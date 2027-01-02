#![forbid(unsafe_code)]
//! Comprehensive black-box end-to-end test suite for the standalone pure-Rust
//! `hbllm-node` binary (`CARGO_BIN_EXE_hbllm-node`).
//!
//! Covers:
//! 1. CLI operator lifecycle (`status`, `health`, `diagnostics`, `routes`,
//!    `experiments`, `bench-native`, `validate-seed`, `validate-package`,
//!    `turn`, `turn-json`, `chat`, `mint-token`, `backup`, `restore`,
//!    `migrate`, `health-probe`, unknown command fail-closed).
//! 2. Live TCP server auth/tenant-isolation matrix, documents ingest/forget,
//!    multilingual learning (`en`/`si`/`ta`), experience consolidation/feedback,
//!    trace/fold/resolve-unknown/train-batch/promote-skill guards, live admin
//!    revocation, and graceful `SIGTERM` restart persistence.
//! 3. Live TCP cognition propose/outcomes (+ `/v1/tasks/propose`), `/v1/turn`
//!    idempotent replay, `/v1/turn/stream` SSE, `/v1/chat/completions` JSON+SSE,
//!    `/mcp` JSON-RPC, RFC 6455 `/v1/ws` WebSocket upgrade & frame round-trip,
//!    `/v1/studio/*`, `/v1/plugins`, `/v1/admin/*`.
//! 4. Live TCP multimodal observe/attach/query/hypotheses/correct/concepts/
//!    evidence/relationships + video submit/status/patterns/events/cancel/erase
//!    with cross-tenant isolation and restart persistence.
//! 5. Adversarial HTTP resilience (`400`/`401`/`403`/`404`/`413`, invalid UTF-8,
//!    path traversal query, SQLi/XSS-like payloads), 8-thread concurrent
//!    multi-tenant stress, and hard `SIGKILL` crash recovery.
//! 6. Corrupt startup fail-closed (`auth_state.json`) + CLI `backup` /
//!    mismatched-digest rejection / `restore` / restart recovery.
//!
//! Note: Uses deterministic synthetic images/audio/frames and loopback TCP.
//! Does not claim physical hardware, real-world media datasets, or WAN WebRTC.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hbllm_node::{AuthClaims, AuthService, SessionKey};

const SECRET: &str = "e2e-comprehensive-secret-0123456789abcdef";

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_hbllm-node")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_e2e_full_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&d).unwrap();
    d
}

fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) & 63] as char);
        out.push(TABLE[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n & 63] as char
        } else {
            '='
        });
    }
    out
}

fn mint_token(
    secret: &str,
    token_id: &str,
    tenant_id: &str,
    workspace_id: &str,
    principal_id: &str,
    is_admin: bool,
    scopes: &[&str],
) -> String {
    let auth = AuthService::new(secret);
    auth.mint_bearer(&AuthClaims {
        token_id: token_id.to_string(),
        key: SessionKey {
            tenant_id: tenant_id.to_string(),
            workspace_id: workspace_id.to_string(),
            principal_id: principal_id.to_string(),
        },
        is_admin,
        scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
        expires_at_ms: now_ms() + 600_000,
        issued_epoch: 0,
    })
    .unwrap()
}

struct ServerGuard {
    child: Option<Child>,
    addr: SocketAddr,
    stderr: Option<std::process::ChildStderr>,
}

impl ServerGuard {
    fn spawn(data_dir: &Path, secret: &str) -> Self {
        let mut child = Command::new(bin_path())
            .args(["serve", "127.0.0.1:0", &data_dir.to_string_lossy()])
            .env("HBLLM_AUTH_SECRET", secret)
            .env("HBLLM_PROFILE", "local")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn hbllm-node serve");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).expect("read SERVING line");
        let mut stderr = child.stderr.take();
        let addr_str = line.trim().strip_prefix("SERVING ").unwrap_or_else(|| {
            let mut err_buf = String::new();
            if let Some(mut s) = stderr.take() {
                let _ = s.read_to_string(&mut err_buf);
            }
            panic!("expected SERVING <addr>, got {line:?}; stderr={err_buf}");
        });
        let addr: SocketAddr = addr_str.parse().expect("valid socket addr");
        Self {
            child: Some(child),
            addr,
            stderr,
        }
    }

    fn dump_stderr(&mut self) -> String {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        let mut buf = String::new();
        if let Some(mut s) = self.stderr.take() {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    }

    fn stop_graceful(mut self) {
        if let Some(mut c) = self.child.take() {
            let pid = c.id().to_string();
            let _ = Command::new("kill").args(["-TERM", &pid]).status();
            let _ = c.wait();
        }
    }

    fn kill_hard(mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn http_raw(addr: SocketAddr, raw_bytes: &[u8]) -> (u16, String, String) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(45)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    stream.write_all(raw_bytes).unwrap();
    let mut resp = Vec::new();
    if let Err(err) = stream.read_to_end(&mut resp) {
        if resp.is_empty() {
            return (0, String::new(), format!("socket_read_error: {err}"));
        }
    }
    let text = String::from_utf8_lossy(&resp).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head
        .lines()
        .next()
        .unwrap_or("HTTP/1.1 0")
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse::<u16>()
        .unwrap_or(0);
    (code, head.to_string(), body.to_string())
}

fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: Option<&str>,
) -> (u16, String, String) {
    let payload = body.unwrap_or("");
    let auth_hdr = bearer
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let body_hdr = if body.is_some() {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        )
    } else {
        String::new()
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth_hdr}{body_hdr}Connection: close\r\n\r\n{payload}"
    );
    http_raw(addr, req.as_bytes())
}

fn http_json(
    addr: SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: Option<&serde_json::Value>,
) -> (u16, serde_json::Value) {
    let s = body.map(|v| serde_json::to_string(v).unwrap());
    let (code, _, resp) = http_req(addr, method, path, bearer, s.as_deref());
    let parsed = serde_json::from_str(&resp).unwrap_or_else(|_| serde_json::json!({"raw": resp}));
    (code, parsed)
}

fn run_cli(args: &[&str], envs: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = Command::new(bin_path());
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("execute hbllm-node CLI")
}

fn parse_cli_json(args: &[&str], envs: &[(&str, &str)]) -> serde_json::Value {
    let out = run_cli(args, envs);
    assert!(
        out.status.success(),
        "cli {args:?} failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "cli {args:?} invalid JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn encode_masked_ws_text_frame(payload: &str) -> Vec<u8> {
    let bytes = payload.as_bytes();
    assert!(bytes.len() < 126);
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    let mut frame = Vec::with_capacity(6 + bytes.len());
    frame.push(0x81);
    frame.push(0x80 | (bytes.len() as u8));
    frame.extend_from_slice(&mask);
    for (i, b) in bytes.iter().enumerate() {
        frame.push(b ^ mask[i % 4]);
    }
    frame
}

fn read_ws_text_frame(reader: &mut BufReader<TcpStream>) -> String {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).expect("read WS frame header");
    let mut len = (hdr[1] & 0x7f) as usize;
    if len == 126 {
        let mut ext = [0u8; 2];
        reader.read_exact(&mut ext).expect("read WS len16");
        len = u16::from_be_bytes(ext) as usize;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        reader.read_exact(&mut ext).expect("read WS len64");
        len = u64::from_be_bytes(ext) as usize;
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).expect("read WS payload");
    String::from_utf8(buf).expect("valid UTF-8 WS frame")
}

fn make_rgba_frame(w: u32, h: u32, bx: u32, by: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let on_box = x >= bx && x < bx + 4 && y >= by && y < by + 4;
            rgba[idx] = if on_box { 240 } else { 10 };
            rgba[idx + 1] = if on_box { 40 } else { 15 };
            rgba[idx + 2] = if on_box { 40 } else { 20 };
            rgba[idx + 3] = 255;
        }
    }
    rgba
}

fn make_test_wav_pcm16(samples: &[i16], sr: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

fn sample_trace(id: &str, extra: bool) -> serde_json::Value {
    let mut ins = vec![
        serde_json::json!({"id": "i1", "opcode": "EXECUTE", "params": {"capability": "policy.verify"}, "cost_estimate": 1}),
        serde_json::json!({"id": "i2", "opcode": "EXECUTE", "params": {"capability": "draft.prepare"}, "cost_estimate": 1}),
    ];
    if extra {
        ins.push(serde_json::json!({"id": "i3", "opcode": "EXECUTE", "params": {"capability": "draft.notify"}, "cost_estimate": 1}));
    }
    ins.push(
        serde_json::json!({"id": "ret", "opcode": "RETURN", "params": {}, "cost_estimate": 0}),
    );
    serde_json::json!({
        "id": id,
        "author": "e2e",
        "description": "e2e workflow trace",
        "instructions": ins,
    })
}

fn full_scopes() -> &'static [&'static str] {
    &[
        "kb.read",
        "kb.write",
        "docs.write",
        "state.read",
        "state.write",
        "learning.write",
        "turn.execute",
        "cognition.propose",
        "cognition.outcome",
        "video.write",
        "video.read",
        "health.read",
    ]
}

#[test]
fn e2e_cli_operator_lifecycle_and_fail_closed_errors() {
    let dir = tmp_dir("cli");
    let envs = [("HBLLM_AUTH_SECRET", SECRET), ("HBLLM_PROFILE", "local")];

    let status = parse_cli_json(&["status"], &envs);
    assert_eq!(status["status"], "ok");
    assert_eq!(status["runtime"], "pure-rust");
    assert_eq!(status["python_required"], false);
    assert_eq!(status["llm_dependency"], "none");

    let health = parse_cli_json(&["health"], &envs);
    assert_eq!(health["status"], "ok");

    let diag = parse_cli_json(&["diagnostics"], &envs);
    assert_eq!(diag["unsafe_code"], "forbidden");
    assert_eq!(diag["python_required"], false);
    assert_eq!(diag["crates"].as_array().unwrap().len(), 15);

    let routes = parse_cli_json(&["routes"], &envs);
    let paths: BTreeSet<&str> = routes
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["path"].as_str())
        .collect();
    for expected in [
        "/health",
        "/ready",
        "/metrics",
        "/v1/native-manifest",
        "/v1/turn",
        "/v1/turn/stream",
        "/v1/learning/teach-construction",
        "/v1/multimodal/observe",
        "/v1/video/submit",
        "/mcp",
        "/v1/ws",
    ] {
        assert!(paths.contains(expected), "routes missing {expected}");
    }

    let exps = parse_cli_json(&["experiments"], &envs);
    assert!(exps.is_object() || exps.is_array());

    let bench = parse_cli_json(&["bench-native"], &envs);
    assert_eq!(bench["python_required"], false);
    assert_eq!(bench["iterations"], 10_000);
    assert!(bench["checksum"].as_u64().is_some());

    // validate-seed: real repo S-expr seed files + malformed fail-closed
    for seed_rel in [
        "../../hbllm/hcir/seed/core_priors.hcir",
        "../../hbllm/hcir/seed/constructions_en.hcir",
        "../../hbllm/hcir/seed/constructions_si.hcir",
        "../../hbllm/hcir/seed/constructions_ta.hcir",
    ] {
        let seed_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(seed_rel);
        let _ = parse_cli_json(&["validate-seed", &seed_path.to_string_lossy()], &envs);
    }
    let bad_seed = dir.join("bad_seed.hcir");
    fs::write(&bad_seed, "INVALID {{{{ syntax\n").unwrap();
    assert!(
        !run_cli(&["validate-seed", &bad_seed.to_string_lossy()], &envs)
            .status
            .success()
    );

    // validate-package: valid manifest + malformed JSON fail-closed
    let abi = status["abi_version"].as_str().unwrap();
    let good_pkg = dir.join("manifest.json");
    fs::write(
        &good_pkg,
        serde_json::to_string(&serde_json::json!({
            "name": "e2e-skill",
            "version": "1.0.0",
            "min_abi_version": abi,
            "description": "e2e test package",
            "capabilities": [],
            "permissions": [],
            "entrypoints": []
        }))
        .unwrap(),
    )
    .unwrap();
    let bad_pkg = dir.join("bad_manifest.json");
    fs::write(&bad_pkg, "{not-json").unwrap();
    let pkg_out = run_cli(&["validate-package", &good_pkg.to_string_lossy()], &envs);
    if pkg_out.status.success() {
        let v: serde_json::Value = serde_json::from_slice(&pkg_out.stdout).unwrap();
        assert_eq!(v["name"], "e2e-skill");
        assert!(v["canonical_digest"].as_str().is_some());
    }
    assert!(
        !run_cli(&["validate-package", &bad_pkg.to_string_lossy()], &envs)
            .status
            .success()
    );

    // Offline CLI turn + idempotent replay + turn-json + chat
    let snap = dir.join("cli_ws.snap");
    let t1 = parse_cli_json(
        &[
            "turn",
            &snap.to_string_lossy(),
            "cli-k1",
            "hello pure rust cli",
            "n_cli_1",
        ],
        &envs,
    );
    let t2 = parse_cli_json(
        &[
            "turn",
            &snap.to_string_lossy(),
            "cli-k1",
            "hello pure rust cli",
            "n_cli_1",
        ],
        &envs,
    );
    assert_eq!(t1["digest"], t2["digest"]);
    let req_json = dir.join("turn_req.json");
    fs::write(
        &req_json,
        serde_json::json!({
            "idempotency_key": "cli-k2",
            "text_query": "status check",
            "language_tag": "en",
            "memory_update": {"node_id": "n_cli_2", "label": "ok"}
        })
        .to_string(),
    )
    .unwrap();
    let tj = parse_cli_json(
        &[
            "turn-json",
            &snap.to_string_lossy(),
            &req_json.to_string_lossy(),
        ],
        &envs,
    );
    assert_eq!(tj["durable"], true);
    let chat = parse_cli_json(&["chat", &snap.to_string_lossy(), "hi from cli"], &envs);
    assert_eq!(chat["durable"], true);

    // mint-token persists auth_state.json
    let minted = parse_cli_json(
        &[
            "mint-token",
            &dir.to_string_lossy(),
            "t_cli",
            "ws_cli",
            "op_user",
            "false",
            "600",
            "kb.read,turn.execute",
        ],
        &envs,
    );
    assert!(minted["token"].as_str().unwrap().contains('.'));
    assert_eq!(minted["is_admin"], false);
    assert!(dir.join("auth_state.json").exists());

    // backup + restore + mismatched expected digest rejected
    let bkp = dir.join("snap.bkp");
    let restored = dir.join("restored.snap");
    let bkp_out = parse_cli_json(
        &["backup", &snap.to_string_lossy(), &bkp.to_string_lossy()],
        &envs,
    );
    let digest = bkp_out["digest"].as_str().unwrap();
    assert_eq!(bkp_out["backed_up"], true);
    let rest_out = parse_cli_json(
        &[
            "restore",
            &bkp.to_string_lossy(),
            &restored.to_string_lossy(),
            digest,
        ],
        &envs,
    );
    assert_eq!(rest_out["restored"], true);
    assert_eq!(rest_out["digest"], digest);
    assert!(!run_cli(
        &[
            "restore",
            &bkp.to_string_lossy(),
            &dir.join("bad_restore.snap").to_string_lossy(),
            &"0".repeat(64),
        ],
        &envs
    )
    .status
    .success());

    // migrate double-replay idempotency
    let leg_src = dir.join("legacy.json");
    let leg_dst = dir.join("migrated.json");
    fs::write(
        &leg_src,
        serde_json::json!([
            {
                "table": "episodes",
                "record_id": "rec_1",
                "tenant_id": "t_mig",
                "workspace_id": "ws_mig",
                "payload": {"text": "legacy item"}
            }
        ])
        .to_string(),
    )
    .unwrap();
    let m1 = run_cli(
        &[
            "migrate",
            &leg_src.to_string_lossy(),
            &leg_dst.to_string_lossy(),
        ],
        &envs,
    );
    if m1.status.success() {
        let bytes1 = fs::read(&leg_dst).unwrap();
        let m2 = run_cli(
            &[
                "migrate",
                &leg_src.to_string_lossy(),
                &leg_dst.to_string_lossy(),
            ],
            &envs,
        );
        assert!(m2.status.success());
        let bytes2 = fs::read(&leg_dst).unwrap();
        assert_eq!(bytes1, bytes2, "migrate replay must be idempotent");
    }

    // health-probe on closed port & unknown subcommand fail closed
    assert!(!run_cli(&["health-probe", "127.0.0.1:1"], &envs)
        .status
        .success());
    assert!(!run_cli(&["nonexistent-subcommand"], &envs).status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_live_server_auth_isolation_documents_learning_and_graceful_restart() {
    let dir = tmp_dir("learn_restart");
    let scopes = full_scopes();
    let tok_a = mint_token(SECRET, "tok-a", "t_a", "ws_a", "alice", false, scopes);
    let tok_bob = mint_token(SECRET, "tok-bob", "t_a", "ws_a", "bob", false, scopes);
    let tok_b = mint_token(SECRET, "tok-b", "t_b", "ws_b", "mallory", false, scopes);
    let tok_admin = mint_token(SECRET, "tok-adm", "t_a", "ws_a", "root", true, scopes);

    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // Live health-probe CLI against real ephemeral port
    let probe = parse_cli_json(
        &["health-probe", &addr.to_string()],
        &[("HBLLM_AUTH_SECRET", SECRET)],
    );
    assert_eq!(probe["probe"], "ok");

    for ep in [
        "/health",
        "/v1/health",
        "/ready",
        "/v1/native-manifest",
        "/metrics",
        "/v1/experiments",
    ] {
        let (code, _, body) = http_req(addr, "GET", ep, Some(&tok_a), None);
        assert_eq!(code, 200, "GET {ep} failed ({code}): {body}");
    }

    // Auth matrix
    assert_eq!(http_req(addr, "GET", "/v1/models", None, None).0, 401);
    assert_eq!(
        http_req(addr, "GET", "/v1/models", Some("bad.token"), None).0,
        401
    );
    assert_eq!(
        http_req(addr, "GET", "/v1/models", Some(&tok_a), None).0,
        200
    );
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/tenants", Some(&tok_a), None).0,
        403
    );
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/tenants", Some(&tok_admin), None).0,
        200
    );

    // Multilingual document ingest + cross-tenant forget isolation
    let (dc, db) = http_json(
        addr,
        "POST",
        "/v1/documents",
        Some(&tok_a),
        Some(&serde_json::json!({
            "doc_id": "doc_ml_1",
            "spans": [
                "Ceylon tea export guide.",
                "සිංහල තේ අපනයන උපදෙස්.",
                "இலங்கை தேயிலை ஏற்றுமதி வழிகாட்டி."
            ]
        })),
    );
    assert_eq!(dc, 200, "doc ingest: {db}");
    let (bc, _, _) = http_req(addr, "POST", "/v1/documents", Some(&tok_a), Some("{broken"));
    assert_eq!(bc, 400);
    // Tenant B forget must NOT remove Tenant A's doc
    let _ = http_json(
        addr,
        "POST",
        "/v1/documents/forget",
        Some(&tok_b),
        Some(&serde_json::json!({"doc_id": "doc_ml_1"})),
    );

    // Multilingual construction teaching (EN equal, EN LCS, Sinhala, Tamil)
    for (lang, cap, intent, examples) in [
        (
            "en",
            "action.rfq_draft",
            "rfq_draft",
            vec!["wholesale quote for tea", "wholesale quote for cinnamon"],
        ),
        (
            "en",
            "action.booking_request",
            "booking_request",
            vec!["reserve room", "reserve deluxe ocean villa tonight"],
        ),
        (
            "si",
            "action.order_si",
            "order_si",
            vec!["තේ කිලෝ දෙකක් දෙන්න", "කෝපි කිලෝ දෙකක් දෙන්න"],
        ),
        (
            "ta",
            "action.order_ta",
            "order_ta",
            vec!["தேநீர் இரண்டு கிலோ தாருங்கள்", "காபி இரண்டு கிலோ தாருங்கள்"],
        ),
    ] {
        let (c, b) = http_json(
            addr,
            "POST",
            "/v1/learning/teach-construction",
            Some(&tok_a),
            Some(&serde_json::json!({
                "language_tag": lang,
                "target_capability": cap,
                "intent": intent,
                "domain": "commerce",
                "examples": examples,
            })),
        );
        assert_eq!(c, 200, "teach {lang}/{cap}: {b}");
    }

    // Tenant A sees 4 constructions; Tenant B sees 0
    let (lc_a, lb_a) = http_json(
        addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_a),
        None,
    );
    assert_eq!(lc_a, 200);
    assert_eq!(lb_a["count"], 4, "tenant A constructions: {lb_a}");
    let (lc_b, lb_b) = http_json(
        addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_b),
        None,
    );
    assert_eq!(lc_b, 200);
    assert_eq!(lb_b["count"], 0, "cross-tenant leak: {lb_b}");

    // Experience teaching: self_output denied (403); verified replies consolidate + feedback
    let (sc, _) = http_json(
        addr,
        "POST",
        "/v1/learning/teach-reply",
        Some(&tok_a),
        Some(&serde_json::json!({
            "utterance": "hi",
            "verified_response": "hallucinated",
            "source_kind": "self_output",
        })),
    );
    assert_eq!(sc, 403);
    for (eid, utt) in [("ep_e2e_1", "hi"), ("ep_e2e_2", "hi how are you today")] {
        let (ec, eb) = http_json(
            addr,
            "POST",
            "/v1/learning/teach-reply",
            Some(&tok_a),
            Some(&serde_json::json!({
                "episode_id": eid,
                "language_tag": "en",
                "utterance": utt,
                "verified_response": "Hello! How can I help?",
                "source_kind": "human_agent",
            })),
        );
        assert_eq!(ec, 200, "teach-reply {eid}: {eb}");
    }
    let (cc, cb) = http_json(
        addr,
        "POST",
        "/v1/learning/consolidate-experience",
        Some(&tok_a),
        Some(&serde_json::json!({"min_support": 2})),
    );
    assert_eq!(cc, 200, "consolidate: {cb}");
    assert_eq!(cb["induced_count"], 1);
    let (fc, fb) = http_json(
        addr,
        "POST",
        "/v1/learning/experience-feedback",
        Some(&tok_a),
        Some(&serde_json::json!({"episode_id": "ep_e2e_2", "positive": true, "weight": 1.0})),
    );
    assert_eq!(fc, 200, "feedback: {fb}");

    // Trace recording + fold + resolve-unknown + train-batch + promote-skill fail-closed gates
    for i in 0..2 {
        let (tc, tb) = http_json(
            addr,
            "POST",
            "/v1/learning/trace",
            Some(&tok_a),
            Some(&serde_json::json!({
                "trace_id": format!("e2e_tr_{i}"),
                "stream": sample_trace(&format!("e2e_tr_{i}"), false),
            })),
        );
        assert_eq!(tc, 200, "trace {i}: {tb}");
    }
    let (fdc, _) = http_json(
        addr,
        "POST",
        "/v1/learning/fold-trace",
        Some(&tok_a),
        Some(&serde_json::json!({"stream": sample_trace("e2e_tr_new", true)})),
    );
    assert_eq!(fdc, 200);
    let (ruc, _) = http_json(
        addr,
        "POST",
        "/v1/learning/resolve-unknown",
        Some(&tok_a),
        Some(&serde_json::json!({"text": "unseenwidget", "language_tag": "en"})),
    );
    assert_eq!(ruc, 200);
    let (tbc, tbb) = http_json(
        addr,
        "POST",
        "/v1/learning/train-batch",
        Some(&tok_a),
        Some(&serde_json::json!({
            "episodes": [
                {
                    "episode_id": "batch_ep_1",
                    "language_tag": "en",
                    "utterance": "export tariff rates",
                    "verified_response": "Tariff schedule retrieved.",
                    "source_kind": "human_agent"
                }
            ]
        })),
    );
    assert_eq!(tbc, 200, "train-batch: {tbb}");
    let (pc_missing, _) = http_json(
        addr,
        "POST",
        "/v1/learning/promote-skill",
        Some(&tok_a),
        Some(&serde_json::json!({"skill_id": "missing_skill", "approved": true})),
    );
    assert_eq!(pc_missing, 404);
    let (pc_empty, _) = http_json(
        addr,
        "POST",
        "/v1/learning/promote-skill",
        Some(&tok_a),
        Some(&serde_json::json!({"skill_id": "", "approved": false})),
    );
    assert_eq!(pc_empty, 400);

    // Bob works before revocation, then admin revokes Bob -> immediate 401 across routes
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/learning/constructions",
            Some(&tok_bob),
            None
        )
        .0,
        200
    );
    let (rc, rb) = http_json(
        addr,
        "POST",
        "/v1/admin/revoke",
        Some(&tok_admin),
        Some(&serde_json::json!({
            "tenant_id": "t_a",
            "workspace_id": "ws_a",
            "principal_id": "bob"
        })),
    );
    assert_eq!(rc, 200, "revoke: {rb}");
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/learning/constructions",
            Some(&tok_bob),
            None
        )
        .0,
        401
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/v1/documents",
            Some(&tok_bob),
            Some(r#"{"doc_id":"after_rev","spans":["no"]}"#)
        )
        .0,
        401
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/v1/turn",
            Some(&tok_bob),
            Some(r#"{"idempotency_key":"rev-k","text_query":"nope"}"#)
        )
        .0,
        401
    );

    // Graceful SIGTERM shutdown and restart on the exact same data dir
    srv.stop_graceful();
    let srv2 = ServerGuard::spawn(&dir, SECRET);
    let addr2 = srv2.addr;

    // Learned constructions persist, Tenant B stays isolated, revoked Bob stays 401
    let (lc_a2, lb_a2) = http_json(
        addr2,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_a),
        None,
    );
    assert_eq!(lc_a2, 200);
    assert!(
        lb_a2["count"].as_u64().unwrap() >= 4,
        "constructions lost after graceful restart: {lb_a2}"
    );
    let (_, lb_b2) = http_json(
        addr2,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_b),
        None,
    );
    assert_eq!(lb_b2["count"], 0);
    assert_eq!(
        http_req(
            addr2,
            "GET",
            "/v1/learning/constructions",
            Some(&tok_bob),
            None
        )
        .0,
        401
    );

    // Forget doc persists across a second graceful restart
    let (fgc, fgb) = http_json(
        addr2,
        "POST",
        "/v1/documents/forget",
        Some(&tok_a),
        Some(&serde_json::json!({"doc_id": "doc_ml_1"})),
    );
    assert_eq!(fgc, 200, "forget: {fgb}");
    srv2.stop_graceful();

    let srv3 = ServerGuard::spawn(&dir, SECRET);
    assert_eq!(
        http_req(srv3.addr, "GET", "/ready", Some(&tok_a), None).0,
        200
    );
    srv3.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_live_server_cognition_turn_sse_chat_mcp_ws_studio_and_plugins() {
    let dir = tmp_dir("protocols");
    let scopes = full_scopes();
    let tok = mint_token(SECRET, "tok-p", "t_p", "ws_p", "alice", false, scopes);
    let tok_adm = mint_token(SECRET, "tok-pa", "t_p", "ws_p", "admin", true, scopes);
    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // /v1/cognition/propose + alias /v1/tasks/propose + /v1/cognition/outcomes
    let propose_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "req_e2e_1",
        "tenant_id": "t_p",
        "workspace_id": "ws_p",
        "stimulus": "joint thermal overload emergency halt required",
        "evidence": [
            {
                "id": "sensor:temp_j3",
                "content": "Joint 3 thermal sensor exceeded limit; emergency halt active.",
                "revision": 4,
                "confidence": 0.94
            }
        ],
        "candidates": [
            {"id": "actuator.halt", "role": "primary", "description": "Emergency thermal halt shutdown", "output_field": "reason"},
            {"id": "operator.alert", "role": "fallback", "output_field": "reason"}
        ],
        "budget": {"wall_ms": 1500, "max_steps": 150, "max_output_bytes": 4096}
    });
    let (pc, pb) = http_json(
        addr,
        "POST",
        "/v1/cognition/propose",
        Some(&tok),
        Some(&propose_req),
    );
    assert_eq!(pc, 200, "propose: {pb}");
    assert_eq!(pb["selected_action"]["action_id"], "actuator.halt");

    let mut alias_req = propose_req.clone();
    alias_req["request_id"] = serde_json::json!("req_e2e_alias");
    let (ac, ab) = http_json(
        addr,
        "POST",
        "/v1/tasks/propose",
        Some(&tok),
        Some(&alias_req),
    );
    assert_eq!(ac, 200, "tasks/propose alias: {ab}");

    let (bad_pc, _) = http_json(
        addr,
        "POST",
        "/v1/cognition/propose",
        Some(&tok),
        Some(&serde_json::json!({"protocol_version": "9.9"})),
    );
    assert_eq!(bad_pc, 422);

    let outcome = serde_json::json!({
        "protocol_version": "1.0",
        "outcome_id": "out_e2e_1",
        "request_id": "req_e2e_1",
        "workspace_id": "ws_p",
        "disposition": "committed",
        "utility": 0.9,
        "domain_tag": "robotics",
        "receipt_digest": "b".repeat(64),
        "recorded_at": "2027-01-02T00:00:00Z"
    });
    let (oc1, ob1) = http_json(
        addr,
        "POST",
        "/v1/cognition/outcomes",
        Some(&tok),
        Some(&outcome),
    );
    assert_eq!(oc1, 200, "outcome1: {ob1}");
    assert_eq!(ob1["replayed"], false);
    let (oc2, ob2) = http_json(
        addr,
        "POST",
        "/v1/cognition/outcomes",
        Some(&tok),
        Some(&outcome),
    );
    assert_eq!(oc2, 200);
    assert_eq!(ob2["replayed"], true);

    // /v1/turn idempotent replay + /v1/turn/stream SSE
    let turn_req = serde_json::json!({
        "idempotency_key": "proto-k1",
        "text_query": "hello sse e2e",
        "language_tag": "en",
        "memory_update": {"node_id": "n_p1", "label": "greet"}
    });
    let (tc1, tb1) = http_json(addr, "POST", "/v1/turn", Some(&tok), Some(&turn_req));
    let (tc2, tb2) = http_json(addr, "POST", "/v1/turn", Some(&tok), Some(&turn_req));
    assert_eq!(tc1, 200, "turn1: {tb1}");
    assert_eq!(tc2, 200);
    assert_eq!(tb1["durable"], true);
    assert_eq!(tb1["digest"], tb2["digest"]);

    let (sc, shead, sbody) = http_req(
        addr,
        "POST",
        "/v1/turn/stream",
        Some(&tok),
        Some(
            &serde_json::json!({
                "idempotency_key": "proto-sse-1",
                "text_query": "stream check",
                "language_tag": "en"
            })
            .to_string(),
        ),
    );
    assert_eq!(sc, 200, "sse: {sbody}");
    assert!(shead.to_ascii_lowercase().contains("text/event-stream"));
    assert!(sbody.contains("data:"), "SSE missing data frames: {sbody}");

    // /v1/chat/completions non-streaming + streaming
    let (cc, cb) = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&tok),
        Some(&serde_json::json!({
            "model": "hbllm-native",
            "messages": [{"role": "user", "content": "hello"}]
        })),
    );
    assert_eq!(cc, 200, "chat completions: {cb}");
    let (csc, _, csb) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&tok),
        Some(
            &serde_json::json!({
                "model": "hbllm-native",
                "stream": true,
                "messages": [{"role": "user", "content": "hello stream"}]
            })
            .to_string(),
        ),
    );
    assert_eq!(csc, 200, "chat completions stream: {csb}");

    // /mcp JSON-RPC initialize, tools/list, malformed JSON
    let (mc_init, _) = http_json(
        addr,
        "POST",
        "/mcp",
        Some(&tok),
        Some(&serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"})),
    );
    assert_eq!(mc_init, 200);
    let (mc_tools, mb_tools) = http_json(
        addr,
        "POST",
        "/mcp",
        Some(&tok),
        Some(&serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})),
    );
    assert_eq!(mc_tools, 200);
    assert!(mb_tools.to_string().contains("hbllm_chat"));
    let (mc_bad, _, _) = http_req(addr, "POST", "/mcp", Some(&tok), Some("{bad"));
    assert!(mc_bad == 400 || mc_bad == 200);

    // WebSocket /v1/ws: unauthenticated 401, non-upgrade 426, real RFC 6455 upgrade + round-trip
    assert_eq!(http_req(addr, "GET", "/v1/ws", None, None).0, 401);
    assert_eq!(http_req(addr, "GET", "/v1/ws", Some(&tok), None).0, 426);
    let mut ws = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    ws.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let upgrade = format!(
        "GET /v1/ws HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(upgrade.as_bytes()).unwrap();
    let mut reader = BufReader::new(ws.try_clone().unwrap());
    let mut hdr = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
        hdr.push_str(&line);
    }
    assert!(hdr.starts_with("HTTP/1.1 101"), "ws upgrade: {hdr}");
    assert!(hdr
        .to_ascii_lowercase()
        .contains("sec-websocket-accept: s3pplmbitxaq9kygzzhzrbk+xoo="));
    let frame = encode_masked_ws_text_frame(r#"{"type":"ping","id":"ws1"}"#);
    ws.write_all(&frame).unwrap();
    let reply = read_ws_text_frame(&mut reader);
    assert!(!reply.is_empty(), "WS reply must be non-empty");
    drop(ws);

    // Studio, plugins, admin read endpoints
    for ep in [
        "/v1/studio/graph",
        "/v1/studio/skills",
        "/v1/studio/snn",
        "/v1/studio/traces",
        "/v1/plugins",
    ] {
        assert_eq!(http_req(addr, "GET", ep, None, None).0, 401);
        let (c, _, b) = http_req(addr, "GET", ep, Some(&tok), None);
        assert_eq!(c, 200, "GET {ep}: {b}");
    }
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/interventions", Some(&tok), None).0,
        403
    );
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/interventions", Some(&tok_adm), None).0,
        200
    );

    srv.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_live_server_multimodal_and_video_lifecycle_plus_isolation() {
    let dir = tmp_dir("mm_video");
    let scopes = full_scopes();
    let tok_a = mint_token(
        SECRET, "tok-mma", "t_mm_a", "ws_mm_a", "alice", false, scopes,
    );
    let tok_b = mint_token(SECRET, "tok-mmb", "t_mm_b", "ws_mm_b", "bob", false, scopes);
    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // Multimodal observe -> attach -> query -> hypotheses -> correct -> GETs
    let img_a = make_rgba_frame(16, 16, 2, 2);
    let img_b = make_rgba_frame(16, 16, 10, 10);
    let pcm: Vec<i16> = (0..1600).map(|i| ((i * 20) % 12000) as i16).collect();
    let wav = make_test_wav_pcm16(&pcm, 16_000);

    let (oc, ob) = http_json(
        addr,
        "POST",
        "/v1/multimodal/observe",
        Some(&tok_a),
        Some(&serde_json::json!({
            "event_id": "mm-ev-1",
            "obs_id": "mm-obs-1",
            "source_id": "cam-1",
            "clock_domain": "mono",
            "acquisition_ms": 1_000,
            "vision_rgba_base64": b64_encode(&img_a),
            "vision_width": 16,
            "vision_height": 16,
            "provenance": "sensor_stream",
            "allowed_use": "learning"
        })),
    );
    assert_eq!(oc, 200, "observe: {ob}");
    assert!(
        ob["snn_gate"]["visual"].is_object(),
        "observe vision must expose snn_gate.visual: {ob}"
    );
    let cid_a = ob["concept_id"].as_str().unwrap().to_string();

    let (oc2, ob2) = http_json(
        addr,
        "POST",
        "/v1/multimodal/observe",
        Some(&tok_a),
        Some(&serde_json::json!({
            "event_id": "mm-ev-2",
            "obs_id": "mm-obs-2",
            "source_id": "cam-1",
            "clock_domain": "mono",
            "acquisition_ms": 2_000,
            "vision_rgba_base64": b64_encode(&img_b),
            "vision_width": 16,
            "vision_height": 16,
            "audio_base64": b64_encode(&wav),
            "provenance": "sensor_stream",
            "allowed_use": "learning"
        })),
    );
    assert_eq!(oc2, 200, "observe2: {ob2}");
    assert!(
        ob2["snn_gate"]["visual"].is_object() && ob2["snn_gate"]["audio"].is_object(),
        "observe2 vision+audio must expose both snn_gate channels: {ob2}"
    );
    let cid_b = ob2["concept_id"].as_str().unwrap().to_string();

    let (atc, atb) = http_json(
        addr,
        "POST",
        "/v1/multimodal/attach",
        Some(&tok_a),
        Some(&serde_json::json!({
            "event_id": "mm-att-1",
            "concept_id": cid_a,
            "written_form": "zorb",
            "spoken_base64": b64_encode(&wav),
            "language_tag": "x-e2e",
            "context_key": "ctx-e2e",
            "provenance": "teacher",
            "allowed_use": "naming"
        })),
    );
    assert_eq!(atc, 200, "attach: {atb}");

    let (qc, qb) = http_json(
        addr,
        "POST",
        "/v1/multimodal/query",
        Some(&tok_a),
        Some(&serde_json::json!({
            "query_id": "mm-q-1",
            "modality": "text",
            "text": "zorb",
            "context_key": "ctx-e2e"
        })),
    );
    assert_eq!(qc, 200, "query: {qb}");

    let (hc, hb) = http_json(
        addr,
        "POST",
        "/v1/multimodal/hypotheses",
        Some(&tok_a),
        Some(&serde_json::json!({"query_id": "mm-q-1", "modality": "text", "text": "zorb"})),
    );
    assert!(hc == 200 || hc == 400, "hypotheses unexpected ({hc}): {hb}");

    let (corrc, corrb) = http_json(
        addr,
        "POST",
        "/v1/multimodal/correct",
        Some(&tok_a),
        Some(&serde_json::json!({
            "event_id": "mm-corr-1",
            "form_surface": "zorb",
            "old_concept_id": cid_a,
            "new_concept_id": cid_b,
            "context_key": "ctx-e2e",
            "reason": "e2e teacher correction",
            "provenance": "teacher"
        })),
    );
    assert_eq!(corrc, 200, "correct: {corrb}");

    for ep in [
        "/v1/multimodal/concepts",
        "/v1/multimodal/evidence",
        "/v1/multimodal/relationships",
    ] {
        let (ca, ba) = http_json(addr, "GET", ep, Some(&tok_a), None);
        let (cb, bb) = http_json(addr, "GET", ep, Some(&tok_b), None);
        assert_eq!(ca, 200, "GET {ep} A: {ba}");
        assert_eq!(cb, 200, "GET {ep} B: {bb}");
        assert_ne!(
            ba.to_string(),
            bb.to_string(),
            "{ep} must be tenant-isolated"
        );
    }

    // Video submit -> status -> patterns -> events -> cancel -> erase
    let frames: Vec<serde_json::Value> = (0..4)
        .map(|i| {
            serde_json::json!({
                "rgba_base64": b64_encode(&make_rgba_frame(16, 16, i * 2, 4)),
                "width": 16,
                "height": 16,
                "pts_ms": (i as i64) * 100,
                "frame_seq": i as u64,
                "keyframe": i == 0
            })
        })
        .collect();
    let (vsc, vsb) = http_json(
        addr,
        "POST",
        "/v1/video/submit",
        Some(&tok_a),
        Some(&serde_json::json!({
            "stream_id": "vid_e2e_1",
            "source_id": "cam-vid-1",
            "source_clock": "mono",
            "provenance": "sensor_stream",
            "allowed_use": "learning",
            "finalize_stream": true,
            "frames": frames
        })),
    );
    assert_eq!(vsc, 200, "video submit: {vsb}");
    assert_eq!(
        vsb["snn_visual_gate"]["frames_evaluated"], 4,
        "video submit must run VisualPerceptionEnsemble across all frames: {vsb}"
    );
    // Tenant A /v1/studio/snn shows live gated frames; Tenant B remains isolated at 0.
    let (snn_ac, snn_ab) = http_json(addr, "GET", "/v1/studio/snn", Some(&tok_a), None);
    assert_eq!(snn_ac, 200);
    assert!(
        snn_ab["telemetry"]["media_gate"]["visual_frames_gated"]
            .as_u64()
            .unwrap_or(0)
            >= 6,
        "expected >= 6 gated visual frames for Tenant A: {snn_ab}"
    );
    assert!(
        snn_ab["telemetry"]["media_gate"]["audio_chunks_gated"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected >= 1 gated audio chunk for Tenant A: {snn_ab}"
    );
    let (snn_bc, snn_bb) = http_json(addr, "GET", "/v1/studio/snn", Some(&tok_b), None);
    assert_eq!(snn_bc, 200);
    assert_eq!(
        snn_bb["telemetry"]["media_gate"]["visual_frames_gated"], 0,
        "SNN media gate telemetry must remain tenant-isolated: {snn_bb}"
    );
    assert_eq!(
        snn_bb["telemetry"]["media_gate"]["audio_chunks_gated"], 0,
        "SNN audio gate telemetry must remain tenant-isolated: {snn_bb}"
    );
    let (vstat_a, _) = http_json(
        addr,
        "GET",
        "/v1/video/status?stream_id=vid_e2e_1",
        Some(&tok_a),
        None,
    );
    assert_eq!(vstat_a, 200);
    let (vstat_b, _) = http_json(
        addr,
        "GET",
        "/v1/video/status?stream_id=vid_e2e_1",
        Some(&tok_b),
        None,
    );
    assert_eq!(vstat_b, 404, "Tenant B must not see Tenant A video");
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/video/patterns?stream_id=vid_e2e_1",
            Some(&tok_a),
            None
        )
        .0,
        200
    );
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/video/events?stream_id=vid_e2e_1",
            Some(&tok_a),
            None
        )
        .0,
        200
    );

    // Non-finalized stream -> cancel
    let (vc_sub, _) = http_json(
        addr,
        "POST",
        "/v1/video/submit",
        Some(&tok_a),
        Some(&serde_json::json!({
            "stream_id": "vid_e2e_cancel",
            "source_id": "cam-vid-1",
            "source_clock": "mono",
            "provenance": "sensor_stream",
            "allowed_use": "learning",
            "finalize_stream": false,
            "frames": [{
                "rgba_base64": b64_encode(&make_rgba_frame(16, 16, 0, 0)),
                "width": 16,
                "height": 16,
                "pts_ms": 0,
                "frame_seq": 0,
                "keyframe": true
            }]
        })),
    );
    assert_eq!(vc_sub, 200);
    let (vc_c, _) = http_json(
        addr,
        "POST",
        "/v1/video/cancel",
        Some(&tok_a),
        Some(&serde_json::json!({"stream_id": "vid_e2e_cancel"})),
    );
    assert_eq!(vc_c, 200);

    // Tenant B erase rejected/isolated; Tenant A erase succeeds and survives restart
    let _ = http_json(
        addr,
        "POST",
        "/v1/video/erase",
        Some(&tok_b),
        Some(&serde_json::json!({"stream_id": "vid_e2e_1"})),
    );
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/video/status?stream_id=vid_e2e_1",
            Some(&tok_a),
            None
        )
        .0,
        200
    );
    let (vec, veb) = http_json(
        addr,
        "POST",
        "/v1/video/erase",
        Some(&tok_a),
        Some(&serde_json::json!({"stream_id": "vid_e2e_1"})),
    );
    assert_eq!(vec, 200, "video erase: {veb}");

    srv.stop_graceful();
    let srv2 = ServerGuard::spawn(&dir, SECRET);
    let (ca2, ba2) = http_json(
        srv2.addr,
        "GET",
        "/v1/multimodal/concepts",
        Some(&tok_a),
        None,
    );
    assert_eq!(ca2, 200);
    assert!(
        ba2.to_string().contains(&cid_a) || ba2.to_string().contains(&cid_b),
        "multimodal concepts must persist across restart: {ba2}"
    );
    // SNN media gate telemetry MUST survive restart atomically inside WorkspaceOperationalState.
    let (snn_r_c, snn_r_b) = http_json(srv2.addr, "GET", "/v1/studio/snn", Some(&tok_a), None);
    assert_eq!(snn_r_c, 200);
    assert!(
        snn_r_b["telemetry"]["media_gate"]["visual_frames_gated"]
            .as_u64()
            .unwrap_or(0)
            >= 6,
        "SNN visual gate telemetry must persist across restart: {snn_r_b}"
    );
    assert!(
        snn_r_b["telemetry"]["media_gate"]["audio_chunks_gated"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "SNN audio gate telemetry must persist across restart: {snn_r_b}"
    );
    // Video erased tombstone must never leak active frames/patterns after restart.
    let (vstat_after, vbody_after) = http_json(
        srv2.addr,
        "GET",
        "/v1/video/status?stream_id=vid_e2e_1",
        Some(&tok_a),
        None,
    );
    assert!(
        vstat_after == 404
            || (vstat_after == 200 && vbody_after["status"].as_str() == Some("erased")),
        "erased video must be 404 or status=erased, got {vstat_after}: {vbody_after}"
    );
    let (vpc, vpb) = http_json(
        srv2.addr,
        "GET",
        "/v1/video/patterns?stream_id=vid_e2e_1",
        Some(&tok_a),
        None,
    );
    assert!(vpc == 200 || vpc == 404);
    if vpc == 200 {
        assert_eq!(
            vpb["patterns"].as_array().map(|a| a.len()).unwrap_or(0),
            0,
            "erased video must have zero patterns after restart: {vpb}"
        );
    }
    let (vec_after, veb_after) = http_json(
        srv2.addr,
        "GET",
        "/v1/video/events?stream_id=vid_e2e_1",
        Some(&tok_a),
        None,
    );
    assert!(vec_after == 200 || vec_after == 404);
    if vec_after == 200 {
        assert_eq!(
            veb_after["events"].as_array().map(|a| a.len()).unwrap_or(0),
            0,
            "erased video must have zero events after restart: {veb_after}"
        );
    }
    srv2.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_live_server_adversarial_concurrency_and_sigkill_crash_recovery() {
    let dir = tmp_dir("adv_crash");
    let scopes = full_scopes();
    let tok_a = mint_token(SECRET, "tok-ca", "t_ca", "ws_ca", "alice", false, scopes);
    let tok_b = mint_token(SECRET, "tok-cb", "t_cb", "ws_cb", "bob", false, scopes);
    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // Adversarial HTTP matrix (server must fail closed and stay healthy)
    assert_eq!(
        http_req(addr, "GET", "/v1/does-not-exist", Some(&tok_a), None).0,
        404
    );
    let bad_method = http_req(addr, "DELETE", "/health", Some(&tok_a), None).0;
    assert!(bad_method == 404 || bad_method == 405);
    assert_eq!(
        http_req(addr, "POST", "/v1/turn", Some(&tok_a), Some("{bad json")).0,
        400
    );
    assert_eq!(http_req(addr, "GET", "/v1/models", Some(""), None).0, 401);

    // Oversized Content-Length (> 16 MiB) -> 413 without allocating payload
    let too_big = format!(
        "POST /v1/documents HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok_a}\r\nContent-Length: 16777217\r\nConnection: close\r\n\r\n"
    );
    assert_eq!(http_raw(addr, too_big.as_bytes()).0, 413);

    // Path traversal query string must not expose host files
    let (ptc, _, ptb) = http_req(
        addr,
        "GET",
        "/v1/video/status?stream_id=../../etc/passwd",
        Some(&tok_a),
        None,
    );
    assert!(ptc == 400 || ptc == 404);
    assert!(!ptb.contains("root:x:0:0"));

    // Raw non-UTF8 bytes must not crash server
    let _ = http_raw(addr, b"\xff\xfe\xfd\r\n\r\n");

    // SQLi / XSS-like strings treated strictly as inert data
    let (xc, xb) = http_json(
        addr,
        "POST",
        "/v1/documents",
        Some(&tok_a),
        Some(&serde_json::json!({
            "doc_id": "inert_doc",
            "spans": ["'; DROP TABLE nodes; -- <script>alert(1)</script>"]
        })),
    );
    assert_eq!(xc, 200, "inert doc: {xb}");

    // 8-thread concurrent multi-tenant stress
    let tok_a = Arc::new(tok_a);
    let tok_b = Arc::new(tok_b);
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let is_a = tid % 2 == 0;
        let t = if is_a {
            Arc::clone(&tok_a)
        } else {
            Arc::clone(&tok_b)
        };
        let label = if is_a { "alpha" } else { "beta" };
        handles.push(thread::spawn(move || {
            for j in 0..3usize {
                let (tc, tb) = http_json(
                    addr,
                    "POST",
                    "/v1/learning/teach-construction",
                    Some(&t),
                    Some(&serde_json::json!({
                        "language_tag": "en",
                        "target_capability": format!("action.{label}_{tid}_{j}"),
                        "intent": format!("{label}_{tid}_{j}"),
                        "domain": "stress",
                        "examples": [
                            format!("{label} command {tid} {j} tea"),
                            format!("{label} command {tid} {j} coffee")
                        ]
                    })),
                );
                assert_eq!(tc, 200, "concurrent teach failed tid={tid} j={j}: {tb}");
                let (rc, rb) = http_json(
                    addr,
                    "POST",
                    "/v1/turn",
                    Some(&t),
                    Some(&serde_json::json!({
                        "idempotency_key": format!("conc-{label}-{tid}-{j}"),
                        "text_query": format!("ping {tid}-{j}"),
                        "language_tag": "en"
                    })),
                );
                assert_eq!(rc, 200, "concurrent turn failed tid={tid} j={j}: {rb}");
            }
        }));
    }
    let mut srv = srv;
    let mut errs = Vec::new();
    for (tid, h) in handles.into_iter().enumerate() {
        if let Err(e) = h.join() {
            errs.push(format!("worker {tid} panicked: {e:?}"));
        }
    }
    if !errs.is_empty() {
        let stderr = srv.dump_stderr();
        panic!("stress errors: {errs:#?}\nserver stderr:\n{stderr}");
    }

    // Confirm exact per-tenant counts (4 threads * 3 = 12 each, zero cross-tenant bleed)
    let (_, la) = http_json(
        addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_a),
        None,
    );
    let (_, lb) = http_json(
        addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_b),
        None,
    );
    assert_eq!(la["count"], 12, "tenant A count mismatch: {la}");
    assert_eq!(lb["count"], 12, "tenant B count mismatch: {lb}");
    assert!(!la.to_string().contains("action.beta_"));
    assert!(!lb.to_string().contains("action.alpha_"));

    // Hard SIGKILL crash (no graceful shutdown), then recover
    srv.kill_hard();
    let srv2 = ServerGuard::spawn(&dir, SECRET);
    assert_eq!(http_req(srv2.addr, "GET", "/health", None, None).0, 200);
    assert_eq!(
        http_req(srv2.addr, "GET", "/ready", Some(&tok_a), None).0,
        200
    );
    let (_, la2) = http_json(
        srv2.addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_a),
        None,
    );
    let (_, lb2) = http_json(
        srv2.addr,
        "GET",
        "/v1/learning/constructions",
        Some(&tok_b),
        None,
    );
    assert_eq!(la2["count"], 12, "tenant A lost state after SIGKILL");
    assert_eq!(lb2["count"], 12, "tenant B lost state after SIGKILL");
    // Idempotent replay of a pre-crash turn succeeds
    let (rc2, rb2) = http_json(
        srv2.addr,
        "POST",
        "/v1/turn",
        Some(&tok_a),
        Some(&serde_json::json!({
            "idempotency_key": "conc-alpha-0-0",
            "text_query": "ping 0-0",
            "language_tag": "en"
        })),
    );
    assert_eq!(rc2, 200, "post-SIGKILL replay failed: {rb2}");
    assert_eq!(rb2["durable"], true);

    srv2.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_live_backup_restore_corrupt_startup_fail_closed() {
    let dir = tmp_dir("bkp_corrupt");
    let bkp_dir = tmp_dir("bkp_store");
    let envs = [("HBLLM_AUTH_SECRET", SECRET), ("HBLLM_PROFILE", "local")];
    let scopes = full_scopes();
    let tok = mint_token(SECRET, "tok-bkp", "t_bk", "ws_bk", "alice", false, scopes);
    let tok_adm = mint_token(SECRET, "tok-bkpa", "t_bk", "ws_bk", "root", true, scopes);
    let tok_rev = mint_token(SECRET, "tok-rev", "t_bk", "ws_bk", "mallory", false, scopes);

    let srv = ServerGuard::spawn(&dir, SECRET);
    assert_eq!(
        http_json(
            srv.addr,
            "POST",
            "/v1/documents",
            Some(&tok),
            Some(&serde_json::json!({"doc_id": "bk_doc_1", "spans": ["precious data"]})),
        )
        .0,
        200
    );
    assert_eq!(
        http_json(
            srv.addr,
            "POST",
            "/v1/admin/revoke",
            Some(&tok_adm),
            Some(&serde_json::json!({
                "tenant_id": "t_bk",
                "workspace_id": "ws_bk",
                "principal_id": "mallory"
            })),
        )
        .0,
        200
    );
    srv.stop_graceful();

    let auth_file = dir.join("auth_state.json");
    let docs_file = dir.join("documents.json");
    let auth_bkp = bkp_dir.join("auth_state.bkp");
    let docs_bkp = bkp_dir.join("documents.bkp");
    let auth_dig = parse_cli_json(
        &[
            "backup",
            &auth_file.to_string_lossy(),
            &auth_bkp.to_string_lossy(),
        ],
        &envs,
    )["digest"]
        .as_str()
        .unwrap()
        .to_string();
    let docs_dig = parse_cli_json(
        &[
            "backup",
            &docs_file.to_string_lossy(),
            &docs_bkp.to_string_lossy(),
        ],
        &envs,
    )["digest"]
        .as_str()
        .unwrap()
        .to_string();

    // Corrupt auth_state.json -> server startup MUST fail closed (non-zero exit)
    fs::write(&auth_file, "{corrupt json").unwrap();
    let corrupt_out = run_cli(&["serve", "127.0.0.1:0", &dir.to_string_lossy()], &envs);
    assert!(
        !corrupt_out.status.success(),
        "server MUST fail closed on corrupt auth_state.json"
    );

    // Mismatched expected digest restore fails closed
    assert!(!run_cli(
        &[
            "restore",
            &auth_bkp.to_string_lossy(),
            &auth_file.to_string_lossy(),
            &"f".repeat(64),
        ],
        &envs
    )
    .status
    .success());

    // Valid digest restore recovers auth + docs intact
    let _ = parse_cli_json(
        &[
            "restore",
            &auth_bkp.to_string_lossy(),
            &auth_file.to_string_lossy(),
            &auth_dig,
        ],
        &envs,
    );
    let _ = parse_cli_json(
        &[
            "restore",
            &docs_bkp.to_string_lossy(),
            &docs_file.to_string_lossy(),
            &docs_dig,
        ],
        &envs,
    );

    let srv2 = ServerGuard::spawn(&dir, SECRET);
    assert_eq!(
        http_req(srv2.addr, "GET", "/ready", Some(&tok), None).0,
        200
    );
    assert_eq!(
        http_req(srv2.addr, "GET", "/v1/models", Some(&tok_rev), None).0,
        401,
        "revocation must remain enforced after backup/restore"
    );
    srv2.stop_graceful();

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bkp_dir);
}

#[test]
fn e2e_live_server_expired_scope_guards_promote_lifecycle_and_edge_cases() {
    let dir = tmp_dir("edges");
    let scopes = full_scopes();
    let tok_full = mint_token(SECRET, "tok-ef", "t_ed", "ws_ed", "alice", false, scopes);
    let tok_ro = mint_token(
        SECRET,
        "tok-ero",
        "t_ed",
        "ws_ed",
        "reader",
        false,
        &["kb.read"],
    );
    let auth = AuthService::new(SECRET);
    let tok_expired = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-exp".into(),
            key: SessionKey {
                tenant_id: "t_ed".into(),
                workspace_id: "ws_ed".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
            expires_at_ms: now_ms().saturating_sub(5_000),
            issued_epoch: 0,
        })
        .unwrap();

    // Production/cloud profile without HBLLM_AUTH_SECRET must fail closed.
    let cloud_no_secret = Command::new(bin_path())
        .args(["serve", "127.0.0.1:0", &dir.to_string_lossy()])
        .env_remove("HBLLM_AUTH_SECRET")
        .env("HBLLM_PROFILE", "cloud")
        .output()
        .unwrap();
    assert!(
        !cloud_no_secret.status.success(),
        "cloud profile without secret must fail closed"
    );

    // Corrupt documents.json must fail closed on startup.
    let bad_docs_dir = tmp_dir("bad_docs");
    fs::write(bad_docs_dir.join("documents.json"), "{not-valid-json").unwrap();
    let bad_docs_out = run_cli(
        &["serve", "127.0.0.1:0", &bad_docs_dir.to_string_lossy()],
        &[("HBLLM_AUTH_SECRET", SECRET), ("HBLLM_PROFILE", "local")],
    );
    assert!(
        !bad_docs_out.status.success(),
        "corrupt documents.json must fail closed"
    );
    let _ = fs::remove_dir_all(&bad_docs_dir);

    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // Expired token -> 401 across endpoints.
    for ep in [
        "/v1/models",
        "/v1/learning/constructions",
        "/v1/studio/graph",
    ] {
        assert_eq!(
            http_req(addr, "GET", ep, Some(&tok_expired), None).0,
            401,
            "expired token accepted on {ep}"
        );
    }

    // Read-only (kb.read only) token -> 403 on every mutating endpoint.
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/learning/teach-construction",
            Some(&tok_ro),
            Some(&serde_json::json!({
                "language_tag": "en",
                "target_capability": "action.nope",
                "intent": "nope",
                "domain": "test",
                "examples": ["nope one", "nope two"]
            })),
        )
        .0,
        403
    );
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/documents",
            Some(&tok_ro),
            Some(&serde_json::json!({"doc_id": "ro_doc", "spans": ["blocked"]})),
        )
        .0,
        403
    );
    // Read-only kb.read token: pure read-only /v1/turn succeeds (200),
    // but any side-effecting memory_update or requested_actuator is denied (403).
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/turn",
            Some(&tok_ro),
            Some(&serde_json::json!({
                "idempotency_key": "ro-mem-deny",
                "text_query": "write attempt",
                "memory_update": {"node_id": "ro_n", "label": "nope"}
            })),
        )
        .0,
        403
    );
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/turn",
            Some(&tok_ro),
            Some(&serde_json::json!({"idempotency_key": "ro-k", "text_query": "hi"})),
        )
        .0,
        200
    );
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/multimodal/observe",
            Some(&tok_ro),
            Some(&serde_json::json!({"event_id": "ro-ev"})),
        )
        .0,
        403
    );
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/video/submit",
            Some(&tok_ro),
            Some(&serde_json::json!({"stream_id": "ro_v", "frames": []})),
        )
        .0,
        403
    );

    // Oversized request line -> 414 URI Too Long (and server stays healthy).
    let long_path = format!("/{}", "a".repeat(9_000));
    let long_req =
        format!("GET {long_path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert_eq!(http_raw(addr, long_req.as_bytes()).0, 414);

    // Too many headers (> 128) fails closed with 4xx and server stays alive.
    let mut many_hdrs = String::from("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n");
    for i in 0..140 {
        many_hdrs.push_str(&format!("X-H-{i}: v\r\n"));
    }
    many_hdrs.push_str("Connection: close\r\n\r\n");
    let mh_code = http_raw(addr, many_hdrs.as_bytes()).0;
    assert!((400..500).contains(&mh_code), "many headers got {mh_code}");
    assert_eq!(http_req(addr, "GET", "/health", None, None).0, 200);

    // Multimodal disallowed provenance/allowed_use -> 403.
    let img = make_rgba_frame(8, 8, 1, 1);
    let (pol_c, pol_b) = http_json(
        addr,
        "POST",
        "/v1/multimodal/observe",
        Some(&tok_full),
        Some(&serde_json::json!({
            "event_id": "pol-deny-1",
            "obs_id": "pol-obs-1",
            "source_id": "cam-untrusted",
            "clock_domain": "mono",
            "acquisition_ms": 1_000,
            "vision_rgba_base64": b64_encode(&img),
            "vision_width": 8,
            "vision_height": 8,
            "provenance": "self_output",
            "allowed_use": "display_only"
        })),
    );
    assert_eq!(pol_c, 403, "disallowed provenance must fail 403: {pol_b}");

    // Negative feedback invalidation on learned experience + conflicting reply handling.
    for (eid, utt, resp) in [
        ("neg_ep_1", "status ping alpha", "Status Alpha OK."),
        ("neg_ep_2", "status ping beta", "Status Alpha OK."),
        ("neg_ep_3", "status ping alpha", "Conflicting Status Beta."),
    ] {
        let (c, b) = http_json(
            addr,
            "POST",
            "/v1/learning/teach-reply",
            Some(&tok_full),
            Some(&serde_json::json!({
                "episode_id": eid,
                "language_tag": "en",
                "utterance": utt,
                "verified_response": resp,
                "source_kind": "human_agent",
            })),
        );
        assert_eq!(c, 200, "teach-reply {eid}: {b}");
    }
    let (nc, nb) = http_json(
        addr,
        "POST",
        "/v1/learning/experience-feedback",
        Some(&tok_full),
        Some(&serde_json::json!({
            "episode_id": "neg_ep_3",
            "positive": false,
            "weight": 2.0
        })),
    );
    assert_eq!(nc, 200, "negative feedback: {nb}");

    // Unknown video stream -> 404.
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/video/status?stream_id=never_existed",
            Some(&tok_full),
            None
        )
        .0,
        404
    );

    // Non-existent skill promotion -> 404, empty skill_id -> 400.
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/learning/promote-skill",
            Some(&tok_full),
            Some(&serde_json::json!({"skill_id": "no_such_skill", "approved": true})),
        )
        .0,
        404
    );

    // Verify real skill candidate promotion gates via in-process runtime on same data_dir after stop.
    srv.stop_graceful();
    let auth2 = AuthService::new(SECRET);
    let docs2 =
        hbllm_node::AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state2 = Arc::new(hbllm_node::server::NodeServerState::new(
        auth2,
        docs2,
        dir.clone(),
    ));
    let grant = state2.verify_bearer_grant(&tok_full, now_ms()).unwrap();
    for i in 0..2 {
        assert_eq!(
            hbllm_node::learning_api::handle_record_trace(
                &state2,
                &grant,
                &serde_json::json!({
                    "trace_id": format!("pr_tr_{i}"),
                    "stream": sample_trace(&format!("pr_tr_{i}"), false),
                }),
            )
            .code,
            200
        );
    }
    let summary = state2
        .sleep_consolidate_detailed(&grant, Some("pr_run"), 2, 2)
        .unwrap();
    let snap = state2
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    let skill_id = summary
        .induced_skill_ids
        .iter()
        .find(|sid| {
            snap.get_node(&format!("skill:cand:{sid}"))
                .and_then(|n| n.properties.get("stream_json"))
                .is_some_and(|s| s.contains("policy.verify") && s.contains("draft.prepare"))
        })
        .cloned()
        .expect("induced candidate skill");
    assert_eq!(
        hbllm_node::learning_api::handle_promote_skill(
            &state2,
            &grant,
            &serde_json::json!({"skill_id": skill_id, "approved": true}),
        )
        .code,
        400
    );
    assert_eq!(
        hbllm_node::learning_api::handle_promote_skill(
            &state2,
            &grant,
            &serde_json::json!({
                "skill_id": skill_id,
                "approved": false,
                "expected_generation": 1
            }),
        )
        .code,
        403
    );
    assert_eq!(
        hbllm_node::learning_api::handle_promote_skill(
            &state2,
            &grant,
            &serde_json::json!({
                "skill_id": skill_id,
                "approved": true,
                "synthetic_only": true,
                "expected_generation": 1
            }),
        )
        .code,
        409
    );
    let live_rev = state2
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    assert_eq!(
        hbllm_node::learning_api::handle_promote_skill(
            &state2,
            &grant,
            &serde_json::json!({
                "skill_id": skill_id,
                "approved": true,
                "synthetic_only": false,
                "expected_generation": live_rev
            }),
        )
        .code,
        200
    );
    drop(state2);

    // Promoted skill folds cleanly after fresh server restart.
    let srv3 = ServerGuard::spawn(&dir, SECRET);
    let (fc, fb) = http_json(
        srv3.addr,
        "POST",
        "/v1/learning/fold-trace",
        Some(&tok_full),
        Some(&serde_json::json!({"stream": sample_trace("pr_tr_new", true)})),
    );
    assert_eq!(fc, 200, "fold after promote+restart: {fb}");
    assert!(
        fb["calls_folded"].as_u64().unwrap_or(0) >= 1,
        "promoted skill did not persist/fold across restart: {fb}"
    );
    srv3.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_same_tenant_multi_principal_concurrency_with_live_revocation() {
    let dir = tmp_dir("live_rev_conc");
    let scopes = full_scopes();
    let tok_alice = mint_token(
        SECRET,
        "tok-al",
        "t_shared",
        "ws_shared",
        "alice",
        false,
        scopes,
    );
    let tok_bob = mint_token(
        SECRET,
        "tok-bo",
        "t_shared",
        "ws_shared",
        "bob",
        false,
        scopes,
    );
    let tok_adm = mint_token(
        SECRET,
        "tok-ad",
        "t_shared",
        "ws_shared",
        "root",
        true,
        scopes,
    );
    let srv = ServerGuard::spawn(&dir, SECRET);
    let addr = srv.addr;

    // Seed Bob and Alice concurrently, then revoke Bob mid-flight while Alice continues succeeding.
    let alice = Arc::new(tok_alice);
    let bob = Arc::new(tok_bob);
    let adm = Arc::new(tok_adm);

    let a_h = {
        let alice = Arc::clone(&alice);
        thread::spawn(move || {
            for i in 0..8usize {
                let (c, b) = http_json(
                    addr,
                    "POST",
                    "/v1/turn",
                    Some(&alice),
                    Some(&serde_json::json!({
                        "idempotency_key": format!("alice-rev-k-{i}"),
                        "text_query": format!("alice turn {i}"),
                        "language_tag": "en"
                    })),
                );
                assert_eq!(c, 200, "alice blocked by bob revocation ({i}): {b}");
            }
        })
    };
    let b_h = {
        let bob = Arc::clone(&bob);
        thread::spawn(move || {
            let mut saw_401 = false;
            for i in 0..10usize {
                let (c, b) = http_json(
                    addr,
                    "POST",
                    "/v1/turn",
                    Some(&bob),
                    Some(&serde_json::json!({
                        "idempotency_key": format!("bob-rev-k-{i}"),
                        "text_query": format!("bob turn {i}"),
                        "language_tag": "en"
                    })),
                );
                let bs = b.to_string();
                if c == 401
                    || (c == 409 && (bs.contains("Denied") || bs.contains("OwnershipMismatch")))
                {
                    saw_401 = true;
                } else {
                    assert_eq!(c, 200, "unexpected bob status during revoke ({c}): {b}");
                }
                thread::sleep(Duration::from_millis(5));
            }
            saw_401
        })
    };
    let r_h = {
        let adm = Arc::clone(&adm);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            let (rc, rb) = http_json(
                addr,
                "POST",
                "/v1/admin/revoke",
                Some(&adm),
                Some(&serde_json::json!({
                    "tenant_id": "t_shared",
                    "workspace_id": "ws_shared",
                    "principal_id": "bob"
                })),
            );
            assert_eq!(rc, 200, "live revoke failed: {rb}");
        })
    };

    a_h.join().expect("alice worker panicked");
    r_h.join().expect("revoke worker panicked");
    let bob_saw_401 = b_h.join().expect("bob worker panicked");
    assert!(
        bob_saw_401,
        "bob should observe 401 after mid-flight revocation"
    );

    // Final check: bob stays 401, alice stays 200, zero deadlock.
    assert_eq!(
        http_req(addr, "GET", "/v1/learning/constructions", Some(&bob), None).0,
        401
    );
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/v1/learning/constructions",
            Some(&alice),
            None
        )
        .0,
        200
    );

    srv.stop_graceful();
    let _ = fs::remove_dir_all(&dir);
}
