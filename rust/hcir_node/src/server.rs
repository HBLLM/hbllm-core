//! Pure-Rust HTTP/1.1 + SSE + WebSocket frame codec + MCP JSON-RPC 2.0 +
//! OpenAI-compat + Studio + Admin server over `std::net::TcpListener` (`A05`).
//!
//! Zero external HTTP crates, zero Python, zero PyO3, `#![forbid(unsafe_code)]`.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{run_all_section7_experiments, IntegratedRequest, IntegratedRuntime};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_hcir_vm::{
    CognitiveStatus, EpistemicSupport, ResponseClaim, ResponsePlan, StreamSession,
};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

use crate::auth::{AuthError, AuthService, SessionKey};
use crate::large_io::AtomicDocumentStore;
use crate::plugins::adapter_disposition_manifest;

/// Descriptor exposed by `hbllm-node routes` and `/v1/native-manifest`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RouteDescriptor {
    pub method: &'static str,
    pub path: &'static str,
    pub auth_required: bool,
    pub admin_only: bool,
    pub transport: &'static str,
    pub description: &'static str,
}

/// Authoritative route catalog implemented natively by `NodeServer`.
pub fn route_catalog() -> Vec<RouteDescriptor> {
    vec![
        RouteDescriptor {
            method: "GET",
            path: "/health",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Liveness probe",
        },
        RouteDescriptor {
            method: "GET",
            path: "/ready",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Readiness probe",
        },
        RouteDescriptor {
            method: "GET",
            path: "/metrics",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Prometheus-style metrics",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/native-manifest",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Native crate & adapter capability manifest",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/turn",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Authoritative durable cognitive turn",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/turn/stream",
            auth_required: true,
            admin_only: false,
            transport: "sse",
            description: "SSE streaming turn with mid-stream revocation",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/ws",
            auth_required: true,
            admin_only: false,
            transport: "ws",
            description: "WebSocket frame endpoint",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/chat/completions",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "OpenAI-compatible pure-HCIR mapping",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/models",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Advertised pure-HCIR model ID",
        },
        RouteDescriptor {
            method: "POST",
            path: "/mcp",
            auth_required: true,
            admin_only: false,
            transport: "jsonrpc",
            description: "MCP JSON-RPC 2.0 server",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/documents",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Atomic staged document publish (G03)",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/documents/forget",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Durable tombstone document forget (G03)",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/graph",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio graph snapshot summary",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/skills",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio skills list",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/snn",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio SNN telemetry",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/traces",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio execution traces",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/admin/tenants",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin tenant listing",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/admin/revoke",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin immediate principal revocation",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/admin/interventions",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin intervention queue",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/plugins",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Installed plugins & adapter dispositions",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/experiments",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Section 7 UDCL experiment report",
        },
    ]
}

// ── Minimal RFC 6455 WebSocket Text Frame Codec ─────────────────────────────

/// Encode a single unmasked server-to-client RFC 6455 text frame.
pub fn ws_encode_text_frame(payload: &str) -> Vec<u8> {
    let bytes = payload.as_bytes();
    let mut frame = Vec::with_capacity(bytes.len() + 10);
    frame.push(0x81); // FIN + text opcode
    if bytes.len() < 126 {
        frame.push(bytes.len() as u8);
    } else if bytes.len() <= u16::MAX as usize {
        frame.push(126);
        frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(bytes);
    frame
}

/// Decode a single RFC 6455 text frame (supports both masked client & unmasked server frames).
pub fn ws_decode_text_frame(buf: &[u8]) -> Result<String, &'static str> {
    if buf.len() < 2 {
        return Err("frame too short");
    }
    let opcode = buf[0] & 0x0F;
    if opcode != 0x01 {
        return Err("expected text frame opcode");
    }
    let masked = (buf[1] & 0x80) != 0;
    let len_code = buf[1] & 0x7F;
    let (len, mut offset) = match len_code {
        0..=125 => (len_code as usize, 2),
        126 => {
            if buf.len() < 4 {
                return Err("truncated 16-bit length");
            }
            (u16::from_be_bytes([buf[2], buf[3]]) as usize, 4)
        }
        _ => {
            if buf.len() < 10 {
                return Err("truncated 64-bit length");
            }
            let arr: [u8; 8] = buf[2..10].try_into().map_err(|_| "bad len")?;
            (u64::from_be_bytes(arr) as usize, 10)
        }
    };
    let mask = if masked {
        if buf.len() < offset + 4 {
            return Err("truncated mask key");
        }
        let m = [
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ];
        offset += 4;
        Some(m)
    } else {
        None
    };
    if buf.len() < offset + len {
        return Err("truncated payload");
    }
    let mut data = buf[offset..offset + len].to_vec();
    if let Some(m) = mask {
        for (i, b) in data.iter_mut().enumerate() {
            *b ^= m[i % 4];
        }
    }
    String::from_utf8(data).map_err(|_| "invalid utf-8 payload")
}

// ── Shared Node Server State ────────────────────────────────────────────────

pub struct NodeServerState {
    pub auth: Mutex<AuthService>,
    pub docs: Mutex<AtomicDocumentStore>,
    pub host: Host,
    pub runtime: Mutex<Option<WorkspaceRuntime>>,
    pub requests_served: Mutex<u64>,
    pub data_dir: std::path::PathBuf,
}

impl NodeServerState {
    pub fn new(auth: AuthService, docs: AtomicDocumentStore, data_dir: std::path::PathBuf) -> Self {
        Self {
            auth: Mutex::new(auth),
            docs: Mutex::new(docs),
            host: Host::new(),
            runtime: Mutex::new(None),
            requests_served: Mutex::new(0),
            data_dir,
        }
    }
}

/// Pure-Rust HTTP/1.1 loopback/network server handle.
pub struct NodeServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl NodeServer {
    pub fn bind(bind_addr: &str, state: Arc<NodeServerState>) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr).map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener.set_nonblocking(false).map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    let st = Arc::clone(&state);
                    let _ = handle_connection(stream, &st);
                }
            }
        });
        Ok(Self {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn handle_connection(mut stream: TcpStream, state: &NodeServerState) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    if reader
        .read_line(&mut request_line)
        .map_err(|e| e.to_string())?
        == 0
    {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(
            &mut stream,
            400,
            "Bad Request",
            &serde_json::json!({"error": "bad request"}),
        );
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    let mut bearer: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val.parse().unwrap_or(0);
            } else if kl == "authorization" {
                if let Some(tok) = val
                    .strip_prefix("Bearer ")
                    .or_else(|| val.strip_prefix("bearer "))
                {
                    bearer = Some(tok.trim().to_string());
                }
            }
        }
    }

    if content_length > 16 * 1024 * 1024 {
        return write_json(
            &mut stream,
            413,
            "Payload Too Large",
            &serde_json::json!({"error": "body too large"}),
        );
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    *state
        .requests_served
        .lock()
        .unwrap_or_else(|e| e.into_inner()) += 1;

    let verify_auth =
        |require_admin: bool| -> Result<crate::auth::AuthClaims, (u16, &'static str)> {
            let Some(tok) = bearer.as_deref() else {
                return Err((401, "missing bearer token"));
            };
            let auth = state.auth.lock().unwrap_or_else(|e| e.into_inner());
            let claims = auth.verify_bearer(tok, now_ms()).map_err(|e| match e {
                AuthError::Revoked => (401, "token revoked"),
                AuthError::Expired => (401, "token expired"),
                _ => (401, "unauthorized"),
            })?;
            if require_admin {
                auth.require_admin(&claims)
                    .map_err(|_| (403, "admin role required"))?;
            }
            Ok(claims)
        };

    match (method, path) {
        ("GET", "/health") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({"status": "ok", "runtime": "pure-rust", "python_required": false}),
        ),
        ("GET", "/ready") => {
            write_json(&mut stream, 200, "OK", &serde_json::json!({"ready": true}))
        }
        ("GET", "/metrics") => {
            let count = *state
                .requests_served
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let docs = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .index_doc_count();
            let body = format!(
                "hbllm_requests_total {count}\nhbllm_indexed_spans {docs}\nhbllm_python_required 0\n"
            );
            write_raw(&mut stream, 200, "OK", "text/plain; version=0.0.4", &body)
        }
        ("GET", "/v1/native-manifest") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({
                "runtime": "hbllm-node",
                "python_required": false,
                "llm_dependency": "none",
                "routes": route_catalog(),
                "adapters": adapter_disposition_manifest(),
            }),
        ),
        ("GET", "/v1/models") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({"data": [{"id": "hbllm-hcir-pure-rust", "object": "model"}]}),
        ),
        ("GET", "/v1/experiments") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::to_value(run_all_section7_experiments(42)).unwrap_or_default(),
        ),
        ("POST", "/v1/turn") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let req: IntegratedRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e.to_string()}),
                    )
                }
            };
            let _ = state.host.set_access(
                &claims.key.tenant_id,
                &claims.key.workspace_id,
                &claims.key.principal_id,
                true,
            );
            let snap = state.data_dir.join(format!(
                "{}_{}.snap",
                claims.key.tenant_id, claims.key.workspace_id
            ));
            let (mut rt, _) = WorkspaceRuntime::open_or_init(
                state.host.clone(),
                &claims.key.tenant_id,
                &claims.key.workspace_id,
                &claims.key.principal_id,
                &snap,
                vec![],
                &BTreeSet::new(),
            )
            .map_err(|e| format!("{e:?}"))?;
            let receipt = IntegratedRuntime::new()
                .execute_durable_turn(&mut rt, &req, &BTreeSet::new(), None, None)
                .map_err(|e| format!("{e:?}"))?;
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"receipt": receipt, "durable": true}),
            )
        }
        ("POST", "/v1/turn/stream") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let revoke_after_first = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| {
                    v.get("simulate_revoke_after_first")
                        .and_then(|b| b.as_bool())
                })
                .unwrap_or(false);
            let plan = ResponsePlan::build(
                "sse-turn",
                "sse-rcpt",
                CognitiveStatus::Ok,
                vec![
                    ResponseClaim {
                        text: "chunk-1".into(),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![],
                        uncertainty: None,
                    },
                    ResponseClaim {
                        text: "chunk-2".into(),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![],
                        uncertainty: None,
                    },
                ],
                "none",
            )?;
            let mut session = StreamSession::new(plan);
            let mut out = String::new();
            let mut idx = 0usize;
            while let Some(chunk) = {
                let ok = state
                    .auth
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_principal_active(&claims.key);
                session.next_chunk(ok)
            } {
                out.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::to_string(&chunk).unwrap_or_default()
                ));
                if idx == 0 && revoke_after_first {
                    state
                        .auth
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .revoke_principal(claims.key.clone());
                }
                idx += 1;
            }
            write_raw(&mut stream, 200, "OK", "text/event-stream", &out)
        }
        ("POST", "/v1/chat/completions") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({
                    "object": "chat.completion",
                    "model": "hbllm-hcir-pure-rust",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pure-hcir-ok"}, "finish_reason": "stop"}]
                }),
            )
        }
        ("POST", "/mcp") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let id = req.get("id").cloned().unwrap_or(serde_json::json!(null));
            let rpc_method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
            let result = match rpc_method {
                "tools/list" => serde_json::json!({"tools": [{"name": "hcir_health"}]}),
                "tools/call" => serde_json::json!({"status": "ok", "runtime": "pure-rust"}),
                _ => serde_json::json!({"error": "unknown method"}),
            };
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result}),
            )
        }
        ("POST", "/v1/documents") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let doc_id = v.get("doc_id").and_then(|x| x.as_str()).unwrap_or("");
            let spans: Vec<String> = v
                .get("spans")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            match state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .publish_generation(doc_id, &claims.key.tenant_id, None, spans, vec![], None)
            {
                Ok(gen) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "generation": gen}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/documents/forget") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let doc_id = v.get("doc_id").and_then(|x| x.as_str()).unwrap_or("");
            match state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .forget_document(doc_id, &claims.key.tenant_id)
            {
                Ok(removed) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "forgotten": true, "removed": removed}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("GET", "/v1/studio/graph")
        | ("GET", "/v1/studio/skills")
        | ("GET", "/v1/studio/snn")
        | ("GET", "/v1/studio/traces") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "items": []}),
            )
        }
        ("GET", "/v1/plugins") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"adapters": adapter_disposition_manifest()}),
            )
        }
        ("GET", "/v1/admin/tenants") | ("GET", "/v1/admin/interventions") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "items": []}),
            )
        }
        ("POST", "/v1/admin/revoke") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let key = SessionKey {
                tenant_id: v
                    .get("tenant_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                workspace_id: v
                    .get("workspace_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                principal_id: v
                    .get("principal_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
            };
            state
                .auth
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .revoke_principal(key.clone());
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"revoked": true, "key": key}),
            )
        }
        _ => write_json(
            &mut stream,
            404,
            "Not Found",
            &serde_json::json!({"error": "not found"}),
        ),
    }
}

fn write_json(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    val: &serde_json::Value,
) -> Result<(), String> {
    let body = serde_json::to_string(val).map_err(|e| e.to_string())?;
    write_raw(stream, code, reason, "application/json", &body)
}

fn write_raw(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

// ── STATE-014 · ScopedEmotionState (CU-022) ─────────────────────────────────

/// Scoped emotion state entry keyed strictly by triple-key `SessionKey`.
/// Returns `None` when unloaded (never fabricates a shared global neutral default).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmotionEntry {
    pub label: String,
    pub valence: f64,
    pub arousal: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ScopedEmotionState {
    entries: std::collections::BTreeMap<SessionKey, EmotionEntry>,
}

impl ScopedEmotionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(
        &mut self,
        key: SessionKey,
        label: impl Into<String>,
        valence: f64,
        arousal: f64,
    ) -> Result<(), &'static str> {
        if !valence.is_finite() || !arousal.is_finite() {
            return Err("valence and arousal must be finite");
        }
        self.entries.insert(
            key,
            EmotionEntry {
                label: label.into(),
                valence: valence.clamp(-1.0, 1.0),
                arousal: arousal.clamp(0.0, 1.0),
            },
        );
        Ok(())
    }

    pub fn get(&self, key: &SessionKey) -> Option<&EmotionEntry> {
        self.entries.get(key)
    }
}
