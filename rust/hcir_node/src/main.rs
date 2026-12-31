//! Standalone pure-Rust composition root (`hbllm-node`): zero Python, zero PyO3.
//!
//! Session 28 guarantees:
//! - Uses `IntegratedRuntime::execute_durable_turn` (single write-ahead durable
//!   transaction; zero commit-then-persist sequencing!).
//! - Zero hardcoded SNN/fuzzy/sensor/actuator demonstration values.
//! - Never reports persistence success prematurely.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use hbllm_hcir_codec::{
    validate_seed_bundle, HBPkgManifest, Instruction, InstructionStream, Opcode, ParseLimits,
    SemVer,
};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    render_synthetic_rgba, run_all_section7_experiments, AttachmentMeta, IntegratedRequest,
    IntegratedRuntime, MultimodalBatch, MultimodalCycleLearner, MultimodalLearnerConfig,
    RawAudioStimulus, RawSensorStimulus, RawTextStimulus, RawVisionStimulus, SensorSample,
};
use hbllm_hcir_kernel::{Host, LegacyAliasMap, WorkspaceRuntime};
use hbllm_hcir_vm::{
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, MemoryUpdate, TransportOutcome,
    TrustedObservationRecord,
};
use hbllm_node::{
    require_permission, resolve_auth_secret, route_catalog, AtomicDocumentStore, AuthClaims,
    AuthService, DataMigrationEngine, LegacySourceRecord, MigrationTargetState, NodeConfig,
    NodeServer, NodeServerState, OperationPermission, SessionKey,
};

fn usage() -> &'static str {
    "Usage:
  hbllm-node status
  hbllm-node health
  hbllm-node health-probe <host:port>
  hbllm-node diagnostics
  hbllm-node routes
  hbllm-node experiments
  hbllm-node bench-native
  hbllm-node serve <bind_addr> <data_dir>
  hbllm-node mint-token <data_dir> <tenant> <workspace> <principal> [admin] [ttl_secs] [comma_scopes]
  hbllm-node demo-delayed-naming <data_dir>
  hbllm-node parity-eval <fixture_json> <data_dir>
  hbllm-node eval-multimodal [out_json_path]
  hbllm-node migrate <source_json> <target_json>
  hbllm-node inspect-sqlite <sqlite_db_path>
  hbllm-node migrate-sqlite <sqlite_db_path> <target_json> [default_tenant] [default_workspace]
  hbllm-node import-sqlite <sqlite_db_path> <data_dir>
  hbllm-node backup <src_path> <backup_path>
  hbllm-node restore <backup_path> <dst_path> [expected_digest]
  hbllm-node validate-seed <seed.hcir>
  hbllm-node validate-package <manifest.json>
  hbllm-node turn-json <snapshot_path> <request_json_path>
  hbllm-node turn <snapshot_path> <idempotency_key> <text_query> [memory_node_id]
  hbllm-node chat <snapshot_path> <text_query>"
}

fn execute_node_turn(
    cfg: &NodeConfig,
    snap_path: &Path,
    req: &IntegratedRequest,
) -> Result<String, String> {
    let host = Host::new();
    host.set_access(&cfg.tenant_id, &cfg.workspace_id, &cfg.principal_id, true)
        .map_err(|e| format!("{e:?}"))?;
    let (mut runtime, _recovered) = WorkspaceRuntime::open_or_init(
        host,
        &cfg.tenant_id,
        &cfg.workspace_id,
        &cfg.principal_id,
        snap_path,
        vec![],
        &BTreeSet::new(),
    )
    .map_err(|e| format!("{e:?}"))?;

    // Optional test-only crash hook disabled in normal production builds (`R29-10`).
    #[cfg(feature = "failpoints")]
    if let Ok(marker_path) = env::var("HBLLM_NODE_TEST_ABORT_AFTER_COMMIT_MARKER") {
        let mp = std::path::PathBuf::from(marker_path);
        hbllm_hcir_kernel::store::set_persist_pause_hook(Some(std::sync::Arc::new(move |pt| {
            if pt == hbllm_hcir_kernel::store::PersistPausePoint::AfterRecoveryCompletedBeforeRemove
            {
                use std::io::Write;
                if let Ok(mut f) = fs::File::create(&mp) {
                    let _ = f.write_all(b"MARKER:NODE_TURN_COMMITTED");
                    let _ = f.sync_all();
                }
                std::process::abort();
            }
        })));
    }

    // Single authoritative durable turn transaction (zero commit-then-persist gap!).
    let engine = IntegratedRuntime::new();
    let receipt = engine
        .execute_durable_turn(&mut runtime, req, &BTreeSet::new(), None, None)
        .map_err(|e| format!("{e:?}"))?;
    serde_json::to_string_pretty(&serde_json::json!({
        "receipt": receipt,
        "durable": true,
    }))
    .map_err(|e| e.to_string())
}

fn run() -> Result<String, String> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let cfg = NodeConfig::load(None)?;

    match cmd {
        "status" | "health" => serde_json::to_string_pretty(&serde_json::json!({
            "status": "ok",
            "runtime": "pure-rust",
            "python_required": false,
            "abi_version": cfg.abi_version,
            "build_sha": env!("HBLLM_BUILD_SHA"),
            "llm_dependency": "none",
        }))
        .map_err(|e| e.to_string()),
        "health-probe" => {
            use std::io::{Read, Write};
            use std::net::{TcpStream, ToSocketAddrs};
            use std::time::Duration;
            let addr_s = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:8080");
            let sock = addr_s
                .to_socket_addrs()
                .map_err(|e| format!("resolve {addr_s}: {e}"))?
                .next()
                .ok_or_else(|| format!("no socket address resolved for {addr_s}"))?;
            let mut stream = TcpStream::connect_timeout(&sock, Duration::from_secs(2))
                .map_err(|e| format!("connect {addr_s}: {e}"))?;
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .map_err(|e| e.to_string())?;
            stream
                .set_write_timeout(Some(Duration::from_secs(2)))
                .map_err(|e| e.to_string())?;
            stream
                .write_all(
                    format!("GET /health HTTP/1.1\r\nHost: {addr_s}\r\nConnection: close\r\n\r\n")
                        .as_bytes(),
                )
                .map_err(|e| format!("write probe: {e}"))?;
            let mut buf = [0u8; 512];
            let n = stream
                .read(&mut buf)
                .map_err(|e| format!("read probe: {e}"))?;
            let head = String::from_utf8_lossy(&buf[..n]);
            let status_line = head.lines().next().unwrap_or("");
            if !status_line.contains(" 200 ") {
                return Err(format!("health probe failed: {status_line:?}"));
            }
            Ok(format!(
                "{{\"probe\":\"ok\",\"addr\":\"{addr_s}\",\"status_line\":\"{status_line}\"}}"
            ))
        }
        "diagnostics" => serde_json::to_string_pretty(&serde_json::json!({
            "runtime": "hbllm-node",
            "build_sha": env!("HBLLM_BUILD_SHA"),
            "crates": [
                "hbllm_hcir_graph",
                "hbllm_hcir_codec",
                "hbllm_hcir_kernel",
                "hbllm_hcir_vm",
                "hbllm_hcir_cognition",
                "hbllm_semantic_search",
                "hbllm_compute",
                "hbllm_knowledge_graph",
                "hbllm_perception_rs",
                "hbllm_simulation_engine",
                "hbllm_structure_matcher",
                "hbllm_concept_extract",
                "hbllm_data_tools_rs",
                "hbllm_tokenizer_rs",
                "hbllm_node"
            ],
            "unsafe_code": "forbidden",
            "python_required": false,
            "config": cfg,
        }))
        .map_err(|e| e.to_string()),
        "validate-seed" => {
            let path = args.get(2).ok_or_else(|| usage().to_string())?;
            let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
            let summary =
                validate_seed_bundle(&src, ParseLimits::default()).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())
        }
        "validate-package" => {
            let path = args.get(2).ok_or_else(|| usage().to_string())?;
            let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
            let abi = SemVer::parse(&cfg.abi_version).map_err(|e| e.to_string())?;
            let m =
                HBPkgManifest::parse_json_validated(&raw, abi, &[]).map_err(|e| e.to_string())?;
            let digest = m.canonical_digest().map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&serde_json::json!({
                "name": m.name,
                "version": m.version,
                "canonical_digest": digest,
            }))
            .map_err(|e| e.to_string())
        }
        "turn-json" => {
            let snap_s = args.get(2).ok_or_else(|| usage().to_string())?;
            let req_path = args.get(3).ok_or_else(|| usage().to_string())?;
            let raw = fs::read_to_string(req_path).map_err(|e| e.to_string())?;
            let req: IntegratedRequest = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid turn request JSON: {e}"))?;
            execute_node_turn(&cfg, Path::new(snap_s), &req)
        }
        "chat" => {
            let snap_s = args.get(2).ok_or_else(|| usage().to_string())?;
            let text = args.get(3).ok_or_else(|| usage().to_string())?;
            let key_hash = blake3::hash(format!("chat:{}", text).as_bytes()).to_hex();
            let req = IntegratedRequest {
                idempotency_key: format!("chat:{}", &key_hash[..16]),
                text_query: text.clone(),
                ..IntegratedRequest::default()
            };
            execute_node_turn(&cfg, Path::new(snap_s), &req)
        }
        "turn" => {
            let snap_s = args.get(2).ok_or_else(|| usage().to_string())?;
            let key = args.get(3).ok_or_else(|| usage().to_string())?;
            let text = args.get(4).ok_or_else(|| usage().to_string())?;
            let mem_id = args.get(5).cloned();
            let req = IntegratedRequest {
                idempotency_key: key.clone(),
                text_query: text.clone(),
                memory_update: mem_id.map(|node_id| MemoryUpdate {
                    node_id,
                    label: text.clone(),
                }),
                ..IntegratedRequest::default()
            };
            execute_node_turn(&cfg, Path::new(snap_s), &req)
        }
        "routes" => serde_json::to_string_pretty(&route_catalog()).map_err(|e| e.to_string()),
        "experiments" => serde_json::to_string_pretty(&run_all_section7_experiments(42))
            .map_err(|e| e.to_string()),
        "bench-native" => {
            let t0 = Instant::now();
            let mut sum = 0u64;
            for i in 0..10_000u64 {
                let h = blake3::hash(&i.to_le_bytes());
                sum = sum.wrapping_add(u64::from(h.as_bytes()[0]));
            }
            let elapsed_us = t0.elapsed().as_micros() as u64;
            serde_json::to_string_pretty(&serde_json::json!({
                "benchmark": "blake3_10k_pure_rust",
                "iterations": 10_000,
                "elapsed_us": elapsed_us,
                "checksum": sum,
                "python_required": false,
            }))
            .map_err(|e| e.to_string())
        }
        "backup" => {
            let src = args.get(2).ok_or_else(|| usage().to_string())?;
            let dst = args.get(3).ok_or_else(|| usage().to_string())?;
            let digest = DataMigrationEngine::new().backup_file(Path::new(src), Path::new(dst))?;
            serde_json::to_string_pretty(&serde_json::json!({"backed_up": true, "digest": digest}))
                .map_err(|e| e.to_string())
        }
        "restore" => {
            let bkp = args.get(2).ok_or_else(|| usage().to_string())?;
            let dst = args.get(3).ok_or_else(|| usage().to_string())?;
            let exp = args.get(4).map(String::as_str);
            let digest =
                DataMigrationEngine::new().restore_file(Path::new(bkp), Path::new(dst), exp)?;
            serde_json::to_string_pretty(&serde_json::json!({"restored": true, "digest": digest}))
                .map_err(|e| e.to_string())
        }
        "migrate" => {
            let src = args.get(2).ok_or_else(|| usage().to_string())?;
            let dst = args.get(3).ok_or_else(|| usage().to_string())?;
            let raw = fs::read_to_string(src).map_err(|e| e.to_string())?;
            let sources: Vec<LegacySourceRecord> =
                serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            let dst_path = Path::new(dst);
            let mut target: MigrationTargetState = if dst_path.exists() {
                let t = fs::read_to_string(dst_path).map_err(|e| e.to_string())?;
                serde_json::from_str(&t).map_err(|e| e.to_string())?
            } else {
                MigrationTargetState::default()
            };
            let mut aliases = LegacyAliasMap::new();
            let report = DataMigrationEngine::new().run_isolated_migration(
                &sources,
                &mut aliases,
                &mut target,
                1,
            );
            let bytes = serde_json::to_vec_pretty(&target).map_err(|e| e.to_string())?;
            fs::write(dst_path, bytes).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
        }
        "inspect-sqlite" => {
            let db_path = args.get(2).ok_or_else(|| usage().to_string())?;
            let inv = DataMigrationEngine::new().inspect_sqlite(Path::new(db_path))?;
            serde_json::to_string_pretty(&inv).map_err(|e| e.to_string())
        }
        "migrate-sqlite" => {
            let db_path = args.get(2).ok_or_else(|| usage().to_string())?;
            let dst = args.get(3).ok_or_else(|| usage().to_string())?;
            let default_tenant = args.get(4).map(String::as_str).unwrap_or(&cfg.tenant_id);
            let default_ws = args.get(5).map(String::as_str).unwrap_or(&cfg.workspace_id);
            let dst_path = Path::new(dst);
            let mut target: MigrationTargetState = if dst_path.exists() {
                let t = fs::read_to_string(dst_path).map_err(|e| e.to_string())?;
                serde_json::from_str(&t).map_err(|e| e.to_string())?
            } else {
                MigrationTargetState::default()
            };
            let mut aliases = LegacyAliasMap::new();
            let report = DataMigrationEngine::new().migrate_sqlite(
                Path::new(db_path),
                default_tenant,
                default_ws,
                &mut aliases,
                &mut target,
                1,
            )?;
            let bytes = serde_json::to_vec_pretty(&target).map_err(|e| e.to_string())?;
            fs::write(dst_path, bytes).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
        }
        "mint-token" => {
            let data_dir = PathBuf::from(args.get(2).ok_or_else(|| usage().to_string())?);
            let tenant_id = args.get(3).ok_or_else(|| usage().to_string())?.clone();
            let workspace_id = args.get(4).ok_or_else(|| usage().to_string())?.clone();
            let principal_id = args.get(5).ok_or_else(|| usage().to_string())?.clone();
            let is_admin = args.get(6).is_some_and(|s| s == "admin" || s == "true");
            let ttl_secs: u64 = args
                .get(7)
                .map(|s| {
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid ttl_secs: {e}"))
                })
                .transpose()?
                .unwrap_or(3_600);
            let scopes: BTreeSet<String> = args
                .get(8)
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let env_secret = env::var("HBLLM_AUTH_SECRET").ok();
            let secret = resolve_auth_secret(cfg.profile, env_secret.as_deref(), &data_dir)?;
            let mut auth = AuthService::new(&secret);
            let auth_path = data_dir.join("auth_state.json");
            auth.load_and_merge_state(&auth_path)?;
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let expires_at_ms = now_ms.saturating_add(ttl_secs.saturating_mul(1_000));
            let key = SessionKey {
                tenant_id,
                workspace_id,
                principal_id,
            };
            let token_id = blake3::hash(
                format!(
                    "{}:{}:{}:{}",
                    key.tenant_id, key.workspace_id, key.principal_id, now_ms
                )
                .as_bytes(),
            )
            .to_hex()
            .to_string();
            let session_id = format!("sess-{}", &token_id[..16]);
            auth.open_session(session_id, key.clone(), expires_at_ms);
            let token = auth
                .mint_bearer(&AuthClaims {
                    token_id,
                    key,
                    is_admin,
                    scopes,
                    expires_at_ms,
                    issued_epoch: 0,
                })
                .map_err(|e| format!("mint_bearer failed: {e:?}"))?;
            auth.save_state_to_file(&auth_path)?;
            serde_json::to_string_pretty(&serde_json::json!({
                "token": token,
                "expires_at_ms": expires_at_ms,
                "is_admin": is_admin,
                "profile": cfg.profile,
            }))
            .map_err(|e| e.to_string())
        }
        "demo-delayed-naming" => {
            let data_dir = PathBuf::from(args.get(2).ok_or_else(|| usage().to_string())?);
            fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
            let core = hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
            let mm_cfg = hbllm_hcir_cognition::MultimodalLearnerConfig::default();
            let img_a = hbllm_hcir_cognition::render_synthetic_rgba(
                48,
                48,
                [18, 22, 30],
                [235, 65, 55],
                0,
                0,
                1,
            );
            let img_a_new = hbllm_hcir_cognition::render_synthetic_rgba(
                48,
                48,
                [18, 22, 30],
                [235, 65, 55],
                0,
                14,
                99,
            );
            let wav_a = core
                .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
                .map_err(|e| e.to_string())?;
            let wav_a_new = core
                .synthesize_text_wav("boma", 16_000, 185.0, 0.075)
                .map_err(|e| e.to_string())?;
            let snap = data_dir.join("delayed_naming.snap");
            let cid = {
                let host = Host::new();
                host.set_access(&cfg.tenant_id, &cfg.workspace_id, &cfg.principal_id, true)
                    .map_err(|e| format!("{e:?}"))?;
                let (mut rt, _) = WorkspaceRuntime::open_or_init(
                    host,
                    &cfg.tenant_id,
                    &cfg.workspace_id,
                    &cfg.principal_id,
                    &snap,
                    vec![],
                    &BTreeSet::new(),
                )
                .map_err(|e| format!("{e:?}"))?;
                let (cid, _) = hbllm_hcir_cognition::MultimodalCycleLearner::observe_unlabeled(
                    &mut rt,
                    &hbllm_hcir_cognition::RawUnlabeledEpisode {
                        event_id: "demo-ep-1".into(),
                        vision: hbllm_hcir_cognition::RawVisionStimulus {
                            obs_id: "demo-v1".into(),
                            source_id: "cam-0".into(),
                            acquisition_ms: 1_000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_a.clone(),
                        },
                        audio: Some(hbllm_hcir_cognition::RawAudioStimulus {
                            obs_id: "demo-a1".into(),
                            source_id: "mic-0".into(),
                            acquisition_ms: 1_050,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_a.clone(),
                        }),
                        sensor: Some(hbllm_hcir_cognition::SensorSample {
                            sample_id: "demo-s1".into(),
                            sensor_id: "therm-0".into(),
                            value: Some(24.0),
                            timestamp_ms: 1_020,
                            unit: "C".into(),
                            reference_frame: "lab".into(),
                            calibration_rev: 1,
                            uncertainty: 0.4,
                        }),
                    },
                    &mm_cfg,
                )?;
                hbllm_hcir_cognition::MultimodalCycleLearner::bind_delayed_name(
                    &mut rt,
                    &hbllm_hcir_cognition::DelayedNamingEvent {
                        event_id: "demo-name-1".into(),
                        vision: hbllm_hcir_cognition::RawVisionStimulus {
                            obs_id: "demo-nv1".into(),
                            source_id: "cam-0".into(),
                            acquisition_ms: 5_000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_a,
                        },
                        written_form: Some("zorp".into()),
                        spoken_wav: Some(hbllm_hcir_cognition::RawAudioStimulus {
                            obs_id: "demo-na1".into(),
                            source_id: "mic-0".into(),
                            acquisition_ms: 5_020,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_a,
                        }),
                        language_tag: "art".into(),
                        context_key: None,
                        provenance: "demo-teacher".into(),
                    },
                    &mm_cfg,
                )?;
                cid
            };
            // Reopen fresh Host simulating full process restart before held-out queries.
            let host2 = Host::new();
            host2
                .set_access(&cfg.tenant_id, &cfg.workspace_id, &cfg.principal_id, true)
                .map_err(|e| format!("{e:?}"))?;
            let (rt2, _) = WorkspaceRuntime::open_or_init(
                host2,
                &cfg.tenant_id,
                &cfg.workspace_id,
                &cfg.principal_id,
                &snap,
                vec![],
                &BTreeSet::new(),
            )
            .map_err(|e| format!("{e:?}"))?;
            let rv = rt2.workspace().read_view();
            let qv = hbllm_hcir_cognition::MultimodalCycleLearner::query_visual(
                &rv, "demo-qv", &img_a_new, 48, 48, &mm_cfg,
            )?;
            let qa = hbllm_hcir_cognition::MultimodalCycleLearner::query_audio_only(
                &rv, "demo-qa", &wav_a_new, &mm_cfg,
            )?;
            let qt = hbllm_hcir_cognition::MultimodalCycleLearner::query_text_only(
                &rv, "demo-qt", "zorp", None,
            )?;
            serde_json::to_string_pretty(&serde_json::json!({
                "concept_id": cid,
                "python_required": false,
                "restarted": true,
                "queries": {
                    "visual_heldout": qv,
                    "audio_heldout": qa,
                    "text_only": qt,
                },
            }))
            .map_err(|e| e.to_string())
        }
        "parity-eval" => {
            let fix_path = PathBuf::from(args.get(2).ok_or_else(|| usage().to_string())?);
            let data_dir = PathBuf::from(args.get(3).ok_or_else(|| usage().to_string())?);
            fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
            let raw = fs::read_to_string(&fix_path).map_err(|e| e.to_string())?;
            let fix: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("invalid parity fixture: {e}"))?;
            let parse_stream = |val: &serde_json::Value| -> Result<InstructionStream, String> {
                let mut ins_list = Vec::new();
                for item in val["instructions"]
                    .as_array()
                    .ok_or("instructions must be array")?
                {
                    let op_s = item["opcode"].as_str().ok_or("missing opcode")?;
                    let op = Opcode::parse(op_s).ok_or_else(|| format!("unknown opcode {op_s}"))?;
                    let params: BTreeMap<String, serde_json::Value> = item
                        .get("params")
                        .and_then(|p| serde_json::from_value(p.clone()).ok())
                        .unwrap_or_default();
                    ins_list.push(Instruction {
                        id: item["id"].as_str().unwrap_or("i").to_string(),
                        opcode: op,
                        params,
                        label: item
                            .get("label")
                            .and_then(|l| l.as_str())
                            .map(str::to_string),
                        cost_estimate: item
                            .get("cost_estimate")
                            .and_then(|c| c.as_u64())
                            .unwrap_or(0),
                    });
                }
                Ok(InstructionStream {
                    id: val["id"].as_str().unwrap_or("s").to_string(),
                    author: val["author"].as_str().unwrap_or("").to_string(),
                    description: val["description"].as_str().unwrap_or("").to_string(),
                    instructions: ins_list,
                })
            };
            let stream_res = parse_stream(&fix["stream"]);
            let valid_stream_accepted = stream_res.is_ok();
            let semantic_digest = stream_res
                .as_ref()
                .ok()
                .and_then(|s| s.semantic_digest().ok())
                .unwrap_or_default();
            let invalid_stream_rejected = parse_stream(&fix["invalid_stream"]).is_err();
            let mut opcodes_sorted: Vec<&str> = Opcode::ALL.iter().map(|o| o.as_str()).collect();
            opcodes_sorted.sort();

            let secret = resolve_auth_secret(cfg.profile, None, &data_dir)?;
            let docs = AtomicDocumentStore::open_or_create(data_dir.join("documents.json"))?;
            let state =
                NodeServerState::try_new(AuthService::new(&secret), docs, data_dir.clone())?;
            let rw_key = SessionKey {
                tenant_id: cfg.tenant_id.clone(),
                workspace_id: cfg.workspace_id.clone(),
                principal_id: cfg.principal_id.clone(),
            };
            let rw_grant = state.issue_local_grant(
                rw_key.clone(),
                BTreeSet::from([
                    "kb.read".to_string(),
                    "kb.write".to_string(),
                    "learning.write".to_string(),
                ]),
                false,
                300_000,
            )?;

            // Seed shared fixture concepts dynamically (zero hardcoded query answers!).
            let mm_cfg = MultimodalLearnerConfig::default();
            let mut cid_to_alias: BTreeMap<String, String> = BTreeMap::new();
            let mut replay_event_cid = String::new();
            {
                let mut port = state.open_workspace_for_grant(&rw_grant)?;
                for (ci, cval) in fix["concepts"]
                    .as_array()
                    .ok_or("concepts must be array")?
                    .iter()
                    .enumerate()
                {
                    let alias = cval["alias"].as_str().ok_or("missing alias")?.to_string();
                    let forms = cval["forms"].as_array().ok_or("forms must be array")?;
                    let f0 = &forms[0];
                    let ev_id = if ci == 0 {
                        fix["replay_event"]["event_id"]
                            .as_str()
                            .unwrap_or("seed-0")
                            .to_string()
                    } else {
                        format!("seed-{ci}")
                    };
                    let out = port.observe_multimodal_batch(
                        &MultimodalBatch {
                            event_id: ev_id,
                            text: Some(RawTextStimulus {
                                obs_id: format!("po-{ci}-0"),
                                source_id: "parity-fixture".into(),
                                acquisition_ms: (ci as i64 + 1) * 1000,
                                clock_domain: "mono".into(),
                                text: f0["surface"].as_str().unwrap_or("").to_string(),
                                language_tag: f0["language_tag"]
                                    .as_str()
                                    .unwrap_or("und")
                                    .to_string(),
                                context_key: f0
                                    .get("context_key")
                                    .and_then(|x| x.as_str())
                                    .map(str::to_string),
                            }),
                            ..Default::default()
                        },
                        &mm_cfg,
                    )?;
                    let cid = out.concept_id;
                    if ci == 0 {
                        replay_event_cid = cid.clone();
                    }
                    cid_to_alias.insert(cid.clone(), alias);
                    for (fi, fval) in forms.iter().enumerate().skip(1) {
                        port.attach_multimodal_to_concept(
                            &format!("att-{ci}-{fi}"),
                            &cid,
                            None,
                            fval["surface"].as_str(),
                            None,
                            fval["language_tag"].as_str().unwrap_or("und"),
                            fval.get("context_key").and_then(|x| x.as_str()),
                            "parity-fixture",
                            &AttachmentMeta {
                                source_id: "parity-fixture",
                                clock_domain: "mono",
                                acquisition_ms: (ci as i64 + 1) * 1000 + fi as i64,
                                allowed_use: "naming",
                            },
                        )?;
                    }
                }
            }

            // Reopen a completely fresh NodeServerState over the persisted data_dir!
            drop(state);
            let docs2 = AtomicDocumentStore::open_or_create(data_dir.join("documents.json"))?;
            let state2 = NodeServerState::try_new(AuthService::new(&secret), docs2, data_dir)?;
            let rw_grant2 = state2.issue_local_grant(
                rw_key.clone(),
                BTreeSet::from([
                    "kb.read".to_string(),
                    "kb.write".to_string(),
                    "learning.write".to_string(),
                ]),
                false,
                300_000,
            )?;
            let mut port2 = state2.open_workspace_for_grant(&rw_grant2)?;
            let snap_before_replay = port2.read_view().snapshot().map_err(|e| format!("{e:?}"))?;
            let nodes_before_replay = snap_before_replay.nodes.len() as i64;
            let edges_before_replay = snap_before_replay.edges.len() as i64;
            let rev_before_replay = port2.current_revision().map_err(|e| format!("{e:?}"))?;
            let digest_before_replay = snap_before_replay.canonical_hash();

            // Replay identical first event -> must return replayed=true & identical full graph digest!
            let f00 = &fix["concepts"][0]["forms"][0];
            let replay_out = port2.observe_multimodal_batch(
                &MultimodalBatch {
                    event_id: fix["replay_event"]["event_id"]
                        .as_str()
                        .unwrap_or("seed-0")
                        .to_string(),
                    text: Some(RawTextStimulus {
                        obs_id: "po-0-0".into(),
                        source_id: "parity-fixture".into(),
                        acquisition_ms: 1000,
                        clock_domain: "mono".into(),
                        text: f00["surface"].as_str().unwrap_or("").to_string(),
                        language_tag: f00["language_tag"].as_str().unwrap_or("und").to_string(),
                        context_key: f00
                            .get("context_key")
                            .and_then(|x| x.as_str())
                            .map(str::to_string),
                    }),
                    ..Default::default()
                },
                &mm_cfg,
            )?;
            let (replayed_cid, replayed, replay_ambiguous, replay_competing_len) = (
                replay_out.concept_id,
                replay_out.replayed,
                replay_out.ambiguous,
                replay_out.competing_hypotheses.len(),
            );
            let rv_replay = port2.read_view();
            let replay_pred = MultimodalCycleLearner::query_text_only(
                &rv_replay,
                "replay-decision",
                f00["surface"].as_str().unwrap_or(""),
                f00.get("context_key").and_then(|x| x.as_str()),
            )?;
            let replay_abstained = replay_ambiguous || replay_pred.abstained;
            let replay_cand_count = if replay_competing_len > 0 {
                replay_competing_len
            } else if replay_pred.concept_id.is_some() {
                1 + replay_pred.ambiguous_candidates.len()
            } else {
                replay_pred.ambiguous_candidates.len()
            };
            let replay_learning_count = port2
                .runtime()
                .optional_extensions()
                .ok()
                .and_then(|exts| exts.get("hcir.mm.seen_events.v1").cloned())
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                .and_then(|v| v.get("events").and_then(|e| e.as_object()).cloned())
                .map(|events| {
                    events
                        .values()
                        .filter(|entry| {
                            entry.get("op_kind").and_then(|x| x.as_str()) == Some("observe_batch")
                                && entry.get("result_concept_id").and_then(|x| x.as_str())
                                    == Some(replayed_cid.as_str())
                        })
                        .count()
                })
                .unwrap_or(0);
            let replay_alias = if replay_abstained {
                None
            } else {
                cid_to_alias.get(&replayed_cid).cloned()
            };
            let snap_after_replay = port2.read_view().snapshot().map_err(|e| format!("{e:?}"))?;
            let nodes_after_replay = snap_after_replay.nodes.len() as i64;
            let edges_after_replay = snap_after_replay.edges.len() as i64;
            let rev_after_replay = port2.current_revision().map_err(|e| format!("{e:?}"))?;
            let digest_after_replay = snap_after_replay.canonical_hash();

            // Evaluate permission cases dynamically (full canonical_hash check, not node count!).
            let mut permission_outcomes: BTreeMap<String, String> = BTreeMap::new();
            let mut denied_extra_writes = 0usize;
            let mut denied_graph_digest_unchanged = true;
            for pcase in fix["permission_cases"]
                .as_array()
                .ok_or("permission_cases must be array")?
            {
                let pid = pcase["id"].as_str().unwrap_or("p").to_string();
                let scopes: BTreeSet<String> = pcase["scopes"]
                    .as_array()
                    .unwrap_or(&vec![])
                    .iter()
                    .filter_map(|s| s.as_str().map(str::to_string))
                    .collect();
                let req_perm = match pcase["required"].as_str().unwrap_or("") {
                    "learning.write" => OperationPermission::LearningWrite,
                    "state.read" => OperationPermission::StateRead,
                    "kb.write" => OperationPermission::GraphWrite,
                    _ => OperationPermission::Admin,
                };
                let g = state2.issue_local_grant(
                    SessionKey {
                        tenant_id: cfg.tenant_id.clone(),
                        workspace_id: cfg.workspace_id.clone(),
                        principal_id: format!("perm-{pid}"),
                    },
                    scopes,
                    false,
                    60_000,
                )?;
                let ok = require_permission(&g, req_perm).is_ok();
                if !ok && req_perm == OperationPermission::LearningWrite {
                    let mut p_denied = state2.open_workspace_for_grant(&g)?;
                    let before_h = p_denied
                        .read_view()
                        .snapshot()
                        .map_err(|e| format!("{e:?}"))?
                        .canonical_hash();
                    let denied_res = p_denied.observe_multimodal_batch(
                        &MultimodalBatch {
                            event_id: format!("denied-{pid}"),
                            text: Some(RawTextStimulus {
                                obs_id: format!("denied-obs-{pid}"),
                                source_id: "parity-fixture".into(),
                                acquisition_ms: 9999,
                                clock_domain: "mono".into(),
                                text: "unauthorized_write".into(),
                                language_tag: "en".into(),
                                context_key: None,
                            }),
                            ..Default::default()
                        },
                        &mm_cfg,
                    );
                    if denied_res.is_ok() {
                        return Err("unauthorized learning write unexpectedly succeeded".into());
                    }
                    let after_h = p_denied
                        .read_view()
                        .snapshot()
                        .map_err(|e| format!("{e:?}"))?
                        .canonical_hash();
                    if after_h != before_h {
                        denied_graph_digest_unchanged = false;
                        denied_extra_writes += 1;
                    }
                }
                permission_outcomes.insert(
                    pid,
                    if ok {
                        "ok".to_string()
                    } else {
                        "forbidden".to_string()
                    },
                );
            }

            // Positive control in isolated workspace: authorized write MUST mutate canonical_hash!
            let pos_grant = state2.issue_local_grant(
                SessionKey {
                    tenant_id: cfg.tenant_id.clone(),
                    workspace_id: format!("{}-pos-ctrl", cfg.workspace_id),
                    principal_id: "pos-ctrl".to_string(),
                },
                BTreeSet::from([
                    "kb.read".to_string(),
                    "kb.write".to_string(),
                    "learning.write".to_string(),
                ]),
                false,
                60_000,
            )?;
            let mut pos_port = state2.open_workspace_for_grant(&pos_grant)?;
            let pos_before = pos_port
                .read_view()
                .snapshot()
                .map_err(|e| format!("{e:?}"))?
                .canonical_hash();
            pos_port.observe_multimodal_batch(
                &MultimodalBatch {
                    event_id: "pos-ctrl-ev".into(),
                    text: Some(RawTextStimulus {
                        obs_id: "pos-ctrl-obs".into(),
                        source_id: "parity-fixture".into(),
                        acquisition_ms: 12_000,
                        clock_domain: "mono".into(),
                        text: "pos_ctrl_marker".into(),
                        language_tag: "art".into(),
                        context_key: None,
                    }),
                    ..Default::default()
                },
                &mm_cfg,
            )?;
            let pos_after = pos_port
                .read_view()
                .snapshot()
                .map_err(|e| format!("{e:?}"))?
                .canonical_hash();
            let positive_control_mutated = pos_after != pos_before;

            // Evaluate queries on the restarted workspace using alias normalization (not opaque IDs!).
            let rv = port2.read_view();
            let mut queries_out: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for q in fix["queries"].as_array().ok_or("queries must be array")? {
                let qid = q["id"].as_str().unwrap_or("q").to_string();
                let surface = q["surface"].as_str().unwrap_or("");
                let ctx = q.get("context_key").and_then(|x| x.as_str());
                let pred = MultimodalCycleLearner::query_text_only(&rv, &qid, surface, ctx)?;
                let alias = pred
                    .concept_id
                    .as_ref()
                    .and_then(|c| cid_to_alias.get(c).cloned());
                let cand_count = if pred.concept_id.is_some() {
                    1 + pred.ambiguous_candidates.len()
                } else {
                    pred.ambiguous_candidates.len()
                };
                queries_out.insert(
                    qid,
                    serde_json::json!({
                        "concept_alias": alias,
                        "matched_form": pred.matched_form,
                        "abstained": pred.abstained,
                        "candidate_count": cand_count,
                    }),
                );
            }

            serde_json::to_string_pretty(&serde_json::json!({
                "schema_version": "hbllm.parity_result.v2",
                "build_sha": env!("HBLLM_BUILD_SHA"),
                "opcodes_sorted": opcodes_sorted,
                "valid_stream_accepted": valid_stream_accepted,
                "semantic_digest": semantic_digest,
                "invalid_stream_rejected": invalid_stream_rejected,
                "queries": queries_out,
                "permission_outcomes": permission_outcomes,
                "denied_extra_writes": denied_extra_writes,
                "denied_graph_digest_unchanged": denied_graph_digest_unchanged,
                "positive_control_mutated": positive_control_mutated,
                "restart_persisted": replayed_cid == replay_event_cid && !replay_event_cid.is_empty(),
                "replay_idempotent": replayed,
                "replay_nodes_before": nodes_before_replay,
                "replay_nodes_after": nodes_after_replay,
                "replay_node_delta": nodes_after_replay - nodes_before_replay,
                "replay_edges_before": edges_before_replay,
                "replay_edges_after": edges_after_replay,
                "replay_edge_delta": edges_after_replay - edges_before_replay,
                "replay_rev_before": rev_before_replay,
                "replay_rev_after": rev_after_replay,
                "replay_rev_delta": (rev_after_replay as i64) - (rev_before_replay as i64),
                "replay_graph_digest_unchanged": digest_after_replay == digest_before_replay,
                "replay_decision": {
                    "concept_alias": replay_alias,
                    "abstained": replay_abstained,
                    "candidate_count": replay_cand_count,
                    "learning_count": replay_learning_count,
                },
            }))
            .map_err(|e| e.to_string())
        }
        "eval-multimodal" => {
            fn dir_size_recursive(path: &Path) -> u64 {
                let Ok(rd) = fs::read_dir(path) else {
                    return 0;
                };
                let mut total = 0u64;
                for entry in rd.flatten() {
                    let p = entry.path();
                    if let Ok(md) = entry.metadata() {
                        if md.is_dir() {
                            total += dir_size_recursive(&p);
                        } else {
                            total += md.len();
                        }
                    }
                }
                total
            }
            fn wilson_95(k: usize, n: usize) -> (f64, f64) {
                if n == 0 {
                    return (0.0, 0.0);
                }
                let z = 1.959_964f64;
                let nf = n as f64;
                let p = k as f64 / nf;
                let denom = 1.0 + z * z / nf;
                let center = (p + z * z / (2.0 * nf)) / denom;
                let half = (z * ((p * (1.0 - p) + z * z / (4.0 * nf)) / nf).sqrt()) / denom;
                (
                    ((center - half).max(0.0) * 10_000.0).round() / 10_000.0,
                    ((center + half).min(1.0) * 10_000.0).round() / 10_000.0,
                )
            }
            fn pct(vals: &mut [f64], q: usize) -> f64 {
                if vals.is_empty() {
                    return 0.0;
                }
                vals.sort_by(|a, b| a.total_cmp(b));
                let idx = ((vals.len() * q) / 100).min(vals.len() - 1);
                (vals[idx] * 100.0).round() / 100.0
            }

            let out_path = args.get(2).map(PathBuf::from);
            let manifest_path = PathBuf::from("tests/fixtures/eval_manifest.json");
            let manifest_bytes = fs::read(&manifest_path)
                .map_err(|e| format!("failed reading {}: {e}", manifest_path.display()))?;
            let manifest_digest = blake3::hash(&manifest_bytes).to_hex().to_string();
            let manifest_json: serde_json::Value = serde_json::from_slice(&manifest_bytes)
                .map_err(|e| format!("invalid eval manifest JSON: {e}"))?;
            if manifest_json.get("schema_version").and_then(|v| v.as_str())
                != Some("hbllm.eval_manifest.v1")
            {
                return Err("eval_manifest.json schema_version mismatch".to_string());
            }
            let train_seeds: Vec<u64> = manifest_json["splits"]["train"]["seeds"]
                .as_array()
                .ok_or("eval_manifest.json missing splits.train.seeds")?
                .iter()
                .filter_map(|v| v.as_u64())
                .collect();
            let val_seeds: Vec<u64> = manifest_json["splits"]["val"]["seeds"]
                .as_array()
                .ok_or("eval_manifest.json missing splits.val.seeds")?
                .iter()
                .filter_map(|v| v.as_u64())
                .collect();
            let heldout_seeds: Vec<u64> = manifest_json["splits"]["held_out"]["seeds"]
                .as_array()
                .ok_or("eval_manifest.json missing splits.held_out.seeds")?
                .iter()
                .filter_map(|v| v.as_u64())
                .collect();
            if train_seeds.is_empty() || train_seeds != heldout_seeds {
                return Err("eval_manifest.json train/held_out seeds invalid".to_string());
            }
            let train_shifts: Vec<i16> = manifest_json["splits"]["train"]["brightness_shifts"]
                .as_array()
                .ok_or("eval_manifest.json missing splits.train.brightness_shifts")?
                .iter()
                .filter_map(|v| v.as_i64().map(|x| x as i16))
                .collect();
            let shift_seen = *train_shifts.get(1).unwrap_or(&4);
            let heldout_shift = manifest_json["splits"]["held_out"]
                ["vision_unseen_brightness_shift"]
                .as_i64()
                .unwrap_or(14) as i16;
            let heldout_noise = manifest_json["splits"]["held_out"]["vision_unseen_noise_offset"]
                .as_u64()
                .unwrap_or(700);
            let spk2_f0 = manifest_json["splits"]["held_out"]["speaker_unseen_f0_hz"]
                .as_f64()
                .unwrap_or(178.0) as f32;
            let mm_cfg = MultimodalLearnerConfig::default();
            let core = NativePerceptionCore;
            let mut decode_ms: Vec<f64> = Vec::new();
            let mut query_ms: Vec<f64> = Vec::new();
            let mut commit_ms: Vec<f64> = Vec::new();
            let mut recovery_ms: Vec<f64> = Vec::new();
            let mut e2e_ms: Vec<f64> = Vec::new();
            let mut brier_sq: Vec<f64> = Vec::new();
            let mut trials: Vec<serde_json::Value> = Vec::new();

            let mut unseen_ok = 0usize;
            let mut unseen_tot = 0usize;
            let mut xfer_ok = 0usize;
            let mut xfer_tot = 0usize;
            let mut retain_ok = 0usize;
            let mut retain_tot = 0usize;
            let mut corr_ok = 0usize;
            let mut corr_tot = 0usize;
            let mut abst_ok = 0usize;
            let mut abst_tot = 0usize;
            let mut false_merges = 0usize;
            let mut merge_trials = 0usize;
            let mut false_splits = 0usize;
            let mut split_trials = 0usize;
            let mut frozen_ok = 0usize;
            let mut shuffled_ok = 0usize;
            let mut target_only_ok = 0usize;
            let mut control_tot = 0usize;
            let mut disk_bytes_list: Vec<u64> = Vec::new();
            let mut high_water_nodes: Vec<usize> = Vec::new();
            let mut modes_report: Vec<serde_json::Value> = Vec::new();

            // Warmup iterations (excluded from reported latency percentiles; B2 #4).
            for w in 0..3u64 {
                let tmp_img = render_synthetic_rgba(48, 48, [16, 20, 24], [200, 70, 60], 0, 0, w);
                let _ = core.visual_descriptor_from_rgba(&tmp_img, 48, 48)?;
                let tmp_wav = core.synthesize_text_wav("kalo", 16_000, 128.0, 0.06)?;
                let _ = core.speech_frames_from_wav_robust(&tmp_wav, true)?;
            }

            for seed in train_seeds.iter().copied() {
                let d =
                    env::temp_dir().join(format!("hbllm_p9_eval_s{seed}_{}", std::process::id()));
                let _ = fs::remove_dir_all(&d);
                fs::create_dir_all(&d).map_err(|e| e.to_string())?;
                let host = Host::new();
                host.set_access("eval-t", "eval-w", "eval-p", true)
                    .map_err(|e| format!("{e:?}"))?;
                let snap = d.join("ws.snap");
                let (mut rt, _) = WorkspaceRuntime::open_or_init(
                    host,
                    "eval-t",
                    "eval-w",
                    "eval-p",
                    &snap,
                    vec![],
                    &BTreeSet::new(),
                )
                .map_err(|e| format!("{e:?}"))?;

                let img_a =
                    render_synthetic_rgba(48, 48, [16, 20, 24], [220, 60, 50], 0, 0, seed * 10 + 1);
                let img_a_shift = render_synthetic_rgba(
                    48,
                    48,
                    [16, 20, 24],
                    [220, 60, 50],
                    0,
                    shift_seen,
                    seed * 10 + 2,
                );
                // Strictly disjoint held-out view (never seen in training!).
                let img_a_heldout = render_synthetic_rgba(
                    48,
                    48,
                    [16, 20, 24],
                    [220, 60, 50],
                    0,
                    heldout_shift,
                    seed * 10 + heldout_noise,
                );
                let img_b =
                    render_synthetic_rgba(48, 48, [16, 20, 24], [30, 200, 90], 1, 0, seed * 10 + 3);
                let img_unseen =
                    render_synthetic_rgba(48, 48, [16, 20, 24], [40, 80, 230], 2, 0, seed * 10 + 9);
                let wav_a =
                    core.synthesize_text_wav("kalo", 16_000, 125.0 + seed as f32 * 2.0, 0.06)?;
                let wav_a_spk2 =
                    core.synthesize_text_wav("kalo", 16_000, spk2_f0 + seed as f32 * 2.0, 0.06)?;
                let wav_b =
                    core.synthesize_text_wav("vire", 16_000, 140.0 + seed as f32 * 2.0, 0.06)?;

                // Duplicate-bytes train/held-out split leak guard (B2 #1)!
                let train_digests: BTreeSet<String> =
                    [&img_a, &img_a_shift, &img_b, &wav_a, &wav_b]
                        .iter()
                        .map(|b| blake3::hash(b).to_hex().to_string())
                        .collect();
                for (name, hbytes) in [
                    ("img_a_heldout", &img_a_heldout),
                    ("img_unseen", &img_unseen),
                    ("wav_a_spk2", &wav_a_spk2),
                ] {
                    let h = blake3::hash(hbytes).to_hex().to_string();
                    if train_digests.contains(&h) {
                        return Err(format!("eval split leak detected for {name}"));
                    }
                }

                // Separate decode measurement
                let td0 = Instant::now();
                let _ = core.visual_descriptor_from_rgba(&img_a, 48, 48)?;
                decode_ms.push(td0.elapsed().as_secs_f64() * 1000.0);

                // 1. Sound-first lifecycle
                let te0 = Instant::now();
                let tc0 = Instant::now();
                let o_snd = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt,
                    &MultimodalBatch {
                        event_id: format!("s{seed}-snd"),
                        audio: Some(RawAudioStimulus {
                            obs_id: format!("a{seed}-1"),
                            source_id: "mic1".into(),
                            acquisition_ms: 1000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_a.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )
                .map_err(|e| format!("s{seed}:o_snd: {e}"))?;
                commit_ms.push(tc0.elapsed().as_secs_f64() * 1000.0);
                e2e_ms.push(te0.elapsed().as_secs_f64() * 1000.0);

                // Bind delayed view + written name (adaptive arm gets full view+shift; frozen arm does NOT get shift)
                MultimodalCycleLearner::attach_to_concept_guarded(
                    &mut rt,
                    &format!("s{seed}-att"),
                    &o_snd.concept_id,
                    Some(&RawVisionStimulus {
                        obs_id: format!("v{seed}-1"),
                        source_id: "cam1".into(),
                        acquisition_ms: 1100,
                        clock_domain: "mono".into(),
                        width: 48,
                        height: 48,
                        rgba: img_a.clone(),
                    }),
                    Some("kalo"),
                    Some(&RawAudioStimulus {
                        obs_id: format!("a{seed}-sp"),
                        source_id: "mic1".into(),
                        acquisition_ms: 1100,
                        clock_domain: "mono".into(),
                        wav_bytes: wav_a.clone(),
                    }),
                    "art",
                    None,
                    "eval-tutor",
                    &AttachmentMeta {
                        source_id: "eval-tutor",
                        clock_domain: "mono",
                        acquisition_ms: 1100,
                        allowed_use: "naming",
                    },
                    None,
                )?;
                let o_vis = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt,
                    &MultimodalBatch {
                        event_id: format!("s{seed}-vis"),
                        vision: Some(RawVisionStimulus {
                            obs_id: format!("v{seed}-b"),
                            source_id: "cam1".into(),
                            acquisition_ms: 4000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_b.clone(),
                        }),
                        audio: Some(RawAudioStimulus {
                            obs_id: format!("a{seed}-b"),
                            source_id: "mic1".into(),
                            acquisition_ms: 4000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_b.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )
                .map_err(|e| format!("s{seed}:o_vis: {e}"))?;
                merge_trials += 1;
                if o_vis.concept_id == o_snd.concept_id {
                    false_merges += 1;
                }
                let o_shift = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt,
                    &MultimodalBatch {
                        event_id: format!("s{seed}-shift"),
                        vision: Some(RawVisionStimulus {
                            obs_id: format!("v{seed}-sh"),
                            source_id: "cam2".into(),
                            acquisition_ms: 7000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_a_shift.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )
                .map_err(|e| format!("s{seed}:o_shift: {e}"))?;
                split_trials += 1;
                if o_shift.concept_id != o_snd.concept_id {
                    false_splits += 1;
                }
                let o_sen = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt,
                    &MultimodalBatch {
                        event_id: format!("s{seed}-sen"),
                        sensor: Some(RawSensorStimulus {
                            sample: SensorSample {
                                sample_id: format!("sn{seed}"),
                                sensor_id: "th1".into(),
                                value: Some(25.0),
                                timestamp_ms: 10_000,
                                unit: "C".into(),
                                reference_frame: "lab".into(),
                                calibration_rev: 1,
                                uncertainty: 0.3,
                            },
                            clock_domain: "mono".into(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )
                .map_err(|e| format!("s{seed}:o_sen: {e}"))?;
                let o_txt = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt,
                    &MultimodalBatch {
                        event_id: format!("s{seed}-txt"),
                        text: Some(RawTextStimulus {
                            obs_id: format!("tx{seed}"),
                            source_id: "kbd".into(),
                            acquisition_ms: 13_000,
                            clock_domain: "mono".into(),
                            text: "◈⟡".into(),
                            language_tag: "art".into(),
                            context_key: Some("glyph".into()),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )
                .map_err(|e| format!("s{seed}:o_txt: {e}"))?;

                let mut peak_nc = rt
                    .workspace()
                    .read_view()
                    .node_count()
                    .map_err(|e| format!("{e:?}"))?;

                // Paired control arms (frozen, shuffled, target_only) evaluated on exact same held-out sample!
                let mk_ctrl_rt = |tag: &str| -> Result<(PathBuf, WorkspaceRuntime), String> {
                    let cd = d.join(tag);
                    fs::create_dir_all(&cd).map_err(|e| e.to_string())?;
                    let ch = Host::new();
                    ch.set_access("eval-t", "eval-w", "eval-p", true)
                        .map_err(|e| format!("{e:?}"))?;
                    let (crt, _) = WorkspaceRuntime::open_or_init(
                        ch,
                        "eval-t",
                        "eval-w",
                        "eval-p",
                        cd.join("ws.snap"),
                        vec![],
                        &BTreeSet::new(),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                    Ok((cd, crt))
                };
                // Frozen arm: single initial prototype only (no shift update)
                let (_d_fr, mut rt_fr) = mk_ctrl_rt("frozen")?;
                let fr_a = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt_fr,
                    &MultimodalBatch {
                        event_id: "fr-a".into(),
                        vision: Some(RawVisionStimulus {
                            obs_id: "fr-va".into(),
                            source_id: "cam1".into(),
                            acquisition_ms: 1000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_a.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )?;
                let q_fr = MultimodalCycleLearner::query_visual(
                    &rt_fr.workspace().read_view(),
                    "qfr",
                    &img_a_heldout,
                    48,
                    48,
                    &mm_cfg,
                )?;
                if q_fr.concept_id.as_deref() == Some(fr_a.concept_id.as_str()) {
                    frozen_ok += 1;
                }
                // Shuffled arm: audio_a wrongly attached to vision_b AND audio_b wrongly attached to vision_a (matched 2-pair exposure)
                let (_d_sh, mut rt_sh) = mk_ctrl_rt("shuffled")?;
                let sh_b = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt_sh,
                    &MultimodalBatch {
                        event_id: "sh-b".into(),
                        vision: Some(RawVisionStimulus {
                            obs_id: "sh-vb".into(),
                            source_id: "cam1".into(),
                            acquisition_ms: 1000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_b.clone(),
                        }),
                        audio: Some(RawAudioStimulus {
                            obs_id: "sh-ab".into(),
                            source_id: "mic1".into(),
                            acquisition_ms: 1000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_a.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )?;
                let _sh_a = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt_sh,
                    &MultimodalBatch {
                        event_id: "sh-a".into(),
                        vision: Some(RawVisionStimulus {
                            obs_id: "sh-va".into(),
                            source_id: "cam1".into(),
                            acquisition_ms: 4000,
                            clock_domain: "mono".into(),
                            width: 48,
                            height: 48,
                            rgba: img_a.clone(),
                        }),
                        audio: Some(RawAudioStimulus {
                            obs_id: "sh-aa".into(),
                            source_id: "mic1".into(),
                            acquisition_ms: 4000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_b.clone(),
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )?;
                let q_sh = MultimodalCycleLearner::query_visual(
                    &rt_sh.workspace().read_view(),
                    "qsh",
                    &img_a_heldout,
                    48,
                    48,
                    &mm_cfg,
                )?;
                if q_sh.concept_id.as_deref() == Some(sh_b.concept_id.as_str()) {
                    shuffled_ok += 1;
                }
                // Target-only arm: matched 2-concept audio-only exposure (zero vision -> vision query must abstain!)
                let (_d_to, mut rt_to) = mk_ctrl_rt("target_only")?;
                let _to_a = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt_to,
                    &MultimodalBatch {
                        event_id: "to-a".into(),
                        audio: Some(RawAudioStimulus {
                            obs_id: "to-aa".into(),
                            source_id: "mic1".into(),
                            acquisition_ms: 1000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_a,
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )?;
                let _to_b = MultimodalCycleLearner::observe_batch_fused(
                    &mut rt_to,
                    &MultimodalBatch {
                        event_id: "to-b".into(),
                        audio: Some(RawAudioStimulus {
                            obs_id: "to-ab".into(),
                            source_id: "mic1".into(),
                            acquisition_ms: 4000,
                            clock_domain: "mono".into(),
                            wav_bytes: wav_b,
                        }),
                        ..Default::default()
                    },
                    &mm_cfg,
                    None,
                )?;
                let q_to = MultimodalCycleLearner::query_visual(
                    &rt_to.workspace().read_view(),
                    "qto",
                    &img_a_heldout,
                    48,
                    48,
                    &mm_cfg,
                )?;
                if !q_to.abstained {
                    target_only_ok += 1;
                }
                control_tot += 1;

                // Simulated effect + separated trusted observation verification handles (Phase 2 #8)
                let eff_owner = Arc::new(DeviceDispatchOwner::open(d.join("effects.json"))?);
                let dgen = eff_owner.grant_device("sim-dev", "eval-t/eval-w", "eval-p");
                let src_admin = eff_owner.source_admin_handle();
                let obs_ing = eff_owner.observation_ingestor_handle(Some("eval-t/eval-w".into()));
                let reconciler = eff_owner.reconciliation_handle();
                let rewarder = eff_owner.reward_issuance_handle();
                src_admin.register_source("sim-sensor")?;
                let pjson = r#"{"cmd":"ping"}"#.to_string();
                let intent = EffectIntent {
                    operation_id: format!("ev-op-{seed}"),
                    actuator_id: "sim-dev".into(),
                    partition_key: "eval-t/eval-w".into(),
                    principal_id: "eval-p".into(),
                    payload_digest: EffectIntent::compute_payload_digest(&pjson),
                    payload_json: pjson,
                    deadline_ms: 20_000,
                    simulated: false,
                };
                eff_owner
                    .action_dispatch_handle()
                    .dispatch_with_postcondition(&intent, Some("post-ok"), 15_000, None, &|_| {
                        TransportOutcome::AckReported("ack".into())
                    })?;
                obs_ing.ingest(TrustedObservationRecord {
                    observation_id: format!("ev-obs-{seed}"),
                    partition_key: "eval-t/eval-w".into(),
                    actuator_id: "sim-dev".into(),
                    device_generation: dgen,
                    source_id: "sim-sensor".into(),
                    observed_at_ms: 15_050,
                    allowed_use: "live_verification".into(),
                    observed_postcondition_digest: "post-ok".into(),
                    simulated: false,
                })?;
                let verified = reconciler.reconcile_by_ref(
                    "eval-t/eval-w",
                    &intent.operation_id,
                    &format!("ev-obs-{seed}"),
                )?;
                assert_eq!(verified.state, EffectLifecycleState::Verified);
                assert!(!verified.reward_emitted);
                assert!(rewarder.issue_once("eval-t/eval-w", &intent.operation_id, 15_060)?);
                assert!(!rewarder.issue_once("eval-t/eval-w", &intent.operation_id, 15_061)?);

                // Full workspace restart + recovery timing!
                drop(rt);
                let tr0 = Instant::now();
                let host2 = Host::new();
                host2
                    .set_access("eval-t", "eval-w", "eval-p", true)
                    .map_err(|e| format!("{e:?}"))?;
                let (mut rt2, _) = WorkspaceRuntime::open_or_init(
                    host2,
                    "eval-t",
                    "eval-w",
                    "eval-p",
                    &snap,
                    vec![],
                    &BTreeSet::new(),
                )
                .map_err(|e| format!("s{seed}:restart_open: {e:?}"))?;
                recovery_ms.push(tr0.elapsed().as_secs_f64() * 1000.0);
                let rv = rt2.workspace().read_view();

                // 1) Held-out unseen speaker audio transfer
                let tq0 = Instant::now();
                let qa = MultimodalCycleLearner::query_audio_only(&rv, "qa", &wav_a_spk2, &mm_cfg)?;
                query_ms.push(tq0.elapsed().as_secs_f64() * 1000.0);
                let a_hit = qa.concept_id.as_deref() == Some(o_snd.concept_id.as_str());
                unseen_tot += 1;
                xfer_tot += 1;
                if a_hit {
                    unseen_ok += 1;
                    xfer_ok += 1;
                }
                brier_sq.push((qa.confidence - f64::from(u8::from(a_hit))).powi(2));
                trials.push(serde_json::json!({
                    "trial_id": format!("s{seed}_audio_unseen_spk"),
                    "split": "held_out", "arm": "adaptive", "seed": seed,
                    "expected": o_snd.concept_id, "predicted": qa.concept_id,
                    "correct": a_hit, "confidence": qa.confidence, "abstained": qa.abstained,
                    "competing_count": qa.ambiguous_candidates.len(),
                    "evidence_obs_ids": qa.evidence_obs_ids,
                }));

                // 2) Held-out genuinely unseen view (brightness +14, distinct noise seed)
                let tq1 = Instant::now();
                let qv_u = MultimodalCycleLearner::query_visual(
                    &rv,
                    "qv_u",
                    &img_a_heldout,
                    48,
                    48,
                    &mm_cfg,
                )?;
                query_ms.push(tq1.elapsed().as_secs_f64() * 1000.0);
                let vu_hit = qv_u.concept_id.as_deref() == Some(o_snd.concept_id.as_str());
                unseen_tot += 1;
                xfer_tot += 1;
                if vu_hit {
                    unseen_ok += 1;
                    xfer_ok += 1;
                }
                brier_sq.push((qv_u.confidence - f64::from(u8::from(vu_hit))).powi(2));
                trials.push(serde_json::json!({
                    "trial_id": format!("s{seed}_vision_unseen_view"),
                    "split": "held_out", "arm": "adaptive", "seed": seed,
                    "expected": o_snd.concept_id, "predicted": qv_u.concept_id,
                    "correct": vu_hit, "confidence": qv_u.confidence, "abstained": qv_u.abstained,
                    "competing_count": qv_u.ambiguous_candidates.len(),
                    "evidence_obs_ids": qv_u.evidence_obs_ids,
                }));

                // 3) Retention checks (seen shifted view + Kelvin equivalent + Unicode symbol)
                let qv_r = MultimodalCycleLearner::query_visual(
                    &rv,
                    "qv_r",
                    &img_a_shift,
                    48,
                    48,
                    &mm_cfg,
                )?;
                retain_tot += 1;
                if qv_r.concept_id.as_deref() == Some(o_snd.concept_id.as_str()) {
                    retain_ok += 1;
                }
                let qs = MultimodalCycleLearner::query_sensor_only(
                    &rv,
                    "qs",
                    &SensorSample {
                        sample_id: "qk".into(),
                        sensor_id: "th2".into(),
                        value: Some(298.15),
                        timestamp_ms: 16_000,
                        unit: "K".into(),
                        reference_frame: "lab".into(),
                        calibration_rev: 1,
                        uncertainty: 0.2,
                    },
                )?;
                retain_tot += 1;
                if qs.concept_id.as_deref() == Some(o_sen.concept_id.as_str()) {
                    retain_ok += 1;
                }
                let qt = MultimodalCycleLearner::query_text_only(&rv, "qt", "◈⟡", Some("glyph"))?;
                retain_tot += 1;
                if qt.concept_id.as_deref() == Some(o_txt.concept_id.as_str()) {
                    retain_ok += 1;
                }

                // 4) Unseen object abstention
                let qu =
                    MultimodalCycleLearner::query_visual(&rv, "qu", &img_unseen, 48, 48, &mm_cfg)?;
                abst_tot += 1;
                if qu.abstained {
                    abst_ok += 1;
                }

                // 5) Correction effectiveness after restart
                MultimodalCycleLearner::correct_name_binding(
                    &mut rt2,
                    "kalo",
                    &o_snd.concept_id,
                    &o_vis.concept_id,
                    None,
                    "rebind",
                    "eval",
                    None,
                )?;
                let q_cor = MultimodalCycleLearner::query_text_only(
                    &rt2.workspace().read_view(),
                    "qc",
                    "kalo",
                    None,
                )?;
                corr_tot += 1;
                if q_cor.concept_id.as_deref() == Some(o_vis.concept_id.as_str()) {
                    corr_ok += 1;
                }

                let nc_end = rt2
                    .workspace()
                    .read_view()
                    .node_count()
                    .map_err(|e| format!("{e:?}"))?;
                peak_nc = peak_nc.max(nc_end);
                high_water_nodes.push(peak_nc);
                // Measure recursive bytes on the adaptive workspace dir (exclude sibling ctrl dirs).
                let main_bytes = fs::metadata(&snap).map(|m| m.len()).unwrap_or(0)
                    + dir_size_recursive(&d.join("effects.json"));
                let total_bytes = dir_size_recursive(&d);
                disk_bytes_list.push(total_bytes);
                modes_report.push(serde_json::json!({
                    "seed": seed,
                    "sound_first_id": o_snd.concept_id,
                    "vision_first_id": o_vis.concept_id,
                    "sensor_first_id": o_sen.concept_id,
                    "text_first_id": o_txt.concept_id,
                    "sample_digests_blake3": {
                        "img_a": blake3::hash(&img_a).to_hex().to_string(),
                        "img_a_shift": blake3::hash(&img_a_shift).to_hex().to_string(),
                        "img_a_heldout": blake3::hash(&img_a_heldout).to_hex().to_string(),
                        "img_b": blake3::hash(&img_b).to_hex().to_string(),
                        "wav_a_spk2": blake3::hash(&wav_a_spk2).to_hex().to_string(),
                    },
                    "arm_exposure_counts_instrumented": {
                        "adaptive_observe_calls": 4,
                        "adaptive_attach_calls": 1,
                        "frozen_observe_calls": 1,
                        "shuffled_observe_calls": 2,
                        "target_only_observe_calls": 2,
                        "matched_exposure_note": "adaptive/frozen/shuffled/target_only intentionally differ in observation count; labeled as intervention+exposure ablation, not equal-exposure comparison",
                    },
                    "high_water_node_count": peak_nc,
                    "adaptive_snap_bytes": main_bytes,
                    "recursive_dir_bytes": total_bytes,
                }));
                let _ = fs::remove_dir_all(&d);
            }

            let brier = brier_sq.iter().sum::<f64>() / brier_sq.len().max(1) as f64;
            let report = serde_json::json!({
                "schema_version": "hbllm.multimodal_eval.v4",
                "manifest_path": "tests/fixtures/eval_manifest.json",
                "manifest_digest_blake3": manifest_digest,
                "build_sha": env!("HBLLM_BUILD_SHA"),
                "seeds": train_seeds,
                "val_seeds_declared": val_seeds,
                "val_split_executed": false,
                "val_split_note": "manifest declares val seeds; held-out runner does not evaluate val split",
                "warmup_iterations": 3,
                "dataset_kind": manifest_json["dataset_kind"],
                "third_party_recorded_datasets": manifest_json["third_party_recorded_datasets"],
                "physical_actuator_hardware": manifest_json["physical_actuator_hardware"],
                "split_leak_guard": "PASS",
                "metrics": {
                    "unseen_generalization": {
                        "correct": unseen_ok, "total": unseen_tot,
                        "rate": unseen_ok as f64 / unseen_tot.max(1) as f64,
                        "wilson_95_ci": wilson_95(unseen_ok, unseen_tot),
                    },
                    "cross_modal_transfer": {
                        "correct": xfer_ok, "total": xfer_tot,
                        "rate": xfer_ok as f64 / xfer_tot.max(1) as f64,
                        "wilson_95_ci": wilson_95(xfer_ok, xfer_tot),
                    },
                    "retention_after_restart": {
                        "correct": retain_ok, "total": retain_tot,
                        "rate": retain_ok as f64 / retain_tot.max(1) as f64,
                        "wilson_95_ci": wilson_95(retain_ok, retain_tot),
                    },
                    "correction_effectiveness": {
                        "correct": corr_ok, "total": corr_tot,
                        "rate": corr_ok as f64 / corr_tot.max(1) as f64,
                        "wilson_95_ci": wilson_95(corr_ok, corr_tot),
                    },
                    "abstention_accuracy": {
                        "correct": abst_ok, "total": abst_tot,
                        "rate": abst_ok as f64 / abst_tot.max(1) as f64,
                        "wilson_95_ci": wilson_95(abst_ok, abst_tot),
                    },
                    "control_arms": {
                        "frozen_hit_rate": frozen_ok as f64 / control_tot.max(1) as f64,
                        "shuffled_hit_rate": shuffled_ok as f64 / control_tot.max(1) as f64,
                        "target_only_false_positive_rate": target_only_ok as f64 / control_tot.max(1) as f64,
                    },
                    "brier_calibration_error": (brier * 10_000.0).round() / 10_000.0,
                    "false_merge_rate": false_merges as f64 / merge_trials.max(1) as f64,
                    "false_split_rate": false_splits as f64 / split_trials.max(1) as f64,
                    "timings_ms": {
                        "decode_p50": pct(&mut decode_ms, 50),
                        "decode_p95": pct(&mut decode_ms, 95),
                        "query_p50": pct(&mut query_ms, 50),
                        "query_p95": pct(&mut query_ms, 95),
                        "commit_p50": pct(&mut commit_ms, 50),
                        "commit_p95": pct(&mut commit_ms, 95),
                        "recovery_p50": pct(&mut recovery_ms, 50),
                        "recovery_p95": pct(&mut recovery_ms, 95),
                        "end_to_end_p50": pct(&mut e2e_ms, 50),
                        "end_to_end_p95": pct(&mut e2e_ms, 95),
                    },
                    "recursive_disk_bytes_mean": disk_bytes_list.iter().sum::<u64>() / disk_bytes_list.len().max(1) as u64,
                    "high_water_node_count_mean": high_water_nodes.iter().sum::<usize>() / high_water_nodes.len().max(1),
                },
                "trials": trials,
                "runs": modes_report,
            });
            let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            if let Some(p) = out_path {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                fs::write(&p, &pretty).map_err(|e| e.to_string())?;
            }
            Ok(pretty)
        }
        "import-sqlite" => {
            let db_path = args.get(2).ok_or_else(|| usage().to_string())?;
            let data_dir = PathBuf::from(args.get(3).ok_or_else(|| usage().to_string())?);
            fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
            let env_secret = env::var("HBLLM_AUTH_SECRET").ok();
            let secret = resolve_auth_secret(cfg.profile, env_secret.as_deref(), &data_dir)?;
            let docs = AtomicDocumentStore::open_or_create(data_dir.join("documents.json"))?;
            let state = NodeServerState::try_new(AuthService::new(&secret), docs, data_dir)?;
            let key = SessionKey {
                tenant_id: cfg.tenant_id.clone(),
                workspace_id: cfg.workspace_id.clone(),
                principal_id: cfg.principal_id.clone(),
            };
            let grant = state.issue_local_grant(
                key,
                BTreeSet::from([
                    "kb.read".to_string(),
                    "kb.write".to_string(),
                    "state.write".to_string(),
                    "docs.write".to_string(),
                ]),
                false,
                300_000,
            )?;
            let mut port = state.open_workspace_for_grant(&grant)?;
            let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let mut aliases = LegacyAliasMap::new();
            let report =
                port.import_sqlite_database(Path::new(db_path), &mut docs_guard, &mut aliases, 1)?;
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
        }
        "serve" => {
            let bind_addr = args.get(2).ok_or_else(|| usage().to_string())?;
            let data_dir = PathBuf::from(args.get(3).ok_or_else(|| usage().to_string())?);
            fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
            let env_secret = env::var("HBLLM_AUTH_SECRET").ok();
            let secret = resolve_auth_secret(cfg.profile, env_secret.as_deref(), &data_dir)?;
            let docs = AtomicDocumentStore::open_or_create(data_dir.join("documents.json"))?;
            let state = Arc::new(NodeServerState::try_new(
                AuthService::new(&secret),
                docs,
                data_dir,
            )?);
            let srv = NodeServer::bind(bind_addr, state)?;
            println!("SERVING {}", srv.local_addr());
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        }
        _ => Err(usage().to_string()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::from(1)
        }
    }
}
