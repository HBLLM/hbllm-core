//! Standalone pure-Rust composition root (`hbllm-node`): zero Python, zero PyO3.
//!
//! Session 28 guarantees:
//! - Uses `IntegratedRuntime::execute_durable_turn` (single write-ahead durable
//!   transaction; zero commit-then-persist sequencing!).
//! - Zero hardcoded SNN/fuzzy/sensor/actuator demonstration values.
//! - Never reports persistence success prematurely.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use hbllm_hcir_codec::{validate_seed_bundle, HBPkgManifest, ParseLimits, SemVer};
use hbllm_hcir_cognition::{run_all_section7_experiments, IntegratedRequest, IntegratedRuntime};
use hbllm_hcir_kernel::{Host, LegacyAliasMap, WorkspaceRuntime};
use hbllm_hcir_vm::MemoryUpdate;
use hbllm_node::{
    resolve_auth_secret, route_catalog, AtomicDocumentStore, AuthClaims, AuthService,
    DataMigrationEngine, LegacySourceRecord, MigrationTargetState, NodeConfig, NodeServer,
    NodeServerState, SessionKey,
};

fn usage() -> &'static str {
    "Usage:
  hbllm-node status
  hbllm-node health
  hbllm-node diagnostics
  hbllm-node routes
  hbllm-node experiments
  hbllm-node bench-native
  hbllm-node serve <bind_addr> <data_dir>
  hbllm-node mint-token <data_dir> <tenant> <workspace> <principal> [admin] [ttl_secs]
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
            "llm_dependency": "none",
        }))
        .map_err(|e| e.to_string()),
        "diagnostics" => serde_json::to_string_pretty(&serde_json::json!({
            "runtime": "hbllm-node",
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
                    scopes: BTreeSet::new(),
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
