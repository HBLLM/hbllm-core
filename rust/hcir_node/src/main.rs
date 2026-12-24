//! Standalone pure-Rust composition root (`hbllm-node`): zero Python, zero PyO3.
//!
//! Session 28 guarantees:
//! - Uses `IntegratedRuntime::execute_durable_turn` (single write-ahead durable
//!   transaction; zero commit-then-persist sequencing!).
//! - Zero hardcoded SNN/fuzzy/sensor/actuator demonstration values.
//! - Never reports persistence success prematurely.

#![forbid(unsafe_code)]

mod config;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use hbllm_hcir_codec::{validate_seed_bundle, HBPkgManifest, ParseLimits, SemVer};
use hbllm_hcir_cognition::{Hedge, IntegratedRequest, IntegratedRuntime, TNorm};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_hcir_vm::MemoryUpdate;

use crate::config::NodeConfig;

fn usage() -> &'static str {
    "Usage:
  hbllm-node status
  hbllm-node health
  hbllm-node diagnostics
  hbllm-node validate-seed <seed.hcir>
  hbllm-node validate-package <manifest.json>
  hbllm-node turn-json <snapshot_path> <request_json_path>
  hbllm-node turn <snapshot_path> <idempotency_key> <text_query> [memory_node_id]"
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
                "hbllm_tokenizer_rs"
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
        "turn" => {
            let snap_s = args.get(2).ok_or_else(|| usage().to_string())?;
            let key = args.get(3).ok_or_else(|| usage().to_string())?;
            let text = args.get(4).ok_or_else(|| usage().to_string())?;
            let mem_id = args.get(5).cloned();
            let req = IntegratedRequest {
                idempotency_key: key.clone(),
                text_query: text.clone(),
                language_tag: None,
                sensor: None,
                memory_update: mem_id.map(|node_id| MemoryUpdate {
                    node_id,
                    label: text.clone(),
                }),
                requested_actuator: None,
                snn_stimulus: Vec::new(),
                fuzzy_grades: None,
                tnorm: TNorm::Product,
                hedge: Hedge::Somewhat,
                plan_steps: Vec::new(),
                plan_budget_limit: 0,
                policy_version: String::new(),
                knowledge_version: String::new(),
            };
            execute_node_turn(&cfg, Path::new(snap_s), &req)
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
