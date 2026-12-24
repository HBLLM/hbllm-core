//! Standalone pure-Rust composition root (`hbllm-node`): zero Python, zero PyO3.

#![forbid(unsafe_code)]

mod config;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use hbllm_hcir_codec::{validate_seed_bundle, HBPkgManifest, ParseLimits, SemVer};
use hbllm_hcir_cognition::{Hedge, IntegratedRequest, IntegratedRuntime, TNorm};
use hbllm_hcir_kernel::{DurableWorkspaceStore, Host};
use hbllm_hcir_vm::MemoryUpdate;

use crate::config::NodeConfig;

fn usage() -> &'static str {
    "Usage:
  hbllm-node status
  hbllm-node health
  hbllm-node diagnostics
  hbllm-node validate-seed <seed.hcir>
  hbllm-node validate-package <manifest.json>
  hbllm-node turn <snapshot_path> <idempotency_key> <text_query> [memory_node_id]"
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
        "turn" => {
            let snap_s = args.get(2).ok_or_else(|| usage().to_string())?;
            let key = args.get(3).ok_or_else(|| usage().to_string())?;
            let text = args.get(4).ok_or_else(|| usage().to_string())?;
            let mem_id = args.get(5).cloned();
            let snap = Path::new(snap_s);

            let host = Host::new();
            host.set_access(&cfg.tenant_id, &cfg.workspace_id, &cfg.principal_id, true)
                .map_err(|e| format!("{e:?}"))?;
            let ws = host
                .open(&cfg.tenant_id, &cfg.workspace_id, &cfg.principal_id)
                .map_err(|e| format!("{e:?}"))?;
            let expected_digest = if snap.exists() {
                let d =
                    DurableWorkspaceStore::peek_disk_digest(snap).map_err(|e| format!("{e:?}"))?;
                DurableWorkspaceStore::restore_owned(snap, &host, &ws, Some(0), &BTreeSet::new())
                    .map_err(|e| format!("{e:?}"))?;
                Some(d)
            } else {
                None
            };

            let rt = IntegratedRuntime::new();
            let req = IntegratedRequest {
                idempotency_key: key.clone(),
                text_query: text.clone(),
                language_tag: None,
                sensor: None,
                memory_update: mem_id.map(|node_id| MemoryUpdate {
                    node_id,
                    label: text.clone(),
                }),
                requested_actuator: Some("actuator.untrusted".to_string()),
                snn_stimulus: vec![1.2, 0.3],
                fuzzy_grades: (0.9, 0.8),
                tnorm: TNorm::Product,
                hedge: Hedge::Somewhat,
                plan_steps: vec![],
                plan_budget_limit: 100,
            };
            let receipt = rt
                .execute_turn(&host, &ws, &req, &BTreeSet::new(), None)
                .map_err(|e| format!("{e:?}"))?;
            let saved_digest =
                DurableWorkspaceStore::save_owned(snap, &host, &ws, expected_digest.as_deref())
                    .map_err(|e| format!("{e:?}"))?;
            serde_json::to_string_pretty(&serde_json::json!({
                "receipt": receipt,
                "saved_digest": saved_digest,
            }))
            .map_err(|e| e.to_string())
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
