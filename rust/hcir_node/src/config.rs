//! Explicit config precedence (`defaults < config file < env overrides`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeConfig {
    pub tenant_id: String,
    pub workspace_id: String,
    pub principal_id: String,
    pub snapshot_path: PathBuf,
    pub abi_version: String,
    pub max_fuel: u64,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            tenant_id: "default".to_string(),
            workspace_id: "main".to_string(),
            principal_id: "operator".to_string(),
            snapshot_path: PathBuf::from("./hbllm_node.snap"),
            abi_version: "1.0.0".to_string(),
            max_fuel: 1_000,
        }
    }
}

impl NodeConfig {
    pub fn load(config_file: Option<&Path>) -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Some(p) = config_file {
            let raw = fs::read_to_string(p).map_err(|e| format!("read config {p:?}: {e}"))?;
            let overlay: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("parse config {p:?}: {e}"))?;
            if let Some(v) = overlay.get("tenant_id").and_then(|x| x.as_str()) {
                cfg.tenant_id = v.to_string();
            }
            if let Some(v) = overlay.get("workspace_id").and_then(|x| x.as_str()) {
                cfg.workspace_id = v.to_string();
            }
            if let Some(v) = overlay.get("principal_id").and_then(|x| x.as_str()) {
                cfg.principal_id = v.to_string();
            }
            if let Some(v) = overlay.get("snapshot_path").and_then(|x| x.as_str()) {
                cfg.snapshot_path = PathBuf::from(v);
            }
            if let Some(v) = overlay.get("max_fuel").and_then(|x| x.as_u64()) {
                cfg.max_fuel = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_TENANT_ID") {
            if !v.is_empty() {
                cfg.tenant_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_WORKSPACE_ID") {
            if !v.is_empty() {
                cfg.workspace_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_PRINCIPAL_ID") {
            if !v.is_empty() {
                cfg.principal_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_SNAPSHOT_PATH") {
            if !v.is_empty() {
                cfg.snapshot_path = PathBuf::from(v);
            }
        }
        if cfg.tenant_id.is_empty() || cfg.workspace_id.is_empty() || cfg.principal_id.is_empty() {
            return Err("tenant_id, workspace_id, and principal_id must be non-empty".to_string());
        }
        Ok(cfg)
    }
}
