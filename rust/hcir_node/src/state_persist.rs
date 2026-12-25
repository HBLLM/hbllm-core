//! Atomic JSON persistence for `NodeServerState` auxiliary runtime stores
//! (`auth_state.json`, `node_state.json`), using `Vec` encodings for composite-key
//! maps so `serde_json` never fails on tuple keys. Zero `unsafe`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use hbllm_hcir_cognition::{
    DurableReceiptInbox, LearningFeedbackGate, PromotionGovernor, ReasoningEngine,
};
use hbllm_hcir_kernel::{Partition, PreferenceEntry};
use hbllm_hcir_vm::Scheduler;
use serde::{Deserialize, Serialize};

use crate::auth::SessionKey;
use crate::hcir_handlers::InterventionRecord;
use crate::server::EmotionEntry;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NodeStateSnapshot {
    pub requests_served: u64,
    pub known_workspaces: Vec<(String, String)>,
    pub preferences: Vec<(Partition, String, PreferenceEntry)>,
    pub emotions: Vec<(SessionKey, EmotionEntry)>,
    pub devices: Vec<(SessionKey, BTreeMap<String, serde_json::Value>)>,
    pub scheduler: Scheduler,
    pub reasoning: ReasoningEngine,
    pub mailboxes: Vec<(SessionKey, Vec<serde_json::Value>)>,
    pub proactive_alerts: Vec<(SessionKey, Vec<serde_json::Value>)>,
    pub consolidation_runs: Vec<(SessionKey, u64)>,
    pub collections: Vec<((String, String), BTreeSet<String>)>,
    pub interventions: BTreeMap<String, InterventionRecord>,
    pub feedback_gate: LearningFeedbackGate,
    pub receipt_inbox: DurableReceiptInbox,
    pub promotion_governor: PromotionGovernor,
}

pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }
    Ok(())
}

pub fn read_json_optional<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val: T = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    Ok(Some(val))
}
