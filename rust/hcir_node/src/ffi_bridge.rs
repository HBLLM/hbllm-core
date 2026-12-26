//! Safe, handle-scoped JSON-ABI bridge for Flutter / mobile / desktop embedding (`R4`).
//!
//! Zero `unsafe`, zero Python, zero global mutable tenancy. Every call binds explicitly
//! to an opaque session handle created by `open_session_json`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use hbllm_hcir_cognition::IntegratedRequest;
use hbllm_hcir_vm::MemoryUpdate;
use serde::{Deserialize, Serialize};

use crate::auth::VerifiedGrant;
use crate::server::NodeServerState;

#[derive(Clone, Debug, Deserialize)]
struct OpenSessionRequest {
    bearer_token: String,
}

#[derive(Clone, Debug, Deserialize)]
struct MobileTurnRequest {
    handle: u64,
    idempotency_key: String,
    text: String,
    #[serde(default)]
    memory_node_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct MobileQueryRequest {
    handle: u64,
    query: String,
    #[serde(default = "default_top_k")]
    top_k: usize,
}

fn default_top_k() -> usize {
    5
}

#[derive(Clone, Debug, Deserialize)]
struct MobileIngestRequest {
    handle: u64,
    doc_id: String,
    spans: Vec<String>,
    #[serde(default)]
    claims: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct CloseSessionRequest {
    handle: u64,
}

#[derive(Clone, Debug, Serialize)]
struct BridgeError {
    ok: bool,
    error: String,
}

fn err_json(msg: impl Into<String>) -> String {
    serde_json::to_string(&BridgeError {
        ok: false,
        error: msg.into(),
    })
    .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"serialization_error\"}".to_string())
}

/// Handle-safe pure-Rust embedding facade for Flutter/mobile FFI bindings.
pub struct MobileRuntimeBridge {
    state: Arc<NodeServerState>,
    sessions: Mutex<BTreeMap<u64, VerifiedGrant>>,
    next_handle: AtomicU64,
}

impl MobileRuntimeBridge {
    pub fn new(state: Arc<NodeServerState>) -> Self {
        Self {
            state,
            sessions: Mutex::new(BTreeMap::new()),
            next_handle: AtomicU64::new(1),
        }
    }

    fn resolve_session(&self, handle: u64) -> Result<VerifiedGrant, String> {
        let grant = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("invalid or closed session handle {handle}"))?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.state
            .verify_grant_live(&grant, now_ms)
            .map_err(|e| format!("session unauthorized: {e:?}"))?;
        Ok(grant)
    }

    /// Open a scoped session strictly from a verified bearer token returning
    /// `{"ok": true, "handle": <u64>}` (never accepts unauthenticated tenant strings; `B1`).
    pub fn open_session_json(&self, req_json: &str) -> String {
        let req: OpenSessionRequest = match serde_json::from_str(req_json) {
            Ok(r) => r,
            Err(e) => return err_json(format!("invalid open_session JSON: {e}")),
        };
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let grant = match self.state.verify_bearer_grant(&req.bearer_token, now_ms) {
            Ok(g) => g,
            Err(e) => return err_json(format!("unauthorized bearer_token: {e:?}")),
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, grant);
        serde_json::json!({"ok": true, "handle": handle}).to_string()
    }

    /// Execute a durable cognitive turn on an open session handle.
    pub fn execute_turn_json(&self, req_json: &str) -> String {
        let req: MobileTurnRequest = match serde_json::from_str(req_json) {
            Ok(r) => r,
            Err(e) => return err_json(format!("invalid execute_turn JSON: {e}")),
        };
        let key = match self.resolve_session(req.handle) {
            Ok(k) => k,
            Err(e) => return err_json(e),
        };
        let ireq = IntegratedRequest {
            idempotency_key: req.idempotency_key,
            text_query: req.text.clone(),
            memory_update: req.memory_node_id.map(|node_id| MemoryUpdate {
                node_id,
                label: req.text,
            }),
            ..IntegratedRequest::default()
        };
        match self.state.process_dialogue(&key, &ireq) {
            Ok(receipt) => serde_json::json!({"ok": true, "receipt": receipt}).to_string(),
            Err(e) => err_json(e),
        }
    }

    /// Ingest an immutable document generation through `AtomicDocumentStore`.
    pub fn ingest_document_json(&self, req_json: &str) -> String {
        let req: MobileIngestRequest = match serde_json::from_str(req_json) {
            Ok(r) => r,
            Err(e) => return err_json(format!("invalid ingest_document JSON: {e}")),
        };
        let key = match self.resolve_session(req.handle) {
            Ok(k) => k,
            Err(e) => return err_json(e),
        };
        let port = match self.state.open_workspace_for_grant(&key) {
            Ok(p) => p,
            Err(e) => return err_json(e),
        };
        let res = self
            .state
            .docs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped(port.workspace())
            .publish(&req.doc_id, None, req.spans, req.claims, None);
        match res {
            Ok(gen) => {
                serde_json::json!({"ok": true, "doc_id": req.doc_id, "generation": gen}).to_string()
            }
            Err(e) => err_json(e),
        }
    }

    /// Query active, non-forgotten document spans strictly inside the session's tenant scope.
    pub fn query_knowledge_json(&self, req_json: &str) -> String {
        let req: MobileQueryRequest = match serde_json::from_str(req_json) {
            Ok(r) => r,
            Err(e) => return err_json(format!("invalid query_knowledge JSON: {e}")),
        };
        let key = match self.resolve_session(req.handle) {
            Ok(k) => k,
            Err(e) => return err_json(e),
        };
        let port = match self.state.open_workspace_for_grant(&key) {
            Ok(p) => p,
            Err(e) => return err_json(e),
        };
        let view = port.read_view();
        let hits = self
            .state
            .docs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .read_scoped(&view)
            .query_spans(&req.query, req.top_k, None);
        serde_json::json!({"ok": true, "hits": hits, "count": hits.len()}).to_string()
    }

    /// Close a previously opened session handle.
    pub fn close_session_json(&self, req_json: &str) -> String {
        let req: CloseSessionRequest = match serde_json::from_str(req_json) {
            Ok(r) => r,
            Err(e) => return err_json(format!("invalid close_session JSON: {e}")),
        };
        let removed = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&req.handle)
            .is_some();
        serde_json::json!({"ok": true, "closed": removed}).to_string()
    }
}
