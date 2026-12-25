//! Pure-Rust HTTP/1.1 + SSE + WebSocket frame codec + MCP JSON-RPC 2.0 +
//! OpenAI-compat + Studio + Admin server over `std::net::TcpListener` (`A05`).
//!
//! Zero external HTTP crates, zero Python, zero PyO3, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::SemVer;
use hbllm_hcir_cognition::{
    run_all_section7_experiments, DurableReceiptInbox, IntegratedRequest, IntegratedRuntime,
    LearningFeedbackGate, PromotionGovernor, ReasoningEngine,
};
use hbllm_hcir_kernel::{Host, ScopedPreferenceStore, WorkspaceRuntime};
use hbllm_hcir_vm::{
    BranchMode, BusEvent, CapabilityOutcome, CognitiveMode, CognitiveStatus, DeviceDispatchOwner,
    EffectIntent, EpistemicSupport, EventBus, NativeCapabilityRegistry, ResponseClaim,
    ResponsePlan, ScheduledJob, Scheduler, StreamSession, TransportOutcome,
};
use serde::{Deserialize, Serialize};

use crate::auth::{AuthError, AuthService, SessionKey};
use crate::entrypoints::{
    all_211_entrypoints, compute_ws_accept_key, entrypoint_audit_summary, find_entrypoint,
    EntrypointDisposition,
};
use crate::hcir_handlers::{dispatch_catalog_http_real, extract_chat_request, InterventionRecord};
use crate::large_io::AtomicDocumentStore;
use crate::network::FederationNode;
use crate::plugins::{adapter_disposition_manifest, PluginHost};
use crate::state_persist::{read_json_optional, write_json_atomic, NodeStateSnapshot};

/// Unambiguous, collision-free snapshot path for `(tenant_id, workspace_id)`.
/// Length-prefixes both fields before BLAKE3 hashing so `(a_b, c)` and `(a, b_c)`
/// or path-traversal strings can never collide or escape `data_dir`.
pub fn workspace_snapshot_path(
    data_dir: &std::path::Path,
    tenant_id: &str,
    workspace_id: &str,
) -> std::path::PathBuf {
    let input = format!(
        "{}:{}:{}:{}",
        tenant_id.len(),
        tenant_id,
        workspace_id.len(),
        workspace_id
    );
    let digest = blake3::hash(input.as_bytes()).to_hex();
    data_dir.join(format!("ws_{}.snap", &digest[..32]))
}

fn parse_json_object(body: &[u8], allow_empty: bool) -> Result<serde_json::Value, &'static str> {
    if body.is_empty() {
        return if allow_empty {
            Ok(serde_json::json!({}))
        } else {
            Err("request body must be valid JSON")
        };
    }
    let val: serde_json::Value =
        serde_json::from_slice(body).map_err(|_| "malformed JSON request body")?;
    if !val.is_object() {
        return Err("JSON body must be an object");
    }
    Ok(val)
}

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

/// Pluggable physical device transport callback registered by the host runtime.
pub type DeviceTransportFn = Arc<dyn Fn(&EffectIntent) -> TransportOutcome + Send + Sync>;

pub struct NodeServerState {
    pub auth: Mutex<AuthService>,
    pub docs: Mutex<AtomicDocumentStore>,
    pub host: Host,
    pub runtime: Mutex<Option<WorkspaceRuntime>>,
    pub requests_served: Mutex<u64>,
    pub data_dir: std::path::PathBuf,
    pub capabilities: Arc<NativeCapabilityRegistry>,
    pub preferences: Mutex<ScopedPreferenceStore>,
    pub emotions: Mutex<ScopedEmotionState>,
    pub devices: Mutex<BTreeMap<SessionKey, BTreeMap<String, serde_json::Value>>>,
    pub scheduler: Mutex<Scheduler>,
    pub event_bus: Mutex<EventBus>,
    pub federation: Mutex<FederationNode>,
    pub plugins: Mutex<PluginHost>,
    pub reasoning: Mutex<ReasoningEngine>,
    pub mailboxes: Mutex<BTreeMap<SessionKey, Vec<serde_json::Value>>>,
    pub proactive_alerts: Mutex<BTreeMap<SessionKey, Vec<serde_json::Value>>>,
    pub consolidation_runs: Mutex<BTreeMap<SessionKey, u64>>,
    pub collections: Mutex<BTreeMap<(String, String), BTreeSet<String>>>,
    pub interventions: Mutex<BTreeMap<String, InterventionRecord>>,
    pub feedback_gate: Mutex<LearningFeedbackGate>,
    pub receipt_inbox: Mutex<DurableReceiptInbox>,
    pub promotion_governor: Mutex<PromotionGovernor>,
    pub known_workspaces: Mutex<BTreeSet<(String, String)>>,
    pub device_owner: Arc<DeviceDispatchOwner>,
    pub device_transport: Mutex<Option<DeviceTransportFn>>,
    seq_counter: AtomicU64,
}

impl NodeServerState {
    pub fn new(
        mut auth: AuthService,
        docs: AtomicDocumentStore,
        data_dir: std::path::PathBuf,
    ) -> Self {
        let _ = std::fs::create_dir_all(&data_dir);
        let auth_path = data_dir.join("auth_state.json");
        let _ = auth.load_and_merge_state(&auth_path);
        let state_path = data_dir.join("node_state.json");
        let persisted = read_json_optional::<NodeStateSnapshot>(&state_path)
            .ok()
            .flatten()
            .unwrap_or_default();
        let mut prefs = ScopedPreferenceStore::new();
        prefs.import_entries(persisted.preferences);
        let mut emos = ScopedEmotionState::new();
        emos.import_entries(persisted.emotions);

        let ledger_path = data_dir.join("effects.ledger.json");
        let device_owner = Arc::new(
            DeviceDispatchOwner::open(&ledger_path)
                .unwrap_or_else(|e| panic!("failed to open device ledger {ledger_path:?}: {e}")),
        );
        Self {
            auth: Mutex::new(auth),
            docs: Mutex::new(docs),
            host: Host::new(),
            runtime: Mutex::new(None),
            requests_served: Mutex::new(persisted.requests_served),
            data_dir,
            capabilities: Arc::new(NativeCapabilityRegistry::with_all_84()),
            preferences: Mutex::new(prefs),
            emotions: Mutex::new(emos),
            devices: Mutex::new(persisted.devices.into_iter().collect()),
            scheduler: Mutex::new(persisted.scheduler),
            event_bus: Mutex::new(EventBus::new(64)),
            federation: Mutex::new(FederationNode::new("node-local", 64)),
            plugins: Mutex::new(PluginHost::new(SemVer {
                major: 1,
                minor: 0,
                patch: 0,
            })),
            reasoning: Mutex::new(persisted.reasoning),
            mailboxes: Mutex::new(persisted.mailboxes.into_iter().collect()),
            proactive_alerts: Mutex::new(persisted.proactive_alerts.into_iter().collect()),
            consolidation_runs: Mutex::new(persisted.consolidation_runs.into_iter().collect()),
            collections: Mutex::new(persisted.collections.into_iter().collect()),
            interventions: Mutex::new(persisted.interventions),
            feedback_gate: Mutex::new(persisted.feedback_gate),
            receipt_inbox: Mutex::new(persisted.receipt_inbox),
            promotion_governor: Mutex::new(persisted.promotion_governor),
            known_workspaces: Mutex::new(persisted.known_workspaces.into_iter().collect()),
            device_owner,
            device_transport: Mutex::new(None),
            seq_counter: AtomicU64::new(1),
        }
    }

    /// Atomically persist all auxiliary `NodeServerState` stores to `<data_dir>/node_state.json`.
    pub fn persist_state(&self) -> Result<(), String> {
        let snap = NodeStateSnapshot {
            requests_served: *self
                .requests_served
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
            known_workspaces: self
                .known_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .cloned()
                .collect(),
            preferences: self
                .preferences
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .export_entries(),
            emotions: self
                .emotions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .export_entries(),
            devices: self
                .devices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            scheduler: self
                .scheduler
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            reasoning: self
                .reasoning
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            mailboxes: self
                .mailboxes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            proactive_alerts: self
                .proactive_alerts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            consolidation_runs: self
                .consolidation_runs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            collections: self
                .collections
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            interventions: self
                .interventions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            feedback_gate: self
                .feedback_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            receipt_inbox: self
                .receipt_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            promotion_governor: self
                .promotion_governor
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        };
        write_json_atomic(&self.data_dir.join("node_state.json"), &snap)
    }

    /// Atomically persist auth revocations & session metadata to `<data_dir>/auth_state.json`.
    pub fn persist_auth(&self) -> Result<(), String> {
        self.auth
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .save_state_to_file(&self.data_dir.join("auth_state.json"))
    }

    /// Register a real external device transport for `POST /v1/devices/{device_id}/action`.
    /// When unset (`None`), non-simulated device actions fail closed with HTTP `503`.
    pub fn set_device_transport(&self, transport: Option<DeviceTransportFn>) {
        *self
            .device_transport
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = transport;
    }

    fn next_seq(&self) -> u64 {
        self.seq_counter.fetch_add(1, Ordering::Relaxed)
    }

    // ── 8 Internal Service Entrypoints (`entrypoint_matrix.tsv`) ───────────

    /// 1. `SVC:CognitiveSystemRegistry.process_dialogue`
    pub fn process_dialogue(
        &self,
        key: &SessionKey,
        req: &IntegratedRequest,
    ) -> Result<hbllm_hcir_cognition::IntegratedReceipt, String> {
        let host = Host::new();
        host.set_access(&key.tenant_id, &key.workspace_id, &key.principal_id, true)
            .map_err(|e| format!("{e:?}"))?;
        let snap = workspace_snapshot_path(&self.data_dir, &key.tenant_id, &key.workspace_id);
        let (mut rt, _) = WorkspaceRuntime::open_or_init(
            host,
            &key.tenant_id,
            &key.workspace_id,
            &key.principal_id,
            &snap,
            vec![],
            &BTreeSet::new(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let receipt = IntegratedRuntime::new()
            .execute_durable_turn(&mut rt, req, &BTreeSet::new(), None, None)
            .map_err(|e| format!("{e:?}"))?;
        self.known_workspaces
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((key.tenant_id.clone(), key.workspace_id.clone()));
        self.persist_state()?;
        Ok(receipt)
    }

    /// 2. `SVC:CognitiveSystemRegistry.execute_capability`
    pub fn execute_capability(
        &self,
        key: &SessionKey,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        granted_scopes: &BTreeSet<String>,
        args: &serde_json::Value,
    ) -> CapabilityOutcome {
        self.capabilities.dispatch(
            capability_id,
            branch,
            mode,
            Some(&key.principal_id),
            granted_scopes,
            args,
        )
    }

    /// 3. `BG:ServingTaskScheduler`
    pub fn schedule_task(
        &self,
        key: &SessionKey,
        job_id: &str,
        payload: serde_json::Value,
    ) -> Result<(), String> {
        let job = ScheduledJob {
            job_id: format!("{}:{}:{}", key.tenant_id, key.workspace_id, job_id),
            tenant_id: key.tenant_id.clone(),
            principal_id: key.principal_id.clone(),
            due_ms: now_ms(),
            max_retries: 3,
            attempts: 0,
            payload,
            cancelled: false,
            completed: false,
        };
        let res = self
            .scheduler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .enqueue(job);
        if res.is_ok() {
            self.persist_state()?;
        }
        res
    }

    /// 4. `BG:ProactiveEngine`
    pub fn emit_proactive_event(
        &self,
        key: &SessionKey,
        topic: &str,
        payload: serde_json::Value,
    ) -> usize {
        let seq = self.next_seq();
        self.proactive_alerts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.clone())
            .or_default()
            .push(serde_json::json!({"seq": seq, "topic": topic, "payload": payload}));
        let ev = BusEvent {
            event_id: format!("ev-{seq}"),
            topic: topic.to_string(),
            tenant_id: key.tenant_id.clone(),
            principal_id: key.principal_id.clone(),
            payload,
            sequence: seq,
        };
        let count = self
            .event_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .publish(ev);
        let _ = self.persist_state();
        count
    }

    /// 5. `NET:MultiAgentCoordinator`
    pub fn coordinate_agents(
        &self,
        key: &SessionKey,
        message: serde_json::Value,
    ) -> Result<usize, String> {
        let len = {
            let mut boxes = self.mailboxes.lock().unwrap_or_else(|e| e.into_inner());
            let entry = boxes.entry(key.clone()).or_default();
            entry.push(message);
            entry.len()
        };
        self.persist_state()?;
        Ok(len)
    }

    /// 6. `DEV:DeviceBridge`
    pub fn dispatch_device_event(
        &self,
        key: &SessionKey,
        device_id: &str,
        state_patch: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        if device_id.trim().is_empty() {
            return Err("device_id must be non-empty".to_string());
        }
        {
            let mut devs = self.devices.lock().unwrap_or_else(|e| e.into_inner());
            let ws_devs = devs.entry(key.clone()).or_default();
            ws_devs.insert(device_id.to_string(), state_patch.clone());
        }
        self.persist_state()?;
        Ok(serde_json::json!({
            "device_id": device_id,
            "workspace": key.workspace_id,
            "state": state_patch,
        }))
    }

    /// 7. `RT:ExecutiveRuntime.sleep_consolidate`
    pub fn sleep_consolidate(&self, key: &SessionKey) -> Result<u64, String> {
        let next_val = {
            let mut runs = self
                .consolidation_runs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let count = runs.entry(key.clone()).or_insert(0);
            *count += 1;
            *count
        };
        self.persist_state()?;
        Ok(next_val)
    }

    /// 8. `RT:DialogueService.process`
    pub fn dialogue_process(
        &self,
        key: &SessionKey,
        idempotency_key: &str,
        text: &str,
    ) -> Result<hbllm_hcir_cognition::IntegratedReceipt, String> {
        let req = IntegratedRequest {
            idempotency_key: idempotency_key.to_string(),
            text_query: text.to_string(),
            ..IntegratedRequest::default()
        };
        self.process_dialogue(key, &req)
    }
}

/// Bounded worker count and queue depth for `NodeServer`.
pub const SERVER_WORKER_THREADS: usize = 8;
pub const SERVER_QUEUE_CAPACITY: usize = 64;
const STREAM_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Pure-Rust HTTP/1.1 + SSE + RFC 6455 WebSocket loopback/network server handle
/// backed by a bounded 8-worker thread pool with `503` backpressure.
pub struct NodeServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept_handle: Option<thread::JoinHandle<()>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl NodeServer {
    pub fn bind(bind_addr: &str, state: Arc<NodeServerState>) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr).map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener.set_nonblocking(false).map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::sync_channel::<TcpStream>(SERVER_QUEUE_CAPACITY);
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(SERVER_WORKER_THREADS);
        for _ in 0..SERVER_WORKER_THREADS {
            let rx_w = Arc::clone(&shared_rx);
            let st_w = Arc::clone(&state);
            workers.push(thread::spawn(move || loop {
                let conn = {
                    let guard = rx_w.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                match conn {
                    Ok(stream) => {
                        let _ = stream.set_read_timeout(Some(STREAM_IO_TIMEOUT));
                        let _ = stream.set_write_timeout(Some(STREAM_IO_TIMEOUT));
                        let _ = handle_connection(stream, &st_w);
                    }
                    Err(_) => break,
                }
            }));
        }

        let stop_bg = Arc::clone(&stop);
        let accept_handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    if let Err(mpsc::TrySendError::Full(mut full_stream)) = tx.try_send(stream) {
                        let _ = full_stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let _ = write_json(
                            &mut full_stream,
                            503,
                            "Service Unavailable",
                            &serde_json::json!({"error": "server overloaded"}),
                        );
                    } else {
                        // Sent into bounded worker pool.
                    }
                }
            }
            drop(tx);
        });
        Ok(Self {
            addr,
            stop,
            accept_handle: Some(accept_handle),
            workers,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.accept_handle.take() {
            let _ = h.join();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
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
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target, None),
    };

    let mut content_length = 0usize;
    let mut bearer: Option<String> = None;
    let mut upgrade_hdr: Option<String> = None;
    let mut ws_key: Option<String> = None;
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
            } else if kl == "upgrade" {
                upgrade_hdr = Some(val.to_ascii_lowercase());
            } else if kl == "sec-websocket-key" {
                ws_key = Some(val.to_string());
            }
        }
    }
    if bearer.is_none() {
        if let Some(q) = query {
            for kv in q.split('&') {
                if let Some(tok) = kv.strip_prefix("token=") {
                    if !tok.is_empty() {
                        bearer = Some(tok.to_string());
                    }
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

    // Real RFC 6455 WebSocket upgrade on `/v1/ws` and required catalog WS routes;
    // retired Studio WS routes return HTTP `410 Gone` after auth.
    let ws_ep = find_entrypoint("WEBSOCKET", "GET", path).map(|(ep, _)| ep);
    let is_ws_route = path == "/v1/ws" || ws_ep.is_some();
    if is_ws_route && method == "GET" {
        let claims = match verify_auth(false) {
            Ok(c) => c,
            Err((code, msg)) => {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
        };
        if let Some(ep) = ws_ep {
            if let EntrypointDisposition::RetiredNonCore { reason } = ep.disposition {
                return write_json(
                    &mut stream,
                    410,
                    "Gone",
                    &serde_json::json!({
                        "error": "endpoint_retired",
                        "disposition": "retired_non_core",
                        "entrypoint_id": ep.entrypoint_id,
                        "path": ep.path_or_symbol,
                        "reason": reason,
                    }),
                );
            }
        }
        if upgrade_hdr.as_deref() == Some("websocket") {
            let Some(key_hdr) = ws_key.as_deref() else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "missing Sec-WebSocket-Key"}),
                );
            };
            let accept = compute_ws_accept_key(key_hdr);
            let handshake = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            stream
                .write_all(handshake.as_bytes())
                .map_err(|e| e.to_string())?;
            stream.flush().map_err(|e| e.to_string())?;
            let _ = handle_ws_session(&mut stream, &mut reader, state, path, &claims.key);
            return Ok(());
        }
        return write_json(
            &mut stream,
            426,
            "Upgrade Required",
            &serde_json::json!({"error": "websocket upgrade required"}),
        );
    }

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
                "entrypoint_count": all_211_entrypoints().len(),
                "entrypoint_audit": entrypoint_audit_summary(),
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
            let receipt = state.process_dialogue(&claims.key, &req)?;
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
            let payload = match parse_json_object(&body, true) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let req = extract_chat_request(&payload, "stream");
            let receipt = match state.process_dialogue(&claims.key, &req) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let plan = ResponsePlan::build(
                &receipt.turn.idempotency_key,
                &receipt.turn.receipt_digest,
                CognitiveStatus::Ok,
                vec![
                    ResponseClaim {
                        text: format!(
                            "receipt={} rev={}",
                            receipt.turn.receipt_digest, receipt.turn.revision_after
                        ),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![receipt.integrated_digest.clone()],
                        uncertainty: None,
                    },
                    ResponseClaim {
                        text: format!("status={:?}", receipt.turn.action_status),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![receipt.turn.receipt_digest.clone()],
                        uncertainty: None,
                    },
                ],
                format!("{:?}", receipt.turn.action_status),
            )?;
            let mut session = StreamSession::new(plan);
            let mut out = String::new();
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
            }
            write_raw(&mut stream, 200, "OK", "text/event-stream", &out)
        }
        ("POST", "/mcp") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let req = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let id = req.get("id").cloned().unwrap_or(serde_json::json!(null));
            let rpc_method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
            let result = match rpc_method {
                "initialize" => serde_json::json!({
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "hbllm-node", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                }),
                "tools/list" => {
                    let tools: Vec<serde_json::Value> = state
                        .capabilities
                        .names()
                        .into_iter()
                        .filter(|n| *n != "code.python_ast")
                        .map(|n| serde_json::json!({"name": n, "description": "Pure-Rust HCIR capability"}))
                        .collect();
                    serde_json::json!({"tools": tools, "count": tools.len()})
                }
                "tools/call" => {
                    let params = req.get("params").cloned().unwrap_or_default();
                    let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if name.is_empty() || name == "hcir_health" {
                        serde_json::json!({"status": "ok", "runtime": "pure-rust"})
                    } else {
                        let args = params
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({}));
                        let scopes: BTreeSet<String> = [
                            "math.read",
                            "math.propose",
                            "kb.read",
                            "planning.read",
                            "io.read",
                            "state.write",
                        ]
                        .into_iter()
                        .map(str::to_string)
                        .collect();
                        let mode = if name.starts_with("math.")
                            || name.starts_with("planning.")
                            || name.starts_with("knowledge.explain")
                            || name == "memory.recall"
                            || name == "agents.list"
                            || name == "agents.status"
                        {
                            CognitiveMode::ReadOnly
                        } else {
                            CognitiveMode::Execute
                        };
                        let out = state.execute_capability(
                            &claims.key,
                            name,
                            BranchMode::Live,
                            mode,
                            &scopes,
                            &args,
                        );
                        serde_json::to_value(out).unwrap_or_default()
                    }
                }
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
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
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
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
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
        ("GET", "/v1/studio/graph") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let snap = workspace_snapshot_path(
                &state.data_dir,
                &claims.key.tenant_id,
                &claims.key.workspace_id,
            );
            let doc_count = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .list_tenant_docs(&claims.key.tenant_id)
                .len();
            let (node_count, edge_count, revision) = if snap.exists() {
                let h = Host::new();
                if h.set_access(
                    &claims.key.tenant_id,
                    &claims.key.workspace_id,
                    &claims.key.principal_id,
                    true,
                )
                .is_ok()
                {
                    match WorkspaceRuntime::open_or_init(
                        h.clone(),
                        &claims.key.tenant_id,
                        &claims.key.workspace_id,
                        &claims.key.principal_id,
                        &snap,
                        vec![],
                        &BTreeSet::new(),
                    ) {
                        Ok((rt, _)) => {
                            let ws = rt.workspace();
                            let rv = ws.read_view();
                            let n = rv.node_count().unwrap_or(0);
                            let e = rv.edge_count().unwrap_or(0);
                            let r = h.tx_revision(ws).unwrap_or(0);
                            (n, e, r)
                        }
                        Err(_) => (0, 0, 0),
                    }
                } else {
                    (0, 0, 0)
                }
            } else {
                (0, 0, 0)
            };
            let summary = serde_json::json!({
                "tenant_id": claims.key.tenant_id,
                "workspace_id": claims.key.workspace_id,
                "node_count": node_count,
                "edge_count": edge_count,
                "revision": revision,
                "doc_count": doc_count,
            });
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "graph": summary, "items": [summary]}),
            )
        }
        ("GET", "/v1/studio/skills") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let gov = state
                .promotion_governor
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let items: Vec<serde_json::Value> = gov
                .active_skills()
                .into_iter()
                .map(|s| {
                    serde_json::json!({
                        "skill_id": s.skill_id,
                        "base_generation": s.base_generation,
                        "active": s.active,
                        "negative_evidence_count": s.negative_evidence_count,
                        "dependencies": s.dependencies,
                    })
                })
                .collect();
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "count": items.len(), "items": items}),
            )
        }
        ("GET", "/v1/studio/snn") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reqs = *state
                .requests_served
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let gate = state
                .feedback_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let inbox_seen = state
                .receipt_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .seen_count();
            let consolidations = state
                .consolidation_runs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&claims.key)
                .copied()
                .unwrap_or(0);
            let telemetry = serde_json::json!({
                "requests_served": reqs,
                "total_reward": gate.total_reward,
                "rule_updates": gate.rule_updates,
                "promotion_count": gate.promotion_count,
                "diagnostic_observations": gate.diagnostic_observations,
                "receipt_inbox_seen": inbox_seen,
                "consolidation_runs": consolidations,
            });
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "telemetry": telemetry, "items": [telemetry]}),
            )
        }
        ("GET", "/v1/studio/traces") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let alerts = state
                .proactive_alerts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&claims.key)
                .cloned()
                .unwrap_or_default();
            let mailbox_count = state
                .mailboxes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&claims.key)
                .map_or(0, Vec::len);
            let interventions: Vec<InterventionRecord> = state
                .interventions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .filter(|r| r.tenant_id == claims.key.tenant_id)
                .cloned()
                .collect();
            let mut items = alerts;
            for iv in interventions {
                items.push(serde_json::to_value(iv).unwrap_or_default());
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({
                    "endpoint": path,
                    "mailbox_count": mailbox_count,
                    "count": items.len(),
                    "items": items
                }),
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
        ("GET", "/v1/admin/tenants") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let mut map: BTreeMap<String, (BTreeSet<String>, BTreeSet<String>)> = BTreeMap::new();
            for s in state
                .auth
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_sessions()
            {
                let entry = map.entry(s.key.tenant_id).or_default();
                entry.0.insert(s.key.workspace_id);
                entry.1.insert(s.key.principal_id);
            }
            for (t, w) in state
                .known_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
            {
                map.entry(t.clone()).or_default().0.insert(w.clone());
            }
            for k in state
                .devices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
            {
                let entry = map.entry(k.tenant_id.clone()).or_default();
                entry.0.insert(k.workspace_id.clone());
                entry.1.insert(k.principal_id.clone());
            }
            for (t, _) in state
                .collections
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
            {
                map.entry(t.clone()).or_default();
            }
            for iv in state
                .interventions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
            {
                let entry = map.entry(iv.tenant_id.clone()).or_default();
                entry.0.insert(iv.workspace_id.clone());
                entry.1.insert(iv.principal_id.clone());
            }
            let items: Vec<serde_json::Value> = map
                .into_iter()
                .map(|(tenant_id, (workspaces, principals))| {
                    serde_json::json!({
                        "tenant_id": tenant_id,
                        "workspaces": workspaces,
                        "principals": principals,
                    })
                })
                .collect();
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "count": items.len(), "items": items}),
            )
        }
        ("GET", "/v1/admin/interventions") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let items: Vec<InterventionRecord> = state
                .interventions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .cloned()
                .collect();
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "items": items}),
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
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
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
            state.persist_auth()?;
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"revoked": true, "key": key}),
            )
        }
        _ => {
            if let Some((ep, path_params)) = find_entrypoint("HTTP", method, path) {
                let claims_opt = if ep.auth_required {
                    match verify_auth(ep.admin_only) {
                        Ok(c) => Some(c),
                        Err((code, msg)) => {
                            return write_json(
                                &mut stream,
                                code,
                                "Error",
                                &serde_json::json!({"error": msg}),
                            );
                        }
                    }
                } else {
                    None
                };
                if let (Some(ref c), Some(param_tid)) = (&claims_opt, path_params.get("tenant_id"))
                {
                    if param_tid != &c.key.tenant_id && !c.is_admin {
                        return write_json(
                            &mut stream,
                            403,
                            "Forbidden",
                            &serde_json::json!({"error": "cross-tenant access denied"}),
                        );
                    }
                }
                let reply = dispatch_catalog_http_real(
                    state,
                    ep,
                    path_params,
                    query,
                    claims_opt.as_ref(),
                    &body,
                    now_ms(),
                );
                if method != "GET" && method != "HEAD" && (200..300).contains(&reply.code) {
                    let _ = state.persist_state();
                    let _ = state.persist_auth();
                }
                return write_raw(
                    &mut stream,
                    reply.code,
                    reply.reason,
                    reply.content_type,
                    &reply.body,
                );
            }
            write_json(
                &mut stream,
                404,
                "Not Found",
                &serde_json::json!({"error": "not found"}),
            )
        }
    }
}

fn handle_ws_session(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    state: &NodeServerState,
    path: &str,
    key: &SessionKey,
) -> Result<(), String> {
    loop {
        let mut hdr = [0u8; 2];
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        let opcode = hdr[0] & 0x0F;
        if opcode == 0x08 {
            let _ = stream.write_all(&[0x88, 0x00]);
            let _ = stream.flush();
            break;
        }
        let masked = (hdr[1] & 0x80) != 0;
        let len_code = hdr[1] & 0x7F;
        let ext_len = match len_code {
            0..=125 => len_code as usize,
            126 => {
                let mut b = [0u8; 2];
                reader.read_exact(&mut b).map_err(|e| e.to_string())?;
                u16::from_be_bytes(b) as usize
            }
            _ => {
                let mut b = [0u8; 8];
                reader.read_exact(&mut b).map_err(|e| e.to_string())?;
                u64::from_be_bytes(b) as usize
            }
        };
        if ext_len > 1024 * 1024 {
            break;
        }
        let mut full = Vec::with_capacity(2 + 8 + 4 + ext_len);
        full.extend_from_slice(&hdr);
        if len_code == 126 {
            full.extend_from_slice(&(ext_len as u16).to_be_bytes());
        } else if len_code == 127 {
            full.extend_from_slice(&(ext_len as u64).to_be_bytes());
        }
        let rest_len = (if masked { 4 } else { 0 }) + ext_len;
        let mut rest = vec![0u8; rest_len];
        if rest_len > 0 {
            reader.read_exact(&mut rest).map_err(|e| e.to_string())?;
        }
        full.extend_from_slice(&rest);
        if let Ok(text) = ws_decode_text_frame(&full) {
            let reply = if let Ok(cmd) = serde_json::from_str::<serde_json::Value>(&text) {
                match cmd.get("op").and_then(|v| v.as_str()) {
                    Some("turn") => {
                        let ikey = cmd
                            .get("idempotency_key")
                            .and_then(|v| v.as_str())
                            .unwrap_or("ws-turn");
                        let q = cmd.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        match state.dialogue_process(key, ikey, q) {
                            Ok(rcpt) => serde_json::json!({
                                "path": path,
                                "op": "turn",
                                "tenant_id": key.tenant_id,
                                "workspace_id": key.workspace_id,
                                "receipt": rcpt,
                                "transport": "ws",
                            }),
                            Err(e) => serde_json::json!({
                                "path": path,
                                "op": "turn",
                                "error": e,
                                "transport": "ws",
                            }),
                        }
                    }
                    _ => serde_json::json!({
                        "path": path,
                        "op": "pong",
                        "tenant_id": key.tenant_id,
                        "workspace_id": key.workspace_id,
                        "echo": text,
                        "transport": "ws",
                    }),
                }
            } else {
                serde_json::json!({
                    "path": path,
                    "tenant_id": key.tenant_id,
                    "workspace_id": key.workspace_id,
                    "echo": text,
                    "transport": "ws",
                })
            }
            .to_string();
            let frame = ws_encode_text_frame(&reply);
            stream.write_all(&frame).map_err(|e| e.to_string())?;
            stream.flush().map_err(|e| e.to_string())?;
        } else {
            break;
        }
    }
    Ok(())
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

    pub fn export_entries(&self) -> Vec<(SessionKey, EmotionEntry)> {
        self.entries
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn import_entries(&mut self, rows: Vec<(SessionKey, EmotionEntry)>) {
        self.entries = rows.into_iter().collect();
    }
}
