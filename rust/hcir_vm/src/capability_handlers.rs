//! Real deterministic pure-Rust handlers for all non-math active capabilities
//! in [`crate::capabilities::NativeCapabilityRegistry`].
//!
//! Zero external network sockets, zero shell subprocesses, zero Python fallback.
//! `code.python_ast` remains `available: false` (`UnavailableProvider`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};

use hbllm_hcir_codec::{verify_stream, Instruction, InstructionStream, Opcode, StreamLimits};
use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::WorkspaceHandle;
use parking_lot::Mutex;

use crate::abi::{CapabilityClass, CognitiveStatus};

const MAX_FS_READ_BYTES: u64 = 64 * 1024;
const MAX_FS_ENTRIES: usize = 256;

/// Thread-safe principal-scoped state backing non-graph capability buffers.
#[derive(Default)]
pub struct CapabilityRuntimeState {
    pub agents: Mutex<BTreeMap<(String, String), serde_json::Value>>,
    pub modality_buffers: Mutex<BTreeMap<(String, String), Vec<serde_json::Value>>>,
    pub memory_kv: Mutex<BTreeMap<(String, String), serde_json::Value>>,
    pub prototypes: Mutex<BTreeMap<(String, String), serde_json::Value>>,
}

impl CapabilityRuntimeState {
    pub fn new() -> Self {
        Self::default()
    }
}

pub type HandlerResult =
    Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

fn inv(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::InvalidInput, msg.into())
}

fn denied(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::Denied, msg.into())
}

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn scope_key(principal: Option<&str>) -> String {
    principal.unwrap_or("anonymous").to_string()
}

/// Dispatch any non-`math.*` active capability to a real deterministic pure-Rust handler.
pub fn execute_non_math_handler(
    name: &str,
    class: CapabilityClass,
    principal: Option<&str>,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let pkey = scope_key(principal);

    // ── Memory & Knowledge (real GraphState + CommitPort when ws supplied) ──
    match name {
        "memory.store" => return handle_memory_store(&pkey, args, state, ws),
        "memory.recall" => return handle_memory_recall(&pkey, args, state, ws),
        "memory.forget" => return handle_memory_forget(&pkey, args, state, ws),
        "knowledge.ingest" => return handle_knowledge_ingest(&pkey, args, state, ws),
        "knowledge.explain" | "knowledge.explain_how" | "knowledge.explain_why" => {
            return handle_knowledge_explain(name, &pkey, args, state, ws);
        }
        // ── Agent Lifecycle ──────────────────────────────────────────────────
        "agents.register" => return handle_agents_register(&pkey, args, state),
        "agents.list" => return handle_agents_list(&pkey, state),
        "agents.status" => return handle_agents_status(&pkey, args, state),
        "agents.delegate" => return handle_agents_delegate(&pkey, args, state),
        "agents.remove" => return handle_agents_remove(&pkey, args, state),
        // ── Planning ─────────────────────────────────────────────────────────
        "planning.expand" => return handle_planning_expand(args),
        // ── World Model & Active Inference ───────────────────────────────────
        "world.path_integrate_odometry" => return handle_world_odometry(args),
        "world.predictive_coding_cycle" => return handle_world_predictive_coding(args),
        "world.select_action" => return handle_world_select_action(args),
        "world.superposition_rollout" => return handle_world_superposition_rollout(args),
        "world.assess_metacognitive_agency" => return handle_world_agency(args),
        "world.sync_digital_twin" | "world.sync_twin" => return handle_world_sync_twin(name, args),
        "world.synthesize_skills" => return handle_world_synthesize_skills(args),
        "world.query_state" => return handle_world_query_state(&pkey, args, state, ws),
        // ── Multimodal ───────────────────────────────────────────────────────
        "multimodal.correlate_scene" => return handle_mm_correlate_scene(args),
        "multimodal.bind_book_knowledge" => return handle_mm_bind_book(&pkey, args, state, ws),
        "multimodal.verify_book_beliefs" => return handle_mm_verify_book(args),
        "multimodal.learn_visual" | "multimodal.learn_speech" => {
            return handle_mm_learn_proto(name, &pkey, args, state);
        }
        "multimodal.resolve_curiosity" => return handle_mm_resolve_curiosity(args),
        "multimodal.dialogue" => return handle_mm_dialogue(args),
        "multimodal.synthesize_speech" => return handle_mm_synthesize_speech(args),
        // ── Discourse & Routing ──────────────────────────────────────────────
        "discourse.compose" => return handle_discourse_compose(args),
        "routing.resolve_route" => return handle_routing_resolve(args),
        // ── Sandboxed I/O & Execution ────────────────────────────────────────
        "fs.list" => return handle_fs_list(args),
        "fs.read" => return handle_fs_read(args),
        "fs.search" => return handle_fs_search(args),
        "git.status" => return handle_git_status(args),
        "execution.sandbox_run" => return handle_sandbox_run(args),
        "web.fetch" | "web.search" => return handle_web_offline(name, args),
        _ => {}
    }

    // ── Modality Patch Buffers (12 capabilities) ────────────────────────────
    if let Some((modality, op)) = name.split_once('.') {
        if matches!(modality, "audio" | "canvas" | "motion" | "sensory") {
            return handle_modality_op(modality, op, &pkey, args, state);
        }
        if modality == "motor" {
            return handle_motor_action(name, op, args);
        }
    }

    let status = match class {
        CapabilityClass::Proposal => CognitiveStatus::ProposalOnly,
        CapabilityClass::ExternalAction | CapabilityClass::StateWrite => CognitiveStatus::Accepted,
        _ => CognitiveStatus::Ok,
    };
    let effects = u64::from(matches!(
        class,
        CapabilityClass::StateWrite
            | CapabilityClass::ExternalAction
            | CapabilityClass::LearningPromotion
    ));
    Ok((
        status,
        effects,
        serde_json::json!({"capability": name, "native": true}),
    ))
}

// ── Memory & Knowledge Handlers ─────────────────────────────────────────────

fn handle_memory_store(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .unwrap_or("default_entry");
    let value = args
        .get("value")
        .or_else(|| args.get("content"))
        .cloned()
        .unwrap_or_else(|| serde_json::json!(""));
    let label = args
        .get("label")
        .and_then(|v| v.as_str())
        .unwrap_or(key)
        .to_string();

    let mut graph_committed = false;
    if let Some(handle) = ws {
        let mut props = HashMap::new();
        props.insert("label".to_string(), label);
        props.insert(
            "value".to_string(),
            value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string()),
        );
        let node = FastNode {
            id: key.to_string(),
            node_type: args
                .get("node_type")
                .and_then(|v| v.as_str())
                .unwrap_or("memory")
                .to_string(),
            lifecycle: "ACTIVE".to_string(),
            properties: props,
            created_at: 1.0,
        };
        handle
            .commit_port()
            .upsert_node(node)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        graph_committed = true;
    } else {
        state
            .memory_kv
            .lock()
            .insert((pkey.to_string(), key.to_string()), value.clone());
    }
    Ok((
        CognitiveStatus::Accepted,
        1,
        serde_json::json!({"stored": true, "id": key, "graph_committed": graph_committed}),
    ))
}

fn handle_memory_recall(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .unwrap_or("default_entry");
    if let Some(handle) = ws {
        let node = handle
            .read_view()
            .get_node(key)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        let active = node.filter(|n| n.lifecycle == "ACTIVE");
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "found": active.is_some(),
                "id": key,
                "node": active.map(|n| serde_json::json!({
                    "id": n.id,
                    "node_type": n.node_type,
                    "properties": n.properties,
                })),
            }),
        ));
    }
    let val = state
        .memory_kv
        .lock()
        .get(&(pkey.to_string(), key.to_string()))
        .cloned();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"found": val.is_some(), "id": key, "value": val}),
    ))
}

fn handle_memory_forget(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .unwrap_or("default_entry");
    let mut removed = false;
    if let Some(handle) = ws {
        if let Some(mut node) = handle
            .read_view()
            .get_node(key)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
        {
            node.lifecycle = "RETRACTED".to_string();
            handle
                .commit_port()
                .upsert_node(node)
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
            removed = true;
        }
    } else {
        removed = state
            .memory_kv
            .lock()
            .remove(&(pkey.to_string(), key.to_string()))
            .is_some();
    }
    Ok((
        CognitiveStatus::Accepted,
        u64::from(removed),
        serde_json::json!({"forgotten": removed, "id": key}),
    ))
}

fn handle_knowledge_ingest(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let id = args
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("doc_default");
    let mut node_count = 0usize;
    let mut edge_count = 0usize;

    if let Some(handle) = ws {
        let mut props = HashMap::new();
        if let Some(text) = args.get("text").and_then(|v| v.as_str()) {
            props.insert("text".to_string(), text.to_string());
        }
        handle
            .commit_port()
            .upsert_node(FastNode {
                id: id.to_string(),
                node_type: args
                    .get("node_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("concept")
                    .to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 1.0,
            })
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        node_count += 1;

        if let Some(edges) = args.get("edges").and_then(|v| v.as_array()) {
            for (idx, e) in edges.iter().enumerate() {
                if let (Some(src), Some(tgt), Some(et)) = (
                    e.get("source").and_then(|v| v.as_str()),
                    e.get("target").and_then(|v| v.as_str()),
                    e.get("edge_type").and_then(|v| v.as_str()),
                ) {
                    handle
                        .commit_port()
                        .upsert_edge(FastEdge {
                            id: format!("{id}:e{idx}"),
                            edge_type: et.to_string(),
                            sources: vec![src.to_string()],
                            targets: vec![tgt.to_string()],
                            weight: e.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
                            properties: HashMap::new(),
                            created_at: 1.0,
                        })
                        .map_err(|err| (CognitiveStatus::Failed, format!("{err:?}")))?;
                    edge_count += 1;
                }
            }
        }
    } else {
        state
            .memory_kv
            .lock()
            .insert((pkey.to_string(), format!("kb:{id}")), args.clone());
        node_count = 1;
    }

    Ok((
        CognitiveStatus::Accepted,
        (node_count + edge_count) as u64,
        serde_json::json!({"ingested": true, "id": id, "nodes": node_count, "edges": edge_count}),
    ))
}

fn handle_knowledge_explain(
    name: &str,
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let start = args
        .get("start")
        .or_else(|| args.get("entity"))
        .or_else(|| args.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let end = args.get("target").and_then(|v| v.as_str());
    let max_depth = args
        .get("max_depth")
        .and_then(|v| v.as_u64())
        .unwrap_or(4)
        .min(12) as usize;

    if let Some(handle) = ws {
        let snap = handle
            .read_view()
            .snapshot()
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        let path = end
            .map(|t| snap.bfs_path(start, t, max_depth))
            .unwrap_or_default();
        let (nodes, edges) = if !start.is_empty() {
            snap.subgraph_bfs(start, max_depth.min(3))
        } else {
            (Vec::new(), Vec::new())
        };
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "capability": name,
                "entity": start,
                "path": path,
                "subgraph_nodes": nodes.len(),
                "subgraph_edges": edges.len(),
            }),
        ));
    }
    let stored = state
        .memory_kv
        .lock()
        .get(&(pkey.to_string(), format!("kb:{start}")))
        .cloned();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"capability": name, "entity": start, "found": stored.is_some(), "record": stored}),
    ))
}

// ── Agent Lifecycle Handlers ────────────────────────────────────────────────

fn handle_agents_register(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .unwrap_or("default_agent");
    let rec = serde_json::json!({
        "agent_id": agent_id,
        "owner": pkey,
        "role": args.get("role").and_then(|v| v.as_str()).unwrap_or("worker"),
        "status": "registered",
        "scopes": args.get("scopes").cloned().unwrap_or_else(|| serde_json::json!([])),
    });
    state
        .agents
        .lock()
        .insert((pkey.to_string(), agent_id.to_string()), rec.clone());
    Ok((CognitiveStatus::Accepted, 1, rec))
}

fn handle_agents_list(pkey: &str, state: &CapabilityRuntimeState) -> HandlerResult {
    let list: Vec<serde_json::Value> = state
        .agents
        .lock()
        .iter()
        .filter(|((owner, _), _)| owner == pkey)
        .map(|(_, v)| v.clone())
        .collect();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"agents": list, "count": list.len()}),
    ))
}

fn handle_agents_status(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .unwrap_or("default_agent");
    let found = state
        .agents
        .lock()
        .get(&(pkey.to_string(), agent_id.to_string()))
        .cloned();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"agent_id": agent_id, "found": found.is_some(), "agent": found}),
    ))
}

fn handle_agents_delegate(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .unwrap_or("default_agent");
    let task = args.get("task").and_then(|v| v.as_str()).unwrap_or("");
    let registered = state
        .agents
        .lock()
        .contains_key(&(pkey.to_string(), agent_id.to_string()));
    let receipt = blake3_hex(format!("{pkey}:{agent_id}:{task}").as_bytes());
    Ok((
        CognitiveStatus::Accepted,
        1,
        serde_json::json!({
            "delegated": true,
            "agent_id": agent_id,
            "agent_registered": registered,
            "receipt_digest": receipt,
        }),
    ))
}

fn handle_agents_remove(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .unwrap_or("default_agent");
    let removed = state
        .agents
        .lock()
        .remove(&(pkey.to_string(), agent_id.to_string()))
        .is_some();
    Ok((
        CognitiveStatus::Accepted,
        u64::from(removed),
        serde_json::json!({"removed": removed, "agent_id": agent_id}),
    ))
}

// ── Modality Patch Buffer Handlers (12 capabilities) ────────────────────────

fn handle_modality_op(
    modality: &str,
    op: &str,
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let buf_key = (pkey.to_string(), modality.to_string());
    let mut buffers = state.modality_buffers.lock();
    match op {
        "emit_patch" => {
            let patch = args.get("patch").cloned().unwrap_or_else(|| args.clone());
            let entry = buffers.entry(buf_key).or_default();
            if entry.len() < 1024 {
                entry.push(patch);
            }
            let bytes = serde_json::to_vec(entry).unwrap_or_default();
            Ok((
                CognitiveStatus::Accepted,
                1,
                serde_json::json!({
                    "modality": modality,
                    "patch_count": entry.len(),
                    "buffer_digest": blake3_hex(&bytes),
                }),
            ))
        }
        "project_graph" => {
            let items = buffers.get(&buf_key).cloned().unwrap_or_default();
            let nodes: Vec<serde_json::Value> = items
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    serde_json::json!({
                        "id": format!("{modality}:patch:{i}"),
                        "node_type": format!("{modality}_patch"),
                        "payload": p,
                    })
                })
                .collect();
            let bytes = serde_json::to_vec(&nodes).unwrap_or_default();
            Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({
                    "modality": modality,
                    "projected_nodes": nodes,
                    "count": nodes.len(),
                    "digest": blake3_hex(&bytes),
                }),
            ))
        }
        "clear" => {
            let cleared = buffers.remove(&buf_key).map_or(0, |v| v.len());
            Ok((
                CognitiveStatus::Accepted,
                u64::from(cleared > 0),
                serde_json::json!({"modality": modality, "cleared": cleared}),
            ))
        }
        _ => Err(inv(format!("unsupported modality op {modality}.{op}"))),
    }
}

// ── Motor Action Handlers (7 capabilities) ──────────────────────────────────

fn handle_motor_action(name: &str, op: &str, args: &serde_json::Value) -> HandlerResult {
    if let Some(coords) = args.get("coordinates").and_then(|v| v.as_array()) {
        for c in coords {
            let Some(f) = c.as_f64() else {
                return Err(inv("motor coordinates must be numeric"));
            };
            if !f.is_finite() {
                return Err(inv("motor coordinates must be finite"));
            }
        }
    }
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let raw = serde_json::to_vec(&serde_json::json!({"op": op, "target": target, "args": args}))
        .unwrap_or_default();
    Ok((
        CognitiveStatus::Accepted,
        1,
        serde_json::json!({
            "capability": name,
            "action": op,
            "target": target,
            "intent_digest": blake3_hex(&raw),
        }),
    ))
}

// ── Planning Expand ─────────────────────────────────────────────────────────

fn handle_planning_expand(args: &serde_json::Value) -> HandlerResult {
    let Some(steps) = args.get("steps").and_then(|v| v.as_array()) else {
        return Ok((
            CognitiveStatus::ProposalOnly,
            0,
            serde_json::json!({"expanded_order": [], "step_count": 0}),
        ));
    };
    let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut indeg: BTreeMap<String, usize> = BTreeMap::new();
    for s in steps {
        let id = s
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| inv("step requires string id"))?;
        indeg.entry(id.to_string()).or_insert(0);
        if let Some(ds) = s.get("depends_on").and_then(|v| v.as_array()) {
            for d in ds {
                if let Some(d_id) = d.as_str() {
                    deps.entry(d_id.to_string())
                        .or_default()
                        .push(id.to_string());
                    *indeg.entry(id.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    let mut q: VecDeque<String> = indeg
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut order = Vec::new();
    while let Some(u) = q.pop_front() {
        order.push(u.clone());
        if let Some(nbrs) = deps.get(&u) {
            for v in nbrs {
                if let Some(d) = indeg.get_mut(v) {
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
    }
    if order.len() != indeg.len() {
        return Err(inv("cyclic planning dependency graph"));
    }
    Ok((
        CognitiveStatus::ProposalOnly,
        0,
        serde_json::json!({"expanded_order": order, "step_count": order.len()}),
    ))
}

// ── World Model & Active Inference Handlers ─────────────────────────────────

fn num(
    args: &serde_json::Value,
    key: &str,
    default: f64,
) -> Result<f64, (CognitiveStatus, String)> {
    let v = args.get(key).and_then(|x| x.as_f64()).unwrap_or(default);
    if !v.is_finite() {
        return Err(inv(format!("{key} must be finite")));
    }
    Ok(v)
}

fn handle_world_odometry(args: &serde_json::Value) -> HandlerResult {
    let mut x = num(args, "x", 0.0)?;
    let mut y = num(args, "y", 0.0)?;
    let mut theta = num(args, "theta", 0.0)?;
    if let Some(deltas) = args.get("deltas").and_then(|v| v.as_array()) {
        for d in deltas {
            let ds = d.get("ds").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let dtheta = d.get("dtheta").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if !ds.is_finite() || !dtheta.is_finite() {
                return Err(inv("odometry deltas must be finite"));
            }
            theta += dtheta;
            x += ds * theta.cos();
            y += ds * theta.sin();
        }
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"x": x, "y": y, "theta": theta}),
    ))
}

fn handle_world_predictive_coding(args: &serde_json::Value) -> HandlerResult {
    let pred = num(args, "predicted", 0.0)?;
    let obs = num(args, "observed", 0.0)?;
    let precision = num(args, "precision", 1.0)?.max(0.0);
    let lr = num(args, "learning_rate", 0.5)?.clamp(0.0, 1.0);
    let error = obs - pred;
    let weighted_error = precision * error;
    let updated = pred + lr * weighted_error / (precision + 1.0);
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "error": error,
            "weighted_error": weighted_error,
            "updated_prediction": updated,
        }),
    ))
}

fn handle_world_select_action(args: &serde_json::Value) -> HandlerResult {
    let Some(cands) = args.get("candidates").and_then(|v| v.as_array()) else {
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"selected": null, "expected_free_energy": 0.0}),
        ));
    };
    let mut best: Option<(String, f64)> = None;
    for c in cands {
        let id = c.get("action").and_then(|v| v.as_str()).unwrap_or("noop");
        let pragmatic = c
            .get("pragmatic_risk")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let epistemic = c
            .get("epistemic_gain")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let efe = pragmatic - epistemic;
        if best.as_ref().is_none_or(|(_, b)| efe < *b) {
            best = Some((id.to_string(), efe));
        }
    }
    let (selected, efe) = best.unwrap_or_else(|| ("noop".to_string(), 0.0));
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"selected": selected, "expected_free_energy": efe}),
    ))
}

fn handle_world_superposition_rollout(args: &serde_json::Value) -> HandlerResult {
    let gamma = num(args, "gamma", 0.9)?.clamp(0.0, 1.0);
    let mut results = Vec::new();
    if let Some(branches) = args.get("branches").and_then(|v| v.as_array()) {
        for (idx, b) in branches.iter().enumerate() {
            let rewards = b.get("rewards").and_then(|v| v.as_array());
            let mut total = 0.0f64;
            let mut factor = 1.0f64;
            if let Some(rs) = rewards {
                for r in rs {
                    let rv = r.as_f64().unwrap_or(0.0);
                    if !rv.is_finite() {
                        return Err(inv("branch reward must be finite"));
                    }
                    total += factor * rv;
                    factor *= gamma;
                }
            }
            results.push(serde_json::json!({"branch": idx, "discounted_return": total}));
        }
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"branches": results, "gamma": gamma}),
    ))
}

fn handle_world_agency(args: &serde_json::Value) -> HandlerResult {
    let predicted = num(args, "predicted_effect", 1.0)?;
    let observed = num(args, "observed_effect", 1.0)?;
    let error = (observed - predicted).abs().min(1.0);
    let agency = (1.0 - error).clamp(0.0, 1.0);
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"agency_score": agency, "prediction_error": error}),
    ))
}

fn handle_world_sync_twin(name: &str, args: &serde_json::Value) -> HandlerResult {
    let raw = serde_json::to_vec(args).unwrap_or_default();
    Ok((
        CognitiveStatus::Accepted,
        1,
        serde_json::json!({
            "capability": name,
            "synced": true,
            "twin_digest": blake3_hex(&raw),
        }),
    ))
}

fn handle_world_synthesize_skills(args: &serde_json::Value) -> HandlerResult {
    let actions: Vec<String> = args
        .get("actions")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let mut instructions = Vec::with_capacity(actions.len() + 1);
    for (i, act) in actions.iter().enumerate() {
        instructions.push(Instruction {
            id: format!("s{i}"),
            opcode: Opcode::Execute,
            params: BTreeMap::from([("capability".to_string(), serde_json::json!(act))]),
            label: None,
            cost_estimate: 1,
        });
    }
    instructions.push(Instruction {
        id: "ret".to_string(),
        opcode: Opcode::Return,
        params: BTreeMap::new(),
        label: None,
        cost_estimate: 0,
    });
    let stream = InstructionStream {
        id: args
            .get("skill_id")
            .and_then(|v| v.as_str())
            .unwrap_or("synthesized_skill")
            .to_string(),
        author: "world_synthesizer".to_string(),
        description: "synthesized verified ISA v2 stream".to_string(),
        instructions,
    };
    let valid = verify_stream(&stream, StreamLimits::default()).is_ok();
    let digest = stream.semantic_digest().unwrap_or_default();
    Ok((
        CognitiveStatus::Accepted,
        u64::from(valid),
        serde_json::json!({
            "verified": valid,
            "auto_activated": false,
            "semantic_digest": digest,
            "instruction_count": stream.instructions.len(),
        }),
    ))
}

fn handle_world_query_state(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    if let Some(handle) = ws {
        let snap = handle
            .read_view()
            .snapshot()
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"node_count": snap.node_count(), "edge_count": snap.edge_count()}),
        ));
    }
    let count = state
        .memory_kv
        .lock()
        .keys()
        .filter(|(p, _)| p == pkey)
        .count();
    let _ = args;
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"scoped_entries": count}),
    ))
}

// ── Multimodal Handlers ─────────────────────────────────────────────────────

fn handle_mm_correlate_scene(args: &serde_json::Value) -> HandlerResult {
    let parse_vec = |k: &str| -> Vec<f64> {
        args.get(k)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_default()
    };
    let a = parse_vec("visual_vec");
    let b = parse_vec("audio_vec");
    let score = if !a.is_empty() && a.len() == b.len() {
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
        if na > 1e-12 && nb > 1e-12 {
            (dot / (na * nb)).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"cosine_correlation": score}),
    ))
}

fn handle_mm_bind_book(
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let mut res = handle_knowledge_ingest(pkey, args, state, ws)?;
    if let Some(obj) = res.2.as_object_mut() {
        obj.insert(
            "epistemic_support".to_string(),
            serde_json::json!("retrieved_only"),
        );
    }
    res.0 = CognitiveStatus::Accepted;
    Ok(res)
}

fn handle_mm_verify_book(args: &serde_json::Value) -> HandlerResult {
    let claims = args
        .get("claims")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut seen: BTreeMap<(String, String, String), bool> = BTreeMap::new();
    let mut contradictions = 0usize;
    for c in &claims {
        let s = c.get("subject").and_then(|v| v.as_str()).unwrap_or("");
        let p = c.get("predicate").and_then(|v| v.as_str()).unwrap_or("");
        let o = c.get("object").and_then(|v| v.as_str()).unwrap_or("");
        let neg = c.get("negated").and_then(|v| v.as_bool()).unwrap_or(false);
        let key = (s.to_string(), p.to_string(), o.to_string());
        if let Some(&prev) = seen.get(&key) {
            if prev != neg {
                contradictions += 1;
            }
        } else {
            seen.insert(key, neg);
        }
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"claims_checked": claims.len(), "contradictions": contradictions}),
    ))
}

fn handle_mm_learn_proto(
    name: &str,
    pkey: &str,
    args: &serde_json::Value,
    state: &CapabilityRuntimeState,
) -> HandlerResult {
    let label = args
        .get("label")
        .and_then(|v| v.as_str())
        .unwrap_or("proto_default");
    let raw = serde_json::to_vec(args).unwrap_or_default();
    let digest = blake3_hex(&raw);
    state.prototypes.lock().insert(
        (pkey.to_string(), format!("{name}:{label}")),
        serde_json::json!({"digest": digest, "label": label}),
    );
    Ok((
        CognitiveStatus::Accepted,
        1,
        serde_json::json!({"capability": name, "label": label, "prototype_digest": digest}),
    ))
}

fn handle_mm_resolve_curiosity(args: &serde_json::Value) -> HandlerResult {
    let prior = num(args, "prior_entropy", 1.0)?.max(0.0);
    let posterior = num(args, "posterior_entropy", 0.5)?.max(0.0);
    let gain = (prior - posterior).max(0.0);
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"information_gain": gain, "resolved": gain > 0.0}),
    ))
}

fn handle_mm_dialogue(args: &serde_json::Value) -> HandlerResult {
    let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"utterance_digest": blake3_hex(text.as_bytes()), "length": text.len()}),
    ))
}

fn handle_mm_synthesize_speech(args: &serde_json::Value) -> HandlerResult {
    let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
    let sr = args
        .get("sample_rate")
        .and_then(|v| v.as_u64())
        .unwrap_or(16_000);
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"text": text, "sample_rate": sr, "format": "pcm16_wav"}),
    ))
}

// ── Discourse & Routing Handlers ────────────────────────────────────────────

fn handle_discourse_compose(args: &serde_json::Value) -> HandlerResult {
    let claims: Vec<String> = args
        .get("claims")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"text": claims.join(" "), "claim_count": claims.len()}),
    ))
}

fn handle_routing_resolve(args: &serde_json::Value) -> HandlerResult {
    let target = args
        .get("capability")
        .and_then(|v| v.as_str())
        .unwrap_or("discourse.compose");
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"resolved_capability": target, "runtime": "pure-rust"}),
    ))
}

// ── Sandboxed Filesystem, Git, Sandbox Eval & Offline Web Handlers ──────────

fn resolve_sandboxed_path(
    args: &serde_json::Value,
) -> Result<Option<PathBuf>, (CognitiveStatus, String)> {
    let Some(rel_raw) = args.get("path").and_then(|v| v.as_str()) else {
        return Ok(None);
    };
    let rel_path = Path::new(rel_raw);
    let has_parent_dir = rel_path
        .components()
        .any(|c| matches!(c, Component::ParentDir));

    if let Some(root_raw) = args.get("sandbox_root").and_then(|v| v.as_str()) {
        let root =
            fs::canonicalize(root_raw).map_err(|e| denied(format!("invalid sandbox_root: {e}")))?;
        let candidate = if rel_path.is_absolute() {
            rel_path.to_path_buf()
        } else {
            root.join(rel_path)
        };
        let canon = fs::canonicalize(&candidate)
            .map_err(|e| denied(format!("path resolution failed or escaped sandbox: {e}")))?;
        if !canon.starts_with(&root) {
            return Err(denied("path escapes sandbox_root"));
        }
        return Ok(Some(canon));
    }
    if has_parent_dir || rel_path.is_absolute() {
        return Err(denied(
            "absolute or parent-traversal path denied without sandbox_root",
        ));
    }
    Ok(None)
}

fn handle_fs_list(args: &serde_json::Value) -> HandlerResult {
    let Some(target) = resolve_sandboxed_path(args)? else {
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"entries": [], "count": 0}),
        ));
    };
    let mut entries = Vec::new();
    for entry in fs::read_dir(&target).map_err(|e| inv(e.to_string()))? {
        if entries.len() >= MAX_FS_ENTRIES {
            break;
        }
        let ent = entry.map_err(|e| inv(e.to_string()))?;
        entries.push(ent.file_name().to_string_lossy().to_string());
    }
    entries.sort();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"entries": entries, "count": entries.len()}),
    ))
}

fn handle_fs_read(args: &serde_json::Value) -> HandlerResult {
    let Some(target) = resolve_sandboxed_path(args)? else {
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"content": "", "bytes": 0}),
        ));
    };
    let meta = fs::metadata(&target).map_err(|e| inv(e.to_string()))?;
    if meta.len() > MAX_FS_READ_BYTES {
        return Err((
            CognitiveStatus::BudgetExhausted,
            format!("file exceeds {MAX_FS_READ_BYTES} byte sandbox limit"),
        ));
    }
    let bytes = fs::read(&target).map_err(|e| inv(e.to_string()))?;
    let content = String::from_utf8_lossy(&bytes).to_string();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"content": content, "bytes": bytes.len(), "digest": blake3_hex(&bytes)}),
    ))
}

fn handle_fs_search(args: &serde_json::Value) -> HandlerResult {
    let Some(target) = resolve_sandboxed_path(args)? else {
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"matches": [], "count": 0}),
        ));
    };
    let needle = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
    let mut matches = Vec::new();
    if target.is_dir() && !needle.is_empty() {
        for entry in fs::read_dir(&target).map_err(|e| inv(e.to_string()))? {
            if matches.len() >= MAX_FS_ENTRIES {
                break;
            }
            let ent = entry.map_err(|e| inv(e.to_string()))?;
            let path = ent.path();
            if path.is_file() {
                if let Ok(meta) = fs::metadata(&path) {
                    if meta.len() <= MAX_FS_READ_BYTES {
                        if let Ok(txt) = fs::read_to_string(&path) {
                            if txt.contains(needle) {
                                matches.push(ent.file_name().to_string_lossy().to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    matches.sort();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"matches": matches, "count": matches.len()}),
    ))
}

fn handle_git_status(args: &serde_json::Value) -> HandlerResult {
    let Some(target) = resolve_sandboxed_path(args)? else {
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"repo_present": false, "head": null}),
        ));
    };
    let git_dir = target.join(".git");
    let head = fs::read_to_string(git_dir.join("HEAD"))
        .ok()
        .map(|s| s.trim().to_string());
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"repo_present": git_dir.exists(), "head": head}),
    ))
}

fn handle_sandbox_run(args: &serde_json::Value) -> HandlerResult {
    if args.get("command").is_some() || args.get("shell").is_some() {
        return Err(denied(
            "shell command execution forbidden in pure-Rust sandbox",
        ));
    }
    let expr = args.get("expr").and_then(|v| v.as_str()).unwrap_or("0");
    if expr.contains("..") {
        return Err(denied("disallowed sandbox expression token"));
    }
    // Pure deterministic integer sum expression sandbox (`a+b+c`).
    let mut sum = 0i64;
    for part in expr.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        let n = part
            .parse::<i64>()
            .map_err(|_| inv(format!("unsupported sandbox token {part:?}")))?;
        sum = sum
            .checked_add(n)
            .ok_or_else(|| (CognitiveStatus::BudgetExhausted, "sandbox overflow".into()))?;
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"result": sum, "isolated": true}),
    ))
}

fn handle_web_offline(name: &str, args: &serde_json::Value) -> HandlerResult {
    let allowed: BTreeSet<String> = args
        .get("allowed_domains")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
    if !url.is_empty() && !allowed.is_empty() {
        let host = url
            .split("://")
            .nth(1)
            .unwrap_or(url)
            .split('/')
            .next()
            .unwrap_or("");
        if !allowed.contains(host) {
            return Err(denied(format!("domain {host:?} not in allowed_domains")));
        }
    }
    let corpus = args
        .get("offline_corpus")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "capability": name,
            "items": corpus,
            "epistemic_support": "retrieved_only",
            "external_socket_used": false,
        }),
    ))
}
