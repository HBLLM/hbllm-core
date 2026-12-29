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

use crate::abi::{CapabilityClass, CognitiveMode, CognitiveStatus};
use crate::capability_context::{
    capability_payload_digest, extract_idem_key, validate_capability_key,
    validate_capability_node_type, ScopedCapabilityPort, CAP_KB_PREFIX, CAP_MEM_PREFIX,
};

const MAX_FS_READ_BYTES: u64 = 64 * 1024;
const MAX_FS_ENTRIES: usize = 256;

pub type HandlerResult =
    Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

fn inv(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::InvalidInput, msg.into())
}

fn denied(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::Denied, msg.into())
}

fn unavail(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::UnavailableProvider, msg.into())
}

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Dispatch any non-`math.*` active capability to a real deterministic pure-Rust handler.
/// Stateful capabilities REQUIRE a live [`ScopedCapabilityPort`] (or `WorkspaceHandle`
/// for graph-only ops); silent process-local fallback maps have been removed (`W01`).
pub fn execute_non_math_handler(
    name: &str,
    class: CapabilityClass,
    principal: Option<&str>,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    execute_non_math_handler_with_mode(
        name,
        class,
        CognitiveMode::ReadOnly,
        principal,
        args,
        port,
        ws,
    )
}

/// Mode-aware dispatch entrypoint so handlers such as `multimodal.resolve_curiosity`
/// can enforce read-only separation between pure estimation and authoritative commits (§2).
pub fn execute_non_math_handler_with_mode(
    name: &str,
    class: CapabilityClass,
    mode: CognitiveMode,
    _principal: Option<&str>,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    // ── Memory & Knowledge (typed namespaces, zero process-local fallback) ──
    match name {
        "memory.store" => return handle_memory_store(name, args, port, ws),
        "memory.recall" => return handle_memory_recall(args, port.as_deref(), ws),
        "memory.forget" => return handle_memory_forget(name, args, port, ws),
        "knowledge.ingest" => return handle_knowledge_ingest(name, args, port, ws),
        "knowledge.explain" | "knowledge.explain_how" | "knowledge.explain_why" => {
            return handle_knowledge_explain(name, args, port.as_deref(), ws);
        }
        // ── Agent Lifecycle (requires live ScopedCapabilityPort) ─────────────
        "agents.register" => return handle_agents_register(args, port),
        "agents.list" => return handle_agents_list(port.as_deref()),
        "agents.status" => return handle_agents_status(args, port.as_deref()),
        "agents.delegate" => return handle_agents_delegate(args, port),
        "agents.remove" => return handle_agents_remove(args, port),
        // ── Planning ─────────────────────────────────────────────────────────
        "planning.expand" => return handle_planning_expand(args),
        // ── World Model & Active Inference ───────────────────────────────────
        "world.path_integrate_odometry" => return handle_world_odometry(args),
        "world.predictive_coding_cycle" => return handle_world_predictive_coding(args),
        "world.select_action" => return handle_world_select_action(args),
        "world.superposition_rollout" => return handle_world_superposition_rollout(args),
        "world.assess_metacognitive_agency" => return handle_world_agency(args),
        "world.sync_digital_twin" | "world.sync_twin" => {
            return handle_world_sync_twin(name, args, port)
        }
        "world.synthesize_skills" => return handle_world_synthesize_skills(args),
        "world.query_state" => return handle_world_query_state(port.as_deref(), ws),
        // ── Multimodal ───────────────────────────────────────────────────────
        "multimodal.correlate_scene" => return handle_mm_correlate_scene(args),
        "multimodal.bind_book_knowledge" => return handle_mm_bind_book(name, args, port, ws),
        "multimodal.verify_book_beliefs" => return handle_mm_verify_book(args, port.as_deref()),
        "multimodal.learn_visual" | "multimodal.learn_speech" => {
            return handle_mm_learn_proto(name, args, port);
        }
        "multimodal.resolve_curiosity" => return handle_mm_resolve_curiosity(mode, args, port),
        "multimodal.dialogue" => return handle_mm_dialogue(args, port),
        "multimodal.synthesize_speech" => return handle_mm_synthesize_speech(args, port),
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
            return handle_modality_op(modality, op, args, port);
        }
        if modality == "motor" {
            return handle_motor_action(name, op, args, port);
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
    cap_name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("memory.store requires string id or key"))?;
    validate_capability_key(key)?;
    let idem_key = extract_idem_key(args)?;
    let digest = capability_payload_digest(cap_name, args);
    let value = args
        .get("value")
        .or_else(|| args.get("content"))
        .cloned()
        .unwrap_or_else(|| serde_json::json!(""));
    let label = args.get("label").and_then(|v| v.as_str()).unwrap_or(key);

    if let Some(p) = port {
        return p.memory_store(key, &value, label, idem_key.as_deref(), &digest);
    }
    if let Some(handle) = ws {
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        let mut props = HashMap::new();
        props.insert("label".to_string(), label.to_string());
        props.insert("owner_namespace".to_string(), "cap_mem".to_string());
        props.insert("value_json".to_string(), value.to_string());
        props.insert("payload_digest".to_string(), digest);
        let node = FastNode {
            id: node_id.clone(),
            node_type: validate_capability_node_type(
                args.get("node_type").and_then(|v| v.as_str()),
                "capability_memory",
            )?,
            lifecycle: "ACTIVE".to_string(),
            properties: props,
            created_at: 1.0,
        };
        handle
            .commit_port()
            .upsert_node(node)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        return Ok((
            CognitiveStatus::Accepted,
            1,
            serde_json::json!({"stored": true, "id": key, "node_id": node_id, "graph_committed": true}),
        ));
    }
    Err(unavail(
        "memory.store requires a scoped workspace port (process-local fallback removed)",
    ))
}

fn handle_memory_recall(
    args: &serde_json::Value,
    port: Option<&dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("memory.recall requires string id or key"))?;
    validate_capability_key(key)?;
    if let Some(p) = port {
        let payload = p.memory_recall(key)?;
        return Ok((CognitiveStatus::Ok, 0, payload));
    }
    if let Some(handle) = ws {
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        let node = handle
            .read_view()
            .get_node(&node_id)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        let active = node.filter(|n| n.lifecycle == "ACTIVE");
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "found": active.is_some(),
                "id": key,
                "node_id": node_id,
                "node": active.map(|n| serde_json::json!({
                    "id": n.id,
                    "node_type": n.node_type,
                    "properties": n.properties,
                })),
            }),
        ));
    }
    Err(unavail(
        "memory.recall requires a scoped workspace port (process-local fallback removed)",
    ))
}

fn handle_memory_forget(
    cap_name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let key = args
        .get("id")
        .or_else(|| args.get("key"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("memory.forget requires string id or key"))?;
    validate_capability_key(key)?;
    let idem_key = extract_idem_key(args)?;
    let digest = capability_payload_digest(cap_name, args);
    if let Some(p) = port {
        return p.memory_forget(key, idem_key.as_deref(), &digest);
    }
    if let Some(handle) = ws {
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        let mut removed = false;
        if let Some(mut node) = handle
            .read_view()
            .get_node(&node_id)
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
        {
            if node.lifecycle == "ACTIVE" {
                node.lifecycle = "RETRACTED".to_string();
                handle
                    .commit_port()
                    .upsert_node(node)
                    .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
                removed = true;
            }
        }
        return Ok((
            CognitiveStatus::Accepted,
            u64::from(removed),
            serde_json::json!({"forgotten": removed, "id": key, "node_id": node_id}),
        ));
    }
    Err(unavail(
        "memory.forget requires a scoped workspace port (process-local fallback removed)",
    ))
}

fn handle_knowledge_ingest(
    cap_name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let id = args
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("knowledge.ingest requires string id"))?;
    validate_capability_key(id)?;
    let safe_type = validate_capability_node_type(
        args.get("node_type").and_then(|v| v.as_str()),
        "capability_concept",
    )?;
    let idem_key = extract_idem_key(args)?;
    let digest = capability_payload_digest(cap_name, args);
    let text = args.get("text").and_then(|v| v.as_str());
    let edges_vec = args
        .get("edges")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    if let Some(p) = port {
        return p.knowledge_ingest(
            id,
            &safe_type,
            text,
            &edges_vec,
            idem_key.as_deref(),
            &digest,
        );
    }
    if let Some(handle) = ws {
        let node_id = format!("{CAP_KB_PREFIX}{id}");
        let mut props = HashMap::new();
        props.insert("owner_namespace".to_string(), "cap_kb".to_string());
        if let Some(t) = text {
            props.insert("text".to_string(), t.to_string());
        }
        handle
            .commit_port()
            .upsert_node(FastNode {
                id: node_id.clone(),
                node_type: safe_type,
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 1.0,
            })
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        let mut edge_count = 0usize;
        for (idx, e) in edges_vec.iter().enumerate() {
            if let (Some(src), Some(tgt), Some(et)) = (
                e.get("source").and_then(|v| v.as_str()),
                e.get("target").and_then(|v| v.as_str()),
                e.get("edge_type").and_then(|v| v.as_str()),
            ) {
                validate_capability_key(src)?;
                validate_capability_key(tgt)?;
                handle
                    .commit_port()
                    .upsert_edge(FastEdge {
                        id: format!("{node_id}:e{idx}"),
                        edge_type: et.to_string(),
                        sources: vec![format!("{CAP_KB_PREFIX}{src}")],
                        targets: vec![format!("{CAP_KB_PREFIX}{tgt}")],
                        weight: e.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
                        properties: HashMap::new(),
                        created_at: 1.0,
                    })
                    .map_err(|err| (CognitiveStatus::Failed, format!("{err:?}")))?;
                edge_count += 1;
            }
        }
        return Ok((
            CognitiveStatus::Accepted,
            (1 + edge_count) as u64,
            serde_json::json!({"ingested": true, "id": id, "node_id": node_id, "nodes": 1, "edges": edge_count}),
        ));
    }
    Err(unavail(
        "knowledge.ingest requires a scoped workspace port (process-local fallback removed)",
    ))
}

fn handle_knowledge_explain(
    name: &str,
    args: &serde_json::Value,
    port: Option<&dyn ScopedCapabilityPort>,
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

    if let Some(p) = port {
        let out = p.knowledge_explain(name, start, end, max_depth)?;
        return Ok((CognitiveStatus::Ok, 0, out));
    }
    if let Some(handle) = ws {
        let snap = handle
            .read_view()
            .snapshot()
            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
        let start_id = if start.is_empty() {
            String::new()
        } else if snap.nodes.contains_key(start) {
            start.to_string()
        } else {
            format!("{CAP_KB_PREFIX}{start}")
        };
        let end_id = end.map(|t| {
            if snap.nodes.contains_key(t) {
                t.to_string()
            } else {
                format!("{CAP_KB_PREFIX}{t}")
            }
        });
        let path = end_id
            .as_deref()
            .map(|t| snap.bfs_path(&start_id, t, max_depth))
            .unwrap_or_default();
        let (nodes, edges) = if !start_id.is_empty() {
            snap.subgraph_bfs(&start_id, max_depth.min(3))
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
    Err(unavail(
        "knowledge.explain requires a scoped workspace port",
    ))
}

// ── Agent Lifecycle Handlers (require ScopedCapabilityPort) ─────────────────

fn handle_agents_register(
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("agents.register requires a scoped workspace port"))?;
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("agents.register requires string agent_id"))?;
    let role = args
        .get("role")
        .and_then(|v| v.as_str())
        .unwrap_or("worker");
    let scopes: Vec<String> = args
        .get("scopes")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    p.agents_register(agent_id, role, &scopes)
}

fn handle_agents_list(port: Option<&dyn ScopedCapabilityPort>) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("agents.list requires a scoped workspace port"))?;
    Ok((CognitiveStatus::Ok, 0, p.agents_list()?))
}

fn handle_agents_status(
    args: &serde_json::Value,
    port: Option<&dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("agents.status requires a scoped workspace port"))?;
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("agents.status requires string agent_id"))?;
    Ok((CognitiveStatus::Ok, 0, p.agents_status(agent_id)?))
}

fn handle_agents_delegate(
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("agents.delegate requires a scoped workspace port"))?;
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("agents.delegate requires string agent_id"))?;
    let task = args.get("task").and_then(|v| v.as_str()).unwrap_or("");
    p.agents_delegate(agent_id, task, args)
}

fn handle_agents_remove(
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("agents.remove requires a scoped workspace port"))?;
    let agent_id = args
        .get("agent_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv("agents.remove requires string agent_id"))?;
    p.agents_remove(agent_id)
}

// ── Modality Patch Buffer Handlers (12 capabilities) ────────────────────────

fn handle_modality_op(
    modality: &str,
    op: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| {
        unavail(format!(
            "{modality}.{op} requires a scoped workspace port (process-local fallback removed)"
        ))
    })?;
    match op {
        "emit_patch" => {
            let patch = args.get("patch").cloned().unwrap_or_else(|| args.clone());
            p.modality_emit_patch(modality, &patch)
        }
        "project_graph" => Ok((CognitiveStatus::Ok, 0, p.modality_project(modality)?)),
        "clear" => p.modality_clear(modality),
        _ => Err(inv(format!("unsupported modality op {modality}.{op}"))),
    }
}

// ── Motor Action Handlers (7 capabilities) ──────────────────────────────────

fn handle_motor_action(
    name: &str,
    op: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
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
    let p = port.ok_or_else(|| {
        unavail(format!(
            "{name} requires a live scoped port backed by DeviceDispatchOwner"
        ))
    })?;
    p.dispatch_motor(name, op, args)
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

fn handle_world_sync_twin(
    name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail("world.sync_twin requires a scoped workspace port"))?;
    p.twin_sync(name, args)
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
    port: Option<&dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    if let Some(p) = port {
        return Ok((CognitiveStatus::Ok, 0, p.world_query_state()?));
    }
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
    Err(unavail(
        "world.query_state requires a scoped workspace port",
    ))
}

// ── Multimodal Handlers ─────────────────────────────────────────────────────

fn parse_finite_vec(
    args: &serde_json::Value,
    key: &str,
) -> Result<Vec<f64>, (CognitiveStatus, String)> {
    let arr = args
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv(format!("missing array field {key:?}")))?;
    if arr.is_empty() {
        return Err(inv(format!("array field {key:?} must be non-empty")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let x = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| inv(format!("{key:?} entries must be finite numbers")))?;
        out.push(x);
    }
    Ok(out)
}

fn validate_prob_dist(
    args: &serde_json::Value,
    key: &str,
) -> Result<Vec<f64>, (CognitiveStatus, String)> {
    let vals = parse_finite_vec(args, key)?;
    if vals.len() < 2 {
        return Err(inv(format!("{key:?} must contain at least 2 outcomes")));
    }
    let mut sum = 0.0;
    for &p in &vals {
        if p < 0.0 || p > 1.0 {
            return Err(inv(format!("{key:?} probabilities must lie in [0, 1]")));
        }
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-3 {
        return Err(inv(format!(
            "{key:?} probabilities must sum to 1.0 (got {sum})"
        )));
    }
    Ok(vals)
}

fn shannon_entropy_bits(probs: &[f64]) -> f64 {
    probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.log2())
        .sum()
}

fn handle_mm_correlate_scene(args: &serde_json::Value) -> HandlerResult {
    let a = parse_finite_vec(args, "visual_vec")?;
    let b = parse_finite_vec(args, "audio_vec")?;
    if a.len() != b.len() {
        return Err(inv("visual_vec and audio_vec must have identical lengths"));
    }
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    let cosine = if na > 1e-12 && nb > 1e-12 {
        (dot / (na * nb)).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let v_ent = args
        .get("visual_entity_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let a_ent = args
        .get("audio_entity_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let v_ev = args
        .get("visual_event_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let a_ev = args
        .get("audio_event_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let v_clk = args
        .get("visual_clock_domain")
        .or_else(|| args.get("clock_domain"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let a_clk = args
        .get("audio_clock_domain")
        .or_else(|| args.get("clock_domain"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let v_ts = args.get("visual_ts_ms").and_then(|v| v.as_i64());
    let a_ts = args.get("audio_ts_ms").and_then(|v| v.as_i64());
    let sync_window_ms = args
        .get("sync_window_ms")
        .and_then(|v| v.as_i64())
        .unwrap_or(1_500);
    if sync_window_ms < 0 {
        return Err(inv("sync_window_ms must be >= 0"));
    }

    let entity_conflict = matches!((v_ent, a_ent), (Some(x), Some(y)) if x != y);
    let event_conflict = matches!((v_ev, a_ev), (Some(x), Some(y)) if x != y);
    let mut link_basis: Vec<&str> = Vec::new();
    if let (Some(x), Some(y)) = (v_ent, a_ent) {
        if x == y {
            link_basis.push("shared_entity");
        }
    }
    if let (Some(x), Some(y)) = (v_ev, a_ev) {
        if x == y {
            link_basis.push("shared_event");
        }
    }
    let time_linked = match (v_clk, a_clk, v_ts, a_ts) {
        (Some(c1), Some(c2), Some(t1), Some(t2)) if c1 == c2 => {
            t1.abs_diff(t2) <= sync_window_ms as u64
        }
        _ => false,
    };
    if time_linked && !entity_conflict && !event_conflict {
        link_basis.push("shared_time");
    }

    let (corroborated, reason) = if entity_conflict || event_conflict {
        (false, "conflicting_entity_or_event")
    } else if link_basis.is_empty() {
        (false, "no_shared_time_entity_or_event")
    } else {
        (true, "evidence_linked")
    };

    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "cosine_correlation": cosine,
            "corroborated": corroborated,
            "link_basis": link_basis,
            "reason": reason,
        }),
    ))
}

fn handle_mm_bind_book(
    cap_name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&WorkspaceHandle>,
) -> HandlerResult {
    let mut res = handle_knowledge_ingest(cap_name, args, port, ws)?;
    if let Some(obj) = res.2.as_object_mut() {
        obj.insert(
            "epistemic_support".to_string(),
            serde_json::json!("retrieved_only"),
        );
    }
    res.0 = CognitiveStatus::Accepted;
    Ok(res)
}

fn handle_mm_verify_book(
    args: &serde_json::Value,
    port: Option<&dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let claims = args
        .get("claims")
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv("multimodal.verify_book_beliefs requires array field 'claims'"))?;
    let mut obs_list: Vec<serde_json::Value> = args
        .get("observations")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(p) = port {
        if let Ok(ws_obs) = p.workspace_observations() {
            obs_list.extend(ws_obs);
        }
    }

    let mut seen: BTreeMap<(String, String, String), bool> = BTreeMap::new();
    let mut contradictions = 0usize;
    let mut corroborated_claims = 0usize;
    let mut uncorroborated_claims = 0usize;
    for c in claims {
        let s = c.get("subject").and_then(|v| v.as_str()).unwrap_or("");
        let p = c.get("predicate").and_then(|v| v.as_str()).unwrap_or("");
        let o = c.get("object").and_then(|v| v.as_str()).unwrap_or("");
        let neg = c.get("negated").and_then(|v| v.as_bool()).unwrap_or(false);
        let c_ent = c
            .get("entity_id")
            .and_then(|v| v.as_str())
            .filter(|x| !x.is_empty());
        let c_ev = c
            .get("event_id")
            .and_then(|v| v.as_str())
            .filter(|x| !x.is_empty());
        let c_ts = c.get("timestamp_ms").and_then(|v| v.as_i64());
        let c_clk = c
            .get("clock_domain")
            .and_then(|v| v.as_str())
            .filter(|x| !x.is_empty());

        let key = (s.to_string(), p.to_string(), o.to_string());
        if let Some(&prev) = seen.get(&key) {
            if prev != neg {
                contradictions += 1;
            }
        } else {
            seen.insert(key, neg);
        }

        // Physical corroboration requires shared entity/event OR same-clock timestamp window
        // AND matching claim polarity/content — zero conflicts alone NEVER corroborates!
        let backed = obs_list.iter().any(|ob| {
            let ob_ent = ob.get("entity_id").and_then(|v| v.as_str()).filter(|x| !x.is_empty());
            let ob_ev = ob.get("event_id").and_then(|v| v.as_str()).filter(|x| !x.is_empty());
            let ob_ts = ob.get("timestamp_ms").and_then(|v| v.as_i64());
            let ob_clk = ob.get("clock_domain").and_then(|v| v.as_str()).filter(|x| !x.is_empty());
            let ob_s = ob.get("subject").and_then(|v| v.as_str()).unwrap_or("");
            let ob_p = ob.get("predicate").and_then(|v| v.as_str()).unwrap_or("");
            let ob_o = ob.get("object").and_then(|v| v.as_str()).unwrap_or("");
            let ob_neg = ob.get("negated").and_then(|v| v.as_bool()).unwrap_or(false);
            let shared_link = (c_ent.is_some() && c_ent == ob_ent)
                || (c_ev.is_some() && c_ev == ob_ev)
                || matches!((c_clk, ob_clk, c_ts, ob_ts), (Some(k1), Some(k2), Some(t1), Some(t2)) if k1 == k2 && t1.abs_diff(t2) <= 1_500);
            shared_link && ob_neg == neg && (ob_s.is_empty() || ob_s == s) && (ob_p.is_empty() || ob_p == p) && (ob_o.is_empty() || ob_o == o)
        });
        if backed {
            corroborated_claims += 1;
        } else {
            uncorroborated_claims += 1;
        }
    }
    let physical_corroboration =
        !claims.is_empty() && corroborated_claims > 0 && contradictions == 0;
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "claims_checked": claims.len(),
            "contradictions": contradictions,
            "corroborated_claims": corroborated_claims,
            "uncorroborated_claims": uncorroborated_claims,
            "physical_corroboration": physical_corroboration,
            "reason": if claims.is_empty() {
                "no_claims"
            } else if contradictions > 0 {
                "contradiction_present"
            } else if corroborated_claims == 0 {
                "no_shared_physical_evidence"
            } else {
                "corroborated_by_shared_evidence"
            }
        }),
    ))
}

fn handle_mm_learn_proto(
    name: &str,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| unavail(format!("{name} requires a scoped workspace port")))?;
    let label = args
        .get("label")
        .and_then(|v| v.as_str())
        .ok_or_else(|| inv(format!("{name} requires string label")))?;
    p.prototype_store(name, label, args)
}

fn parse_unique_str_list(
    args: &serde_json::Value,
    key: &str,
) -> Result<Vec<String>, (CognitiveStatus, String)> {
    let Some(arr) = args.get(key).and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = BTreeSet::new();
    for item in arr {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| inv(format!("{key} entries must be non-empty strings")))?;
        if !seen.insert(s.to_string()) {
            return Err(inv(format!("duplicate entry {s:?} in {key}")));
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn handle_mm_resolve_curiosity(
    mode: CognitiveMode,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let question_id = args
        .get("question_id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| inv("multimodal.resolve_curiosity requires non-empty question_id"))?;

    let action = args
        .get("action")
        .or_else(|| args.get("resolution_mode"))
        .and_then(|v| v.as_str())
        .unwrap_or("estimate");
    let authoritative_req = match action {
        "estimate" => false,
        "resolve" => true,
        other => {
            return Err(inv(format!(
                "multimodal.resolve_curiosity action must be \"estimate\" or \"resolve\" (got {other:?})"
            )));
        }
    };
    if authoritative_req && mode == CognitiveMode::ReadOnly {
        return Err(denied(
            "authoritative curiosity resolution is forbidden in ReadOnly mode; use action=\"estimate\"",
        ));
    }

    let after_evidence = parse_unique_str_list(args, "after_evidence_ids")?;
    if after_evidence.is_empty() {
        if authoritative_req {
            return Err(inv(
                "authoritative curiosity resolution requires non-empty after_evidence_ids",
            ));
        }
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "question_id": question_id,
                "result_kind": "estimate",
                "authoritative": false,
                "effects_committed": 0,
                "information_gain": 0.0,
                "entropy_delta": 0.0,
                "uncertainty_increased": false,
                "resolved": false,
                "status": "unresolved",
                "reason": "missing_evidence",
            }),
        ));
    }

    let mut hypothesis_ids = parse_unique_str_list(args, "hypothesis_ids")?;
    let posterior_hypothesis_ids = parse_unique_str_list(args, "posterior_hypothesis_ids")?;
    if !posterior_hypothesis_ids.is_empty()
        && !hypothesis_ids.is_empty()
        && posterior_hypothesis_ids != hypothesis_ids
    {
        return Err(inv(
            "posterior_hypothesis_ids must match hypothesis_ids identities and exact order",
        ));
    }
    if hypothesis_ids.is_empty() && !posterior_hypothesis_ids.is_empty() {
        hypothesis_ids = posterior_hypothesis_ids;
    }

    let (prior, posterior, posterior_probs_opt) = if args.get("prior_probs").is_some()
        || args.get("posterior_probs").is_some()
    {
        let pp = validate_prob_dist(args, "prior_probs")?;
        let qp = validate_prob_dist(args, "posterior_probs")?;
        if pp.len() != qp.len() {
            return Err(inv(
                "prior_probs and posterior_probs must share identical support length",
            ));
        }
        if authoritative_req && hypothesis_ids.len() != pp.len() {
            return Err(inv(
                "authoritative curiosity resolution with probability vectors requires hypothesis_ids matching support length",
            ));
        }
        if !hypothesis_ids.is_empty() && hypothesis_ids.len() != pp.len() {
            return Err(inv(
                "hypothesis_ids length must match prior_probs/posterior_probs length",
            ));
        }
        (
            shannon_entropy_bits(&pp),
            shannon_entropy_bits(&qp),
            Some(qp),
        )
    } else {
        if authoritative_req {
            return Err(inv(
                "authoritative curiosity resolution requires explicit prior_probs, posterior_probs, and hypothesis_ids",
            ));
        }
        let prior = args
            .get("prior_entropy")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                inv("multimodal.resolve_curiosity requires explicit finite non-negative prior_entropy or prior_probs (no defaults)")
            })?;
        let posterior = args
            .get("posterior_entropy")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                inv("multimodal.resolve_curiosity requires explicit finite non-negative posterior_entropy or posterior_probs (no defaults)")
            })?;
        (prior, posterior, None)
    };

    let min_confidence = args
        .get("min_confidence")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.70);
    let min_margin = args
        .get("min_margin")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.25);
    if !min_confidence.is_finite()
        || !(0.0..=1.0).contains(&min_confidence)
        || !min_margin.is_finite()
        || !(0.0..=1.0).contains(&min_margin)
    {
        return Err(inv(
            "min_confidence and min_margin must be finite values in [0, 1]",
        ));
    }

    let entropy_delta = posterior - prior;
    let uncertainty_increased = posterior > prior + 1e-12;
    let gain = (prior - posterior).max(0.0);
    let mut decision_ok = gain > 1e-9;
    let mut ambiguity_remains = false;
    let mut top_hypothesis: Option<String> = None;
    let mut top_confidence = None;
    let mut decision_margin = None;
    if let Some(ref qp) = posterior_probs_opt {
        let mut ranked: Vec<(usize, f64)> = qp.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_p = ranked[0].1;
        let second_p = ranked.get(1).map_or(0.0, |x| x.1);
        let margin = top_p - second_p;
        top_confidence = Some(top_p);
        decision_margin = Some(margin);
        if !hypothesis_ids.is_empty() {
            top_hypothesis = Some(hypothesis_ids[ranked[0].0].clone());
        }
        if gain > 1e-9 && (top_p < min_confidence || margin < min_margin) {
            decision_ok = false;
            ambiguity_remains = true;
        }
    }
    let resolved = decision_ok && !uncertainty_increased;
    let reason = if resolved {
        "resolved"
    } else if uncertainty_increased {
        "uncertainty_increased"
    } else if ambiguity_remains {
        "ambiguity_remains"
    } else {
        "insufficient_information_gain"
    };

    if !authoritative_req {
        // Pure read-only estimate: NEVER touches port, durable state, or receipt ledgers!
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "question_id": question_id,
                "result_kind": "estimate",
                "authoritative": false,
                "effects_committed": 0,
                "prior_entropy": prior,
                "posterior_entropy": posterior,
                "entropy_delta": entropy_delta,
                "information_gain": gain,
                "uncertainty_increased": uncertainty_increased,
                "duplicate_receipt": false,
                "top_hypothesis": top_hypothesis,
                "top_confidence": top_confidence,
                "decision_margin": decision_margin,
                "resolved": resolved,
                "status": if resolved {
                    "estimated_resolved"
                } else if uncertainty_increased {
                    "uncertainty_increased"
                } else {
                    "unresolved"
                },
                "reason": reason,
            }),
        ));
    }

    let p = port.ok_or_else(|| {
        unavail("authoritative multimodal.resolve_curiosity requires a live scoped workspace port")
    })?;
    let mut enriched = args.clone();
    if let Some(obj) = enriched.as_object_mut() {
        obj.insert("prior_entropy".into(), serde_json::json!(prior));
        obj.insert("posterior_entropy".into(), serde_json::json!(posterior));
        obj.insert("entropy_delta".into(), serde_json::json!(entropy_delta));
        obj.insert("information_gain".into(), serde_json::json!(gain));
        obj.insert(
            "uncertainty_increased".into(),
            serde_json::json!(uncertainty_increased),
        );
        obj.insert("top_hypothesis".into(), serde_json::json!(top_hypothesis));
        obj.insert("top_confidence".into(), serde_json::json!(top_confidence));
        obj.insert("decision_margin".into(), serde_json::json!(decision_margin));
        obj.insert("resolved".into(), serde_json::json!(resolved));
        obj.insert("reason".into(), serde_json::json!(reason));
    }
    p.resolve_curiosity_authoritative(&enriched)
}

fn handle_mm_dialogue(
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let text_present = args
        .get("text")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    let has_audio = args.get("audio_ref").is_some_and(|v| !v.is_null())
        || args
            .get("audio_base64")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        || args.get("audio_silence").and_then(|v| v.as_bool()) == Some(true);
    let has_scene = args.get("scene_ref").is_some_and(|v| !v.is_null());
    let has_sensor = args.get("sensor_ref").is_some_and(|v| !v.is_null())
        || args.get("sensor").is_some_and(|v| !v.is_null());
    let has_session = args
        .get("session_ref")
        .or_else(|| args.get("session_id"))
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    if !(text_present || has_audio || has_scene || has_sensor || has_session) {
        return Err(inv(
            "multimodal.dialogue rejects empty request: supply text, audio, scene_ref, sensor_ref, or session_ref",
        ));
    }
    if let Some(ts) = args.get("timestamp_ms") {
        if ts.as_i64().is_none() {
            return Err(inv("timestamp_ms must be an integer"));
        }
    }
    if let Some(au) = args.get("allowed_use").and_then(|v| v.as_str()) {
        if !matches!(
            au,
            "query" | "learning" | "observation" | "naming" | "live_verification"
        ) {
            return Err(denied(format!(
                "disallowed allowed_use={au:?} for multimodal.dialogue"
            )));
        }
    }
    let p =
        port.ok_or_else(|| unavail("multimodal.dialogue requires a live scoped workspace port"))?;
    p.multimodal_dialogue(args)
}

fn handle_mm_synthesize_speech(
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
) -> HandlerResult {
    let p = port.ok_or_else(|| {
        unavail("multimodal.synthesize_speech requires a live scoped speech WAV provider")
    })?;
    p.synthesize_speech(args)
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
            "mode": "offline_corpus_only",
            "live_fetch_performed": false,
            "items": corpus,
            "epistemic_support": "retrieved_only",
            "external_socket_used": false,
        }),
    ))
}
