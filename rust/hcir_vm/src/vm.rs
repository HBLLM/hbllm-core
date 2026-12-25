//! Pure-Rust 12-opcode ISA v2 register-unification VM executing strictly through
//! `hbllm_hcir_kernel::Host` and `WorkspaceHandle` (State Ownership Invariant).
//!
//! Phase C guarantees:
//! - Atomic root `MERGE` via `CommitPort::in_branch_if_revision(fork.base_revision, ...)`
//!   checked under the SAME `tx_lock` + `HostState` mutex authorizing the commit (`C01`).
//! - Complete speculative isolation: `ROLLBACK` restores registers, variable bindings,
//!   and nested staged graph operations (`C02`).
//! - External side effects (`EXECUTE`) forbidden inside uncommitted speculative forks.
//! - Coherent `StagedGraphView` resolving ID & type queries consistently across
//!   `ASSERT`, `RETRACT`, `RETRACT->ASSERT`, type changes, and nested forks (`C03`).
//! - Mandatory `verify_stream` at both `register_skill` and `Opcode::Call` (`C04`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_codec::{verify_stream, InstructionStream, Opcode, StreamLimits};
use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceHandle};
use serde::{Deserialize, Serialize};

use crate::registers::{CallFrame, CallStack, RegisterFile};

/// Deterministic VM execution errors.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VmError {
    VerificationFailed(String),
    InvalidRegister(String),
    FuelExhausted(u64),
    CallDepthExceeded(usize),
    CallCycle(String),
    Cancelled,
    SyscallDenied(String),
    SyscallFailed(String),
    SideEffectInFork(String),
    Kernel(String),
    InvalidOperand(String),
    UnknownBranchTarget(String),
    UnknownCallee(String),
    UnmatchedMerge,
    UnmatchedRollback,
}

impl From<KernelError> for VmError {
    fn from(err: KernelError) -> Self {
        VmError::Kernel(format!("{err:?}"))
    }
}

/// Allowlisted Layer-0 syscall router invoked by `Opcode::Execute`.
pub trait SyscallRouter: Send + Sync {
    fn execute(
        &self,
        capability: &str,
        params: &BTreeMap<String, serde_json::Value>,
        ws: &WorkspaceHandle,
    ) -> Result<serde_json::Value, VmError>;
}

/// Default deny-all syscall router (zero ambient authority).
pub struct DenyAllSyscalls;

impl SyscallRouter for DenyAllSyscalls {
    fn execute(
        &self,
        capability: &str,
        _params: &BTreeMap<String, serde_json::Value>,
        _ws: &WorkspaceHandle,
    ) -> Result<serde_json::Value, VmError> {
        Err(VmError::SyscallDenied(capability.to_string()))
    }
}

/// Single step recorded in a deterministic VM execution trace.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TraceStep {
    pub step: usize,
    pub opcode: Opcode,
    pub label: Option<String>,
    pub fuel_remaining: u64,
    pub revision_after: u64,
    pub status: String,
}

/// Immutable result of executing an [`InstructionStream`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VmResult {
    pub yielded: BTreeMap<String, serde_json::Value>,
    pub registers: BTreeMap<String, serde_json::Value>,
    pub vars: BTreeMap<String, serde_json::Value>,
    pub steps: Vec<TraceStep>,
    pub fuel_used: u64,
    pub final_revision: u64,
    pub trace_digest: String,
}

/// Resource and control bounds for one VM invocation.
#[derive(Clone, Debug)]
pub struct VmConfig {
    pub max_fuel: u64,
    pub max_call_depth: usize,
    pub stream_limits: StreamLimits,
    pub cancel_token: Option<Arc<AtomicBool>>,
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            max_fuel: 1_000,
            max_call_depth: 16,
            stream_limits: StreamLimits::default(),
            cancel_token: None,
        }
    }
}

/// Staged mutation buffered during a `FORK` speculation branch.
#[derive(Clone, Debug)]
enum ForkOp {
    Upsert(FastNode),
    UpsertEdge(FastEdge),
    Retract(String),
}

struct ForkFrame {
    base_revision: u64,
    staged: Vec<ForkOp>,
    registers: RegisterFile,
    vars: BTreeMap<String, serde_json::Value>,
}

fn check_stream(stream: &InstructionStream, limits: StreamLimits) -> Result<(), VmError> {
    verify_stream(stream, limits).map_err(|errs| {
        VmError::VerificationFailed(
            errs.into_iter()
                .map(|e| format!("@{}: {}", e.index, e.message))
                .collect::<Vec<_>>()
                .join("; "),
        )
    })
}

/// Build a single coherent staged graph view applying all nested `FORK` frames
/// in exact chronological order over the committed workspace snapshot (`C03`).
/// Guarantees consistent semantics for `ASSERT->QUERY`, `ASSERT->RETRACT`,
/// `RETRACT->ASSERT`, duplicate IDs, and node-type changes.
fn build_staged_view(
    forks: &[ForkFrame],
    ws: &WorkspaceHandle,
) -> Result<hbllm_hcir_graph::GraphState, VmError> {
    let mut view = ws.read_view().snapshot()?;
    for frame in forks {
        for op in &frame.staged {
            match op {
                ForkOp::Upsert(n) => {
                    view = view.with_node_added(n.clone());
                }
                ForkOp::UpsertEdge(e) => {
                    view = view.with_edge_added(e.clone());
                }
                ForkOp::Retract(id) => {
                    if let Some(mut existing) = view.get_node(id).cloned() {
                        existing.lifecycle = "RETRACTED".to_string();
                        view = view.with_node_added(existing);
                    }
                }
            }
        }
    }
    Ok(view)
}

fn lookup_node_coherent(
    forks: &[ForkFrame],
    ws: &WorkspaceHandle,
    target_id: Option<&str>,
    node_type: Option<&str>,
    match_props: Option<&serde_json::Map<String, serde_json::Value>>,
    regs: &RegisterFile,
    vars: &BTreeMap<String, serde_json::Value>,
) -> Result<Option<FastNode>, VmError> {
    let view = build_staged_view(forks, ws)?;
    let props_match = |n: &FastNode| -> bool {
        let Some(mp) = match_props else {
            return true;
        };
        mp.iter().all(|(k, expected)| {
            let exp_s = resolve_str_or_json(expected, regs, vars);
            n.properties.get(k).is_some_and(|v| v == &exp_s)
        })
    };
    if let Some(id_raw) = target_id {
        let resolved = resolve_token(id_raw, regs, vars);
        return Ok(view.get_node(&resolved).filter(|n| props_match(n)).cloned());
    }
    let nt = node_type.unwrap_or("concept");
    let mut matches: Vec<&FastNode> = view
        .nodes_of_type(nt)
        .into_iter()
        .filter(|n| n.lifecycle == "ACTIVE" && props_match(n))
        .collect();
    matches.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(matches.into_iter().next().cloned())
}

#[allow(clippy::too_many_arguments)]
fn lookup_edge_coherent(
    forks: &[ForkFrame],
    ws: &WorkspaceHandle,
    edge_id: Option<&str>,
    edge_type: Option<&str>,
    source: Option<&str>,
    target: Option<&str>,
    min_weight: Option<f64>,
    regs: &RegisterFile,
    vars: &BTreeMap<String, serde_json::Value>,
) -> Result<Option<FastEdge>, VmError> {
    let view = build_staged_view(forks, ws)?;
    let src_r = source.map(|s| resolve_token(s, regs, vars));
    let tgt_r = target.map(|t| resolve_token(t, regs, vars));
    let matches_filter = |e: &FastEdge| -> bool {
        if let Some(et) = edge_type {
            if e.edge_type != et {
                return false;
            }
        }
        if let Some(ref s) = src_r {
            if !e.sources.contains(s) {
                return false;
            }
        }
        if let Some(ref t) = tgt_r {
            if !e.targets.contains(t) {
                return false;
            }
        }
        if let Some(mw) = min_weight {
            if !e.weight.is_finite() || e.weight < mw {
                return false;
            }
        }
        true
    };
    if let Some(eid_raw) = edge_id {
        let resolved = resolve_token(eid_raw, regs, vars);
        return Ok(view
            .get_edge(&resolved)
            .filter(|e| matches_filter(e))
            .cloned());
    }
    let mut matches: Vec<&FastEdge> = if let Some(ref s) = src_r {
        view.edges_from(s)
            .into_iter()
            .filter(|e| matches_filter(e))
            .collect()
    } else if let Some(ref t) = tgt_r {
        view.edges_to(t)
            .into_iter()
            .filter(|e| matches_filter(e))
            .collect()
    } else {
        view.edges.values().filter(|e| matches_filter(e)).collect()
    };
    matches.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(matches.into_iter().next().cloned())
}

/// Pure-Rust ISA v2 register-unification VM.
pub struct HcirVm {
    syscalls: Arc<dyn SyscallRouter>,
    skills: BTreeMap<String, InstructionStream>,
    registration_limits: StreamLimits,
}

impl HcirVm {
    pub fn new(syscalls: Arc<dyn SyscallRouter>) -> Self {
        Self {
            syscalls,
            skills: BTreeMap::new(),
            registration_limits: StreamLimits::default(),
        }
    }

    /// Register a callable skill stream after strict static verification (`C04`).
    pub fn register_skill(
        &mut self,
        name: impl Into<String>,
        stream: InstructionStream,
    ) -> Result<(), VmError> {
        check_stream(&stream, self.registration_limits)?;
        self.skills.insert(name.into(), stream);
        Ok(())
    }

    /// Execute `stream` deterministically under `host`/`ws` authority.
    pub fn execute(
        &self,
        stream: &InstructionStream,
        host: &Host,
        ws: &WorkspaceHandle,
        config: &VmConfig,
    ) -> Result<VmResult, VmError> {
        check_stream(stream, config.stream_limits)?;

        let mut fuel = config.max_fuel;
        let mut regs = RegisterFile::new();
        let mut vars: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let mut saved_caller_vars: Vec<BTreeMap<String, serde_json::Value>> = Vec::new();
        let mut call_stack = CallStack::new(config.max_call_depth);
        let mut forks: Vec<ForkFrame> = Vec::new();
        let mut steps = Vec::new();
        let mut yielded = BTreeMap::new();
        let mut active_stream: Vec<&InstructionStream> = vec![stream];
        let mut pc_stack: Vec<usize> = vec![0];

        loop {
            if config
                .cancel_token
                .as_ref()
                .is_some_and(|c| c.load(Ordering::SeqCst))
            {
                return Err(VmError::Cancelled);
            }
            let Some(&cur_stream) = active_stream.last() else {
                break;
            };
            let cur_pc = *pc_stack.last().unwrap_or(&0);
            if cur_pc >= cur_stream.instructions.len() {
                if let Some(frame) = call_stack.pop() {
                    active_stream.pop();
                    pc_stack.pop();
                    regs = frame.registers;
                    vars = saved_caller_vars.pop().unwrap_or_default();
                    if let Some(caller_pc) = pc_stack.last_mut() {
                        *caller_pc = frame.return_pc;
                    }
                    continue;
                }
                break;
            }
            if fuel == 0 {
                return Err(VmError::FuelExhausted(config.max_fuel));
            }
            fuel -= 1;

            let ins = &cur_stream.instructions[cur_pc];
            let mut next_pc = cur_pc + 1;
            let mut status = "ok".to_string();

            match ins.opcode {
                Opcode::Assert => {
                    let id = ins
                        .params
                        .get("id")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| VmError::InvalidOperand("ASSERT missing 'id'".to_string()))?
                        .to_string();
                    let is_edge = ins.params.contains_key("edge_type")
                        || (ins.params.contains_key("sources")
                            && ins.params.contains_key("targets"));
                    if is_edge {
                        let edge_type = ins
                            .params
                            .get("edge_type")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                VmError::InvalidOperand(
                                    "edge ASSERT missing 'edge_type'".to_string(),
                                )
                            })?
                            .to_string();
                        let parse_id_list = |key: &str| -> Result<Vec<String>, VmError> {
                            let arr = ins.params.get(key).and_then(|v| v.as_array()).ok_or_else(
                                || {
                                    VmError::InvalidOperand(format!(
                                        "edge ASSERT missing '{key}' array"
                                    ))
                                },
                            )?;
                            Ok(arr
                                .iter()
                                .map(|v| resolve_str_or_json(v, &regs, &vars))
                                .collect())
                        };
                        let sources = parse_id_list("sources")?;
                        let targets = parse_id_list("targets")?;
                        let weight = ins
                            .params
                            .get("weight")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.0);
                        if !weight.is_finite() {
                            return Err(VmError::InvalidOperand(
                                "edge ASSERT weight must be finite".to_string(),
                            ));
                        }
                        let mut properties = HashMap::new();
                        if let Some(obj) = ins.params.get("properties").and_then(|v| v.as_object())
                        {
                            for (k, v) in obj {
                                properties.insert(k.clone(), resolve_str_or_json(v, &regs, &vars));
                            }
                        }
                        let edge = FastEdge {
                            id: id.clone(),
                            edge_type,
                            sources,
                            targets,
                            weight,
                            properties,
                            created_at: 1.0,
                        };
                        if let Some(fork) = forks.last_mut() {
                            fork.staged.push(ForkOp::UpsertEdge(edge));
                            status = "staged_edge_in_fork".to_string();
                        } else {
                            ws.commit_port().upsert_edge(edge)?;
                        }
                    } else {
                        let node_type = ins
                            .params
                            .get("node_type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("concept")
                            .to_string();
                        let mut properties = HashMap::new();
                        if let Some(obj) = ins.params.get("properties").and_then(|v| v.as_object())
                        {
                            for (k, v) in obj {
                                let s = resolve_str_or_json(v, &regs, &vars);
                                properties.insert(k.clone(), s);
                            }
                        }
                        let node = FastNode {
                            id: id.clone(),
                            node_type,
                            lifecycle: "ACTIVE".to_string(),
                            properties,
                            created_at: 1.0,
                        };
                        if let Some(fork) = forks.last_mut() {
                            fork.staged.push(ForkOp::Upsert(node));
                            status = "staged_in_fork".to_string();
                        } else {
                            ws.commit_port().upsert_node(node)?;
                        }
                    }
                    if let Some(bind) = ins.params.get("bind").and_then(|v| v.as_str()) {
                        regs.set(bind, serde_json::json!(id))?;
                    }
                }
                Opcode::Retract => {
                    let id = ins
                        .params
                        .get("id")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            VmError::InvalidOperand("RETRACT missing 'id'".to_string())
                        })?;
                    let resolved = resolve_token(id, &regs, &vars);
                    if let Some(fork) = forks.last_mut() {
                        fork.staged.push(ForkOp::Retract(resolved));
                        status = "staged_retract".to_string();
                    } else if let Some(mut existing) = ws.read_view().get_node(&resolved)? {
                        existing.lifecycle = "RETRACTED".to_string();
                        ws.commit_port().upsert_node(existing)?;
                    } else {
                        status = "not_found".to_string();
                    }
                }
                Opcode::Query | Opcode::Unify => {
                    let is_edge_query = ins.params.contains_key("edge_id")
                        || ins.params.contains_key("edge_type")
                        || ins.params.contains_key("source");
                    let matched = if is_edge_query {
                        lookup_edge_coherent(
                            &forks,
                            ws,
                            ins.params.get("edge_id").and_then(|v| v.as_str()),
                            ins.params.get("edge_type").and_then(|v| v.as_str()),
                            ins.params.get("source").and_then(|v| v.as_str()),
                            ins.params.get("target").and_then(|v| v.as_str()),
                            ins.params.get("min_weight").and_then(|v| v.as_f64()),
                            &regs,
                            &vars,
                        )?
                        .map(|e| {
                            serde_json::json!({
                                "id": e.id,
                                "edge_type": e.edge_type,
                                "sources": e.sources,
                                "targets": e.targets,
                                "weight": e.weight,
                                "properties": e.properties,
                            })
                        })
                    } else {
                        let target_id = ins.params.get("id").and_then(|v| v.as_str());
                        let node_type = ins.params.get("node_type").and_then(|v| v.as_str());
                        let match_props = ins
                            .params
                            .get("match_properties")
                            .and_then(|v| v.as_object());
                        lookup_node_coherent(
                            &forks,
                            ws,
                            target_id,
                            node_type,
                            match_props,
                            &regs,
                            &vars,
                        )?
                        .map(|n| {
                            serde_json::json!({
                                "id": n.id,
                                "node_type": n.node_type,
                                "lifecycle": n.lifecycle,
                                "properties": n.properties,
                            })
                        })
                    };
                    if let Some(val) = matched {
                        if let Some(bind) = ins.params.get("bind").and_then(|v| v.as_str()) {
                            regs.set(bind, val.clone())?;
                        }
                        if let Some(bv) = ins.params.get("bind_var").and_then(|v| v.as_str()) {
                            vars.insert(bv.to_string(), val);
                        }
                        status = "matched".to_string();
                    } else {
                        status = "no_match".to_string();
                    }
                }
                Opcode::Execute => {
                    let cap = ins
                        .params
                        .get("capability")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            VmError::InvalidOperand("EXECUTE missing 'capability'".to_string())
                        })?;
                    if !forks.is_empty() {
                        return Err(VmError::SideEffectInFork(cap.to_string()));
                    }
                    let res = self.syscalls.execute(cap, &ins.params, ws)?;
                    if let Some(bind) = ins.params.get("bind").and_then(|v| v.as_str()) {
                        regs.set(bind, res)?;
                    }
                }
                Opcode::Wait => {
                    status = "waited".to_string();
                }
                Opcode::Fork => {
                    let base_rev = host.tx_revision(ws)?;
                    forks.push(ForkFrame {
                        base_revision: base_rev,
                        staged: Vec::new(),
                        registers: regs.clone(),
                        vars: vars.clone(),
                    });
                    status = format!("fork_depth_{}", forks.len());
                }
                Opcode::Merge => {
                    let fork = forks.pop().ok_or(VmError::UnmatchedMerge)?;
                    if let Some(parent) = forks.last_mut() {
                        parent.staged.extend(fork.staged);
                        status = "merged_into_parent_fork".to_string();
                    } else if !fork.staged.is_empty() {
                        // Atomic expected-revision commit checked UNDER the same lock (`C01`)!
                        ws.commit_port()
                            .in_branch_if_revision(fork.base_revision, |branch| {
                                for op in &fork.staged {
                                    match op {
                                        ForkOp::Upsert(n) => {
                                            *branch = branch.with_node_added(n.clone());
                                        }
                                        ForkOp::UpsertEdge(e) => {
                                            *branch = branch.with_edge_added(e.clone());
                                        }
                                        ForkOp::Retract(id) => {
                                            if let Some(mut existing) = branch.get_node(id).cloned()
                                            {
                                                existing.lifecycle = "RETRACTED".to_string();
                                                *branch = branch.with_node_added(existing);
                                            }
                                        }
                                    }
                                }
                                Ok(())
                            })?;
                        status = "merged".to_string();
                    } else {
                        // Empty fork still validates base revision under lock? No mutation needed.
                        if host.tx_revision(ws)? != fork.base_revision {
                            return Err(VmError::Kernel("StaleRevision".to_string()));
                        }
                        status = "merged_empty".to_string();
                    }
                }
                Opcode::Rollback => {
                    let fork = forks.pop().ok_or(VmError::UnmatchedRollback)?;
                    // Restore BOTH registers AND variable bindings (`C02`, `R28-13`).
                    regs = fork.registers;
                    vars = fork.vars;
                    status = "rolled_back".to_string();
                }
                Opcode::Branch => {
                    let cond_ok = if let (Some(slot), Some(min_deg)) = (
                        ins.params.get("degree_slot").and_then(|v| v.as_str()),
                        ins.params.get("min_degree").and_then(|v| v.as_f64()),
                    ) {
                        if !min_deg.is_finite() || !(0.0..=1.0).contains(&min_deg) {
                            return Err(VmError::InvalidOperand(
                                "BRANCH min_degree must be finite in [0.0, 1.0]".to_string(),
                            ));
                        }
                        regs.get(slot)?
                            .and_then(|v| v.as_f64())
                            .is_some_and(|d| d.is_finite() && d >= min_deg)
                    } else {
                        match ins.params.get("if_bound").and_then(|v| v.as_str()) {
                            Some(slot) => regs.is_bound(slot)?,
                            None => true,
                        }
                    };
                    let key = if cond_ok {
                        if ins.params.contains_key("then_label") {
                            "then_label"
                        } else {
                            "target"
                        }
                    } else {
                        "else_label"
                    };
                    if let Some(lbl) = ins.params.get(key).and_then(|v| v.as_str()) {
                        let target_pc = cur_stream
                            .instructions
                            .iter()
                            .position(|i| i.label.as_deref() == Some(lbl))
                            .ok_or_else(|| VmError::UnknownBranchTarget(lbl.to_string()))?;
                        next_pc = target_pc;
                        status = format!("jump:{lbl}");
                    } else {
                        status = "fallthrough".to_string();
                    }
                }
                Opcode::Call => {
                    let callee = ins
                        .params
                        .get("skill")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            VmError::InvalidOperand("CALL missing 'skill'".to_string())
                        })?;
                    let target = self
                        .skills
                        .get(callee)
                        .ok_or_else(|| VmError::UnknownCallee(callee.to_string()))?;
                    check_stream(target, config.stream_limits)?;
                    let rev = host.tx_revision(ws)?;
                    let args_bytes = serde_json::to_vec(&ins.params)
                        .map_err(|e| VmError::InvalidOperand(e.to_string()))?;
                    let frame = CallFrame {
                        callee_id: callee.to_string(),
                        args_digest: blake3::hash(&args_bytes).to_hex().to_string(),
                        graph_revision: rev,
                        return_pc: cur_pc + 1,
                        registers: regs.clone(),
                    };
                    call_stack.push(frame)?;
                    saved_caller_vars.push(vars.clone());
                    active_stream.push(target);
                    pc_stack.push(0);
                    status = format!("call:{callee}");
                    let rev_after = host.tx_revision(ws)?;
                    steps.push(TraceStep {
                        step: steps.len(),
                        opcode: ins.opcode,
                        label: ins.label.clone(),
                        fuel_remaining: fuel,
                        revision_after: rev_after,
                        status,
                    });
                    continue;
                }
                Opcode::Return => {
                    if let Some(arr) = ins.params.get("yield").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(slot) = item.as_str() {
                                if let Some(val) = regs.get(slot)? {
                                    yielded.insert(slot.to_string(), val.clone());
                                }
                            }
                        }
                    }
                    if let Some(frame) = call_stack.pop() {
                        active_stream.pop();
                        pc_stack.pop();
                        regs = frame.registers;
                        vars = saved_caller_vars.pop().unwrap_or_default();
                        for (k, v) in &yielded {
                            let _ = regs.set(k, v.clone());
                        }
                        if let Some(caller_pc) = pc_stack.last_mut() {
                            *caller_pc = frame.return_pc;
                        }
                        status = "returned_frame".to_string();
                        let rev_after = host.tx_revision(ws)?;
                        steps.push(TraceStep {
                            step: steps.len(),
                            opcode: ins.opcode,
                            label: ins.label.clone(),
                            fuel_remaining: fuel,
                            revision_after: rev_after,
                            status,
                        });
                        continue;
                    }
                    status = "returned_root".to_string();
                    let rev_after = host.tx_revision(ws)?;
                    steps.push(TraceStep {
                        step: steps.len(),
                        opcode: ins.opcode,
                        label: ins.label.clone(),
                        fuel_remaining: fuel,
                        revision_after: rev_after,
                        status,
                    });
                    break;
                }
            }

            let rev_after = host.tx_revision(ws)?;
            steps.push(TraceStep {
                step: steps.len(),
                opcode: ins.opcode,
                label: ins.label.clone(),
                fuel_remaining: fuel,
                revision_after: rev_after,
                status,
            });
            if let Some(slot_pc) = pc_stack.last_mut() {
                *slot_pc = next_pc;
            }
        }

        let final_revision = host.tx_revision(ws)?;
        let trace_bytes =
            serde_json::to_vec(&steps).map_err(|e| VmError::InvalidOperand(e.to_string()))?;
        Ok(VmResult {
            yielded,
            registers: regs.snapshot(),
            vars,
            steps,
            fuel_used: config.max_fuel - fuel,
            final_revision,
            trace_digest: blake3::hash(&trace_bytes).to_hex().to_string(),
        })
    }
}

fn resolve_token(
    raw: &str,
    regs: &RegisterFile,
    vars: &BTreeMap<String, serde_json::Value>,
) -> String {
    if let Ok(Some(v)) = regs.get(raw) {
        return v
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| v.to_string());
    }
    if let Some(v) = vars.get(raw) {
        return v
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| v.to_string());
    }
    raw.to_string()
}

fn resolve_str_or_json(
    v: &serde_json::Value,
    regs: &RegisterFile,
    vars: &BTreeMap<String, serde_json::Value>,
) -> String {
    match v {
        serde_json::Value::String(s) => resolve_token(s, regs, vars),
        other => other.to_string(),
    }
}
