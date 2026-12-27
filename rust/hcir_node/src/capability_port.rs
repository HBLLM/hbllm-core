//! Single-authority `NodeScopedCapabilityPort` bridging `hbllm_hcir_vm`'s
//! [`ScopedCapabilityPort`] onto [`ScopedWorkspacePort`] (`W01`).
//!
//! Guarantees:
//! - Partition scoping derives strictly from the verified live [`VerifiedGrant`]
//!   sealed inside [`ScopedWorkspacePort`] (zero `tenant_id` parameters, zero
//!   process-local fallback maps).
//! - Every mutating capability executes inside a single M1
//!   `transact_graph_and_extension_with_rev` boundary with live `CommitAuthVerifier`
//!   revalidation INSIDE the transaction lock.
//! - `memory.store`, `memory.forget`, and `knowledge.ingest` write strictly into
//!   typed namespaces (`cap_mem:*`, `cap_kb:*`) and atomically record idempotency
//!   receipts in `WorkspaceOperationalState::capability_idem`.
//! - `BranchMode::Simulation` never mutates durable snapshot state (`effects_committed == 0`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_cognition::hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::KernelError;
use hbllm_hcir_vm::{
    validate_capability_key, validate_capability_node_type, CapabilityAuthoritySnapshot,
    CapabilityIdemRecord, CognitiveStatus, ScopedCapabilityPort, CAP_KB_PREFIX, CAP_MEM_PREFIX,
    MAX_CAP_IDEM_ENTRIES,
};

use crate::auth::{require_permission, OperationPermission};
use crate::state_persist::{
    ScopedWorkspacePort, WorkspaceOperationalState, WORKSPACE_STATE_EXT_KEY,
};

/// Live workspace-backed implementation of [`ScopedCapabilityPort`].
pub struct NodeScopedCapabilityPort<'a> {
    port: &'a mut ScopedWorkspacePort,
    now_ms: u64,
    policy_allows: bool,
    tainted_evidence: bool,
    requires_human_intervention: bool,
    simulation: bool,
    sim_mem: BTreeMap<String, serde_json::Value>,
    sim_agents: BTreeMap<String, serde_json::Value>,
    sim_buffers: BTreeMap<String, Vec<serde_json::Value>>,
}

impl<'a> NodeScopedCapabilityPort<'a> {
    pub fn new(
        port: &'a mut ScopedWorkspacePort,
        now_ms: u64,
        policy_allows: bool,
        simulation: bool,
    ) -> Self {
        Self {
            port,
            now_ms,
            policy_allows,
            tainted_evidence: false,
            requires_human_intervention: false,
            simulation,
            sim_mem: BTreeMap::new(),
            sim_agents: BTreeMap::new(),
            sim_buffers: BTreeMap::new(),
        }
    }

    pub fn with_taint(mut self, tainted: bool) -> Self {
        self.tainted_evidence = tainted;
        self
    }

    pub fn with_human_intervention(mut self, required: bool) -> Self {
        self.requires_human_intervention = required;
        self
    }

    fn decode_ops(prev_ext: Option<&str>) -> Result<WorkspaceOperationalState, KernelError> {
        match prev_ext {
            Some(raw) => serde_json::from_str(raw)
                .map_err(|e| KernelError::Codec(format!("corrupt operational state: {e}"))),
            None => Ok(WorkspaceOperationalState::default()),
        }
    }

    fn map_kernel_err(e: KernelError) -> (CognitiveStatus, String) {
        match e {
            KernelError::Denied => (CognitiveStatus::Denied, "grant denied or revoked".into()),
            KernelError::StaleRevision => (
                CognitiveStatus::StaleRevision,
                "stale workspace revision".into(),
            ),
            KernelError::Conflict | KernelError::IdempotencyMismatch => {
                (CognitiveStatus::Conflict, format!("{e:?}"))
            }
            KernelError::Cancelled => (CognitiveStatus::Cancelled, "operation cancelled".into()),
            KernelError::UncertainCommit(m) => (CognitiveStatus::UnknownOutcome, m),
            other => (CognitiveStatus::Failed, format!("{other:?}")),
        }
    }

    fn check_idem(
        ops: &WorkspaceOperationalState,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<Option<serde_json::Value>, KernelError> {
        let Some(k) = idem_key else {
            return Ok(None);
        };
        if let Some(prev) = ops.capability_idem.get(k) {
            if prev.payload_digest != payload_digest {
                return Err(KernelError::IdempotencyMismatch);
            }
            let mut val = prev.result.clone();
            if let Some(obj) = val.as_object_mut() {
                obj.insert("replayed".to_string(), serde_json::json!(true));
            }
            return Ok(Some(val));
        }
        Ok(None)
    }

    fn record_idem(
        ops: &mut WorkspaceOperationalState,
        idem_key: Option<&str>,
        payload_digest: &str,
        revision_after: u64,
        result: &serde_json::Value,
    ) {
        if let Some(k) = idem_key {
            if ops.capability_idem.len() >= MAX_CAP_IDEM_ENTRIES {
                if let Some(oldest) = ops.capability_idem.keys().next().cloned() {
                    ops.capability_idem.remove(&oldest);
                }
            }
            ops.capability_idem.insert(
                k.to_string(),
                CapabilityIdemRecord {
                    payload_digest: payload_digest.to_string(),
                    revision_after,
                    result: result.clone(),
                },
            );
        }
    }

    fn required_perm_for_scopes(scopes: &BTreeSet<String>) -> OperationPermission {
        if scopes.contains("learning.write") {
            OperationPermission::LearningWrite
        } else if scopes.contains("motor.actuate") {
            OperationPermission::DeviceActuate
        } else if scopes.contains("state.write") {
            OperationPermission::GraphWrite
        } else {
            OperationPermission::GraphRead
        }
    }
}

impl ScopedCapabilityPort for NodeScopedCapabilityPort<'_> {
    fn authority(&self) -> CapabilityAuthoritySnapshot {
        let grant = self.port.grant();
        let expired = self.now_ms > grant.expires_at_ms();
        let verifier = self.port.auth_verifier();
        let revoked = verifier(grant, OperationPermission::GraphRead).is_err() && !expired;
        CapabilityAuthoritySnapshot {
            principal_id: Some(grant.key().principal_id.clone()),
            granted_scopes: grant.scopes().clone(),
            now_ms: self.now_ms,
            deadline_ms: grant.expires_at_ms(),
            grant_expired: expired,
            grant_revoked: revoked,
            existing_normative_tier: 1,
            proposed_normative_tier: 1,
            attempts_verifier_modification: false,
            tainted_evidence_for_privileged_op: self.tainted_evidence,
            violates_constitutional_rule: false,
            policy_allows: self.policy_allows,
            requires_human_intervention: self.requires_human_intervention,
            schema_version_supported: true,
        }
    }

    fn recheck_authority(
        &self,
        required_scopes: &BTreeSet<String>,
    ) -> Result<(), (CognitiveStatus, String)> {
        let grant = self.port.grant();
        for req in required_scopes {
            if !grant.scopes().contains(req) {
                return Err((
                    CognitiveStatus::Denied,
                    format!("missing required scope {req:?}"),
                ));
            }
        }
        let perm = Self::required_perm_for_scopes(required_scopes);
        require_permission(grant, perm).map_err(|e| (CognitiveStatus::Denied, e))?;
        let verifier = self.port.auth_verifier();
        verifier(grant, perm).map_err(Self::map_kernel_err)
    }

    fn is_simulation(&self) -> bool {
        self.simulation
    }

    fn memory_store(
        &mut self,
        key: &str,
        value: &serde_json::Value,
        label: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        if self.simulation {
            self.sim_mem.insert(
                node_id.clone(),
                serde_json::json!({"id": key, "label": label, "value": value}),
            );
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "stored": false,
                    "simulated": true,
                    "id": key,
                    "node_id": node_id,
                    "graph_committed": false,
                    "replayed": false,
                }),
            ));
        }

        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        let value_str = value.to_string();
        let label_str = label.to_string();
        let digest_str = payload_digest.to_string();
        let idem_owned = idem_key.map(str::to_string);
        let now_ms = self.now_ms;

        let (replayed, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) =
                        Self::check_idem(&ops, idem_owned.as_deref(), &digest_str)?
                    {
                        return Ok((None, (true, prev_res)));
                    }
                    let mut props = HashMap::new();
                    props.insert("label".to_string(), label_str);
                    props.insert("owner_namespace".to_string(), "cap_mem".to_string());
                    props.insert("value_json".to_string(), value_str);
                    props.insert("payload_digest".to_string(), digest_str.clone());
                    let node = FastNode {
                        id: node_id.clone(),
                        node_type: "capability_memory".to_string(),
                        lifecycle: "ACTIVE".to_string(),
                        properties: props,
                        created_at: now_ms as f64,
                    };
                    *graph = graph.with_node_added(node);
                    let rev_after = base_rev.saturating_add(1);
                    let out = serde_json::json!({
                        "stored": true,
                        "simulated": false,
                        "id": key,
                        "node_id": node_id,
                        "graph_committed": true,
                        "revision_after": rev_after,
                        "replayed": false,
                    });
                    Self::record_idem(
                        &mut ops,
                        idem_owned.as_deref(),
                        &digest_str,
                        rev_after,
                        &out,
                    );
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok((Some(encoded), (false, out)))
                },
            )
            .map_err(Self::map_kernel_err)?;

        Ok((CognitiveStatus::Accepted, u64::from(!replayed), payload))
    }

    fn memory_recall(&self, key: &str) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        if self.simulation {
            if let Some(sim_val) = self.sim_mem.get(&node_id) {
                return Ok(serde_json::json!({
                    "found": true,
                    "simulated": true,
                    "id": key,
                    "node_id": node_id,
                    "node": sim_val,
                }));
            }
        }
        let node = self
            .port
            .read_view()
            .get_node(&node_id)
            .map_err(Self::map_kernel_err)?
            .filter(|n| n.lifecycle == "ACTIVE");
        Ok(serde_json::json!({
            "found": node.is_some(),
            "id": key,
            "node_id": node_id,
            "node": node.map(|n| serde_json::json!({
                "id": n.id,
                "node_type": n.node_type,
                "properties": n.properties,
            })),
        }))
    }

    fn memory_forget(
        &mut self,
        key: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        if self.simulation {
            let removed = self.sim_mem.remove(&node_id).is_some();
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "forgotten": false,
                    "simulated": true,
                    "would_forget": removed,
                    "id": key,
                    "node_id": node_id,
                }),
            ));
        }

        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        let digest_str = payload_digest.to_string();
        let idem_owned = idem_key.map(str::to_string);

        let (effects, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) =
                        Self::check_idem(&ops, idem_owned.as_deref(), &digest_str)?
                    {
                        return Ok((None, (0u64, prev_res)));
                    }
                    let mut removed = false;
                    if let Some(existing) = graph.nodes.get(&node_id).cloned() {
                        if existing.lifecycle == "ACTIVE" {
                            let mut retracted = existing;
                            retracted.lifecycle = "RETRACTED".to_string();
                            *graph = graph.with_node_added(retracted);
                            removed = true;
                        }
                    }
                    let rev_after = if removed {
                        base_rev.saturating_add(1)
                    } else {
                        base_rev
                    };
                    let out = serde_json::json!({
                        "forgotten": removed,
                        "simulated": false,
                        "id": key,
                        "node_id": node_id,
                        "revision_after": rev_after,
                        "replayed": false,
                    });
                    if removed || idem_owned.is_some() {
                        Self::record_idem(
                            &mut ops,
                            idem_owned.as_deref(),
                            &digest_str,
                            rev_after,
                            &out,
                        );
                        let encoded = serde_json::to_string(&ops)
                            .map_err(|e| KernelError::Codec(e.to_string()))?;
                        Ok((Some(encoded), (u64::from(removed), out)))
                    } else {
                        Ok((None, (0u64, out)))
                    }
                },
            )
            .map_err(Self::map_kernel_err)?;

        Ok((CognitiveStatus::Accepted, effects, payload))
    }

    fn knowledge_ingest(
        &mut self,
        id: &str,
        node_type: &str,
        text: Option<&str>,
        edges: &[serde_json::Value],
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(id)?;
        let safe_type = validate_capability_node_type(Some(node_type), "capability_concept")?;
        let node_id = format!("{CAP_KB_PREFIX}{id}");
        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "ingested": false,
                    "simulated": true,
                    "id": id,
                    "node_id": node_id,
                    "nodes": 0,
                    "edges": 0,
                }),
            ));
        }

        // Validate all edge endpoints before acquiring commit lock.
        let mut prepared_edges = Vec::with_capacity(edges.len());
        for (idx, e) in edges.iter().enumerate() {
            if let (Some(src), Some(tgt), Some(et)) = (
                e.get("source").and_then(|v| v.as_str()),
                e.get("target").and_then(|v| v.as_str()),
                e.get("edge_type").and_then(|v| v.as_str()),
            ) {
                validate_capability_key(src)?;
                validate_capability_key(tgt)?;
                prepared_edges.push(FastEdge {
                    id: format!("{node_id}:e{idx}"),
                    edge_type: et.to_string(),
                    sources: vec![format!("{CAP_KB_PREFIX}{src}")],
                    targets: vec![format!("{CAP_KB_PREFIX}{tgt}")],
                    weight: e.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
                    properties: HashMap::new(),
                    created_at: self.now_ms as f64,
                });
            }
        }

        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        let text_owned = text.map(str::to_string);
        let digest_str = payload_digest.to_string();
        let idem_owned = idem_key.map(str::to_string);
        let now_ms = self.now_ms;

        let (effects, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) =
                        Self::check_idem(&ops, idem_owned.as_deref(), &digest_str)?
                    {
                        return Ok((None, (0u64, prev_res)));
                    }
                    let mut props = HashMap::new();
                    props.insert("owner_namespace".to_string(), "cap_kb".to_string());
                    if let Some(t) = text_owned {
                        props.insert("text".to_string(), t);
                    }
                    let mut next = graph.with_node_added(FastNode {
                        id: node_id.clone(),
                        node_type: safe_type,
                        lifecycle: "ACTIVE".to_string(),
                        properties: props,
                        created_at: now_ms as f64,
                    });
                    let edge_count = prepared_edges.len();
                    for edge in prepared_edges {
                        next = next.with_edge_added(edge);
                    }
                    *graph = next;
                    let rev_after = base_rev.saturating_add(1);
                    let out = serde_json::json!({
                        "ingested": true,
                        "simulated": false,
                        "id": id,
                        "node_id": node_id,
                        "nodes": 1,
                        "edges": edge_count,
                        "revision_after": rev_after,
                        "replayed": false,
                    });
                    Self::record_idem(
                        &mut ops,
                        idem_owned.as_deref(),
                        &digest_str,
                        rev_after,
                        &out,
                    );
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok((Some(encoded), ((1 + edge_count) as u64, out)))
                },
            )
            .map_err(Self::map_kernel_err)?;

        Ok((CognitiveStatus::Accepted, effects, payload))
    }

    fn knowledge_explain(
        &self,
        capability: &str,
        start: &str,
        target: Option<&str>,
        max_depth: usize,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let snap = self
            .port
            .read_view()
            .snapshot()
            .map_err(Self::map_kernel_err)?;
        let start_id = if start.is_empty() {
            String::new()
        } else if snap.nodes.contains_key(start) {
            start.to_string()
        } else {
            format!("{CAP_KB_PREFIX}{start}")
        };
        let end_id = target.map(|t| {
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
        Ok(serde_json::json!({
            "capability": capability,
            "entity": start,
            "path": path,
            "subgraph_nodes": nodes.len(),
            "subgraph_edges": edges.len(),
        }))
    }

    fn world_query_state(&self) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let snap = self
            .port
            .read_view()
            .snapshot()
            .map_err(Self::map_kernel_err)?;
        Ok(serde_json::json!({
            "node_count": snap.node_count(),
            "edge_count": snap.edge_count(),
        }))
    }

    fn agents_register(
        &mut self,
        agent_id: &str,
        role: &str,
        scopes: &[String],
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(agent_id)?;
        let owner = self.port.grant().key().principal_id.clone();
        let rec = serde_json::json!({
            "agent_id": agent_id,
            "owner": owner,
            "role": role,
            "status": "registered",
            "scopes": scopes,
        });
        if self.simulation {
            self.sim_agents.insert(agent_id.to_string(), rec.clone());
            return Ok((CognitiveStatus::Accepted, 0, rec));
        }
        let rec_clone = rec.clone();
        let aid = agent_id.to_string();
        self.port
            .mutate_operational(move |ops| {
                ops.agents.insert(aid, rec_clone);
                Ok(())
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        Ok((CognitiveStatus::Accepted, 1, rec))
    }

    fn agents_list(&self) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let ops = self
            .port
            .read_operational()
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let list: Vec<serde_json::Value> = ops.agents.values().cloned().collect();
        Ok(serde_json::json!({"agents": list, "count": list.len()}))
    }

    fn agents_status(
        &self,
        agent_id: &str,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let ops = self
            .port
            .read_operational()
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let found = ops.agents.get(agent_id).cloned();
        Ok(serde_json::json!({"agent_id": agent_id, "found": found.is_some(), "agent": found}))
    }

    fn agents_remove(
        &mut self,
        agent_id: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        if self.simulation {
            let would = self.sim_agents.remove(agent_id).is_some();
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({"removed": false, "simulated": true, "would_remove": would, "agent_id": agent_id}),
            ));
        }
        let aid = agent_id.to_string();
        let removed = self
            .port
            .mutate_operational(move |ops| Ok(ops.agents.remove(&aid).is_some()))
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        Ok((
            CognitiveStatus::Accepted,
            u64::from(removed),
            serde_json::json!({"removed": removed, "agent_id": agent_id}),
        ))
    }

    fn agents_delegate(
        &mut self,
        agent_id: &str,
        task: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        if task.trim().is_empty() {
            return Err((
                CognitiveStatus::InvalidInput,
                "agents.delegate requires non-empty task".into(),
            ));
        }
        let now_ms = self.now_ms;
        let caller_scopes = self.port.grant().scopes().clone();
        let grant_deadline = self.port.grant().expires_at_ms();
        let req_deadline = args
            .get("deadline_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(grant_deadline);
        if req_deadline < now_ms {
            return Err((
                CognitiveStatus::Timeout,
                "delegation deadline_ms is already in the past".into(),
            ));
        }
        if req_deadline > grant_deadline {
            return Err((
                CognitiveStatus::Denied,
                "delegation deadline exceeds caller grant expiry".into(),
            ));
        }
        let step_budget = args
            .get("step_budget")
            .and_then(|v| v.as_u64())
            .unwrap_or(50);
        if step_budget == 0 || step_budget > 1000 {
            return Err((
                CognitiveStatus::BudgetExhausted,
                "delegation step_budget must be in 1..=1000".into(),
            ));
        }
        let requested_scopes: Option<Vec<String>> =
            args.get("scopes").and_then(|v| v.as_array()).map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            });
        let idem_key = args
            .get("idempotency_key")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let payload_digest = hbllm_hcir_vm::capability_payload_digest("agents.delegate", args);

        let ops = self
            .port
            .read_operational()
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let Some(agent_rec) = ops.agents.get(agent_id) else {
            return Ok((
                CognitiveStatus::InvalidInput,
                0,
                serde_json::json!({
                    "delegated": false,
                    "agent_id": agent_id,
                    "agent_registered": false,
                    "status": "rejected_missing_agent",
                }),
            ));
        };
        if agent_rec.get("status").and_then(|v| v.as_str()) == Some("offline") {
            return Err((
                CognitiveStatus::UnavailableProvider,
                format!("agent {agent_id:?} is offline"),
            ));
        }
        let agent_scopes: BTreeSet<String> = agent_rec
            .get("scopes")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let allowed_intersection: BTreeSet<String> = if agent_scopes.is_empty() {
            caller_scopes.clone()
        } else {
            caller_scopes.intersection(&agent_scopes).cloned().collect()
        };
        let narrowed_scopes: Vec<String> = match requested_scopes {
            Some(reqs) => {
                for r in &reqs {
                    if !allowed_intersection.contains(r) {
                        return Err((
                            CognitiveStatus::Denied,
                            format!("delegation scope {r:?} exceeds caller/agent grant"),
                        ));
                    }
                }
                reqs
            }
            None => allowed_intersection.into_iter().collect(),
        };

        if let Some(ref ik) = idem_key {
            if let Some(existing) = ops
                .agent_jobs
                .values()
                .find(|j| j.idempotency_key.as_deref() == Some(ik.as_str()))
            {
                if existing.payload_digest != payload_digest {
                    return Err((
                        CognitiveStatus::Conflict,
                        format!("delegation idempotency conflict for {ik:?}"),
                    ));
                }
                return Ok((
                    CognitiveStatus::Accepted,
                    0,
                    serde_json::json!({
                        "delegated": true,
                        "replayed": true,
                        "job_id": existing.job_id,
                        "agent_id": existing.agent_id,
                        "agent_registered": true,
                        "job_status": existing.status,
                        "narrowed_scopes": existing.narrowed_scopes,
                        "deadline_ms": existing.deadline_ms,
                        "step_budget": existing.step_budget,
                        "receipt_digest": existing.receipt_digest,
                    }),
                ));
            }
        }

        let job_hash = blake3::hash(
            format!(
                "{agent_id}:{task}:{now_ms}:{}",
                idem_key.as_deref().unwrap_or("")
            )
            .as_bytes(),
        )
        .to_hex();
        let job_id = format!("job_{}", &job_hash[..16]);
        let receipt = blake3::hash(format!("{job_id}:{payload_digest}").as_bytes())
            .to_hex()
            .to_string();
        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "delegated": false,
                    "simulated": true,
                    "job_id": job_id,
                    "agent_id": agent_id,
                    "agent_registered": true,
                    "job_status": "simulated",
                    "narrowed_scopes": narrowed_scopes,
                    "receipt_digest": receipt,
                }),
            ));
        }

        let job = crate::state_persist::AgentDelegationJob {
            job_id: job_id.clone(),
            agent_id: agent_id.to_string(),
            task: task.to_string(),
            status: "accepted".to_string(),
            narrowed_scopes: narrowed_scopes.clone(),
            deadline_ms: req_deadline,
            step_budget,
            idempotency_key: idem_key,
            payload_digest,
            receipt_digest: receipt.clone(),
            worker_claim_token: None,
            result: None,
            created_at_ms: now_ms,
        };
        let j_id = job_id.clone();
        self.port
            .mutate_operational(move |ops| {
                ops.agent_jobs.insert(j_id, job);
                Ok(())
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;

        Ok((
            CognitiveStatus::Accepted,
            1,
            serde_json::json!({
                "delegated": true,
                "replayed": false,
                "job_id": job_id,
                "agent_id": agent_id,
                "agent_registered": true,
                "job_status": "accepted",
                "narrowed_scopes": narrowed_scopes,
                "deadline_ms": req_deadline,
                "step_budget": step_budget,
                "receipt_digest": receipt,
            }),
        ))
    }

    fn modality_emit_patch(
        &mut self,
        modality: &str,
        patch: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        if self.simulation {
            let entry = self.sim_buffers.entry(modality.to_string()).or_default();
            entry.push(patch.clone());
            let bytes = serde_json::to_vec(entry).unwrap_or_default();
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "modality": modality,
                    "simulated": true,
                    "patch_count": entry.len(),
                    "buffer_digest": blake3::hash(&bytes).to_hex().to_string(),
                }),
            ));
        }
        let m = modality.to_string();
        let p = patch.clone();
        let (count, digest) = self
            .port
            .mutate_operational(move |ops| {
                let entry = ops.modality_buffers.entry(m).or_default();
                if entry.len() < 1024 {
                    entry.push(p);
                }
                let bytes = serde_json::to_vec(entry).unwrap_or_default();
                Ok((entry.len(), blake3::hash(&bytes).to_hex().to_string()))
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        Ok((
            CognitiveStatus::Accepted,
            1,
            serde_json::json!({
                "modality": modality,
                "patch_count": count,
                "buffer_digest": digest,
            }),
        ))
    }

    fn modality_project(
        &self,
        modality: &str,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let ops = self
            .port
            .read_operational()
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let items = ops
            .modality_buffers
            .get(modality)
            .cloned()
            .unwrap_or_default();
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
        Ok(serde_json::json!({
            "modality": modality,
            "projected_nodes": nodes,
            "count": nodes.len(),
            "digest": blake3::hash(&bytes).to_hex().to_string(),
        }))
    }

    fn modality_clear(
        &mut self,
        modality: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({"modality": modality, "simulated": true, "cleared": 0}),
            ));
        }
        let m = modality.to_string();
        let cleared = self
            .port
            .mutate_operational(move |ops| {
                Ok(ops.modality_buffers.remove(&m).map_or(0, |v| v.len()))
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        Ok((
            CognitiveStatus::Accepted,
            u64::from(cleared > 0),
            serde_json::json!({"modality": modality, "cleared": cleared}),
        ))
    }

    fn prototype_store(
        &mut self,
        capability: &str,
        label: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(label)?;
        let raw = serde_json::to_vec(args).unwrap_or_default();
        let digest = blake3::hash(&raw).to_hex().to_string();
        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({"capability": capability, "label": label, "simulated": true, "prototype_digest": digest}),
            ));
        }
        let key = format!("{capability}:{label}");
        let rec = serde_json::json!({"digest": digest, "label": label});
        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        self.port
            .runtime_mut()
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                move |_rev, _graph, prev_ext| {
                    verifier(&grant, OperationPermission::LearningWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    ops.prototypes.insert(key, rec);
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok((Some(encoded), ()))
                },
            )
            .map_err(Self::map_kernel_err)?;
        Ok((
            CognitiveStatus::Accepted,
            1,
            serde_json::json!({"capability": capability, "label": label, "prototype_digest": digest}),
        ))
    }

    fn twin_sync(
        &mut self,
        capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let raw = serde_json::to_vec(args).unwrap_or_default();
        let digest = blake3::hash(&raw).to_hex().to_string();
        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({"capability": capability, "synced": false, "simulated": true, "twin_digest": digest}),
            ));
        }
        let k = capability.to_string();
        let val = args.clone();
        self.port
            .mutate_operational(move |ops| {
                ops.twin_state.insert(k, val);
                Ok(())
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        Ok((
            CognitiveStatus::Accepted,
            1,
            serde_json::json!({"capability": capability, "synced": true, "twin_digest": digest}),
        ))
    }
}
