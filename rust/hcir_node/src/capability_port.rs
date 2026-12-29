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
use std::sync::Arc;

use hbllm_hcir_cognition::hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    MultimodalBatch, MultimodalCycleLearner, MultimodalLearnerConfig, RawAudioStimulus,
    RawVisionStimulus,
};
use hbllm_hcir_kernel::KernelError;
use hbllm_hcir_vm::{
    validate_capability_key, validate_capability_node_type, CapabilityAuthoritySnapshot,
    CapabilityIdemRecord, CognitiveStatus, DeviceDispatchOwner, EffectIntent, ScopedCapabilityPort,
    TransportOutcome, CAP_KB_PREFIX, CAP_MEM_PREFIX, MAX_CAP_IDEM_ENTRIES,
};

use crate::auth::{require_permission, OperationPermission};
use crate::entrypoints::base64_encode;
use crate::hcir_handlers::base64_decode;
use crate::server::DeviceTransportFn;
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
    device_owner: Option<Arc<DeviceDispatchOwner>>,
    device_transport: Option<DeviceTransportFn>,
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
            device_owner: None,
            device_transport: None,
            sim_mem: BTreeMap::new(),
            sim_agents: BTreeMap::new(),
            sim_buffers: BTreeMap::new(),
        }
    }

    pub fn with_device_dispatch(
        mut self,
        owner: Arc<DeviceDispatchOwner>,
        transport: Option<DeviceTransportFn>,
    ) -> Self {
        self.device_owner = Some(owner);
        self.device_transport = transport;
        self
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

    fn idem_key_digest(idem_key: &str, scope_key: &str) -> String {
        let mut h = blake3::Hasher::new();
        h.update(scope_key.as_bytes());
        h.update(&[0u8]);
        h.update(idem_key.as_bytes());
        h.finalize().to_hex()[..16].to_string()
    }

    fn check_idem(
        ops: &WorkspaceOperationalState,
        idem_key: Option<&str>,
        scope_key: &str,
        payload_digest: &str,
        now_ms: u64,
    ) -> Result<Option<serde_json::Value>, KernelError> {
        let Some(k) = idem_key else {
            return Ok(None);
        };
        if let Some(prev) = ops.capability_idem.get(k) {
            if prev.payload_digest != payload_digest
                || (!prev.scope_key.is_empty() && prev.scope_key != scope_key)
            {
                return Err(KernelError::IdempotencyMismatch);
            }
            let window = if ops.capability_idem_window_ms > 0 {
                ops.capability_idem_window_ms
            } else {
                hbllm_hcir_vm::capability_context::DEFAULT_CAP_IDEM_WINDOW_MS
            };
            if prev.recorded_at_ms > 0 && now_ms.saturating_sub(prev.recorded_at_ms) > window {
                return Err(KernelError::Conflict);
            }
            let mut val = prev.result.clone();
            if let Some(obj) = val.as_object_mut() {
                obj.insert("replayed".to_string(), serde_json::json!(true));
            }
            return Ok(Some(val));
        }
        let d = Self::idem_key_digest(k, scope_key);
        if ops.replay_window_requires_reconciliation || ops.evicted_idem_digests.contains(&d) {
            return Err(KernelError::Conflict);
        }
        Ok(None)
    }

    fn record_idem(
        ops: &mut WorkspaceOperationalState,
        idem_key: Option<&str>,
        scope_key: &str,
        payload_digest: &str,
        revision_after: u64,
        now_ms: u64,
        result: &serde_json::Value,
    ) {
        if let Some(k) = idem_key {
            if ops.capability_idem.len() >= MAX_CAP_IDEM_ENTRIES {
                // True oldest-first FIFO eviction by recorded_seq (never lexicographic key order!).
                if let Some((evict_k, evict_seq, evict_scope)) = ops
                    .capability_idem
                    .iter()
                    .min_by_key(|(ek, rec)| (rec.recorded_seq, *ek))
                    .map(|(ek, rec)| (ek.clone(), rec.recorded_seq, rec.scope_key.clone()))
                {
                    ops.capability_idem.remove(&evict_k);
                    ops.capability_idem_floor_seq = ops.capability_idem_floor_seq.max(evict_seq);
                    if ops.evicted_idem_digests.len()
                        >= hbllm_hcir_vm::capability_context::MAX_EVICTED_IDEM_DIGESTS
                    {
                        ops.replay_window_requires_reconciliation = true;
                    } else {
                        ops.evicted_idem_digests
                            .insert(Self::idem_key_digest(&evict_k, &evict_scope));
                    }
                }
            }
            ops.capability_idem_seq = ops.capability_idem_seq.saturating_add(1);
            let seq = ops.capability_idem_seq;
            ops.capability_idem.insert(
                k.to_string(),
                CapabilityIdemRecord {
                    payload_digest: payload_digest.to_string(),
                    revision_after,
                    result: result.clone(),
                    recorded_seq: seq,
                    recorded_at_ms: now_ms,
                    scope_key: scope_key.to_string(),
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

        let scope_key = format!(
            "{}::{}::memory.store",
            grant.key().tenant_id,
            grant.key().workspace_id
        );
        let (replayed, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) = Self::check_idem(
                        &ops,
                        idem_owned.as_deref(),
                        &scope_key,
                        &digest_str,
                        now_ms,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (true, prev_res),
                        )));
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
                        &scope_key,
                        &digest_str,
                        rev_after,
                        now_ms,
                        &out,
                    );
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        (false, out),
                    )))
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

        let now_ms = self.now_ms;
        let scope_key = format!(
            "{}::{}::memory.forget",
            grant.key().tenant_id,
            grant.key().workspace_id
        );
        let (effects, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) = Self::check_idem(
                        &ops,
                        idem_owned.as_deref(),
                        &scope_key,
                        &digest_str,
                        now_ms,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (0u64, prev_res),
                        )));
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
                            &scope_key,
                            &digest_str,
                            rev_after,
                            now_ms,
                            &out,
                        );
                        let encoded = serde_json::to_string(&ops)
                            .map_err(|e| KernelError::Codec(e.to_string()))?;
                        Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                            Some(encoded),
                            (u64::from(removed), out),
                        )))
                    } else {
                        Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (0u64, out),
                        )))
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

        let scope_key = format!(
            "{}::{}::knowledge.ingest",
            grant.key().tenant_id,
            grant.key().workspace_id
        );
        let (effects, payload) = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphWrite)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if let Some(prev_res) = Self::check_idem(
                        &ops,
                        idem_owned.as_deref(),
                        &scope_key,
                        &digest_str,
                        now_ms,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (0u64, prev_res),
                        )));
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
                        &scope_key,
                        &digest_str,
                        rev_after,
                        now_ms,
                        &out,
                    );
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        ((1 + edge_count) as u64, out),
                    )))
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
        let aid = agent_id.to_string();
        let owner_c = owner.clone();
        let role_c = role.to_string();
        let scopes_c = scopes.to_vec();
        let rec = self
            .port
            .mutate_operational(move |ops| {
                let existing_gen = ops
                    .agents
                    .get(&aid)
                    .and_then(|a| a.get("generation").and_then(|g| g.as_u64()))
                    .unwrap_or(0);
                let prev_mono = ops.agent_generations.get(&aid).copied().unwrap_or(0);
                let next_gen = prev_mono.max(existing_gen).saturating_add(1);
                ops.agent_generations.insert(aid.clone(), next_gen);
                let rec = serde_json::json!({
                    "agent_id": aid,
                    "owner": owner_c,
                    "role": role_c,
                    "status": "registered",
                    "scopes": scopes_c,
                    "generation": next_gen,
                });
                ops.agents.insert(aid, rec.clone());
                Ok(rec)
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
        let aid_owned = agent_id.to_string();
        let task_owned = task.to_string();
        let is_sim = self.simulation;

        // P0.3: Perform registration, status, scope narrowing, deadline, budget, duplicate,
        // and insertion checks inside ONE atomic M1 transaction (no TOCTOU race!).
        let tx_res = self
            .port
            .mutate_operational_or_noop(move |ops| {
                let Some(agent_rec) = ops.agents.get(&aid_owned) else {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                        0u64,
                        serde_json::json!({
                            "delegated": false,
                            "agent_id": aid_owned,
                            "agent_registered": false,
                            "status": "rejected_missing_agent",
                        }),
                    ))));
                };
                if agent_rec.get("status").and_then(|v| v.as_str()) == Some("offline") {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err((
                        CognitiveStatus::UnavailableProvider,
                        format!("agent {aid_owned:?} is offline"),
                    ))));
                }
                let agent_gen = agent_rec
                    .get("generation")
                    .and_then(|g| g.as_u64())
                    .unwrap_or(1);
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
                                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                                    (
                                        CognitiveStatus::Denied,
                                        format!(
                                            "delegation scope {r:?} exceeds caller/agent grant"
                                        ),
                                    ),
                                )));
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
                            return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err((
                                CognitiveStatus::Conflict,
                                format!("delegation idempotency conflict for {ik:?}"),
                            ))));
                        }
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                            0u64,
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
                        ))));
                    }
                }

                // Deterministic job ID bound to key/payload (never wall-clock time on idempotent ops!).
                let id_basis = match idem_key.as_deref() {
                    Some(ik) => format!("{aid_owned}:idem:{ik}"),
                    None => format!("{aid_owned}:{task_owned}:{payload_digest}:{now_ms}"),
                };
                let job_hash = blake3::hash(id_basis.as_bytes()).to_hex();
                let job_id = format!("job_{}", &job_hash[..16]);
                let receipt = blake3::hash(format!("{job_id}:{payload_digest}").as_bytes())
                    .to_hex()
                    .to_string();
                if is_sim {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                        0u64,
                        serde_json::json!({
                            "delegated": false,
                            "simulated": true,
                            "job_id": job_id,
                            "agent_id": aid_owned,
                            "agent_registered": true,
                            "job_status": "simulated",
                            "narrowed_scopes": narrowed_scopes,
                            "receipt_digest": receipt,
                        }),
                    ))));
                }
                let job = crate::state_persist::AgentDelegationJob {
                    job_id: job_id.clone(),
                    agent_id: aid_owned.clone(),
                    task: task_owned,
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
                    agent_generation: agent_gen,
                    claimed_by_principal: None,
                    claim_expires_at_ms: None,
                };
                ops.agent_jobs.insert(job_id.clone(), job);
                Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok((
                    1u64,
                    serde_json::json!({
                        "delegated": true,
                        "replayed": false,
                        "job_id": job_id,
                        "agent_id": aid_owned,
                        "agent_registered": true,
                        "job_status": "accepted",
                        "narrowed_scopes": narrowed_scopes,
                        "deadline_ms": req_deadline,
                        "step_budget": step_budget,
                        "receipt_digest": receipt,
                    }),
                ))))
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let (effects, payload) = tx_res?;
        let status =
            if payload.get("status").and_then(|v| v.as_str()) == Some("rejected_missing_agent") {
                CognitiveStatus::InvalidInput
            } else {
                CognitiveStatus::Accepted
            };
        Ok((status, effects, payload))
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
        let allowed_use = args
            .get("allowed_use")
            .and_then(|v| v.as_str())
            .unwrap_or("learning")
            .to_string();
        let provenance = args
            .get("provenance")
            .and_then(|v| v.as_str())
            .unwrap_or("capability_input")
            .to_string();
        if !hbllm_hcir_cognition::is_permitted_for_learning(&allowed_use, &provenance) {
            return Err((
                CognitiveStatus::Denied,
                format!(
                    "learning denied for allowed_use={allowed_use:?}, provenance={provenance:?}"
                ),
            ));
        }

        let obs_id = args
            .get("obs_id")
            .or_else(|| args.get("event_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("cap_obs:{capability}:{label}:{}", self.now_ms));
        let source_id = args
            .get("source_id")
            .and_then(|v| v.as_str())
            .unwrap_or("cap_sensor")
            .to_string();
        let clock_domain = args
            .get("clock_domain")
            .and_then(|v| v.as_str())
            .unwrap_or("mono")
            .to_string();
        let acq_ms = args
            .get("acquisition_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(self.now_ms as i64);

        let mut batch = MultimodalBatch {
            event_id: obs_id.clone(),
            allowed_use,
            provenance,
            ..MultimodalBatch::default()
        };

        if capability == "multimodal.learn_visual" {
            let (Some(w), Some(h), Some(rgba_arr)) = (
                args.get("width").and_then(|v| v.as_u64()),
                args.get("height").and_then(|v| v.as_u64()),
                args.get("rgba").and_then(|v| v.as_array()),
            ) else {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "multimodal.learn_visual requires raw rgba, width, and height (no label-only shortcut)"
                        .into(),
                ));
            };
            let rgba: Result<Vec<u8>, _> = rgba_arr
                .iter()
                .map(|x| {
                    x.as_u64()
                        .filter(|&n| n <= 255)
                        .map(|n| n as u8)
                        .ok_or_else(|| {
                            (
                                CognitiveStatus::InvalidInput,
                                "rgba values must be 0..=255 integers".to_string(),
                            )
                        })
                })
                .collect();
            let rgba = rgba?;
            if rgba.len() != (w as usize).saturating_mul(h as usize).saturating_mul(4) {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "rgba length must equal width * height * 4".into(),
                ));
            }
            batch.vision = Some(RawVisionStimulus {
                obs_id,
                source_id,
                acquisition_ms: acq_ms,
                clock_domain,
                width: w as u32,
                height: h as u32,
                rgba,
            });
        } else {
            let Some(b64) = args
                .get("wav_base64")
                .or_else(|| args.get("audio_base64"))
                .and_then(|v| v.as_str())
            else {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "multimodal.learn_speech requires raw wav_base64 or audio_base64 (no label-only shortcut)"
                        .into(),
                ));
            };
            let wav_bytes = base64_decode(b64).map_err(|e| (CognitiveStatus::InvalidInput, e))?;
            batch.audio = Some(RawAudioStimulus {
                obs_id,
                source_id,
                acquisition_ms: acq_ms,
                clock_domain,
                wav_bytes,
            });
        }

        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "capability": capability,
                    "label": label,
                    "simulated": true,
                    "routed_through": "MultimodalCycleLearner",
                }),
            ));
        }

        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        let guard = move || verifier(&grant, OperationPermission::LearningWrite);
        let cfg = MultimodalLearnerConfig::default();
        let outcome = MultimodalCycleLearner::observe_batch_fused(
            self.port.runtime_mut(),
            &batch,
            &cfg,
            Some(&guard),
        )
        .map_err(|e| {
            if e.contains("policy_denied") {
                (CognitiveStatus::Denied, e)
            } else {
                (CognitiveStatus::InvalidInput, e)
            }
        })?;
        // P0.2: Do NOT issue a second write-only transaction into ops.prototypes (duplicate state
        // owner). MultimodalCycleLearner::observe_batch_fused already committed the graph node,
        // evidence edges, and hcir.mm.seen_events.v1 replay receipt atomically in one M1 commit.
        let authoritative = !outcome.provisional && !outcome.ambiguous;
        Ok((
            CognitiveStatus::Accepted,
            u64::from(!outcome.replayed),
            serde_json::json!({
                "capability": capability,
                "label": label,
                "concept_id": outcome.concept_id,
                "authoritative": authoritative,
                "replayed": outcome.replayed,
                "provisional": outcome.provisional,
                "ambiguous": outcome.ambiguous,
                "hypotheses": outcome.competing_hypotheses,
                "explanation": outcome.explanation,
                "routed_through": "MultimodalCycleLearner",
            }),
        ))
    }

    fn synthesize_speech(
        &mut self,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let text = if let Some(t) = args.get("text").and_then(|v| v.as_str()) {
            t.trim().to_string()
        } else if let Some(toks) = args.get("articulatory_tokens").and_then(|v| v.as_array()) {
            toks.iter()
                .filter_map(|x| x.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            String::new()
        };
        if text.is_empty() || text.len() > 512 {
            return Err((
                CognitiveStatus::InvalidInput,
                "synthesize_speech requires non-empty text or articulatory_tokens (<=512 bytes)"
                    .into(),
            ));
        }
        let sr = args
            .get("sample_rate")
            .and_then(|v| v.as_u64())
            .unwrap_or(16_000) as u32;
        let f0 = args.get("f0_hz").and_then(|v| v.as_f64()).unwrap_or(130.0) as f32;
        let dur = args
            .get("phone_duration_s")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.06) as f32;
        if !(8_000..=48_000).contains(&sr)
            || !f0.is_finite()
            || !(50.0..=500.0).contains(&f0)
            || !dur.is_finite()
            || !(0.02..=0.5).contains(&dur)
        {
            return Err((
                CognitiveStatus::InvalidInput,
                "speech synthesis parameter out of safe range".into(),
            ));
        }
        let wav = NativePerceptionCore
            .synthesize_text_wav(&text, sr, f0, dur)
            .map_err(|e| (CognitiveStatus::InvalidInput, e))?;
        Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "format": "wav",
                "sample_rate": sr,
                "bytes_len": wav.len(),
                "wav_size_bytes": wav.len(),
                "audio_wav_b64": base64_encode(&wav),
                "self_generated": true,
                "allowed_use": "self_output",
                "provenance": "self:speech_synth",
            }),
        ))
    }

    fn dispatch_motor(
        &mut self,
        capability: &str,
        op: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let Some(ref owner) = self.device_owner else {
            return Err((
                CognitiveStatus::UnavailableProvider,
                "DeviceDispatchOwner unavailable".into(),
            ));
        };
        let target = args
            .get("target")
            .or_else(|| args.get("actuator_id"))
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let simulated = self.simulation
            || args
                .get("simulated")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        if !simulated && self.device_transport.is_none() {
            return Err((
                CognitiveStatus::UnavailableProvider,
                "physical device transport unavailable (fail closed)".into(),
            ));
        }
        // P0.4: Live actions REQUIRE a stable operation_id (or idempotency_key) — never default
        // to wall-clock time!
        let op_id = if let Some(explicit) = args
            .get("operation_id")
            .or_else(|| args.get("idempotency_key"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            explicit.to_string()
        } else if simulated {
            format!("sim:{op}:{target}")
        } else {
            return Err((
                CognitiveStatus::InvalidInput,
                "live motor action requires stable operation_id or idempotency_key".into(),
            ));
        };
        self.recheck_authority(&BTreeSet::from(["motor.actuate".to_string()]))?;
        let had_prior = owner.record(&op_id).is_some();
        let part_key = self.port.workspace().partition().canonical_id();
        let pjson = serde_json::json!({
            "capability": capability,
            "op": op,
            "target": target,
            "args": args,
        })
        .to_string();
        let intent = EffectIntent {
            operation_id: op_id,
            actuator_id: target.to_string(),
            partition_key: part_key,
            principal_id: self.port.grant().key().principal_id.clone(),
            payload_digest: EffectIntent::compute_payload_digest(&pjson),
            payload_json: pjson,
            deadline_ms: self.now_ms.saturating_add(30_000),
            simulated,
        };
        let expected_post = args
            .get("expected_postcondition_digest")
            .and_then(|v| v.as_str());
        let res = if simulated {
            owner.dispatch_with_postcondition(&intent, expected_post, self.now_ms, None, &|_| {
                TransportOutcome::LostAck
            })
        } else {
            let t = self.device_transport.as_ref().unwrap();
            owner.dispatch_with_postcondition(&intent, expected_post, self.now_ms, None, &|i| t(i))
        };
        match res {
            Ok(rec) => {
                let is_unknown = matches!(rec.state, hbllm_hcir_vm::EffectLifecycleState::Unknown);
                let new_send = !simulated && !had_prior && !is_unknown;
                let delivery = if simulated {
                    "simulated"
                } else if is_unknown {
                    "unknown_outcome"
                } else if had_prior {
                    "replayed_receipt"
                } else {
                    "sent"
                };
                Ok((
                    if is_unknown {
                        CognitiveStatus::UnknownOutcome
                    } else {
                        CognitiveStatus::Accepted
                    },
                    u64::from(new_send),
                    serde_json::json!({
                        "capability": capability,
                        "action": op,
                        "target": target,
                        "simulated": simulated,
                        "replayed": had_prior,
                        "delivery": delivery,
                        "effect_record": rec,
                    }),
                ))
            }
            Err(e) => Err((CognitiveStatus::Conflict, e)),
        }
    }

    fn twin_sync(
        &mut self,
        capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let Some(source_id) = args
            .get("source_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        else {
            return Err((
                CognitiveStatus::InvalidInput,
                "twin sync requires non-empty source_id".into(),
            ));
        };
        let Some(version) = args
            .get("version")
            .and_then(|v| v.as_u64())
            .filter(|&v| v >= 1)
        else {
            return Err((
                CognitiveStatus::InvalidInput,
                "twin sync requires monotonic integer version >= 1".into(),
            ));
        };
        let Some(state_val) = args.get("state").filter(|v| v.is_object()) else {
            return Err((
                CognitiveStatus::InvalidInput,
                "twin sync requires state JSON object".into(),
            ));
        };
        let digest = hbllm_hcir_vm::capability_payload_digest(capability, state_val);

        if self.simulation {
            return Ok((
                CognitiveStatus::Accepted,
                0,
                serde_json::json!({
                    "capability": capability,
                    "source_id": source_id,
                    "version": version,
                    "synced": false,
                    "simulated": true,
                    "state_digest": digest,
                }),
            ));
        }
        let sid = source_id.to_string();
        let state_clone = state_val.clone();
        let digest_clone = digest.clone();
        let now_ms = self.now_ms;
        let outcome = self
            .port
            .mutate_operational_or_noop(move |ops| {
                if let Some(prev) = ops.twin_state.get(&sid) {
                    let prev_ver = prev.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
                    let prev_dig = prev
                        .get("state_digest")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if version < prev_ver {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err((
                            CognitiveStatus::StaleRevision,
                            format!("stale twin version {version} < {prev_ver}"),
                        ))));
                    }
                    if version == prev_ver {
                        if prev_dig != digest_clone {
                            return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err((
                                CognitiveStatus::Conflict,
                                format!("twin version {version} digest conflict"),
                            ))));
                        }
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                            true, prev_ver,
                        ))));
                    }
                    ops.twin_state.insert(
                        sid,
                        serde_json::json!({
                            "version": version,
                            "state": state_clone,
                            "state_digest": digest_clone,
                            "updated_at_ms": now_ms,
                        }),
                    );
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok((false, prev_ver))))
                } else {
                    ops.twin_state.insert(
                        sid,
                        serde_json::json!({
                            "version": version,
                            "state": state_clone,
                            "state_digest": digest_clone,
                            "updated_at_ms": now_ms,
                        }),
                    );
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok((false, 0u64))))
                }
            })
            .map_err(|e| (CognitiveStatus::Failed, e))?;
        let (replayed, prev_ver) = outcome?;
        Ok((
            CognitiveStatus::Accepted,
            u64::from(!replayed),
            serde_json::json!({
                "capability": capability,
                "source_id": source_id,
                "version": version,
                "previous_version": prev_ver,
                "synced": true,
                "replayed": replayed,
                "state_digest": digest,
            }),
        ))
    }

    fn world_predict(
        &self,
        _capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let mut alias_vals = BTreeMap::new();
        for k in [
            "action_intent",
            "action",
            "hypothesis",
            "scenario",
            "intent",
        ] {
            if let Some(s) = args
                .get(k)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                alias_vals.insert(k, s);
            }
        }
        let distinct: BTreeSet<&str> = alias_vals.values().copied().collect();
        if distinct.len() > 1 {
            return Err((
                CognitiveStatus::InvalidInput,
                format!("conflicting action aliases: {alias_vals:?}"),
            ));
        }
        let action_intent = distinct
            .into_iter()
            .next()
            .or_else(|| args.get("target").and_then(|v| v.as_str()).map(str::trim))
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                (
                    CognitiveStatus::InvalidInput,
                    "action_intent is required".into(),
                )
            })?;

        let tokens: BTreeSet<String> = action_intent
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| s.len() >= 2)
            .map(str::to_string)
            .collect();
        let req_subj = args
            .get("subject")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let req_pred = args
            .get("predicate")
            .or_else(|| args.get("relation"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let req_obj = args
            .get("object")
            .or_else(|| args.get("property"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let horizon = args
            .get("horizon")
            .or_else(|| args.get("time_interval"))
            .and_then(|v| v.as_str())
            .unwrap_or("unspecified");
        let scope = args
            .get("scope")
            .and_then(|v| v.as_str())
            .unwrap_or("workspace");
        let rev = self.port.current_revision().unwrap_or(0);
        // Reject/abstain on explicitly unsupported horizons (negative durations, unbounded, non-finite).
        if horizon != "unspecified"
            && (horizon.trim().starts_with('-')
                || horizon.eq_ignore_ascii_case("unbounded")
                || horizon.eq_ignore_ascii_case("infinite"))
        {
            return Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({
                    "prediction_id": null,
                    "action_intent": action_intent,
                    "horizon": horizon,
                    "scope": scope,
                    "predicted_outcome": null,
                    "epistemic_kind": "unsupported_horizon",
                    "abstained": true,
                    "abstention_reason": "unsupported_horizon",
                    "causal_claim": false,
                    "calibrated_forecast": false,
                    "supporting_model_revision": rev,
                    "supporting_claim_ids": [],
                    "contradicting_claim_ids": [],
                    "competing_hypotheses": [],
                }),
            ));
        }
        let initial_state: BTreeMap<String, String> = args
            .get("initial_state")
            .and_then(|v| v.as_object())
            .map(|m| {
                m.iter()
                    .map(|(k, v)| {
                        (
                            k.trim().to_lowercase(),
                            v.to_string().trim_matches('"').trim().to_lowercase(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let engine = self
            .port
            .reasoning_engine()
            .map_err(|e| (CognitiveStatus::Failed, e))?;

        // S6: Retrieve candidates lexically, filter `requires` prerequisites strictly using
        // typed exact equality (unknown/empty/substring states NEVER authorize a transition;
        // explicit `predicate: "requires"` still retrieves the requirement as a fact!), and
        // partition evidence strictly by canonical proposition key `(subject, predicate, object)`.
        type PropKey = (String, String, String);
        let mut by_prop: BTreeMap<PropKey, (usize, usize, Vec<&hbllm_hcir_cognition::ClaimEntry>)> =
            BTreeMap::new();
        for clm in engine.claims().values() {
            let s_lo = clm.subject.trim().to_lowercase();
            let p_lo = clm.predicate.trim().to_lowercase();
            let o_lo = clm.object.trim().to_lowercase();
            if req_subj.as_deref().is_some_and(|rs| rs != s_lo)
                || req_pred.as_deref().is_some_and(|rp| rp != p_lo)
                || req_obj.as_deref().is_some_and(|ro| ro != o_lo)
            {
                continue;
            }
            let claim_tokens: BTreeSet<String> = format!("{s_lo} {p_lo} {o_lo}")
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|s| s.len() >= 2)
                .map(str::to_string)
                .collect();
            let hits = tokens.intersection(&claim_tokens).count();
            if hits == 0 {
                continue;
            }
            if p_lo == "requires" && req_pred.as_deref() != Some("requires") {
                // Unknown, empty, or partial substring state (e.g. "active" vs "inactive")
                // MUST NOT satisfy a typed prerequisite!
                match initial_state.get(&s_lo) {
                    Some(cond_val) if !cond_val.is_empty() && cond_val == &o_lo => {}
                    _ => continue,
                }
            }
            let exact_typed_bonus = usize::from(req_subj.is_some())
                + usize::from(req_pred.is_some())
                + usize::from(req_obj.is_some());
            // Precision-weighted score: exact matches on compact propositions beat high-token spam.
            let extra = claim_tokens.len().saturating_sub(hits);
            let rank_key = (hits.saturating_add(exact_typed_bonus))
                .saturating_mul(100)
                .saturating_div(extra.saturating_add(1));
            let entry = by_prop
                .entry((s_lo, p_lo, o_lo))
                .or_insert((0, 0, Vec::new()));
            entry.0 = entry.0.max(rank_key);
            entry.1 = entry.1.max(hits);
            entry.2.push(clm);
        }
        let Some((winning_prop, (_, _, prop_claims))) =
            by_prop
                .into_iter()
                .max_by(|(ka, (ra, ha, _)), (kb, (rb, hb, _))| {
                    ra.cmp(rb).then_with(|| ha.cmp(hb)).then_with(|| kb.cmp(ka))
                })
        else {
            return Err((
                CognitiveStatus::UnavailableProvider,
                format!("zero_support: no supporting workspace world model for action_intent {action_intent:?}"),
            ));
        };
        let mut matched_claims = Vec::new();
        let mut pos_claim_ids = Vec::new();
        let mut contradicting_claims = Vec::new();
        let mut pos_mass = 0.0_f64;
        let mut neg_mass = 0.0_f64;
        let mut best_claim: Option<&hbllm_hcir_cognition::ClaimEntry> = None;
        for clm in &prop_claims {
            matched_claims.push(clm.claim_id.clone());
            if clm.negated {
                neg_mass += clm.epistemic_confidence.max(0.0);
                contradicting_claims.push(clm.claim_id.clone());
            } else {
                pos_mass += clm.epistemic_confidence.max(0.0);
                pos_claim_ids.push(clm.claim_id.clone());
            }
            if best_claim.is_none_or(|b| clm.epistemic_confidence > b.epistemic_confidence) {
                best_claim = Some(clm);
            }
        }
        matched_claims.sort();
        pos_claim_ids.sort();
        contradicting_claims.sort();
        let clm = best_claim.expect("winning partition non-empty");
        let total_mass = pos_mass + neg_mass;
        let contested = pos_mass > 0.0 && neg_mass > 0.0;
        let pos_prob = if total_mass > 0.0 {
            pos_mass / total_mass
        } else {
            0.5
        };
        let init_canonical = serde_json::to_string(&initial_state).unwrap_or_else(|_| "{}".into());
        let pred_id = {
            let mut h = blake3::Hasher::new();
            for part in [
                action_intent,
                &init_canonical,
                horizon,
                scope,
                &winning_prop.0,
                &winning_prop.1,
                &winning_prop.2,
            ] {
                h.update(&(part.len() as u64).to_le_bytes());
                h.update(part.as_bytes());
            }
            h.update(&rev.to_le_bytes());
            for cid in &matched_claims {
                h.update(&(cid.len() as u64).to_le_bytes());
                h.update(cid.as_bytes());
            }
            format!("pred_{}", &h.finalize().to_hex()[..12])
        };
        let mut competing_hypotheses = Vec::new();
        if contested {
            competing_hypotheses.push(serde_json::json!({
                "polarity": "positive",
                "outcome": format!("{} {} {}", winning_prop.0, winning_prop.1, winning_prop.2),
                "total_support": pos_mass,
                "share": pos_prob,
                "claim_ids": pos_claim_ids,
            }));
            competing_hypotheses.push(serde_json::json!({
                "polarity": "negative",
                "outcome": format!("{} not {} {}", winning_prop.0, winning_prop.1, winning_prop.2),
                "total_support": neg_mass,
                "share": 1.0 - pos_prob,
                "claim_ids": contradicting_claims,
            }));
        }
        let predicted_outcome = if contested {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(format!(
                "{} {}{} {}",
                clm.subject,
                if clm.negated { "not " } else { "" },
                clm.predicate,
                clm.object
            ))
        };
        let observed_at_ms = args
            .get("observed_at_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let stale = args
            .get("max_age_rev")
            .and_then(|v| v.as_u64())
            .is_some_and(|max_age| rev > max_age);
        if stale {
            return Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({
                    "prediction_id": pred_id,
                    "action_intent": action_intent,
                    "horizon": horizon,
                    "scope": scope,
                    "proposition": {
                        "subject": winning_prop.0,
                        "predicate": winning_prop.1,
                        "object": winning_prop.2,
                    },
                    "predicted_outcome": null,
                    "epistemic_kind": "stale_evidence",
                    "abstained": true,
                    "abstention_reason": "stale_evidence",
                    "causal_claim": false,
                    "calibrated_forecast": false,
                    "evidence_basis": "workspace_transition_claims",
                    "evidence_observed_at_ms": observed_at_ms,
                    "supporting_model_revision": rev,
                    "supporting_claim_ids": matched_claims,
                    "contradicting_claim_ids": contradicting_claims,
                    "competing_hypotheses": competing_hypotheses,
                }),
            ));
        }
        Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "prediction_id": pred_id,
                "action_intent": action_intent,
                "horizon": horizon,
                "scope": scope,
                "proposition": {
                    "subject": winning_prop.0,
                    "predicate": winning_prop.1,
                    "object": winning_prop.2,
                },
                "predicted_outcome": predicted_outcome,
                "confidence": if contested { pos_prob.max(1.0 - pos_prob) } else { clm.epistemic_confidence },
                "confidence_kind": if contested { "contested_support_ratio" } else { "evidence_claim_confidence" },
                "epistemic_kind": if contested { "contested" } else { "retrieved_claim" },
                "abstained": contested,
                "abstention_reason": if contested { serde_json::json!("unresolved_conflict") } else { serde_json::Value::Null },
                "causal_claim": false,
                "calibrated_forecast": false,
                "evidence_basis": "workspace_transition_claims",
                "evidence_observed_at_ms": observed_at_ms,
                "distribution": {"positive": pos_prob, "negative": 1.0 - pos_prob},
                "supporting_model_revision": rev,
                "supporting_claim_ids": matched_claims,
                "contradicting_claim_ids": contradicting_claims,
                "competing_hypotheses": competing_hypotheses,
            }),
        ))
    }

    fn plan_capability(
        &self,
        capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        const MAX_PLAN_BYTES: usize = 65_536;
        const MAX_OPS: usize = 256;
        const MAX_FRONTIER: usize = 2_048;
        const MAX_DEPTH: usize = 64;
        const MAX_EXPANDED: usize = 512;

        if serde_json::to_vec(args)
            .map(|b| b.len())
            .unwrap_or(usize::MAX)
            > MAX_PLAN_BYTES
        {
            return Err((
                CognitiveStatus::InvalidInput,
                "planning request exceeds maximum input byte limit".into(),
            ));
        }
        let budget_limit = match args.get("budget_limit") {
            None => 100u64,
            Some(v) => v.as_u64().ok_or_else(|| {
                (
                    CognitiveStatus::InvalidInput,
                    "budget_limit must be a non-negative integer".into(),
                )
            })?,
        };
        let parse_fact_set = |val: Option<&serde_json::Value>,
                              field: &str|
         -> Result<BTreeSet<String>, (CognitiveStatus, String)> {
            let Some(v) = val else {
                return Ok(BTreeSet::new());
            };
            let Some(arr) = v.as_array() else {
                return Err((
                    CognitiveStatus::InvalidInput,
                    format!("{field} must be an array of non-empty strings"),
                ));
            };
            let mut out = BTreeSet::new();
            for (i, item) in arr.iter().enumerate() {
                let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("{field}[{i}] must be a non-empty string"),
                    ));
                };
                out.insert(s.to_string());
            }
            Ok(out)
        };
        let mut satisfied = parse_fact_set(args.get("satisfied_facts"), "satisfied_facts")?;
        if let Ok(re) = self.port.reasoning_engine() {
            for c in re.claims().values().filter(|c| !c.negated) {
                satisfied.insert(format!("{}:{}", c.subject, c.object));
                satisfied.insert(c.subject.clone());
            }
        }

        if let Some(steps_val) = args.get("steps") {
            let steps: Vec<hbllm_hcir_cognition::PlanStep> =
                serde_json::from_value(steps_val.clone()).map_err(|e| {
                    (
                        CognitiveStatus::InvalidInput,
                        format!("invalid plan steps: {e}"),
                    )
                })?;
            return match hbllm_hcir_cognition::validate_and_order_plan(
                &steps,
                &satisfied,
                budget_limit,
            ) {
                Ok((order, total_cost)) => Ok((
                    CognitiveStatus::ProposalOnly,
                    0,
                    serde_json::json!({
                        "valid": true,
                        "order": order,
                        "total_cost": total_cost,
                        "step_count": order.len(),
                        "candidates": order,
                    }),
                )),
                Err(hbllm_hcir_cognition::PlanError::BudgetExceeded { total, limit }) => Err((
                    CognitiveStatus::BudgetExhausted,
                    format!("plan cost {total} exceeds budget {limit}"),
                )),
                Err(hbllm_hcir_cognition::PlanError::CycleDetected) => Err((
                    CognitiveStatus::InvalidInput,
                    "cyclic plan dependency graph detected".into(),
                )),
                Err(e) => Err((
                    CognitiveStatus::InvalidInput,
                    format!("infeasible plan: {e:?}"),
                )),
            };
        }

        // S6 / P1.1: Strict typed goal-directed minimum-cost additive operator search.
        // Rejects duplicate IDs, malformed facts/costs, and delete effects; uses stable operator
        // indices and checked arithmetic; independently simulates the returned plan!
        if let Some(goal_val) = args.get("goal") {
            let goal_facts: BTreeSet<String> = if let Some(s) = goal_val.as_str() {
                let st = s.trim();
                if st.is_empty() {
                    return Err((CognitiveStatus::InvalidInput, "goal cannot be empty".into()));
                }
                BTreeSet::from([st.to_string()])
            } else {
                let set = parse_fact_set(Some(goal_val), "goal")?;
                if set.is_empty() {
                    return Err((CognitiveStatus::InvalidInput, "goal cannot be empty".into()));
                }
                set
            };
            let Some(ops_val) = args.get("operators").and_then(|v| v.as_array()) else {
                return Err((
                    CognitiveStatus::UnavailableProvider,
                    "goal planning requires explicit operators (no solver provider configured)"
                        .into(),
                ));
            };
            if ops_val.len() > MAX_OPS {
                return Err((
                    CognitiveStatus::InvalidInput,
                    format!("operators count {} exceeds limit {MAX_OPS}", ops_val.len()),
                ));
            }
            #[derive(Clone)]
            struct Op {
                id: String,
                capability: String,
                pre: BTreeSet<String>,
                eff: BTreeSet<String>,
                cost: u64,
            }
            let mut ops = Vec::with_capacity(ops_val.len());
            let mut seen_ids = BTreeSet::new();
            for (idx, o) in ops_val.iter().enumerate() {
                if !o.is_object() {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("operators[{idx}] must be an object"),
                    ));
                }
                let (Some(id), Some(cap)) = (
                    o.get("id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    o.get("capability")
                        .or_else(|| o.get("action"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                ) else {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("operators[{idx}] requires non-empty string id and capability"),
                    ));
                };
                if !seen_ids.insert(id.to_string()) {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("duplicate operator id {id:?}"),
                    ));
                }
                if o.get("delete_effects").is_some() {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("operators[{idx}] delete_effects unsupported in additive profile"),
                    ));
                }
                let pre = parse_fact_set(
                    o.get("preconditions"),
                    &format!("operators[{idx}].preconditions"),
                )?;
                let eff = parse_fact_set(o.get("effects"), &format!("operators[{idx}].effects"))?;
                if eff
                    .iter()
                    .any(|f| f.starts_with('!') || f.to_lowercase().starts_with("not "))
                {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("operators[{idx}] negative/delete effects unsupported in additive profile"),
                    ));
                }
                let cost = match o.get("cost") {
                    None => 1u64,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        (
                            CognitiveStatus::InvalidInput,
                            format!("operators[{idx}].cost must be a non-negative u64 integer"),
                        )
                    })?,
                };
                ops.push(Op {
                    id: id.to_string(),
                    capability: cap.to_string(),
                    pre,
                    eff,
                    cost,
                });
            }

            #[derive(Eq, PartialEq)]
            struct SearchNode {
                cost: u64,
                path_ids: Vec<String>,
                path_idx: Vec<usize>,
                facts: BTreeSet<String>,
            }
            impl Ord for SearchNode {
                fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                    other
                        .cost
                        .cmp(&self.cost)
                        .then_with(|| other.path_ids.cmp(&self.path_ids))
                }
            }
            impl PartialOrd for SearchNode {
                fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                    Some(self.cmp(other))
                }
            }

            let mut frontier = std::collections::BinaryHeap::new();
            let mut visited: BTreeSet<BTreeSet<String>> = BTreeSet::new();
            let mut saw_over_budget = false;
            let mut hit_search_limit = false;
            frontier.push(SearchNode {
                cost: 0,
                path_ids: Vec::new(),
                path_idx: Vec::new(),
                facts: satisfied.clone(),
            });
            let mut expanded = 0usize;
            while let Some(cur) = frontier.pop() {
                if goal_facts.is_subset(&cur.facts) {
                    // Independent forward simulation of the returned plan from initial facts.
                    let mut sim_facts = satisfied.clone();
                    let mut sim_cost = 0u64;
                    let mut steps_json = Vec::with_capacity(cur.path_idx.len());
                    for &oi in &cur.path_idx {
                        let op = &ops[oi];
                        if !op.pre.is_subset(&sim_facts) {
                            return Err((
                                CognitiveStatus::Failed,
                                format!(
                                    "planner simulation failed prerequisite check for {}",
                                    op.id
                                ),
                            ));
                        }
                        sim_cost = sim_cost.checked_add(op.cost).ok_or_else(|| {
                            (CognitiveStatus::InvalidInput, "plan cost overflow".into())
                        })?;
                        sim_facts.extend(op.eff.iter().cloned());
                        steps_json.push(serde_json::json!({
                            "id": op.id,
                            "capability": op.capability,
                            "cost": op.cost,
                        }));
                    }
                    if sim_cost != cur.cost || !goal_facts.is_subset(&sim_facts) {
                        return Err((
                            CognitiveStatus::Failed,
                            "planner simulation mismatch on cost or goal satisfaction".into(),
                        ));
                    }
                    return Ok((
                        CognitiveStatus::ProposalOnly,
                        0,
                        serde_json::json!({
                            "valid": true,
                            "solved_from_goal": true,
                            "simulated_verified": true,
                            "order": cur.path_ids,
                            "steps": steps_json,
                            "total_cost": sim_cost,
                            "expanded_states": expanded,
                            "candidates": cur.path_ids,
                        }),
                    ));
                }
                if !visited.insert(cur.facts.clone()) {
                    continue;
                }
                expanded += 1;
                if expanded > MAX_EXPANDED {
                    hit_search_limit = true;
                    break;
                }
                if cur.path_idx.len() >= MAX_DEPTH {
                    hit_search_limit = true;
                    continue;
                }
                for (oi, op) in ops.iter().enumerate() {
                    if op.pre.is_subset(&cur.facts) && !op.eff.is_subset(&cur.facts) {
                        let Some(next_cost) = cur.cost.checked_add(op.cost) else {
                            return Err((
                                CognitiveStatus::InvalidInput,
                                format!("plan cost overflow adding operator {:?}", op.id),
                            ));
                        };
                        if next_cost > budget_limit {
                            saw_over_budget = true;
                            continue;
                        }
                        if frontier.len() >= MAX_FRONTIER {
                            hit_search_limit = true;
                            break;
                        }
                        let mut next_facts = cur.facts.clone();
                        next_facts.extend(op.eff.iter().cloned());
                        let mut next_ids = cur.path_ids.clone();
                        next_ids.push(op.id.clone());
                        let mut next_idx = cur.path_idx.clone();
                        next_idx.push(oi);
                        frontier.push(SearchNode {
                            cost: next_cost,
                            path_ids: next_ids,
                            path_idx: next_idx,
                            facts: next_facts,
                        });
                    }
                }
                if hit_search_limit {
                    break;
                }
            }
            return if hit_search_limit {
                Ok((
                    CognitiveStatus::BudgetExhausted,
                    0,
                    serde_json::json!({
                        "valid": false,
                        "candidates": [],
                        "reason": "search_limit_exceeded",
                        "expanded_states": expanded,
                    }),
                ))
            } else if saw_over_budget {
                Err((
                    CognitiveStatus::BudgetExhausted,
                    format!("goal unreachable within budget {budget_limit}"),
                ))
            } else {
                Ok((
                    CognitiveStatus::ProposalOnly,
                    0,
                    serde_json::json!({
                        "valid": false,
                        "candidates": [],
                        "reason": "no_feasible_plan",
                        "expanded_states": expanded,
                    }),
                ))
            };
        }

        if capability == "planning.generate_candidates" {
            let mut steps = Vec::new();
            if let Some(cands) = args.get("candidate_actions").and_then(|v| v.as_array()) {
                for (i, c) in cands.iter().enumerate() {
                    let Some(cap) = c
                        .get("capability")
                        .or_else(|| c.get("action_type"))
                        .or_else(|| c.get("intent"))
                        .and_then(|v| v.as_str())
                        .or_else(|| c.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                    else {
                        return Err((
                            CognitiveStatus::InvalidInput,
                            format!(
                                "candidate_actions[{i}] missing non-empty capability/action_type"
                            ),
                        ));
                    };
                    let id = c
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("cand_{i}"));
                    let depends_on = c
                        .get("depends_on")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let preconditions = c
                        .get("preconditions")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    let cost = c.get("cost").and_then(|v| v.as_u64()).unwrap_or(1);
                    steps.push(hbllm_hcir_cognition::PlanStep {
                        id,
                        capability: cap,
                        depends_on,
                        preconditions,
                        cost,
                    });
                }
            }
            if steps.is_empty() {
                if args.get("allow_default_schemas").and_then(|v| v.as_bool()) == Some(true) {
                    for (i, act) in ["OBSERVE", "QUERY", "EXECUTE"].iter().enumerate() {
                        steps.push(hbllm_hcir_cognition::PlanStep {
                            id: format!("def_{i}"),
                            capability: (*act).to_string(),
                            depends_on: Vec::new(),
                            preconditions: Vec::new(),
                            cost: 1,
                        });
                    }
                } else {
                    return Ok((
                        CognitiveStatus::ProposalOnly,
                        0,
                        serde_json::json!({
                            "candidates": [],
                            "reason": "no_feasible_candidates",
                        }),
                    ));
                }
            }
            let (order, total_cost) =
                hbllm_hcir_cognition::validate_and_order_plan(&steps, &satisfied, budget_limit)
                    .map_err(|e| match e {
                        hbllm_hcir_cognition::PlanError::BudgetExceeded { total, limit } => (
                            CognitiveStatus::BudgetExhausted,
                            format!("plan cost {total} exceeds budget {limit}"),
                        ),
                        hbllm_hcir_cognition::PlanError::CycleDetected => (
                            CognitiveStatus::InvalidInput,
                            "cyclic plan dependency graph detected".into(),
                        ),
                        other => (
                            CognitiveStatus::InvalidInput,
                            format!("infeasible plan: {other:?}"),
                        ),
                    })?;
            return Ok((
                CognitiveStatus::ProposalOnly,
                0,
                serde_json::json!({
                    "candidates": order,
                    "candidates_generated": order.len(),
                    "total_cost": total_cost,
                    "valid": true,
                }),
            ));
        }

        let cost = args.get("cost").and_then(|v| v.as_u64()).unwrap_or(0);
        if cost > budget_limit {
            return Err((
                CognitiveStatus::BudgetExhausted,
                format!("plan cost {cost} exceeds budget {budget_limit}"),
            ));
        }
        Ok((
            CognitiveStatus::ProposalOnly,
            0,
            serde_json::json!({"valid": true, "cost": cost}),
        ))
    }

    fn multimodal_dialogue(
        &mut self,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let rv = self.port.read_view();
        let text_raw = args.get("text").and_then(|v| v.as_str()).map(str::trim);
        let text_present = text_raw.is_some_and(|s| !s.is_empty());
        let audio_silence = args.get("audio_silence").and_then(|v| v.as_bool()) == Some(true);
        let audio_b64 = args
            .get("audio_base64")
            .or_else(|| args.get("wav_base64"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let audio_ref = args
            .get("audio_ref")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let scene_ref = args
            .get("scene_ref")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let sensor_ref = args
            .get("sensor_ref")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let session_ref = args
            .get("session_ref")
            .or_else(|| args.get("session_id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let context_hint = args.get("context_hint").and_then(|v| v.as_str());
        let action_intent = args.get("action_intent").cloned();

        let audio_present = audio_b64.is_some() || audio_ref.is_some() || audio_silence;
        let scene_present = scene_ref.is_some();
        let sensor_present = sensor_ref.is_some();
        let session_present = session_ref.is_some();
        if !(text_present || audio_present || scene_present || sensor_present || session_present) {
            return Err((
                CognitiveStatus::InvalidInput,
                "multimodal.dialogue requires at least one non-empty modality or session reference"
                    .into(),
            ));
        }
        let cfg = MultimodalLearnerConfig::default();
        let mut supporting_obs: BTreeSet<String> = BTreeSet::new();
        let mut matched_concepts: Vec<String> = Vec::new();
        let mut ambiguities: Vec<String> = Vec::new();
        let mut answers: Vec<String> = Vec::new();
        let mut best_uncertainty = 1.0_f64;

        // 1. Audio waveform grounding (distinguish explicit silence from absent modality!).
        if let Some(b64) = audio_b64 {
            let wav = base64_decode(b64).map_err(|e| (CognitiveStatus::InvalidInput, e))?;
            if let Ok(pred) =
                MultimodalCycleLearner::query_audio_only(&rv, "vm-mm-audio", &wav, &cfg)
            {
                if let Some(cid) = pred.concept_id {
                    let unc = (1.0 - pred.confidence).clamp(0.0, 1.0);
                    best_uncertainty = best_uncertainty.min(unc);
                    supporting_obs.extend(pred.evidence_obs_ids);
                    let label = if pred.names.is_empty() {
                        cid.clone()
                    } else {
                        pred.names.join(", ")
                    };
                    answers.push(format!("{cid} ({label})"));
                    matched_concepts.push(cid);
                } else if !pred.ambiguous_candidates.is_empty() {
                    ambiguities.extend(pred.ambiguous_candidates);
                }
            }
        }

        // 2. Text grounding via the exact same Unicode + active-concept + claim path as HTTP.
        if let Some(txt) = text_raw.filter(|s| !s.is_empty()) {
            let ir = hbllm_hcir_codec::lower_to_meaning_ir(txt, None);
            let mut toks: BTreeSet<String> = ir
                .tokens
                .iter()
                .filter(|t| t.is_word)
                .map(|t| t.normalized.clone())
                .collect();
            // Also try whole trimmed surface for multi-token/exact names.
            toks.insert(txt.to_string());
            if let Ok(re) = hbllm_hcir_cognition::hydrate_reasoning_engine(&rv) {
                let contras = re.detect_contradictions();
                for clm in re.claims().values() {
                    let hit = [
                        clm.subject.as_str(),
                        clm.predicate.as_str(),
                        clm.object.as_str(),
                    ]
                    .iter()
                    .any(|f| {
                        f.split(|c: char| !c.is_alphanumeric())
                            .filter(|t| !t.is_empty())
                            .any(|t| toks.contains(&t.to_lowercase()))
                    });
                    if hit {
                        let is_contra = contras.iter().any(|p| {
                            p.positive_claim_id == clm.claim_id
                                || p.negative_claim_id == clm.claim_id
                        });
                        let unc = if is_contra {
                            1.0
                        } else {
                            (1.0 - clm.epistemic_confidence).clamp(0.0, 1.0)
                        };
                        best_uncertainty = best_uncertainty.min(unc);
                        supporting_obs.insert(clm.source_id.clone());
                        answers.push(format!("{} {} {}", clm.subject, clm.predicate, clm.object));
                    }
                }
            }
            for tok in &toks {
                if let Ok(pred) =
                    MultimodalCycleLearner::query_text_only(&rv, "vm-mm-text", tok, context_hint)
                {
                    if let Some(cid) = pred.concept_id {
                        let unc = (1.0 - pred.confidence).clamp(0.0, 1.0);
                        best_uncertainty = best_uncertainty.min(unc);
                        supporting_obs.extend(pred.evidence_obs_ids);
                        let label = if pred.names.is_empty() {
                            tok.clone()
                        } else {
                            pred.names.join(", ")
                        };
                        answers.push(format!("{cid} ({label})"));
                        if !matched_concepts.contains(&cid) {
                            matched_concepts.push(cid);
                        }
                    } else if !pred.ambiguous_candidates.is_empty() {
                        ambiguities.extend(pred.ambiguous_candidates);
                    }
                }
            }
        }

        // 3. Explicit scene / sensor observation references must resolve to active observations.
        if let Ok(snap) = rv.snapshot() {
            for r in [audio_ref, scene_ref, sensor_ref].into_iter().flatten() {
                if let Some(n) = snap.get_node(r) {
                    if n.lifecycle == hbllm_hcir_cognition::VALIDITY_ACTIVE {
                        supporting_obs.insert(r.to_string());
                    }
                }
            }
        }

        let (status, answer, clarification) = if !answers.is_empty() && ambiguities.is_empty() {
            ("answered", answers.join("; "), serde_json::Value::Null)
        } else if !ambiguities.is_empty() {
            ambiguities.sort();
            ambiguities.dedup();
            (
                "clarification_required",
                "Ambiguous reference; clarification required.".to_string(),
                serde_json::json!({
                    "reason": "ambiguous_candidates",
                    "candidates": ambiguities,
                }),
            )
        } else {
            (
                "insufficient_evidence",
                "Insufficient grounded evidence to answer.".to_string(),
                serde_json::json!({
                    "reason": "no_active_matching_observation_or_claim",
                }),
            )
        };

        Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({
                "status": status,
                "answer": answer,
                "clarification": clarification,
                "concept_id": matched_concepts.first().cloned(),
                "matched_concepts": matched_concepts,
                "supporting_observations": supporting_obs.into_iter().collect::<Vec<_>>(),
                "uncertainty": best_uncertainty,
                "action_intent": action_intent.unwrap_or(serde_json::Value::Null),
                "committed_effects": 0,
                "modalities_present": {
                    "text": text_present,
                    "audio": audio_present,
                    "scene": scene_present,
                    "sensor": sensor_present,
                    "session": session_present,
                },
                "audio_silence": audio_silence,
                "diagnostics": {
                    "service": "shared_multimodal_grounding",
                    "simulation": self.simulation,
                    "utterance_digest": text_raw.map(|t| blake3::hash(t.as_bytes()).to_hex().to_string()),
                }
            }),
        ))
    }

    fn record_curiosity_receipt(
        &mut self,
        question_id: &str,
        receipt_id: &str,
    ) -> Result<bool, (CognitiveStatus, String)> {
        let idem_key = format!("curiosity::{question_id}::{receipt_id}");
        if self.simulation {
            return Ok(!self.sim_mem.contains_key(&idem_key));
        }
        let grant = self.port.grant().clone();
        let verifier = self.port.auth_verifier();
        let scope_key = format!(
            "{}::{}::multimodal.resolve_curiosity",
            grant.key().tenant_id,
            grant.key().workspace_id
        );
        let digest = blake3::hash(idem_key.as_bytes()).to_hex().to_string();
        let now_ms = self.now_ms;
        let fresh = self
            .port
            .runtime_mut()
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                move |base_rev, _graph, prev_ext| {
                    verifier(&grant, OperationPermission::GraphRead)?;
                    let mut ops = Self::decode_ops(prev_ext)?;
                    if ops.capability_idem.contains_key(&idem_key) {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None, false,
                        )));
                    }
                    let res = serde_json::json!({"recorded": true});
                    Self::record_idem(
                        &mut ops,
                        Some(&idem_key),
                        &scope_key,
                        &digest,
                        base_rev.saturating_add(1),
                        now_ms,
                        &res,
                    );
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((Some(encoded), true)))
                },
            )
            .map_err(Self::map_kernel_err)?;
        Ok(fresh)
    }

    fn workspace_observations(&self) -> Result<Vec<serde_json::Value>, (CognitiveStatus, String)> {
        let snap = self
            .port
            .read_view()
            .snapshot()
            .map_err(Self::map_kernel_err)?;
        let mut out = Vec::new();
        for node in snap.nodes.values() {
            if node.node_type == hbllm_hcir_cognition::NODE_TYPE_OBSERVATION
                && node.lifecycle == hbllm_hcir_cognition::VALIDITY_ACTIVE
            {
                if let Ok(rec) = hbllm_hcir_cognition::node_to_observation(node) {
                    out.push(serde_json::json!({
                        "obs_id": rec.obs_id,
                        "source_id": rec.source_id,
                        "modality": rec.modality,
                        "timestamp_ms": rec.acquisition_ms,
                        "clock_domain": rec.clock_domain,
                        "allowed_use": rec.allowed_use,
                    }));
                }
            }
        }
        Ok(out)
    }
}
