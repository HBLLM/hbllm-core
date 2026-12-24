//! Scoped workspace authority boundary (G13, G14, G15, G16).
//!
//! - Constructors for `Partition`, `GrantEpoch`, `WorkspaceHandle`, `ReadView`,
//!   and `CommitPort` are private to this module so external callers cannot
//!   forge grants or bypass authorization.
//! - `ReadView` exposes only read operations (compile-time write denial).
//! - Revoking and regranting increments `GrantEpoch`, so old handles remain
//!   permanently denied.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::publication::{
    DerivedWorkTicket, ProjectionKind, PublicationLedger, PublishOutcome, TicketOperation,
};

static NEXT_HOST_ID: AtomicU64 = AtomicU64::new(1);

/// Opaque server-verified partition key. Never constructed by cognitive code.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct Partition {
    tenant_id: String,
    workspace_id: String,
    principal_id: String,
}

impl Partition {
    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
    }

    pub fn principal_id(&self) -> &str {
        &self.principal_id
    }

    /// Unambiguous, injective length-framed composite identity (item 1).
    /// Prevents delimiter collisions such as `("a::b", "c", "d")` vs `("a", "b::c", "d")`.
    pub fn canonical_id(&self) -> String {
        format!(
            "{}:{}{}:{}{}:{}",
            self.tenant_id.len(),
            self.tenant_id,
            self.workspace_id.len(),
            self.workspace_id,
            self.principal_id.len(),
            self.principal_id
        )
    }

    /// Parse a legacy `"tenant::workspace::principal"` string into a typed `Partition`.
    /// Rejects ambiguous strings (fewer or more than 3 segments, or empty segments)
    /// with `KernelError::Conflict` (G18 / Session 11 item 9).
    pub fn from_legacy_delimited(raw: &str) -> Result<Self, KernelError> {
        let parts: Vec<&str> = raw.split("::").collect();
        if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
            return Err(KernelError::Conflict);
        }
        Ok(Self {
            tenant_id: parts[0].to_string(),
            workspace_id: parts[1].to_string(),
            principal_id: parts[2].to_string(),
        })
    }
}

/// Monotonic grant epoch. Never wraps or resets on regrant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct GrantEpoch(u64);

impl GrantEpoch {
    pub fn value(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelError {
    Denied,
    StaleRevision,
    Conflict,
    UnsupportedSchema(String),
    InvalidRoles,
    Superseded,
    Exhausted,
    ReplayCapacityExceeded,
    IdempotencyMismatch,
    ReceiptKindMismatch,
    InvalidReceipt(String),
    UnsupportedReceiptVersion(u32),
    DirtyLocalState,
    Cancelled,
    Io(String),
    Codec(String),
    /// Post-rename directory sync failed or commit durability is uncertain.
    /// Callers MUST NOT blindly roll back in-memory state; fence until safe reopen.
    UncertainCommit(String),
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

/// Disjoint typed node owner (`M1-19-05`).
/// A real document named `"__standalone__"` is `NodeOwner::Document("__standalone__")`,
/// completely disjoint from `NodeOwner::Standalone`.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id")]
pub enum NodeOwner {
    Standalone,
    Document(String),
}

/// Exact per-source contribution to a graph node (`M1-19-06`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodeContribution {
    pub node_type: String,
    pub lifecycle: String,
    pub properties: BTreeMap<String, String>,
    pub created_at_bits: u64,
}

impl NodeContribution {
    fn from_node(node: &FastNode) -> Self {
        Self {
            node_type: node.node_type.clone(),
            lifecycle: node.lifecycle.clone(),
            properties: node.properties.clone().into_iter().collect(),
            created_at_bits: node.created_at.to_bits(),
        }
    }
}

/// Reserved prefix forbidden on ordinary `optional_extensions` (`B02`, `R29-03`).
pub const RESERVED_REPLAY_EXT_PREFIX: &str = "turn_receipt:";

/// Current version of the kernel-owned replay receipt envelope (`R29-03`).
pub const RECEIPT_SCHEMA_VERSION: u32 = 1;

/// Recognized modern receipt kinds validated strictly by the kernel (`R30-05`).
pub const VM_TURN_RECEIPT_KIND: &str = "vm_turn";
pub const INTEGRATED_TURN_RECEIPT_KIND: &str = "integrated_turn";

/// Returns `true` for recognized modern receipt kind identifiers (`R30-05`).
pub fn is_recognized_receipt_kind(kind: &str) -> bool {
    matches!(kind, VM_TURN_RECEIPT_KIND | INTEGRATED_TURN_RECEIPT_KIND)
}

fn default_receipt_schema_version() -> u32 {
    RECEIPT_SCHEMA_VERSION
}

/// Validate all required structural fields of a `vm_turn` response JSON object (`R30-05`).
fn validate_vm_turn_json_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    expected_key: &str,
    expected_payload_digest: &str,
    expected_revision: u64,
    allow_integrated_parent: bool,
) -> Result<(), KernelError> {
    if !allow_integrated_parent
        && (obj.contains_key("integrated_digest") || obj.contains_key("turn"))
    {
        return Err(KernelError::InvalidReceipt(
            "integrated receipt payload presented as vm_turn".to_string(),
        ));
    }
    let ek = obj
        .get("idempotency_key")
        .and_then(|v| v.as_str())
        .ok_or_else(|| KernelError::InvalidReceipt("missing idempotency_key string".to_string()))?;
    if ek != expected_key {
        return Err(KernelError::InvalidReceipt(
            "embedded idempotency_key mismatch".to_string(),
        ));
    }
    let ed = obj
        .get("payload_digest")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| KernelError::InvalidReceipt("missing payload_digest string".to_string()))?;
    if ed != expected_payload_digest {
        return Err(KernelError::InvalidReceipt(
            "embedded payload_digest mismatch".to_string(),
        ));
    }
    let er = obj
        .get("revision_after")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| KernelError::InvalidReceipt("missing revision_after u64".to_string()))?;
    if er != expected_revision {
        return Err(KernelError::InvalidReceipt(format!(
            "embedded revision_after {er} does not match record revision {expected_revision}"
        )));
    }
    if !obj.get("meaning").is_some_and(|v| v.is_object()) {
        return Err(KernelError::InvalidReceipt(
            "missing meaning object".to_string(),
        ));
    }
    if obj
        .get("retrieved_node_count")
        .and_then(|v| v.as_u64())
        .is_none()
    {
        return Err(KernelError::InvalidReceipt(
            "missing retrieved_node_count u64".to_string(),
        ));
    }
    if obj
        .get("memory_committed")
        .and_then(|v| v.as_bool())
        .is_none()
    {
        return Err(KernelError::InvalidReceipt(
            "missing memory_committed bool".to_string(),
        ));
    }
    if obj
        .get("sensor_recorded")
        .and_then(|v| v.as_bool())
        .is_none()
    {
        return Err(KernelError::InvalidReceipt(
            "missing sensor_recorded bool".to_string(),
        ));
    }
    if obj
        .get("action_status")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .is_none()
    {
        return Err(KernelError::InvalidReceipt(
            "missing action_status string".to_string(),
        ));
    }
    if obj
        .get("receipt_digest")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .is_none()
    {
        return Err(KernelError::InvalidReceipt(
            "missing receipt_digest string".to_string(),
        ));
    }
    if obj.get("replayed").and_then(|v| v.as_bool()).is_none() {
        return Err(KernelError::InvalidReceipt(
            "missing replayed bool".to_string(),
        ));
    }
    Ok(())
}

/// Infer the modern `receipt_kind` strictly from a validated historical response JSON object
/// without fabricating any missing fields (`R30-01`, `R30-02`).
pub fn infer_historical_receipt_kind(response_json: &str) -> Result<&'static str, KernelError> {
    let parsed: serde_json::Value = serde_json::from_str(response_json).map_err(|e| {
        KernelError::UnsupportedSchema(format!("historical receipt invalid JSON: {e}"))
    })?;
    let obj = parsed.as_object().ok_or_else(|| {
        KernelError::UnsupportedSchema("historical receipt payload must be a JSON object".into())
    })?;
    if obj.get("turn").is_some_and(|v| v.is_object())
        && obj
            .get("integrated_digest")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
    {
        return Ok(INTEGRATED_TURN_RECEIPT_KIND);
    }
    if obj.get("meaning").is_some_and(|v| v.is_object())
        && obj
            .get("receipt_digest")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        && obj.get("action_status").and_then(|v| v.as_str()).is_some()
        && !obj.contains_key("integrated_digest")
        && !obj.contains_key("turn")
    {
        return Ok(VM_TURN_RECEIPT_KIND);
    }
    Err(KernelError::UnsupportedSchema(
        "historical receipt lacks complete vm_turn or integrated_turn structure".into(),
    ))
}

/// Centralized extension key validation forbidding reserved replay prefixes (`R29-03`).
pub fn validate_extension_key(key: &str) -> Result<(), KernelError> {
    if key.starts_with(RESERVED_REPLAY_EXT_PREFIX) {
        return Err(KernelError::Denied);
    }
    Ok(())
}

/// Explicit bounded retention limit for kernel-owned durable replay records (`R29-08`).
/// Never silently evicts records (which could allow duplicate execution); returns
/// `Err(KernelError::ReplayCapacityExceeded)` when full.
pub const MAX_REPLAY_RECORDS: usize = 10_000;

/// Compute canonical BLAKE3 integrity digest of a receipt response payload.
pub fn compute_response_digest(response_json: &str) -> String {
    blake3::hash(response_json.as_bytes()).to_hex().to_string()
}

/// Kernel-controlled, versioned, partition-bound replay receipt envelope (`R29-03`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DurableReplayRecord {
    #[serde(default = "default_receipt_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub receipt_kind: String,
    pub idempotency_key: String,
    pub owner_partition: Partition,
    pub payload_digest: String,
    pub response_json: String,
    #[serde(default)]
    pub response_digest: String,
    pub revision_after: u64,
}

impl DurableReplayRecord {
    /// Construct and validate a new versioned replay receipt envelope (`R29-03`).
    pub fn new_validated(
        receipt_kind: impl Into<String>,
        idempotency_key: impl Into<String>,
        owner_partition: Partition,
        payload_digest: impl Into<String>,
        response_json: impl Into<String>,
        revision_after: u64,
    ) -> Result<Self, KernelError> {
        let key = idempotency_key.into();
        let kind = receipt_kind.into();
        let digest = payload_digest.into();
        let resp = response_json.into();
        let resp_digest = compute_response_digest(&resp);
        let rec = Self {
            schema_version: RECEIPT_SCHEMA_VERSION,
            receipt_kind: kind,
            idempotency_key: key.clone(),
            owner_partition: owner_partition.clone(),
            payload_digest: digest,
            response_json: resp,
            response_digest: resp_digest,
            revision_after,
        };
        rec.validate(&key, &owner_partition, revision_after)?;
        Ok(rec)
    }

    /// Strictly validate schema version, recognized receipt kind, ownership,
    /// key/payload/response integrity digests, JSON object shape, kind-specific
    /// required fields, embedded identities/revision, and revision monotonicity (`R30-05`).
    pub fn validate(
        &self,
        expected_map_key: &str,
        expected_partition: &Partition,
        snapshot_revision: u64,
    ) -> Result<(), KernelError> {
        if self.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(KernelError::UnsupportedReceiptVersion(self.schema_version));
        }
        if self.owner_partition != *expected_partition {
            return Err(KernelError::Denied);
        }
        if expected_map_key.is_empty()
            || self.idempotency_key != expected_map_key
            || self.payload_digest.is_empty()
            || self.receipt_kind.is_empty()
        {
            return Err(KernelError::InvalidReceipt(
                "missing or mismatched key/kind/payload_digest".to_string(),
            ));
        }
        if !is_recognized_receipt_kind(&self.receipt_kind) {
            return Err(KernelError::InvalidReceipt(format!(
                "unrecognized receipt_kind: {:?}",
                self.receipt_kind
            )));
        }
        if self.revision_after > snapshot_revision {
            return Err(KernelError::InvalidReceipt(format!(
                "record revision {} exceeds snapshot revision {}",
                self.revision_after, snapshot_revision
            )));
        }
        if self.response_digest.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "missing response_digest".to_string(),
            ));
        }
        let computed = compute_response_digest(&self.response_json);
        if self.response_digest != computed {
            return Err(KernelError::InvalidReceipt(
                "response_digest mismatch".to_string(),
            ));
        }
        let parsed: serde_json::Value = serde_json::from_str(&self.response_json)
            .map_err(|e| KernelError::InvalidReceipt(format!("invalid response JSON: {e}")))?;
        let obj = parsed.as_object().ok_or_else(|| {
            KernelError::InvalidReceipt("response_json must be a JSON object".to_string())
        })?;
        match self.receipt_kind.as_str() {
            VM_TURN_RECEIPT_KIND => {
                validate_vm_turn_json_object(
                    obj,
                    &self.idempotency_key,
                    &self.payload_digest,
                    self.revision_after,
                    false,
                )?;
            }
            INTEGRATED_TURN_RECEIPT_KIND => {
                let turn_obj = obj.get("turn").and_then(|v| v.as_object()).ok_or_else(|| {
                    KernelError::InvalidReceipt("integrated_turn missing turn object".to_string())
                })?;
                validate_vm_turn_json_object(
                    turn_obj,
                    &self.idempotency_key,
                    &self.payload_digest,
                    self.revision_after,
                    true,
                )?;
                if obj
                    .get("integrated_digest")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .is_none()
                {
                    return Err(KernelError::InvalidReceipt(
                        "integrated_turn missing integrated_digest string".to_string(),
                    ));
                }
                if !obj.get("plan_order").is_some_and(|v| v.is_array()) {
                    return Err(KernelError::InvalidReceipt(
                        "integrated_turn missing plan_order array".to_string(),
                    ));
                }
                if obj
                    .get("plan_total_cost")
                    .and_then(|v| v.as_u64())
                    .is_none()
                {
                    return Err(KernelError::InvalidReceipt(
                        "integrated_turn missing plan_total_cost u64".to_string(),
                    ));
                }
                match obj.get("snn_spike_count") {
                    Some(serde_json::Value::Null) => {}
                    Some(v) if v.as_u64().is_some() => {}
                    _ => {
                        return Err(KernelError::InvalidReceipt(
                            "integrated_turn missing/invalid snn_spike_count".to_string(),
                        ));
                    }
                }
                match obj.get("fuzzy_combined_grade") {
                    Some(serde_json::Value::Null) => {}
                    Some(v) if v.as_f64().is_some_and(f64::is_finite) => {}
                    _ => {
                        return Err(KernelError::InvalidReceipt(
                            "integrated_turn missing/invalid fuzzy_combined_grade".to_string(),
                        ));
                    }
                }
            }
            other => {
                return Err(KernelError::InvalidReceipt(format!(
                    "unrecognized receipt_kind: {other:?}"
                )));
            }
        }
        Ok(())
    }
}

/// Single authoritative per-workspace state owned inside `Host`'s mutex.
/// Graph, transaction position, publication ledger (generations, pending work,
/// visible projections, tombstones), node ownership/contributions, kernel-owned
/// durable replay records, isolated volatile replay records (`R29-01`), and
/// schema extensions always move together under ONE transaction boundary.
#[derive(Clone, Default)]
pub(crate) struct PartitionState {
    pub(crate) graph: GraphState,
    pub(crate) tx_revision: u64,
    pub(crate) publication: PublicationLedger,
    pub(crate) optional_extensions: BTreeMap<String, String>,
    pub(crate) required_features: BTreeSet<String>,
    /// Disjoint typed owners for each node ID (`M1-19-05`).
    pub(crate) node_owners: BTreeMap<String, BTreeSet<NodeOwner>>,
    /// Per-source node contributions for deterministic re-materialization (`M1-19-06`).
    pub(crate) node_contributions: BTreeMap<String, BTreeMap<NodeOwner, NodeContribution>>,
    /// Kernel-owned **durable** replay records (written ONLY via `WorkspaceRuntime::execute_durable_turn`).
    pub(crate) replay_records: BTreeMap<String, DurableReplayRecord>,
    /// Isolated **volatile** replay records (written by in-memory `CommitPort::commit_turn_atomic`;
    /// NEVER persisted as durable authority, `R29-01`).
    pub(crate) volatile_replay_records: BTreeMap<String, DurableReplayRecord>,
}

impl PartitionState {
    pub(crate) fn record_contribution(&mut self, node: FastNode, owner: NodeOwner) {
        let node_id = node.id.clone();
        let contrib = NodeContribution::from_node(&node);
        self.node_owners
            .entry(node_id.clone())
            .or_default()
            .insert(owner.clone());
        self.node_contributions
            .entry(node_id.clone())
            .or_default()
            .insert(owner, contrib);
        self.rematerialize_node(&node_id);
    }

    pub(crate) fn remove_document_contributions(&mut self, doc_id: &str) {
        let target_owner = NodeOwner::Document(doc_id.to_string());
        let mut to_remove = Vec::new();
        let mut to_remat = Vec::new();
        let node_ids: Vec<String> = self
            .node_owners
            .keys()
            .cloned()
            .chain(self.node_contributions.keys().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for node_id in node_ids {
            let mut touched = false;
            if let Some(owners) = self.node_owners.get_mut(&node_id) {
                if owners.remove(&target_owner) {
                    touched = true;
                }
            }
            if let Some(contribs) = self.node_contributions.get_mut(&node_id) {
                if contribs.remove(&target_owner).is_some() {
                    touched = true;
                }
            }
            if !touched {
                continue;
            }
            let remaining = self
                .node_owners
                .get(&node_id)
                .is_some_and(|s| !s.is_empty());
            if remaining {
                to_remat.push(node_id);
            } else {
                to_remove.push(node_id);
            }
        }
        for nid in to_remove {
            self.node_owners.remove(&nid);
            self.node_contributions.remove(&nid);
            self.graph = self.graph.with_node_removed(&nid);
        }
        for nid in to_remat {
            self.rematerialize_node(&nid);
        }
    }

    fn rematerialize_node(&mut self, node_id: &str) {
        let Some(contribs) = self.node_contributions.get(node_id) else {
            return;
        };
        let mut iter = contribs.values();
        let Some(first) = iter.next() else {
            self.graph = self.graph.with_node_removed(node_id);
            return;
        };
        let mut node_type = first.node_type.clone();
        let mut lifecycle = first.lifecycle.clone();
        let mut created_at_bits = first.created_at_bits;
        let mut props: BTreeMap<String, String> = first.properties.clone();
        for c in iter {
            node_type = c.node_type.clone();
            lifecycle = c.lifecycle.clone();
            if c.created_at_bits < created_at_bits {
                created_at_bits = c.created_at_bits;
            }
            for (k, v) in &c.properties {
                props.insert(k.clone(), v.clone());
            }
        }
        let properties: HashMap<String, String> = props.into_iter().collect();
        self.graph = self.graph.with_node_added(FastNode {
            id: node_id.to_string(),
            node_type,
            lifecycle,
            properties,
            created_at: f64::from_bits(created_at_bits),
        });
    }

    pub(crate) fn commit_knowledge_with_targets_local(
        &mut self,
        pkey: String,
        node: FastNode,
        doc_id: &str,
        content: &str,
        targets: &[(ProjectionKind, String, String, String)],
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let next_rev = self
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let tickets = self
            .publication
            .commit_document_with_targets(pkey, doc_id, content, targets)?;
        // If this document previously contributed to a different node ID, remove its
        // old contribution when corrected to a new node ID (`M1-19-06`).
        let old_doc_owner = NodeOwner::Document(doc_id.to_string());
        let stale_node_ids: Vec<String> = self
            .node_owners
            .iter()
            .filter(|(nid, owners)| *nid != &node.id && owners.contains(&old_doc_owner))
            .map(|(nid, _)| nid.clone())
            .collect();
        for old_nid in stale_node_ids {
            if let Some(owners) = self.node_owners.get_mut(&old_nid) {
                owners.remove(&old_doc_owner);
            }
            if let Some(contribs) = self.node_contributions.get_mut(&old_nid) {
                contribs.remove(&old_doc_owner);
            }
            if self
                .node_owners
                .get(&old_nid)
                .is_none_or(BTreeSet::is_empty)
            {
                self.node_owners.remove(&old_nid);
                self.node_contributions.remove(&old_nid);
                self.graph = self.graph.with_node_removed(&old_nid);
            } else {
                self.rematerialize_node(&old_nid);
            }
        }
        self.record_contribution(node, old_doc_owner);
        self.tx_revision = next_rev;
        Ok((next_rev, tickets))
    }

    pub(crate) fn tombstone_knowledge_derived_local(
        &mut self,
        pkey: &str,
        doc_id: &str,
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let next_rev = self
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let (_gen, tickets) = self.publication.commit_tombstone_derived(pkey, doc_id)?;
        self.remove_document_contributions(doc_id);
        self.tx_revision = next_rev;
        Ok((next_rev, tickets))
    }

    /// Reconcile a whole-graph replacement (`commit_if_hash_matches` / `in_branch`)
    /// with typed ownership and per-source contributions (Session 21 §3).
    /// Rejects atomically (`Err(KernelError::Conflict)`) if the candidate edits or
    /// removes any node carrying `NodeOwner::Document(_)` provenance.
    pub(crate) fn replace_graph_preserving_ownership(
        &mut self,
        candidate: GraphState,
    ) -> Result<(), KernelError> {
        let mut all_ids: BTreeSet<String> = self.graph.nodes.keys().cloned().collect();
        for id in candidate.nodes.keys() {
            all_ids.insert(id.clone());
        }

        let mut added: Vec<FastNode> = Vec::new();
        let mut edited_standalone: Vec<FastNode> = Vec::new();
        let mut removed_standalone: Vec<String> = Vec::new();

        for id in all_ids {
            let old_node = self.graph.get_node(&id);
            let new_node = candidate.get_node(&id);
            let has_doc_owner = self
                .node_owners
                .get(&id)
                .is_some_and(|owners| owners.iter().any(|o| matches!(o, NodeOwner::Document(_))));

            match (old_node, new_node) {
                (None, Some(n)) => {
                    added.push(n.clone());
                }
                (Some(_), None) => {
                    if has_doc_owner {
                        return Err(KernelError::Conflict);
                    }
                    removed_standalone.push(id);
                }
                (Some(old), Some(new)) => {
                    let changed = old.node_type != new.node_type
                        || old.lifecycle != new.lifecycle
                        || old.properties != new.properties
                        || old.created_at.to_bits() != new.created_at.to_bits();
                    if changed {
                        if has_doc_owner {
                            return Err(KernelError::Conflict);
                        }
                        edited_standalone.push(new.clone());
                    }
                }
                (None, None) => {}
            }
        }

        // Apply reconciled ownership changes only after validation succeeds.
        for nid in removed_standalone {
            self.node_owners.remove(&nid);
            self.node_contributions.remove(&nid);
        }
        for n in added.into_iter().chain(edited_standalone) {
            let nid = n.id.clone();
            let contrib = NodeContribution::from_node(&n);
            self.node_owners
                .entry(nid.clone())
                .or_default()
                .insert(NodeOwner::Standalone);
            self.node_contributions
                .entry(nid)
                .or_default()
                .insert(NodeOwner::Standalone, contrib);
        }
        self.graph = candidate;
        Ok(())
    }
}

/// Consistent snapshot captured from a single `HostState` lock acquisition.
#[derive(Clone)]
pub(crate) struct WorkspaceSnapshotCapture {
    pub(crate) owner_partition: Partition,
    pub(crate) graph: GraphState,
    pub(crate) tx_revision: u64,
    pub(crate) publication: PublicationLedger,
    pub(crate) optional_extensions: BTreeMap<String, String>,
    pub(crate) required_features: BTreeSet<String>,
    pub(crate) node_owners: BTreeMap<String, BTreeSet<NodeOwner>>,
    pub(crate) node_contributions: BTreeMap<String, BTreeMap<NodeOwner, NodeContribution>>,
    pub(crate) replay_records: BTreeMap<String, DurableReplayRecord>,
}

/// Host-local identity of the authoritative snapshot file (never serialized into portable snapshots).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StorageIdentity {
    canonical_path: std::path::PathBuf,
}

impl StorageIdentity {
    pub(crate) fn from_path(path: &std::path::Path) -> Self {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => std::path::Path::new("."),
        };
        let canon_parent = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        let file_name = path.file_name().unwrap_or(path.as_os_str());
        Self {
            canonical_path: canon_parent.join(file_name),
        }
    }
}

/// Trusted host-side recovery context captured when a partition is fenced (`M1-21-03`).
/// Never serialized into portable symbolic data; used solely to verify incoming snapshots
/// during fenced recovery on the originating `Host`.
#[derive(Clone)]
pub struct RecoveryContext {
    pub partition: Partition,
    pub(crate) storage_identity: StorageIdentity,
    /// Last verified on-disk snapshot digest prior to the uncertain write (`None` on first save).
    pub last_verified_digest: Option<String>,
    /// Intended candidate revision & digest written during the uncertain save.
    pub candidate_revision: u64,
    pub candidate_digest: String,
    /// Pre-uncertainty live revision on this `Host` (`0` on an unpopulated partition, `R6`).
    pub base_revision: u64,
    /// Exact in-memory candidate state attempted during the uncertain save (proves `R5` successors).
    pub(crate) candidate_state: PartitionState,
}

impl std::fmt::Debug for RecoveryContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecoveryContext")
            .field("partition", &self.partition)
            .field("last_verified_digest", &self.last_verified_digest)
            .field("candidate_revision", &self.candidate_revision)
            .field("candidate_digest", &self.candidate_digest)
            .field("base_revision", &self.base_revision)
            .finish()
    }
}

#[cfg(feature = "failpoints")]
pub type RevokeContentionHook = Arc<dyn Fn() + Send + Sync>;

#[cfg(feature = "failpoints")]
static REVOKE_CONTENTION_HOOK: Mutex<Option<RevokeContentionHook>> = Mutex::new(None);

#[cfg(feature = "failpoints")]
static TX_CONTENTION_HOOK: Mutex<Option<RevokeContentionHook>> = Mutex::new(None);

#[cfg(feature = "failpoints")]
pub fn set_revoke_contention_hook(hook: Option<RevokeContentionHook>) {
    *REVOKE_CONTENTION_HOOK.lock() = hook;
}

#[cfg(feature = "failpoints")]
pub fn set_tx_contention_hook(hook: Option<RevokeContentionHook>) {
    *TX_CONTENTION_HOOK.lock() = hook;
}

#[cfg(feature = "failpoints")]
fn lock_with_tx_contention_hook(tx_lock: &Mutex<()>) -> parking_lot::MutexGuard<'_, ()> {
    if let Some(guard) = tx_lock.try_lock() {
        guard
    } else {
        let hook = TX_CONTENTION_HOOK.lock().clone();
        if let Some(cb) = hook {
            cb();
        }
        tx_lock.lock()
    }
}

#[cfg(not(feature = "failpoints"))]
fn lock_with_tx_contention_hook(tx_lock: &Mutex<()>) -> parking_lot::MutexGuard<'_, ()> {
    tx_lock.lock()
}

/// Explicit privileged recovery operation categories (`M1-24-03`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecoveryOp {
    CommitStaged,
    AbortPrevious,
    ReconcileAuthoritative,
    CleanupStaging,
}

/// Unforgeable, single-use, host-issued administrative recovery capability (`M1-24-03`, `M1-25-03`).
/// Bound to host, partition, workspace `GrantEpoch`, monotonic `admin_epoch`,
/// `RecoveryOp`, authoritative `StorageIdentity`, and exact recovery `operation_id`.
pub struct RecoveryCapability {
    host_id: u64,
    partition: Partition,
    epoch: GrantEpoch,
    admin_epoch: u64,
    allowed_op: RecoveryOp,
    storage_identity: StorageIdentity,
    operation_id: Option<String>,
    used: AtomicBool,
}

impl RecoveryCapability {
    pub fn allowed_op(&self) -> RecoveryOp {
        self.allowed_op
    }

    pub fn operation_id(&self) -> Option<&str> {
        self.operation_id.as_deref()
    }

    pub fn admin_epoch(&self) -> u64 {
        self.admin_epoch
    }

    pub(crate) fn principal_id(&self) -> &str {
        &self.partition.principal_id
    }
}

/// Minimal structured audit receipt for privileged administrative recovery decisions.
/// Contains zero private knowledge payloads or secrets (`M1-24-03`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecoveryReceipt {
    pub operation_id: String,
    pub op: RecoveryOp,
    pub previous_revision: Option<u64>,
    pub resulting_revision: u64,
    pub outcome: String,
    pub authorized_principal: String,
}

/// Tracks a durably written `Completed` abortion record on a still-fenced `Host`
/// so retrying after an interrupted unlink (`unlink` succeeded, `sync_parent_dir`
/// failed) can finish the missing directory sync and clear the fence without
/// ever treating an externally deleted recovery record as safe (`M1-25-02`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PendingFinalizedRecovery {
    pub(crate) operation_id: String,
    pub(crate) is_initial_create: bool,
    pub(crate) outcome: String,
    pub(crate) previous_revision: Option<u64>,
    pub(crate) previous_digest: Option<String>,
    pub(crate) storage_key: String,
}

#[derive(Default)]
struct HostState {
    grants: BTreeMap<Partition, (GrantEpoch, bool)>,
    /// Monotonic administrative authorization generation (`admin_epoch`, allowed).
    /// Revoking and regranting always increments `admin_epoch` so earlier capabilities
    /// never revive (`M1-25-03`).
    recovery_admins: BTreeMap<Partition, (u64, bool)>,
    partitions: BTreeMap<Partition, PartitionState>,
    tx_locks: BTreeMap<Partition, Arc<Mutex<()>>>,
    fenced_partitions: BTreeMap<Partition, RecoveryContext>,
    pending_finalized: BTreeMap<Partition, PendingFinalizedRecovery>,
}

/// Administrative host boundary. Never exposed to plugins or cognitive code.
#[derive(Clone)]
pub struct Host {
    host_id: u64,
    state: Arc<Mutex<HostState>>,
}

impl Default for Host {
    fn default() -> Self {
        Self::new()
    }
}

impl Host {
    pub fn new() -> Self {
        Self {
            host_id: NEXT_HOST_ID.fetch_add(1, Ordering::Relaxed),
            state: Arc::new(Mutex::new(HostState::default())),
        }
    }

    /// Obtain the per-partition serialization guard (`M1-19-02`, `M1-19-04`).
    /// Lock order strictly: `os_lock -> partition_tx_lock -> HostState mutex`.
    pub(crate) fn partition_tx_lock(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<Arc<Mutex<()>>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let mut st = self.state.lock();
        Ok(Arc::clone(
            st.tx_locks.entry(ws.partition.clone()).or_default(),
        ))
    }

    fn partition_tx_lock_for(&self, partition: &Partition) -> Arc<Mutex<()>> {
        let mut st = self.state.lock();
        Arc::clone(st.tx_locks.entry(partition.clone()).or_default())
    }

    /// Fence all handles for `ws`'s partition with a trusted `RecoveryContext`.
    /// Never overwrites an existing fence so prior recovery evidence cannot be lost.
    pub(crate) fn fence_partition_with_context(&self, ws: &WorkspaceHandle, ctx: RecoveryContext) {
        if ws.host_id != self.host_id {
            return;
        }
        let mut st = self.state.lock();
        if !st.fenced_partitions.contains_key(&ws.partition) {
            st.pending_finalized.remove(&ws.partition);
            st.fenced_partitions.insert(ws.partition.clone(), ctx);
        }
    }

    /// Record a durably written `Completed` abortion outcome on an already-fenced
    /// partition immediately before attempting metadata unlink + dir-sync (`M1-25-02`).
    pub(crate) fn set_pending_finalized_recovery(
        &self,
        ws: &WorkspaceHandle,
        pending: PendingFinalizedRecovery,
    ) {
        if ws.host_id != self.host_id {
            return;
        }
        let mut st = self.state.lock();
        if st.fenced_partitions.contains_key(&ws.partition) {
            st.pending_finalized.insert(ws.partition.clone(), pending);
        }
    }

    /// Inspect any durably finalized abortion outcome recorded for `ws`.
    pub(crate) fn pending_finalized_recovery(
        &self,
        ws: &WorkspaceHandle,
    ) -> Option<PendingFinalizedRecovery> {
        if ws.host_id != self.host_id {
            return None;
        }
        let st = self.state.lock();
        st.pending_finalized.get(&ws.partition).cloned()
    }

    /// Read-only inspection of the active `RecoveryContext` for an authorized handle
    /// (usable while fenced to support explicit reconciliation diagnostics).
    pub fn recovery_context(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<Option<RecoveryContext>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        Ok(st.fenced_partitions.get(&ws.partition).cloned())
    }

    /// Grant or revoke access for an authenticated `(tenant, workspace, principal)`.
    /// Serialized through `partition_tx_lock` so revocation has ONE unambiguous
    /// authorization ordering point with in-flight deletions/publications (`M1-19-04`).
    /// Always advances `GrantEpoch` so prior handles never revive on regrant.
    pub fn set_access(
        &self,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        principal_id: impl Into<String>,
        allow: bool,
    ) -> Result<GrantEpoch, KernelError> {
        let partition = Partition {
            tenant_id: tenant_id.into(),
            workspace_id: workspace_id.into(),
            principal_id: principal_id.into(),
        };
        let tx_lock = self.partition_tx_lock_for(&partition);
        let _tx_guard = {
            #[cfg(feature = "failpoints")]
            {
                if let Some(guard) = tx_lock.try_lock() {
                    guard
                } else {
                    let hook = REVOKE_CONTENTION_HOOK.lock().clone();
                    if let Some(cb) = hook {
                        cb();
                    }
                    tx_lock.lock()
                }
            }
            #[cfg(not(feature = "failpoints"))]
            {
                tx_lock.lock()
            }
        };
        let mut st = self.state.lock();
        let next = match st.grants.get(&partition).copied() {
            Some((epoch, _)) => GrantEpoch(epoch.0.checked_add(1).ok_or(KernelError::Exhausted)?),
            None => GrantEpoch(1),
        };
        if !allow {
            if let Some((adm_epoch, _)) = st.recovery_admins.get(&partition).copied() {
                let next_adm = adm_epoch.checked_add(1).ok_or(KernelError::Exhausted)?;
                st.recovery_admins
                    .insert(partition.clone(), (next_adm, false));
            }
        }
        st.grants.insert(partition, (next, allow));
        Ok(next)
    }

    /// Convenience alias for `set_access(..., false)`.
    /// Also revokes administrative recovery privileges for that partition (`M1-24-03`).
    pub fn revoke(
        &self,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Result<GrantEpoch, KernelError> {
        let t = tenant_id.into();
        let w = workspace_id.into();
        let p = principal_id.into();
        let epoch = self.set_access(t.clone(), w.clone(), p.clone(), false)?;
        let partition = Partition {
            tenant_id: t,
            workspace_id: w,
            principal_id: p,
        };
        let mut st = self.state.lock();
        if let Some((adm_epoch, _)) = st.recovery_admins.get(&partition).copied() {
            let next_adm = adm_epoch.checked_add(1).ok_or(KernelError::Exhausted)?;
            st.recovery_admins.insert(partition, (next_adm, false));
        }
        Ok(epoch)
    }

    /// Explicitly grant or revoke privileged administrative recovery authority
    /// separate from ordinary workspace access (`M1-24-03`).
    pub fn set_recovery_admin(
        &self,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        principal_id: impl Into<String>,
        allow: bool,
    ) -> Result<(), KernelError> {
        let partition = Partition {
            tenant_id: tenant_id.into(),
            workspace_id: workspace_id.into(),
            principal_id: principal_id.into(),
        };
        let tx_lock = self.partition_tx_lock_for(&partition);
        let _tx_guard = tx_lock.lock();
        let mut st = self.state.lock();
        let next_adm = match st.recovery_admins.get(&partition).copied() {
            Some((cur, _)) => cur.checked_add(1).ok_or(KernelError::Exhausted)?,
            None => 1,
        };
        st.recovery_admins.insert(partition, (next_adm, allow));
        Ok(())
    }

    /// Read-only inspection of the current monotonic `admin_epoch` when allowed.
    pub fn recovery_admin_epoch(&self, ws: &WorkspaceHandle) -> Result<Option<u64>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .recovery_admins
            .get(&ws.partition)
            .and_then(|(ep, allow)| if *allow { Some(*ep) } else { None }))
    }

    /// Issue a single-use, scoped `RecoveryCapability` bound to host, partition,
    /// grant epoch, monotonic `admin_epoch`, operation, authoritative storage identity,
    /// and optional `operation_id`.
    pub fn issue_recovery_capability(
        &self,
        ws: &WorkspaceHandle,
        allowed_op: RecoveryOp,
        snapshot_path: &std::path::Path,
        operation_id: Option<&str>,
    ) -> Result<RecoveryCapability, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        let admin_epoch = match st.recovery_admins.get(&ws.partition).copied() {
            Some((ep, true)) => ep,
            _ => return Err(KernelError::Denied),
        };
        // Destructive recovery capabilities MUST be bound to an exact operation_id (`B01`).
        // Only `CleanupStaging` (which may run with no active recovery record) may omit it.
        if allowed_op != RecoveryOp::CleanupStaging && operation_id.is_none_or(|id| id.is_empty()) {
            return Err(KernelError::Denied);
        }
        Ok(RecoveryCapability {
            host_id: self.host_id,
            partition: ws.partition.clone(),
            epoch: ws.epoch,
            admin_epoch,
            allowed_op,
            storage_identity: StorageIdentity::from_path(snapshot_path),
            operation_id: operation_id.map(str::to_string),
            used: AtomicBool::new(false),
        })
    }

    /// Validate a `RecoveryCapability` WITHOUT consuming it (prevalidation phase).
    pub(crate) fn validate_recovery_capability(
        &self,
        cap: &RecoveryCapability,
        ws: &WorkspaceHandle,
        expected_op: RecoveryOp,
        snapshot_path: &std::path::Path,
        expected_op_id: Option<&str>,
    ) -> Result<(), KernelError> {
        if cap.host_id != self.host_id
            || ws.host_id != self.host_id
            || cap.partition != ws.partition
            || cap.epoch != ws.epoch
            || cap.allowed_op != expected_op
            || cap.storage_identity != StorageIdentity::from_path(snapshot_path)
            || cap.used.load(Ordering::SeqCst)
        {
            return Err(KernelError::Denied);
        }
        if let Some(exp_id) = expected_op_id {
            if cap.operation_id.as_deref() != Some(exp_id) {
                return Err(KernelError::Denied);
            }
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        match st.recovery_admins.get(&ws.partition).copied() {
            Some((ep, true)) if ep == cap.admin_epoch => Ok(()),
            _ => Err(KernelError::Denied),
        }
    }

    /// Atomically mark a validated `RecoveryCapability` as consumed so it cannot be reused.
    pub(crate) fn consume_recovery_capability(
        &self,
        cap: &RecoveryCapability,
    ) -> Result<(), KernelError> {
        if cap
            .used
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(KernelError::Denied);
        }
        Ok(())
    }

    /// Open a scoped workspace handle for a pre-authenticated principal.
    pub fn open(
        &self,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Result<WorkspaceHandle, KernelError> {
        let partition = Partition {
            tenant_id: tenant_id.into(),
            workspace_id: workspace_id.into(),
            principal_id: principal_id.into(),
        };
        let st = self.state.lock();
        let epoch = match st.grants.get(&partition).copied() {
            Some((e, true)) => e,
            _ => return Err(KernelError::Denied),
        };
        Ok(WorkspaceHandle {
            host_id: self.host_id,
            state: Arc::clone(&self.state),
            partition,
            epoch,
        })
    }

    /// Revalidate that `ws` belongs to this host, holds an active grant epoch,
    /// and is NOT fenced by an uncertain commit.
    pub(crate) fn check_handle_live(&self, ws: &WorkspaceHandle) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)
    }

    /// Revalidate host + live grant epoch ONLY (used by recovery/restore paths that
    /// are explicitly permitted during a partition fence).
    pub(crate) fn check_handle_authorized(&self, ws: &WorkspaceHandle) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)
    }

    /// Narrow recovery diagnostic returning the partition's current `tx_revision`
    /// even while fenced, strictly so authorized recovery can pass `expected_tx_revision`
    /// to `DurableWorkspaceStore::restore_owned`.
    pub fn diagnostic_tx_revision_for_recovery(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<u64, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .partitions
            .get(&ws.partition)
            .map_or(0, |p| p.tx_revision))
    }

    /// Atomically capture graph, tx_revision, publication ledger, tombstones, pending work,
    /// and schema extensions from ONE `HostState` lock acquisition.
    /// Rejects persistence whenever unpromoted volatile turn mutations exist (`R30-03`).
    pub(crate) fn capture_workspace_snapshot(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<WorkspaceSnapshotCapture, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let ps = st
            .partitions
            .get(&ws.partition)
            .ok_or(KernelError::Denied)?;
        if !ps.volatile_replay_records.is_empty() {
            return Err(KernelError::DirtyLocalState);
        }
        Ok(WorkspaceSnapshotCapture {
            owner_partition: ws.partition.clone(),
            graph: ps.graph.clone(),
            tx_revision: ps.tx_revision,
            publication: ps.publication.clone(),
            optional_extensions: ps.optional_extensions.clone(),
            required_features: ps.required_features.clone(),
            node_owners: ps.node_owners.clone(),
            node_contributions: ps.node_contributions.clone(),
            replay_records: ps.replay_records.clone(),
        })
    }

    /// Capture a private candidate `PartitionState` + its `base_revision` without
    /// modifying live state (`M1-19-02`). Concurrent readers see ONLY committed state.
    /// Rejects persistence whenever unpromoted volatile turn mutations exist (`R30-03`).
    pub(crate) fn capture_candidate(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<(u64, PartitionState), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let ps = st
            .partitions
            .get(&ws.partition)
            .cloned()
            .unwrap_or_default();
        if !ps.volatile_replay_records.is_empty() {
            return Err(KernelError::DirtyLocalState);
        }
        Ok((ps.tx_revision, ps))
    }

    /// Fail closed if the workspace has unpromoted volatile turn mutations (`R30-03`).
    pub(crate) fn ensure_no_volatile_turns(&self, ws: &WorkspaceHandle) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        if st
            .partitions
            .get(&ws.partition)
            .is_some_and(|p| !p.volatile_replay_records.is_empty())
        {
            return Err(KernelError::DirtyLocalState);
        }
        Ok(())
    }

    /// Return a snapshot of all currently known durable replay records for monotonicity
    /// verification during automatic disk refresh (`R30-04`).
    pub(crate) fn durable_replay_records_snapshot(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<BTreeMap<String, DurableReplayRecord>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .partitions
            .get(&ws.partition)
            .map_or_else(BTreeMap::new, |p| p.replay_records.clone()))
    }

    /// Install a persisted candidate `PartitionState` atomically if live revision still
    /// matches `expected_base_rev` and the handle remains valid and unfenced (`M1-19-02`).
    /// On failure **after** disk replacement already succeeded, fences with `RecoveryContext`.
    pub(crate) fn commit_candidate_if_revision(
        &self,
        ws: &WorkspaceHandle,
        expected_base_rev: u64,
        candidate: PartitionState,
        ctx: RecoveryContext,
    ) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let mut st = self.state.lock();
        #[cfg(feature = "failpoints")]
        if crate::store::take_post_write_install_fail() {
            st.fenced_partitions
                .entry(ws.partition.clone())
                .or_insert(ctx);
            return Err(KernelError::UncertainCommit(
                "injected post-write install failure; partition fenced".into(),
            ));
        }
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let current_rev = st
            .partitions
            .get(&ws.partition)
            .map_or(0, |p| p.tx_revision);
        if current_rev != expected_base_rev {
            st.fenced_partitions
                .entry(ws.partition.clone())
                .or_insert(ctx);
            return Err(KernelError::UncertainCommit(
                "disk write succeeded but host revision drifted; partition fenced".into(),
            ));
        }
        st.partitions.insert(ws.partition.clone(), candidate);
        Ok(())
    }

    /// Read-only preflight matching `restore_workspace_snapshot` so callers can verify
    /// authority, `expected_tx_revision`, `StorageIdentity`, and lineage **before**
    /// removing durable recovery metadata on disk (`Session 23 §5`, `S7`/`S8`).
    pub(crate) fn validate_restore_preconditions(
        &self,
        ws: &WorkspaceHandle,
        snap: &WorkspaceSnapshotCapture,
        expected_tx_revision: Option<u64>,
        source_identity: &StorageIdentity,
        incoming_digest: &str,
    ) -> Result<(), KernelError> {
        if ws.host_id != self.host_id || snap.owner_partition != ws.partition {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        if let Some(ctx) = st.fenced_partitions.get(&ws.partition) {
            match expected_tx_revision {
                Some(exp) if exp == ctx.base_revision => {}
                _ => return Err(KernelError::StaleRevision),
            }
            if source_identity != &ctx.storage_identity {
                return Err(KernelError::Conflict);
            }
            let exact_candidate = incoming_digest == ctx.candidate_digest
                && snap.tx_revision == ctx.candidate_revision;
            let proven_successor =
                !exact_candidate && is_valid_recovery_successor_state(&ctx.candidate_state, snap);
            if !exact_candidate && !proven_successor {
                return Err(KernelError::Conflict);
            }
        } else if let Some(existing) = st.partitions.get(&ws.partition) {
            match expected_tx_revision {
                Some(exp) if existing.tx_revision == exp => {}
                Some(_) | None => return Err(KernelError::StaleRevision),
            }
        }
        if !snap
            .publication
            .verify_all_belong_to(&ws.partition.canonical_id())
        {
            return Err(KernelError::Denied);
        }
        Ok(())
    }

    /// Restore a verified consistent snapshot into `ws`'s partition.
    /// Enforces host match, live grant epoch, owner match, mandatory
    /// `expected_tx_revision` when replacing a populated OR fenced partition,
    /// and strict `RecoveryContext` lineage verification when fenced (`M1-21-03`).
    pub(crate) fn restore_workspace_snapshot(
        &self,
        ws: &WorkspaceHandle,
        snap: WorkspaceSnapshotCapture,
        expected_tx_revision: Option<u64>,
        source_identity: &StorageIdentity,
        incoming_digest: &str,
    ) -> Result<String, KernelError> {
        if ws.host_id != self.host_id || snap.owner_partition != ws.partition {
            return Err(KernelError::Denied);
        }
        let mut st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        if let Some(ctx) = st.fenced_partitions.get(&ws.partition) {
            // Even on an unpopulated partition (`R6`), implicit `None` cannot clear a fence.
            match expected_tx_revision {
                Some(exp) if exp == ctx.base_revision => {}
                _ => return Err(KernelError::StaleRevision),
            }
            if source_identity != &ctx.storage_identity {
                return Err(KernelError::Conflict);
            }
            let exact_candidate = incoming_digest == ctx.candidate_digest
                && snap.tx_revision == ctx.candidate_revision;
            let proven_successor =
                !exact_candidate && is_valid_recovery_successor_state(&ctx.candidate_state, &snap);
            if !exact_candidate && !proven_successor {
                return Err(KernelError::Conflict);
            }
        } else if let Some(existing) = st.partitions.get(&ws.partition) {
            match expected_tx_revision {
                Some(exp) if existing.tx_revision == exp => {}
                Some(_) | None => return Err(KernelError::StaleRevision),
            }
        }
        if !snap
            .publication
            .verify_all_belong_to(&ws.partition.canonical_id())
        {
            return Err(KernelError::Denied);
        }
        let hash = snap.graph.canonical_hash();
        st.partitions.insert(
            ws.partition.clone(),
            PartitionState {
                graph: snap.graph,
                tx_revision: snap.tx_revision,
                publication: snap.publication,
                optional_extensions: snap.optional_extensions,
                required_features: snap.required_features,
                node_owners: snap.node_owners,
                node_contributions: snap.node_contributions,
                replay_records: snap.replay_records,
                volatile_replay_records: BTreeMap::new(),
            },
        );
        // Verified restore from authoritative storage clears the uncertain-commit fence.
        st.fenced_partitions.remove(&ws.partition);
        st.pending_finalized.remove(&ws.partition);
        Ok(hash)
    }

    /// Explicit, auditable administrative reconciliation for a fenced partition when
    /// another writer legitimately advanced the authoritative snapshot beyond pending
    /// replay (`R5` extended write), OR in a fresh process using durable recovery metadata
    /// (`M1-23-03`). Never accepts older backups, same-revision divergences, alternate
    /// paths, or mismatched `expected_disk_digest`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reconcile_workspace_snapshot(
        &self,
        ws: &WorkspaceHandle,
        snap: WorkspaceSnapshotCapture,
        expected_base_revision: u64,
        expected_disk_digest: &str,
        source_identity: &StorageIdentity,
        incoming_digest: &str,
        durable_bounds: Option<(u64, u64)>,
    ) -> Result<String, KernelError> {
        if ws.host_id != self.host_id || snap.owner_partition != ws.partition {
            return Err(KernelError::Denied);
        }
        if incoming_digest != expected_disk_digest {
            return Err(KernelError::StaleRevision);
        }
        let mut st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        let (req_base, req_cand) = if let Some(ctx) = st.fenced_partitions.get(&ws.partition) {
            if source_identity != &ctx.storage_identity {
                return Err(KernelError::Conflict);
            }
            (ctx.base_revision, ctx.candidate_revision)
        } else if let Some(bounds) = durable_bounds {
            bounds
        } else {
            return Err(KernelError::Conflict);
        };
        if expected_base_revision != req_base {
            return Err(KernelError::StaleRevision);
        }
        if snap.tx_revision <= req_cand {
            return Err(KernelError::Conflict);
        }
        if !snap
            .publication
            .verify_all_belong_to(&ws.partition.canonical_id())
        {
            return Err(KernelError::Denied);
        }
        let hash = snap.graph.canonical_hash();
        st.partitions.insert(
            ws.partition.clone(),
            PartitionState {
                graph: snap.graph,
                tx_revision: snap.tx_revision,
                publication: snap.publication,
                optional_extensions: snap.optional_extensions,
                required_features: snap.required_features,
                node_owners: snap.node_owners,
                node_contributions: snap.node_contributions,
                replay_records: snap.replay_records,
                volatile_replay_records: BTreeMap::new(),
            },
        );
        st.fenced_partitions.remove(&ws.partition);
        st.pending_finalized.remove(&ws.partition);
        Ok(hash)
    }

    /// Strictly non-mutating precondition check matching `install_aborted_previous_state`
    /// (`M1-25-02`). Rejects populated secondary hosts without matching recovery context!
    pub(crate) fn validate_aborted_previous_state(
        &self,
        ws: &WorkspaceHandle,
        snap: &WorkspaceSnapshotCapture,
        expected_base_rev: Option<u64>,
        source_identity: &StorageIdentity,
    ) -> Result<(), KernelError> {
        if ws.host_id != self.host_id || snap.owner_partition != ws.partition {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        if !matches!(
            st.recovery_admins.get(&ws.partition).copied(),
            Some((_, true))
        ) {
            return Err(KernelError::Denied);
        }
        if let Some(ctx) = st.fenced_partitions.get(&ws.partition) {
            if source_identity != &ctx.storage_identity {
                return Err(KernelError::Conflict);
            }
            match expected_base_rev {
                Some(exp) if exp == ctx.base_revision => {}
                _ => return Err(KernelError::StaleRevision),
            }
        } else if let Some(existing) = st.partitions.get(&ws.partition) {
            // Secondary populated host without recovery context: NEVER silently overwrite
            // independently accepted state!
            match expected_base_rev {
                Some(exp) if existing.tx_revision == exp => {
                    if existing.graph.canonical_hash() != snap.graph.canonical_hash() {
                        return Err(KernelError::Conflict);
                    }
                }
                _ => return Err(KernelError::Conflict),
            }
        }
        if !snap
            .publication
            .verify_all_belong_to(&ws.partition.canonical_id())
        {
            return Err(KernelError::Denied);
        }
        Ok(())
    }

    /// Install an explicitly authorized aborted previous state (bypasses the
    /// candidate-only predicate used by ordinary `restore_workspace_snapshot`)
    /// while still enforcing host, grant, recovery-admin, owner, and `expected_base_rev`
    /// (`M1-24-02`, `M1-25-02`).
    pub(crate) fn install_aborted_previous_state(
        &self,
        ws: &WorkspaceHandle,
        snap: WorkspaceSnapshotCapture,
        expected_base_rev: Option<u64>,
        source_identity: &StorageIdentity,
    ) -> Result<String, KernelError> {
        self.validate_aborted_previous_state(ws, &snap, expected_base_rev, source_identity)?;
        let mut st = self.state.lock();
        let hash = snap.graph.canonical_hash();
        st.partitions.insert(
            ws.partition.clone(),
            PartitionState {
                graph: snap.graph,
                tx_revision: snap.tx_revision,
                publication: snap.publication,
                optional_extensions: snap.optional_extensions,
                required_features: snap.required_features,
                node_owners: snap.node_owners,
                node_contributions: snap.node_contributions,
                replay_records: snap.replay_records,
                volatile_replay_records: BTreeMap::new(),
            },
        );
        st.fenced_partitions.remove(&ws.partition);
        st.pending_finalized.remove(&ws.partition);
        Ok(hash)
    }

    /// Strictly non-mutating eligibility check for initial-create abortion (`M1-25-01`, `B02`).
    /// Never modifies live partition state or removes the fence!
    /// Binds to exact `source_identity`, `candidate_digest`, `candidate_revision`, and
    /// `base_revision` so evidence from another snapshot path cannot clear a fence.
    pub(crate) fn validate_aborted_initial_create(
        &self,
        ws: &WorkspaceHandle,
        source_identity: &StorageIdentity,
        candidate_digest: &str,
        candidate_revision: u64,
        base_revision: u64,
    ) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        if !matches!(
            st.recovery_admins.get(&ws.partition).copied(),
            Some((_, true))
        ) {
            return Err(KernelError::Denied);
        }
        if let Some(existing) = st.partitions.get(&ws.partition) {
            if existing.tx_revision != 0
                || existing.graph.node_count() != 0
                || existing.graph.edge_count() != 0
                || !existing.optional_extensions.is_empty()
                || !existing.replay_records.is_empty()
                || !existing
                    .publication
                    .pending_tickets_for(&ws.partition.canonical_id())
                    .is_empty()
            {
                return Err(KernelError::Conflict);
            }
        }
        if let Some(ctx) = st.fenced_partitions.get(&ws.partition) {
            if ctx.base_revision != 0
                || ctx.last_verified_digest.is_some()
                || &ctx.storage_identity != source_identity
                || ctx.candidate_digest != candidate_digest
                || ctx.candidate_revision != candidate_revision
                || ctx.base_revision != base_revision
            {
                return Err(KernelError::Conflict);
            }
        }
        Ok(())
    }

    /// Install an explicitly recovered initial-empty state after durable abortion
    /// metadata has already been finalized (`M1-25-01`, `B02`).
    pub(crate) fn install_aborted_initial_create(
        &self,
        ws: &WorkspaceHandle,
        source_identity: &StorageIdentity,
        candidate_digest: &str,
        candidate_revision: u64,
        base_revision: u64,
    ) -> Result<(), KernelError> {
        self.validate_aborted_initial_create(
            ws,
            source_identity,
            candidate_digest,
            candidate_revision,
            base_revision,
        )?;
        let mut st = self.state.lock();
        st.partitions.remove(&ws.partition);
        st.fenced_partitions.remove(&ws.partition);
        st.pending_finalized.remove(&ws.partition);
        Ok(())
    }

    /// Read-only inspection of the workspace's current transaction revision.
    pub fn tx_revision(&self, ws: &WorkspaceHandle) -> Result<u64, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .partitions
            .get(&ws.partition)
            .map_or(0, |p| p.tx_revision))
    }

    /// Read-only inspection of pending publication tickets owned by `ws`.
    pub fn pending_tickets(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let pkey = ws.partition.canonical_id();
        Ok(st
            .partitions
            .get(&ws.partition)
            .map_or_else(Vec::new, |p| p.publication.pending_tickets_for(&pkey)))
    }

    /// Read-only lookup of live document payload for a pending ticket inside `ws`.
    pub(crate) fn live_payload_for(
        &self,
        ws: &WorkspaceHandle,
        doc_id: &str,
    ) -> Result<Option<String>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let pkey = ws.partition.canonical_id();
        Ok(st
            .partitions
            .get(&ws.partition)
            .and_then(|p| p.publication.get(&pkey, doc_id))
            .and_then(|d| d.live_payload.clone()))
    }

    /// Read-only approval check (phase 1) against the workspace-owned publication ledger.
    pub(crate) fn begin_publish_checked(
        &self,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        if ws.host_id != self.host_id
            || ticket.partition_key != ws.partition.canonical_id()
            || ticket.operation != TicketOperation::Publish
        {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let Some(ps) = st.partitions.get(&ws.partition) else {
            return Ok(PublishOutcome::Superseded);
        };
        Ok(ps.publication.begin_publish(ticket, rendered_payload))
    }

    /// Read-only inspection of pending deletion tickets owned by `ws`.
    pub fn pending_deletion_tickets(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let pkey = ws.partition.canonical_id();
        Ok(st.partitions.get(&ws.partition).map_or_else(Vec::new, |p| {
            p.publication.pending_deletion_tickets_for(&pkey)
        }))
    }

    /// Non-mutating deletion approval check (phase 1) using the exact same ticket
    /// predicate as `confirm_deletion_checked`.
    pub(crate) fn begin_deletion_checked(
        &self,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        if ws.host_id != self.host_id
            || ticket.partition_key != ws.partition.canonical_id()
            || ticket.operation != TicketOperation::Delete
        {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        let Some(ps) = st.partitions.get(&ws.partition) else {
            return Ok(PublishOutcome::Superseded);
        };
        Ok(ps.publication.begin_deletion(ticket))
    }

    /// Direct O(log n) lookup of a kernel-owned **durable** replay record (`R29-01`, `B02`).
    /// Never returns volatile-only in-memory receipts!
    pub fn get_replay_record(
        &self,
        ws: &WorkspaceHandle,
        idempotency_key: &str,
    ) -> Result<Option<DurableReplayRecord>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .partitions
            .get(&ws.partition)
            .and_then(|p| p.replay_records.get(idempotency_key).cloned()))
    }

    /// Direct O(log n) lookup across volatile (in-memory) then durable replay records
    /// for **in-memory-only** `TurnEngine::handle_turn` calls (`R29-01`).
    pub fn get_volatile_or_durable_replay_record(
        &self,
        ws: &WorkspaceHandle,
        idempotency_key: &str,
    ) -> Result<Option<DurableReplayRecord>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        Ok(st.partitions.get(&ws.partition).and_then(|p| {
            p.volatile_replay_records
                .get(idempotency_key)
                .or_else(|| p.replay_records.get(idempotency_key))
                .cloned()
        }))
    }

    /// Read-only access to the workspace's preserved optional schema extensions.
    pub fn optional_extensions(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<BTreeMap<String, String>, KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &ws.partition, ws.epoch)?;
        Ok(st
            .partitions
            .get(&ws.partition)
            .map_or_else(BTreeMap::new, |p| p.optional_extensions.clone()))
    }
}

/// Scoped workspace handle issued exclusively by `Host::open`.
pub struct WorkspaceHandle {
    host_id: u64,
    state: Arc<Mutex<HostState>>,
    partition: Partition,
    epoch: GrantEpoch,
}

impl WorkspaceHandle {
    /// Narrow read-only port (compile-time write denial).
    pub fn read_view(&self) -> ReadView {
        ReadView {
            state: Arc::clone(&self.state),
            partition: self.partition.clone(),
            epoch: self.epoch,
        }
    }

    /// Scoped mutation port checked against live grant epoch on every commit.
    pub fn commit_port(&self) -> CommitPort {
        CommitPort {
            state: Arc::clone(&self.state),
            partition: self.partition.clone(),
            epoch: self.epoch,
        }
    }

    pub fn epoch(&self) -> GrantEpoch {
        self.epoch
    }

    /// Server-scoped partition key for host-internal persistence adapters only.
    pub(crate) fn partition_key(&self) -> String {
        self.partition.canonical_id()
    }

    /// Server-scoped typed partition identity for host-internal persistence adapters only.
    pub(crate) fn partition_clone(&self) -> Partition {
        self.partition.clone()
    }
}

/// Error precedence: unauthorized/revoked callers ALWAYS receive `Denied`
/// before checking whether the partition is fenced.
fn check_grant_and_not_fenced(
    st: &HostState,
    partition: &Partition,
    epoch: GrantEpoch,
) -> Result<(), KernelError> {
    check_grant(st, partition, epoch)?;
    if st.fenced_partitions.contains_key(partition) {
        return Err(KernelError::UncertainCommit(
            "partition is fenced after uncertain commit; reopen via open_or_init".into(),
        ));
    }
    Ok(())
}

/// Verify `snap` is a strictly monotonic replay of pending obligations already present
/// in `candidate` (`M1-21-03` / `R5`), with identical graph, ownership, contributions,
/// extensions, required features, and exact revision accounting.
fn is_valid_recovery_successor_state(
    candidate: &PartitionState,
    snap: &WorkspaceSnapshotCapture,
) -> bool {
    if snap.graph.canonical_hash() != candidate.graph.canonical_hash()
        || snap.node_owners != candidate.node_owners
        || snap.node_contributions != candidate.node_contributions
        || snap.optional_extensions != candidate.optional_extensions
        || snap.required_features != candidate.required_features
        || snap.replay_records != candidate.replay_records
    {
        return false;
    }
    let Some(completed) = candidate
        .publication
        .is_valid_recovery_successor(&snap.publication)
    else {
        return false;
    };
    candidate.tx_revision.checked_add(completed) == Some(snap.tx_revision)
}

fn check_grant(
    st: &HostState,
    partition: &Partition,
    epoch: GrantEpoch,
) -> Result<(), KernelError> {
    match st.grants.get(partition).copied() {
        Some((current, true)) if current == epoch => Ok(()),
        _ => Err(KernelError::Denied),
    }
}

/// Read-only scoped view. Intentionally has zero mutation methods (G14).
pub struct ReadView {
    state: Arc<Mutex<HostState>>,
    partition: Partition,
    epoch: GrantEpoch,
}

impl ReadView {
    pub fn get_node(&self, id: &str) -> Result<Option<FastNode>, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .and_then(|p| p.graph.get_node(id).cloned()))
    }

    pub fn get_edge(&self, id: &str) -> Result<Option<FastEdge>, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .and_then(|p| p.graph.get_edge(id).cloned()))
    }

    pub fn node_count(&self) -> Result<usize, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .map_or(0, |p| p.graph.node_count()))
    }

    pub fn edge_count(&self) -> Result<usize, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .map_or(0, |p| p.graph.edge_count()))
    }

    pub fn canonical_hash(&self) -> Result<String, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .map(|p| p.graph.canonical_hash())
            .unwrap_or_else(|| GraphState::default().canonical_hash()))
    }

    pub fn snapshot(&self) -> Result<GraphState, KernelError> {
        let st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        Ok(st
            .partitions
            .get(&self.partition)
            .map(|p| p.graph.snapshot())
            .unwrap_or_default())
    }
}

/// Scoped write port. Rechecks grant epoch on every mutation (G16).
pub struct CommitPort {
    state: Arc<Mutex<HostState>>,
    partition: Partition,
    epoch: GrantEpoch,
}

impl CommitPort {
    fn lock_tx(&self) -> Arc<Mutex<()>> {
        let mut st = self.state.lock();
        Arc::clone(st.tx_locks.entry(self.partition.clone()).or_default())
    }

    pub fn upsert_node(&self, node: FastNode) -> Result<String, KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = lock_with_tx_contention_hook(&tx_lock);
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        ps.record_contribution(node, NodeOwner::Standalone);
        let hash = ps.graph.canonical_hash();
        ps.tx_revision = next_rev;
        Ok(hash)
    }

    pub fn upsert_edge(&self, edge: FastEdge) -> Result<String, KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = tx_lock.lock();
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let next = ps.graph.with_edge_added(edge);
        let hash = next.canonical_hash();
        ps.graph = next;
        ps.tx_revision = next_rev;
        Ok(hash)
    }

    /// Atomic knowledge transaction with explicit physical targets
    /// `(kind, adapter_id, target_id, transform_version)`.
    /// Tracks typed document ownership & per-source contributions (`M1-19-05`, `M1-19-06`).
    pub fn commit_knowledge_with_targets(
        &self,
        node: FastNode,
        doc_id: &str,
        content: &str,
        targets: &[(ProjectionKind, String, String, String)],
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = tx_lock.lock();
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let pkey = self.partition.canonical_id();
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        ps.commit_knowledge_with_targets_local(pkey, node, doc_id, content, targets)
    }

    /// Atomic knowledge transaction: commits graph node, bumps `tx_revision`, records
    /// document content, invalidates prior visibility, and schedules all requested
    /// derived projection tickets inside ONE `HostState` lock acquisition.
    pub fn commit_knowledge(
        &self,
        node: FastNode,
        doc_id: &str,
        content: &str,
        transform_version: &str,
        projection_kinds: &[ProjectionKind],
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let targets: Vec<(ProjectionKind, String, String, String)> = projection_kinds
            .iter()
            .map(|k| {
                (
                    k.clone(),
                    String::new(),
                    String::new(),
                    transform_version.to_string(),
                )
            })
            .collect();
        self.commit_knowledge_with_targets(node, doc_id, content, &targets)
    }

    /// Derive durable tombstone cleanup obligations strictly from stored state and
    /// remove `NodeOwner::Document(doc_id)` contributions — re-materializing surviving
    /// contributors or removing the node if no owners remain (`M1-19-05`, `M1-19-06`).
    pub fn tombstone_knowledge_derived(
        &self,
        doc_id: &str,
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = tx_lock.lock();
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let pkey = self.partition.canonical_id();
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        ps.tombstone_knowledge_derived_local(&pkey, doc_id)
    }

    /// Record a durable tombstone and pending deletion tickets derived from durable state.
    pub fn tombstone_knowledge_with_projections(
        &self,
        doc_id: &str,
        _targets: &[(ProjectionKind, String)],
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        self.tombstone_knowledge_derived(doc_id)
    }

    /// Record a durable tombstone atomically in the workspace-owned publication ledger.
    pub fn tombstone_knowledge(&self, doc_id: &str) -> Result<u64, KernelError> {
        let (rev, _tickets) = self.tombstone_knowledge_derived(doc_id)?;
        Ok(rev)
    }

    /// Attach or update an unknown optional schema extension preserved across all
    /// subsequent workspace persistence cycles.
    /// Rejects reserved replay prefixes (`turn_receipt:`) via centralized validation (`R29-03`).
    pub fn set_optional_extension(
        &self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        let key_s = key.into();
        validate_extension_key(&key_s)?;
        let tx_lock = self.lock_tx();
        let _tx_guard = tx_lock.lock();
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        ps.optional_extensions.insert(key_s, value.into());
        ps.tx_revision = next_rev;
        Ok(())
    }

    /// Replace partition graph only if current hash matches `expected_hash` (CAS),
    /// preserving typed ownership and refusing edits/removals of document-owned nodes.
    pub fn commit_if_hash_matches(
        &self,
        expected_hash: &str,
        candidate: GraphState,
    ) -> Result<String, KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = lock_with_tx_contention_hook(&tx_lock);
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let current_hash = st
            .partitions
            .get(&self.partition)
            .map(|p| p.graph.canonical_hash())
            .unwrap_or_else(|| GraphState::default().canonical_hash());
        if current_hash != expected_hash {
            return Err(KernelError::StaleRevision);
        }
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        ps.replace_graph_preserving_ownership(candidate)?;
        ps.tx_revision = next_rev;
        Ok(ps.graph.canonical_hash())
    }

    /// Atomically commit a staged batch of nodes together with an **isolated volatile**
    /// replay record under ONE in-memory revision (`R29-01`, `R29-03`, `R29-07`).
    /// Never writes into durable `replay_records` (only `WorkspaceRuntime::execute_durable_turn`
    /// may promote durable replay authority).
    pub fn commit_turn_atomic(
        &self,
        expected_revision: Option<u64>,
        nodes: Vec<FastNode>,
        receipt_kind: impl Into<String>,
        idempotency_key: impl Into<String>,
        payload_digest: impl Into<String>,
        response_json: impl Into<String>,
    ) -> Result<(u64, String), KernelError> {
        let tx_lock = self.lock_tx();
        let _tx_guard = lock_with_tx_contention_hook(&tx_lock);
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let kind = receipt_kind.into();
        let key = idempotency_key.into();
        let digest = payload_digest.into();
        let resp = response_json.into();
        if key.is_empty() || digest.is_empty() || kind.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "replay key, kind, and payload digest must be non-empty".to_string(),
            ));
        }
        let cur_rev = st
            .partitions
            .get(&self.partition)
            .map_or(0, |p| p.tx_revision);
        if let Some(exp) = expected_revision {
            if cur_rev != exp {
                return Err(KernelError::StaleRevision);
            }
        }
        if let Some(ps_ref) = st.partitions.get(&self.partition) {
            if let Some(existing) = ps_ref
                .volatile_replay_records
                .get(&key)
                .or_else(|| ps_ref.replay_records.get(&key))
            {
                if existing.receipt_kind != kind {
                    return Err(KernelError::ReceiptKindMismatch);
                }
                if existing.payload_digest != digest {
                    return Err(KernelError::IdempotencyMismatch);
                }
                return Err(KernelError::Conflict);
            }
            if ps_ref.volatile_replay_records.len() + ps_ref.replay_records.len()
                >= MAX_REPLAY_RECORDS
            {
                return Err(KernelError::ReplayCapacityExceeded);
            }
        }
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let mut candidate = ps.graph.snapshot();
        for node in nodes {
            candidate = candidate.with_node_added(node);
        }
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let rec = DurableReplayRecord::new_validated(
            kind,
            key.clone(),
            self.partition.clone(),
            digest,
            resp,
            next_rev,
        )?;
        ps.replace_graph_preserving_ownership(candidate)?;
        ps.volatile_replay_records.insert(key, rec);
        ps.tx_revision = next_rev;
        Ok((next_rev, ps.graph.canonical_hash()))
    }

    /// Atomic expected-revision branch commit (`C01`, `R28-12`): verifies `expected_revision`
    /// under the **exact same `tx_lock` + `HostState` mutex** that authorizes the commit!
    pub fn in_branch_if_revision<F, T>(
        &self,
        expected_revision: u64,
        f: F,
    ) -> Result<(T, String, u64), KernelError>
    where
        F: FnOnce(&mut GraphState) -> Result<T, KernelError>,
    {
        let (base_hash, mut branch) = {
            let st = self.state.lock();
            check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
            let ps = st.partitions.get(&self.partition);
            let rev = ps.map_or(0, |p| p.tx_revision);
            if rev != expected_revision {
                return Err(KernelError::StaleRevision);
            }
            let current = ps.map(|p| p.graph.clone()).unwrap_or_default();
            (current.canonical_hash(), current.snapshot())
        };
        let value = f(&mut branch)?;
        let tx_lock = self.lock_tx();
        let _tx_guard = lock_with_tx_contention_hook(&tx_lock);
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let current_rev = st
            .partitions
            .get(&self.partition)
            .map_or(0, |p| p.tx_revision);
        let current_hash = st
            .partitions
            .get(&self.partition)
            .map(|p| p.graph.canonical_hash())
            .unwrap_or_else(|| GraphState::default().canonical_hash());
        if current_rev != expected_revision || current_hash != base_hash {
            return Err(KernelError::StaleRevision);
        }
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        ps.replace_graph_preserving_ownership(branch)?;
        ps.tx_revision = next_rev;
        Ok((value, ps.graph.canonical_hash(), next_rev))
    }

    /// Isolated branch helper: mutates a copy-on-write snapshot outside locks and
    /// commits via CAS on BOTH `tx_revision` AND canonical hash, preserving ownership.
    pub fn in_branch<F, T>(&self, f: F) -> Result<(T, String), KernelError>
    where
        F: FnOnce(&mut GraphState) -> Result<T, KernelError>,
    {
        let (base_rev, base_hash, mut branch) = {
            let st = self.state.lock();
            check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
            let ps = st.partitions.get(&self.partition);
            let rev = ps.map_or(0, |p| p.tx_revision);
            let current = ps.map(|p| p.graph.clone()).unwrap_or_default();
            (rev, current.canonical_hash(), current.snapshot())
        };
        let value = f(&mut branch)?;
        let tx_lock = self.lock_tx();
        let _tx_guard = lock_with_tx_contention_hook(&tx_lock);
        let mut st = self.state.lock();
        check_grant_and_not_fenced(&st, &self.partition, self.epoch)?;
        let current_rev = st
            .partitions
            .get(&self.partition)
            .map_or(0, |p| p.tx_revision);
        let current_hash = st
            .partitions
            .get(&self.partition)
            .map(|p| p.graph.canonical_hash())
            .unwrap_or_else(|| GraphState::default().canonical_hash());
        if current_rev != base_rev || current_hash != base_hash {
            return Err(KernelError::StaleRevision);
        }
        let ps = st.partitions.entry(self.partition.clone()).or_default();
        let next_rev = ps
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        ps.replace_graph_preserving_ownership(branch)?;
        ps.tx_revision = next_rev;
        Ok((value, ps.graph.canonical_hash()))
    }
}
