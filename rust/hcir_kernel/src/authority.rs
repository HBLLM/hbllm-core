//! Scoped workspace authority boundary (G13, G14, G15, G16).
//!
//! - Constructors for `Partition`, `GrantEpoch`, `WorkspaceHandle`, `ReadView`,
//!   and `CommitPort` are private to this module so external callers cannot
//!   forge grants or bypass authorization.
//! - `ReadView` exposes only read operations (compile-time write denial).
//! - Revoking and regranting increments `GrantEpoch`, so old handles remain
//!   permanently denied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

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
    Io(String),
    Codec(String),
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

#[derive(Default)]
struct HostState {
    grants: BTreeMap<Partition, (GrantEpoch, bool)>,
    graphs: BTreeMap<Partition, GraphState>,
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

    /// Grant or revoke access for an authenticated `(tenant, workspace, principal)`.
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
        let mut st = self.state.lock();
        let next = match st.grants.get(&partition).copied() {
            Some((epoch, _)) => GrantEpoch(epoch.0.checked_add(1).ok_or(KernelError::Exhausted)?),
            None => GrantEpoch(1),
        };
        st.grants.insert(partition, (next, allow));
        Ok(next)
    }

    /// Convenience alias for `set_access(..., false)`.
    pub fn revoke(
        &self,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Result<GrantEpoch, KernelError> {
        self.set_access(tenant_id, workspace_id, principal_id, false)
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

    /// Revalidate that `ws` belongs to this host and still holds an active grant epoch (item 4).
    pub(crate) fn check_handle_live(&self, ws: &WorkspaceHandle) -> Result<(), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)
    }

    /// Export a verified copy of the workspace's graph state (M02).
    /// Rejects handles from another host, revoked/stale epochs, and missing partitions.
    pub(crate) fn export_partition_checked(
        &self,
        ws: &WorkspaceHandle,
    ) -> Result<(Partition, GraphState), KernelError> {
        if ws.host_id != self.host_id {
            return Err(KernelError::Denied);
        }
        let st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        let graph = st
            .graphs
            .get(&ws.partition)
            .cloned()
            .ok_or(KernelError::Denied)?;
        Ok((ws.partition.clone(), graph))
    }

    /// Import a verified graph state into the workspace's own partition (M02).
    /// Rejects cross-host handles, revoked epochs, owner mismatch, and stale destinations.
    pub(crate) fn import_partition_checked(
        &self,
        ws: &WorkspaceHandle,
        owner: &Partition,
        graph: GraphState,
        expected_current_hash: Option<&str>,
    ) -> Result<String, KernelError> {
        if ws.host_id != self.host_id || owner != &ws.partition {
            return Err(KernelError::Denied);
        }
        let mut st = self.state.lock();
        check_grant(&st, &ws.partition, ws.epoch)?;
        if let Some(exp) = expected_current_hash {
            let current_hash = st
                .graphs
                .get(&ws.partition)
                .cloned()
                .unwrap_or_default()
                .canonical_hash();
            if current_hash != exp {
                return Err(KernelError::StaleRevision);
            }
        }
        let hash = graph.canonical_hash();
        st.graphs.insert(ws.partition.clone(), graph);
        Ok(hash)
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
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .and_then(|g| g.get_node(id).cloned()))
    }

    pub fn get_edge(&self, id: &str) -> Result<Option<FastEdge>, KernelError> {
        let st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .and_then(|g| g.get_edge(id).cloned()))
    }

    pub fn node_count(&self) -> Result<usize, KernelError> {
        let st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .map_or(0, GraphState::node_count))
    }

    pub fn edge_count(&self) -> Result<usize, KernelError> {
        let st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .map_or(0, GraphState::edge_count))
    }

    pub fn canonical_hash(&self) -> Result<String, KernelError> {
        let st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .cloned()
            .unwrap_or_default()
            .canonical_hash())
    }

    pub fn snapshot(&self) -> Result<GraphState, KernelError> {
        let st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        Ok(st
            .graphs
            .get(&self.partition)
            .cloned()
            .unwrap_or_default()
            .snapshot())
    }
}

/// Scoped write port. Rechecks grant epoch on every mutation (G16).
pub struct CommitPort {
    state: Arc<Mutex<HostState>>,
    partition: Partition,
    epoch: GrantEpoch,
}

impl CommitPort {
    pub fn upsert_node(&self, node: FastNode) -> Result<String, KernelError> {
        let mut st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        let next = st
            .graphs
            .get(&self.partition)
            .cloned()
            .unwrap_or_default()
            .with_node_added(node);
        let hash = next.canonical_hash();
        st.graphs.insert(self.partition.clone(), next);
        Ok(hash)
    }

    pub fn upsert_edge(&self, edge: FastEdge) -> Result<String, KernelError> {
        let mut st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        let next = st
            .graphs
            .get(&self.partition)
            .cloned()
            .unwrap_or_default()
            .with_edge_added(edge);
        let hash = next.canonical_hash();
        st.graphs.insert(self.partition.clone(), next);
        Ok(hash)
    }

    /// Replace partition graph only if current hash matches `expected_hash` (CAS).
    pub fn commit_if_hash_matches(
        &self,
        expected_hash: &str,
        candidate: GraphState,
    ) -> Result<String, KernelError> {
        let mut st = self.state.lock();
        check_grant(&st, &self.partition, self.epoch)?;
        let current_hash = st
            .graphs
            .get(&self.partition)
            .cloned()
            .unwrap_or_default()
            .canonical_hash();
        if current_hash != expected_hash {
            return Err(KernelError::StaleRevision);
        }
        let next_hash = candidate.canonical_hash();
        st.graphs.insert(self.partition.clone(), candidate);
        Ok(next_hash)
    }

    /// Isolated branch helper: mutates a copy-on-write snapshot and commits via CAS
    /// only if the closure succeeds; any error leaves the workspace untouched.
    pub fn in_branch<F, T>(&self, f: F) -> Result<(T, String), KernelError>
    where
        F: FnOnce(&mut GraphState) -> Result<T, KernelError>,
    {
        let (base_hash, mut branch) = {
            let st = self.state.lock();
            check_grant(&st, &self.partition, self.epoch)?;
            let current = st.graphs.get(&self.partition).cloned().unwrap_or_default();
            (current.canonical_hash(), current.snapshot())
        };
        let value = f(&mut branch)?;
        let new_hash = self.commit_if_hash_matches(&base_hash, branch)?;
        Ok((value, new_hash))
    }
}
