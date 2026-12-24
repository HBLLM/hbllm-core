//! Durable file-backed workspace snapshot + OS-locked publication store (items 1, 2, 4, 5, 6, 8).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::authority::{
    Host, KernelError, NodeContribution, NodeOwner, Partition, PartitionState, RecoveryContext,
    StorageIdentity, WorkspaceHandle, WorkspaceSnapshotCapture,
};
use crate::ontology::{
    Envelope, CAPABILITY_ABI_VERSION, CODEC_VERSION, SCHEMA_VERSION, STORAGE_VERSION,
};
use crate::publication::{
    DerivedWorkTicket, DurableIndexReceipt, ProjectionKind, PublicationLedger, PublishOutcome,
};

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "failpoints")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistFailpoint {
    BeforeRename,
    AfterRenameBeforeDirSync,
    AfterRenameBeforeInstall,
    FinalSaveFail,
}

#[cfg(feature = "failpoints")]
pub type PersistPauseHook = std::sync::Arc<dyn Fn(PersistPausePoint) + Send + Sync>;

#[cfg(feature = "failpoints")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistPausePoint {
    AfterStagingBeforeRename,
    AfterRenameBeforeHostInstall,
    AfterApprovalBeforeRemoval,
    AfterRemovalBeforeConfirmation,
}

#[cfg(feature = "failpoints")]
thread_local! {
    static NEXT_PERSIST_FAILPOINT: std::cell::Cell<Option<PersistFailpoint>> =
        const { std::cell::Cell::new(None) };
    static PAUSE_HOOK: std::cell::RefCell<Option<PersistPauseHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "failpoints")]
pub fn arm_persist_failpoint(fp: Option<PersistFailpoint>) {
    NEXT_PERSIST_FAILPOINT.with(|c| c.set(fp));
}

#[cfg(feature = "failpoints")]
pub fn set_persist_pause_hook(hook: Option<PersistPauseHook>) {
    PAUSE_HOOK.with(|h| *h.borrow_mut() = hook);
}

#[cfg(feature = "failpoints")]
pub(crate) fn fire_pause_hook(point: PersistPausePoint) {
    let hook = PAUSE_HOOK.with(|h| h.borrow().clone());
    if let Some(cb) = hook {
        cb(point);
    }
}

#[cfg(feature = "failpoints")]
pub(crate) fn take_post_write_install_fail() -> bool {
    take_persist_failpoint(PersistFailpoint::AfterRenameBeforeInstall)
}

#[cfg(feature = "failpoints")]
fn take_persist_failpoint(expected: PersistFailpoint) -> bool {
    NEXT_PERSIST_FAILPOINT.with(|c| {
        if c.get() == Some(expected) {
            c.set(None);
            true
        } else {
            false
        }
    })
}

/// Item 1: Canonical node representation using `BTreeMap` for deterministic serialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CanonicalNode {
    id: String,
    node_type: String,
    lifecycle: String,
    properties: BTreeMap<String, String>,
    created_at: f64,
}

impl From<FastNode> for CanonicalNode {
    fn from(n: FastNode) -> Self {
        Self {
            id: n.id,
            node_type: n.node_type,
            lifecycle: n.lifecycle,
            properties: n.properties.into_iter().collect(),
            created_at: n.created_at,
        }
    }
}

impl From<CanonicalNode> for FastNode {
    fn from(n: CanonicalNode) -> Self {
        Self {
            id: n.id,
            node_type: n.node_type,
            lifecycle: n.lifecycle,
            properties: n.properties.into_iter().collect(),
            created_at: n.created_at,
        }
    }
}

/// Item 1: Canonical edge representation using `BTreeMap` for deterministic serialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CanonicalEdge {
    id: String,
    edge_type: String,
    sources: Vec<String>,
    targets: Vec<String>,
    weight: f64,
    properties: BTreeMap<String, String>,
    created_at: f64,
}

impl From<FastEdge> for CanonicalEdge {
    fn from(e: FastEdge) -> Self {
        Self {
            id: e.id,
            edge_type: e.edge_type,
            sources: e.sources,
            targets: e.targets,
            weight: e.weight,
            properties: e.properties.into_iter().collect(),
            created_at: e.created_at,
        }
    }
}

impl From<CanonicalEdge> for FastEdge {
    fn from(e: CanonicalEdge) -> Self {
        Self {
            id: e.id,
            edge_type: e.edge_type,
            sources: e.sources,
            targets: e.targets,
            weight: e.weight,
            properties: e.properties.into_iter().collect(),
            created_at: e.created_at,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct PersistedGraph {
    nodes: Vec<CanonicalNode>,
    edges: Vec<CanonicalEdge>,
}

#[derive(Serialize, Deserialize)]
struct SnapshotBody {
    schema_version: String,
    codec_version: String,
    storage_version: String,
    capability_abi_version: String,
    owner_partition: Partition,
    /// Monotonic transaction revision captured inside the same `HostState` lock.
    #[serde(default)]
    tx_revision: u64,
    /// Item 2: Canonical graph hash bound inside the snapshot integrity envelope.
    graph_canonical_hash: String,
    optional_extensions: BTreeMap<String, String>,
    required_features: BTreeSet<String>,
    /// Tracks disjoint typed ownership of each graph node ID (`M1-19-05`).
    #[serde(default)]
    node_owners: BTreeMap<String, BTreeSet<NodeOwner>>,
    /// Per-source node contributions stored as sorted `(NodeOwner, NodeContribution)` pairs (`M1-19-06`).
    #[serde(default)]
    node_contributions: BTreeMap<String, Vec<(NodeOwner, NodeContribution)>>,
    graph: PersistedGraph,
    publication: PublicationLedger,
}

#[derive(Serialize, Deserialize)]
struct PersistedSnapshot {
    body: SnapshotBody,
    payload_digest: String,
}

fn digest_body(body: &SnapshotBody) -> Result<String, KernelError> {
    let bytes = serde_json::to_vec(body).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

pub(crate) fn acquire_os_lock(path: &Path) -> Result<File, KernelError> {
    let lock_path = path.with_extension("lock");
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| KernelError::Io(e.to_string()))?;
    file.lock().map_err(|e| KernelError::Io(e.to_string()))?;
    Ok(file)
}

fn write_staged_synced(path: &Path, bytes: &[u8]) -> Result<std::path::PathBuf, KernelError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
    }
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("tmp.{}.{}", std::process::id(), seq));
    let mut file = File::create(&tmp_path).map_err(|e| KernelError::Io(e.to_string()))?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(KernelError::Io(err.to_string()));
    }
    drop(file);
    Ok(tmp_path)
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> Result<(), KernelError> {
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(dir)
            .and_then(|f| f.sync_all())
            .map_err(|e| KernelError::Io(e.to_string()))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> Result<(), KernelError> {
    Ok(())
}

fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> Result<(), KernelError> {
    let tmp_path = write_staged_synced(path, bytes)?;
    fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
    sync_parent_dir(path)?;
    Ok(())
}

/// Host-local durable uncertainty fence sidecar (`<snapshot>.fence`).
/// Never written into portable `SnapshotBody` JSON; allows a fresh `Host` after process
/// restart to reject older backups or divergent same-revision snapshots before clearing.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
struct FenceSidecar {
    partition: Partition,
    last_verified_digest: Option<String>,
    candidate_revision: u64,
    candidate_digest: String,
    base_revision: u64,
}

fn fence_sidecar_path(snapshot_path: &Path) -> std::path::PathBuf {
    snapshot_path.with_extension("fence")
}

pub(crate) fn write_fence_sidecar(snapshot_path: &Path, ctx: &RecoveryContext) {
    let rec = FenceSidecar {
        partition: ctx.partition.clone(),
        last_verified_digest: ctx.last_verified_digest.clone(),
        candidate_revision: ctx.candidate_revision,
        candidate_digest: ctx.candidate_digest.clone(),
        base_revision: ctx.base_revision,
    };
    if let Ok(bytes) = serde_json::to_vec_pretty(&rec) {
        let _ = write_file_atomic_synced(&fence_sidecar_path(snapshot_path), &bytes);
    }
}

fn read_fence_sidecar(snapshot_path: &Path) -> Result<Option<FenceSidecar>, KernelError> {
    let fpath = fence_sidecar_path(snapshot_path);
    let bytes = match fs::read(&fpath) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(KernelError::Io(e.to_string())),
    };
    let rec: FenceSidecar =
        serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(Some(rec))
}

fn clear_fence_sidecar(snapshot_path: &Path) {
    let fpath = fence_sidecar_path(snapshot_path);
    match fs::remove_file(&fpath) {
        Ok(()) => {
            let _ = sync_parent_dir(&fpath);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => {}
    }
}

struct ValidatedSnapshot {
    snap: PersistedSnapshot,
    graph: GraphState,
    graph_hash: String,
    node_contributions: BTreeMap<String, BTreeMap<NodeOwner, NodeContribution>>,
}

/// Shared integrity, schema, ownership, and graph-hash validator used by
/// `write_capture_locked`, `peek_disk_digest_locked`, and `restore_owned_locked` (`M1-21-01`).
fn validate_snapshot_bytes(
    bytes: &[u8],
    expected_partition: &Partition,
    supported_features: &BTreeSet<String>,
) -> Result<ValidatedSnapshot, KernelError> {
    let mut snap: PersistedSnapshot =
        serde_json::from_slice(bytes).map_err(|e| KernelError::Codec(e.to_string()))?;

    // Check ownership BEFORE digest/schema/graph checks so foreign tenants
    // cannot probe integrity or schema details of another workspace's file.
    if snap.body.owner_partition != *expected_partition {
        return Err(KernelError::Denied);
    }

    let computed = digest_body(&snap.body)?;
    if computed != snap.payload_digest {
        return Err(KernelError::Conflict);
    }

    let env = Envelope {
        schema_version: snap.body.schema_version.clone(),
        codec_version: snap.body.codec_version.clone(),
        storage_version: snap.body.storage_version.clone(),
        capability_abi_version: snap.body.capability_abi_version.clone(),
        payload_json: String::new(),
        optional_extensions: snap.body.optional_extensions.clone(),
        required_features: snap.body.required_features.clone(),
    };
    env.validate(supported_features)?;

    let mut graph = GraphState::new();
    for node in &snap.body.graph.nodes {
        graph = graph.with_node_added(FastNode::from(node.clone()));
    }
    for edge in &snap.body.graph.edges {
        graph = graph.with_edge_added(FastEdge::from(edge.clone()));
    }

    let graph_hash = graph.canonical_hash();
    if graph_hash != snap.body.graph_canonical_hash {
        return Err(KernelError::Conflict);
    }
    if !snap
        .body
        .publication
        .verify_all_belong_to(&expected_partition.canonical_id())
    {
        return Err(KernelError::Denied);
    }

    // Migrate pre-Session-19 pending_by_kind/visible_by_kind/pending_deletions_by_kind
    // losslessly into Session 19's `pending_obligations` and `materialized_targets`.
    snap.body.publication.migrate_legacy_entries();

    let node_contributions: BTreeMap<String, BTreeMap<NodeOwner, NodeContribution>> = snap
        .body
        .node_contributions
        .iter()
        .map(|(nid, vec)| (nid.clone(), vec.iter().cloned().collect()))
        .collect();

    Ok(ValidatedSnapshot {
        snap,
        graph,
        graph_hash,
        node_contributions,
    })
}

/// Atomic, integrity-checked, OS-locked, authority-scoped persistence helper (items 1, 4, 5, 8).
pub struct DurableWorkspaceStore;

impl DurableWorkspaceStore {
    /// Read and validate the on-disk snapshot `payload_digest` while holding `acquire_os_lock`.
    /// Returns `Ok(None)` only on `NotFound`; propagates ownership, integrity, schema, I/O,
    /// and codec errors (`M1-21-01`).
    pub(crate) fn peek_disk_digest_locked(
        path: &Path,
        expected_partition: &Partition,
        supported_features: &BTreeSet<String>,
    ) -> Result<Option<String>, KernelError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };
        let validated = validate_snapshot_bytes(&bytes, expected_partition, supported_features)?;
        Ok(Some(validated.snap.payload_digest))
    }

    /// Workspace-owned consistent snapshot save (items 1, 2, 9, 10).
    /// Captures graph, `tx_revision`, publication ledger, pending work, tombstones,
    /// and unknown schema extensions atomically from ONE `HostState` lock acquisition.
    /// No independently supplied `PublicationLedger` or extensions parameter exists.
    pub fn save_owned(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_disk_digest: Option<&str>,
    ) -> Result<(String, String), KernelError> {
        let _lock = acquire_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        Self::save_owned_locked(path, host, ws, expected_disk_digest, None)
    }

    /// Same as `save_owned`, for callers already holding `acquire_os_lock(path)`,
    /// with optional byte-size budget (`KernelError::Exhausted` on overrun).
    pub(crate) fn save_owned_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_disk_digest: Option<&str>,
        max_snapshot_bytes: Option<usize>,
    ) -> Result<(String, String), KernelError> {
        host.check_handle_live(ws)?;
        let capture = host.capture_workspace_snapshot(ws)?;
        let base_rev = capture.tx_revision;
        Self::write_capture_locked(
            path,
            host,
            ws,
            base_rev,
            capture,
            expected_disk_digest,
            max_snapshot_bytes,
        )
    }

    /// Persist a **private staged candidate** `PartitionState` without touching live
    /// `HostState` (`M1-19-02`). Concurrent readers see ONLY committed state while saving.
    pub(crate) fn save_candidate_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        base_rev: u64,
        candidate: &PartitionState,
        expected_disk_digest: Option<&str>,
        max_snapshot_bytes: Option<usize>,
    ) -> Result<(String, String), KernelError> {
        host.check_handle_live(ws)?;
        let capture = WorkspaceSnapshotCapture {
            owner_partition: ws.partition_clone(),
            graph: candidate.graph.clone(),
            tx_revision: candidate.tx_revision,
            publication: candidate.publication.clone(),
            optional_extensions: candidate.optional_extensions.clone(),
            required_features: candidate.required_features.clone(),
            node_owners: candidate.node_owners.clone(),
            node_contributions: candidate.node_contributions.clone(),
        };
        Self::write_capture_locked(
            path,
            host,
            ws,
            base_rev,
            capture,
            expected_disk_digest,
            max_snapshot_bytes,
        )
    }

    fn write_capture_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        base_rev: u64,
        capture: WorkspaceSnapshotCapture,
        expected_disk_digest: Option<&str>,
        max_snapshot_bytes: Option<usize>,
    ) -> Result<(String, String), KernelError> {
        if capture.owner_partition != ws.partition_clone() {
            return Err(KernelError::Denied);
        }
        // Distinguish NotFound from permission/metadata/corruption errors (`M1-21-01`).
        match fs::read(path) {
            Ok(bytes) => {
                let expected = expected_disk_digest.ok_or(KernelError::StaleRevision)?;
                let existing = validate_snapshot_bytes(
                    &bytes,
                    &ws.partition_clone(),
                    &capture.required_features,
                )?;
                if existing.snap.payload_digest != expected {
                    return Err(KernelError::StaleRevision);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if expected_disk_digest.is_some() {
                    return Err(KernelError::StaleRevision);
                }
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        }
        if !capture
            .publication
            .verify_all_belong_to(&ws.partition_key())
        {
            return Err(KernelError::Denied);
        }

        let candidate_state = PartitionState {
            graph: capture.graph.clone(),
            tx_revision: capture.tx_revision,
            publication: capture.publication.clone(),
            optional_extensions: capture.optional_extensions.clone(),
            required_features: capture.required_features.clone(),
            node_owners: capture.node_owners.clone(),
            node_contributions: capture.node_contributions.clone(),
        };
        let graph_canonical_hash = capture.graph.canonical_hash();
        let mut nodes: Vec<CanonicalNode> = capture
            .graph
            .nodes
            .keys()
            .filter_map(|k| capture.graph.nodes.get(k).cloned().map(CanonicalNode::from))
            .collect();
        nodes.sort_by(|a, b| a.id.cmp(&b.id));

        let mut edges: Vec<CanonicalEdge> = capture
            .graph
            .edges
            .keys()
            .filter_map(|k| capture.graph.edges.get(k).cloned().map(CanonicalEdge::from))
            .collect();
        edges.sort_by(|a, b| a.id.cmp(&b.id));

        let node_contributions: BTreeMap<String, Vec<(NodeOwner, NodeContribution)>> = capture
            .node_contributions
            .into_iter()
            .map(|(nid, map)| (nid, map.into_iter().collect()))
            .collect();

        let body = SnapshotBody {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            owner_partition: capture.owner_partition,
            tx_revision: capture.tx_revision,
            graph_canonical_hash: graph_canonical_hash.clone(),
            optional_extensions: capture.optional_extensions,
            required_features: capture.required_features,
            node_owners: capture.node_owners,
            node_contributions,
            graph: PersistedGraph { nodes, edges },
            publication: capture.publication,
        };
        let payload_digest = digest_body(&body)?;
        let snap = PersistedSnapshot {
            body,
            payload_digest: payload_digest.clone(),
        };
        let bytes =
            serde_json::to_vec_pretty(&snap).map_err(|e| KernelError::Codec(e.to_string()))?;
        if let Some(limit) = max_snapshot_bytes {
            if bytes.len() > limit {
                return Err(KernelError::Exhausted);
            }
        }
        let tmp_path = write_staged_synced(path, &bytes)?;

        if let Err(err) = host.check_handle_live(ws) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        #[cfg(feature = "failpoints")]
        if take_persist_failpoint(PersistFailpoint::FinalSaveFail) {
            let _ = fs::remove_file(&tmp_path);
            return Err(KernelError::Io("injected final save failure".into()));
        }
        #[cfg(feature = "failpoints")]
        fire_pause_hook(PersistPausePoint::AfterStagingBeforeRename);
        #[cfg(feature = "failpoints")]
        if take_persist_failpoint(PersistFailpoint::BeforeRename) {
            let _ = fs::remove_file(&tmp_path);
            return Err(KernelError::Io("injected failure before rename".into()));
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(KernelError::Io(err.to_string()));
        }
        // Rename ALREADY succeeded! Any directory-sync failure below means the new
        // snapshot is on disk with uncertain power-loss durability: fence the shared
        // partition directly at this common boundary with trusted RecoveryContext (`M1-21-02`).
        let mk_ctx = || RecoveryContext {
            partition: ws.partition_clone(),
            storage_identity: StorageIdentity::from_path(path),
            last_verified_digest: expected_disk_digest.map(str::to_string),
            candidate_revision: candidate_state.tx_revision,
            candidate_digest: payload_digest.clone(),
            base_revision: base_rev,
            candidate_state: candidate_state.clone(),
        };
        #[cfg(feature = "failpoints")]
        if take_persist_failpoint(PersistFailpoint::AfterRenameBeforeDirSync) {
            let ctx = mk_ctx();
            write_fence_sidecar(path, &ctx);
            host.fence_partition_with_context(ws, ctx);
            return Err(KernelError::UncertainCommit(
                "injected dir sync failure after rename".into(),
            ));
        }
        if let Err(err) = sync_parent_dir(path) {
            let ctx = mk_ctx();
            write_fence_sidecar(path, &ctx);
            host.fence_partition_with_context(ws, ctx);
            return Err(KernelError::UncertainCommit(format!(
                "parent directory sync failed after rename: {err}"
            )));
        }
        #[cfg(feature = "failpoints")]
        fire_pause_hook(PersistPausePoint::AfterRenameBeforeHostInstall);
        Ok((graph_canonical_hash, payload_digest))
    }

    /// Restore a verified workspace-owned snapshot atomically into `ws`'s partition.
    /// Returns `(graph_hash, disk_payload_digest, tx_revision)`.
    pub fn restore_owned(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_tx_revision: Option<u64>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        let _lock = acquire_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        Self::restore_owned_locked(path, host, ws, expected_tx_revision, supported_features)
    }

    /// Same as `restore_owned`, for callers already holding `acquire_os_lock(path)`.
    pub(crate) fn restore_owned_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_tx_revision: Option<u64>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        host.check_handle_authorized(ws)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let validated = validate_snapshot_bytes(&bytes, &ws.partition_clone(), supported_features)?;
        let source_identity = StorageIdentity::from_path(path);
        let tx_rev = validated.snap.body.tx_revision;
        let payload_digest = validated.snap.payload_digest;
        let expected_graph_hash = validated.graph_hash;

        // Enforce durable `<snapshot>.fence` sidecar across process restarts!
        if let Some(sidecar) = read_fence_sidecar(path)? {
            if sidecar.partition != ws.partition_clone() {
                return Err(KernelError::Denied);
            }
            let exact_candidate =
                payload_digest == sidecar.candidate_digest && tx_rev == sidecar.candidate_revision;
            if !exact_candidate {
                return Err(KernelError::Conflict);
            }
        }

        let graph_hash = host.restore_workspace_snapshot(
            ws,
            WorkspaceSnapshotCapture {
                owner_partition: validated.snap.body.owner_partition,
                graph: validated.graph,
                tx_revision: tx_rev,
                publication: validated.snap.body.publication,
                optional_extensions: validated.snap.body.optional_extensions,
                required_features: validated.snap.body.required_features,
                node_owners: validated.snap.body.node_owners,
                node_contributions: validated.node_contributions,
            },
            expected_tx_revision,
            &source_identity,
            &payload_digest,
        )?;
        // Only clear the durable fence sidecar once parent directory is synced and
        // verified state is installed cleanly.
        if fence_sidecar_path(path).exists() {
            sync_parent_dir(path)?;
            clear_fence_sidecar(path);
        }
        debug_assert_eq!(graph_hash, expected_graph_hash);
        Ok((graph_hash, payload_digest, tx_rev))
    }

    /// Explicit, auditable administrative reconciliation for a fenced partition when
    /// another writer legitimately advanced the authoritative snapshot beyond pending
    /// replay (`R5` extended write). Never accepts older backups, same-revision
    /// divergences, alternate paths, or mismatched `expected_disk_digest`.
    pub fn reconcile_fenced_to_authoritative(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_base_revision: u64,
        expected_disk_digest: &str,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        let _lock = acquire_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        host.check_handle_authorized(ws)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let validated = validate_snapshot_bytes(&bytes, &ws.partition_clone(), supported_features)?;
        let source_identity = StorageIdentity::from_path(path);
        let tx_rev = validated.snap.body.tx_revision;
        let payload_digest = validated.snap.payload_digest;
        let graph_hash = host.reconcile_workspace_snapshot(
            ws,
            WorkspaceSnapshotCapture {
                owner_partition: validated.snap.body.owner_partition,
                graph: validated.graph,
                tx_revision: tx_rev,
                publication: validated.snap.body.publication,
                optional_extensions: validated.snap.body.optional_extensions,
                required_features: validated.snap.body.required_features,
                node_owners: validated.snap.body.node_owners,
                node_contributions: validated.node_contributions,
            },
            expected_base_revision,
            expected_disk_digest,
            &source_identity,
            &payload_digest,
        )?;
        sync_parent_dir(path)?;
        clear_fence_sidecar(path);
        Ok((graph_hash, payload_digest, tx_rev))
    }

    /// Return the current on-disk `payload_digest` without modifying state (for CAS saves).
    pub fn peek_disk_digest(path: &Path) -> Result<String, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
        Ok(snap.payload_digest)
    }
}

/// Pure-Rust cross-process OS-locked durable store for `PublicationLedger` (items 2, 5, 6).
pub struct DurablePublicationStore;

impl DurablePublicationStore {
    /// Load raw publication ledger (host/storage internal only).
    pub fn load(path: &Path) -> Result<PublicationLedger, KernelError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(PublicationLedger::new());
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };
        serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))
    }

    fn write_atomic(path: &Path, ledger: &PublicationLedger) -> Result<(), KernelError> {
        let bytes =
            serde_json::to_vec_pretty(ledger).map_err(|e| KernelError::Codec(e.to_string()))?;
        write_file_atomic_synced(path, &bytes)
    }

    /// Item 2 & 6: Workspace-bound commit scheduling multiple projections under one generation.
    pub fn commit_projections_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        projection_kinds: &[ProjectionKind],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let mut ledger = Self::load(path)?;
        let tickets = ledger.commit_document_with_projections(
            ws.partition_key(),
            doc_id,
            payload,
            transform_version,
            projection_kinds,
        )?;
        host.check_handle_live(ws)?;
        Self::write_atomic(path, &ledger)?;
        Ok(tickets)
    }

    /// Phase 1: Validate `ticket` is approved to start writing to the derived index
    /// while **retaining** it in `pending` until durable confirmation.
    pub fn begin_publish_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let ledger = Self::load(path)?;
        Ok(ledger.begin_publish(ticket, rendered_payload))
    }

    /// Two-phase coordinated publication: holds the OS lock across approval check,
    /// derived index write closure (`write_index`), receipt verification, auth recheck,
    /// and durable ledger confirmation.
    /// - `write_index` must return a verified `DurableIndexReceipt` matching `ticket`
    ///   and `rendered_payload`.
    /// - If `ticket` is superseded before entering the lock, `write_index` is NEVER called.
    /// - If `write_index` fails (or process crashes), `pending` stays durable for recovery.
    pub fn execute_coordinated_publish_for_ws<F>(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        write_index: F,
    ) -> Result<PublishOutcome, KernelError>
    where
        F: FnOnce(&DerivedWorkTicket) -> Result<DurableIndexReceipt, KernelError>,
    {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let mut ledger = Self::load(path)?;
        let approval = ledger.begin_publish(ticket, rendered_payload);
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }

        let receipt = write_index(ticket)?;
        let expected_out = blake3::hash(rendered_payload.as_bytes())
            .to_hex()
            .to_string();
        if receipt.ticket() != ticket || receipt.output_digest() != expected_out {
            return Err(KernelError::Conflict);
        }
        receipt.verify_on_disk()?;

        host.check_handle_live(ws)?;
        let final_outcome = ledger.publish_projection(ticket, rendered_payload);
        if final_outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(final_outcome)
    }

    /// Item 9: Automatic startup pending-work recovery for `ws` without manual ticket
    /// resubmission. Replays all retained pending tickets via coordinated publication
    /// and returns the count of newly published tickets (`0` when already converged).
    pub fn recover_pending_for_ws<F>(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        mut persist_one: F,
    ) -> Result<usize, KernelError>
    where
        F: FnMut(&DerivedWorkTicket, &str) -> Result<DurableIndexReceipt, KernelError>,
    {
        let pending = Self::pending_tickets_for_ws(path, host, ws)?;
        let mut recovered = 0usize;
        for ticket in pending {
            let live_payload = {
                let _lock = acquire_os_lock(path)?;
                host.check_handle_live(ws)?;
                let ledger = Self::load(path)?;
                ledger
                    .get(&ticket.partition_key, &ticket.doc_id)
                    .and_then(|d| d.live_payload.clone())
            };
            let Some(payload) = live_payload else {
                continue;
            };
            let out =
                Self::execute_coordinated_publish_for_ws(path, host, ws, &ticket, &payload, |t| {
                    persist_one(t, &payload)
                })?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }

    /// Item 2: Legacy direct ledger publish restricted to crate-internal tests/adapters.
    /// Production callers must use `execute_coordinated_publish_for_ws`.
    #[allow(dead_code)]
    pub(crate) fn publish_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            host.check_handle_live(ws)?;
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }

    /// Item 4: Workspace-bound tombstone commit.
    pub fn commit_tombstone_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let mut ledger = Self::load(path)?;
        let gen = ledger.commit_tombstone(&ws.partition_key(), doc_id)?;
        host.check_handle_live(ws)?;
        Self::write_atomic(path, &ledger)?;
        Ok(gen)
    }

    /// Item 4: Workspace-bound recovery query listing only this workspace's pending tickets.
    pub fn pending_tickets_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let ledger = Self::load(path)?;
        Ok(ledger.pending_tickets_for(&ws.partition_key()))
    }

    /// Workspace-bound query listing pending deletion tickets owned by `ws`.
    pub fn pending_deletion_tickets_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let ledger = Self::load(path)?;
        Ok(ledger.pending_deletion_tickets_for(&ws.partition_key()))
    }

    /// Two-phase coordinated deletion under the OS lock: approves deletion ticket
    /// BEFORE invoking `remove_index`, verifies `DurableDeletionReceipt` proving
    /// durable absence, re-checks handle authority, and persists confirmation.
    pub fn execute_coordinated_delete_for_ws<F>(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        adapter_id: &str,
        target_id: &str,
        remove_index: F,
    ) -> Result<PublishOutcome, KernelError>
    where
        F: FnOnce(
            &DerivedWorkTicket,
        ) -> Result<crate::publication::DurableDeletionReceipt, KernelError>,
    {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let mut ledger = Self::load(path)?;
        let approval = ledger.begin_deletion(ticket);
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }
        let receipt = remove_index(ticket)?;
        receipt.verify_persistent(adapter_id, target_id, ticket)?;
        host.check_handle_live(ws)?;
        let outcome = ledger.confirm_deletion(ticket);
        if outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }

    /// Item 4: Workspace-bound visible projection read.
    pub fn get_visible_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        kind: &ProjectionKind,
    ) -> Result<Option<crate::publication::PublishedProjection>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let ledger = Self::load(path)?;
        Ok(ledger
            .get_visible_kind(&ws.partition_key(), doc_id, kind)
            .cloned())
    }

    /// Workspace-bound commit helper returning a single ticket under `ws`.
    pub fn commit_document_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let mut tickets = Self::commit_projections_for_ws(
            path,
            host,
            ws,
            doc_id,
            payload,
            transform_version,
            &[kind],
        )?;
        Ok(tickets.remove(0))
    }

    /// Low-level unrestricted commit (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn commit_document(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let ticket =
            ledger.commit_document(partition_key, doc_id, payload, transform_version, kind)?;
        Self::write_atomic(path, &ledger)?;
        Ok(ticket)
    }

    /// Low-level unrestricted tombstone (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn commit_tombstone(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let gen = ledger.commit_tombstone(partition_key, doc_id)?;
        Self::write_atomic(path, &ledger)?;
        Ok(gen)
    }

    /// Low-level unrestricted publish (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn publish(
        path: &Path,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }
}
