//! Durable file-backed workspace snapshot + OS-locked publication store (items 1, 2, 4, 5, 6, 8).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::authority::{
    compute_response_digest, infer_historical_receipt_kind, validate_extension_key,
    DurableReplayRecord, Host, KernelError, NodeContribution, NodeOwner, Partition, PartitionState,
    PendingFinalizedRecovery, RecoveryCapability, RecoveryContext, RecoveryOp, RecoveryReceipt,
    StorageIdentity, WorkspaceHandle, WorkspaceSnapshotCapture, MAX_REPLAY_RECORDS,
    RECEIPT_SCHEMA_VERSION, RESERVED_REPLAY_EXT_PREFIX,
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
    RecoveryPrepareSerialize,
    RecoveryPrepareWrite,
    RecoveryPrepareFileSync,
    RecoveryPrepareRename,
    RecoveryPrepareDirSync,
    RecoveryRemoveFail,
    RecoveryRemoveDirSyncFail,
}

#[cfg(feature = "failpoints")]
pub type PersistPauseHook = std::sync::Arc<dyn Fn(PersistPausePoint) + Send + Sync>;

#[cfg(feature = "failpoints")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistPausePoint {
    AfterStagingBeforeRename,
    AfterPrepareBeforeRename,
    AfterRenameBeforeHostInstall,
    AfterRecoveryCompletedBeforeRemove,
    AfterAbortCompletedBeforeRemove,
    AfterPrepareBeforeReconcileCleanup,
    AfterApprovalBeforeRemoval,
    AfterRemovalBeforeConfirmation,
}

#[cfg(feature = "failpoints")]
pub type OsLockContentionHook = std::sync::Arc<dyn Fn(&Path) + Send + Sync>;

#[cfg(feature = "failpoints")]
static OS_LOCK_CONTENTION_HOOK: parking_lot::Mutex<Option<OsLockContentionHook>> =
    parking_lot::Mutex::new(None);

#[cfg(feature = "failpoints")]
pub fn set_os_lock_contention_hook(hook: Option<OsLockContentionHook>) {
    *OS_LOCK_CONTENTION_HOOK.lock() = hook;
}

#[cfg(feature = "failpoints")]
fn fire_os_lock_contention_hook(lock_path: &Path) {
    let hook = OS_LOCK_CONTENTION_HOOK.lock().clone();
    if let Some(cb) = hook {
        cb(lock_path);
    }
}

/// Centralized transaction phase classification (`M1-23-01`).
/// Production I/O errors AND injected failpoint I/O errors pass through this exact
/// same classifier so behavior is identical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PersistPhase {
    PrepareSerialize,
    PrepareWrite,
    PrepareFileSync,
    PrepareRename,
    PrepareDirSync,
    SnapshotRename,
    SnapshotDirSync,
    FinalizeWrite,
    FinalizeRemove,
    FinalizeDirSync,
}

fn classify_phase_error(phase: PersistPhase, detail: impl std::fmt::Display) -> KernelError {
    match phase {
        PersistPhase::PrepareSerialize => {
            KernelError::Codec(format!("recovery prepare serialize failed: {detail}"))
        }
        PersistPhase::PrepareWrite => {
            KernelError::Io(format!("recovery prepare write failed: {detail}"))
        }
        PersistPhase::PrepareFileSync => {
            KernelError::Io(format!("recovery prepare file sync failed: {detail}"))
        }
        PersistPhase::PrepareRename => {
            KernelError::Io(format!("recovery prepare rename failed: {detail}"))
        }
        PersistPhase::PrepareDirSync => KernelError::UncertainCommit(format!(
            "recovery prepare directory sync failed (outcome uncertain): {detail}"
        )),
        PersistPhase::SnapshotRename => {
            KernelError::Io(format!("snapshot rename failed before replace: {detail}"))
        }
        PersistPhase::SnapshotDirSync => KernelError::UncertainCommit(format!(
            "snapshot directory sync failed after rename (outcome uncertain): {detail}"
        )),
        PersistPhase::FinalizeWrite => KernelError::UncertainCommit(format!(
            "recovery record finalize write failed (outcome uncertain): {detail}"
        )),
        PersistPhase::FinalizeRemove => KernelError::UncertainCommit(format!(
            "recovery record removal failed after durable commit (outcome uncertain): {detail}"
        )),
        PersistPhase::FinalizeDirSync => KernelError::UncertainCommit(format!(
            "recovery metadata dir sync failed after removal (outcome uncertain): {detail}"
        )),
    }
}

#[cfg(feature = "failpoints")]
fn injected_io_err(fp: PersistFailpoint, msg: &str) -> Option<std::io::Error> {
    if take_persist_failpoint(fp) {
        Some(std::io::Error::other(msg.to_string()))
    } else {
        None
    }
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
    /// Kernel-owned durable replay records (`B02`; omitted when empty for backward compatibility).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    replay_records: BTreeMap<String, DurableReplayRecord>,
    /// Immediate predecessor snapshot `payload_digest` (`R31-02`; omitted when `None` for
    /// exact historical digest compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_digest: Option<String>,
    /// Bounded tail of ancestor snapshot `payload_digest`s proving state continuity
    /// independent of `replay_records` (`R31-02`; omitted when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lineage_digests: Vec<String>,
    graph: PersistedGraph,
    publication: PublicationLedger,
}

/// Maximum number of ancestor digests retained in `SnapshotBody::lineage_digests` (`R31-02`).
/// Beyond this window, automatic refresh fails closed (`Conflict`) and requires explicit reopen.
pub const LINEAGE_HISTORY_WINDOW: usize = 256;

#[derive(Serialize, Deserialize)]
struct PersistedSnapshot {
    body: SnapshotBody,
    payload_digest: String,
}

/// Historical Session 28 (`1e1e133a`) 5-field replay record schema (`R30-01`).
/// Preserves the exact original serialized field set so integrity hashing uses
/// the historical format without injecting Session 29+ fields.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct DurableReplayRecordV28 {
    idempotency_key: String,
    owner_partition: Partition,
    payload_digest: String,
    response_json: String,
    revision_after: u64,
}

#[derive(Serialize, Deserialize)]
struct SnapshotBodyV28 {
    schema_version: String,
    codec_version: String,
    storage_version: String,
    capability_abi_version: String,
    owner_partition: Partition,
    #[serde(default)]
    tx_revision: u64,
    graph_canonical_hash: String,
    optional_extensions: BTreeMap<String, String>,
    required_features: BTreeSet<String>,
    #[serde(default)]
    node_owners: BTreeMap<String, BTreeSet<NodeOwner>>,
    #[serde(default)]
    node_contributions: BTreeMap<String, Vec<(NodeOwner, NodeContribution)>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    replay_records: BTreeMap<String, DurableReplayRecordV28>,
    graph: PersistedGraph,
    publication: PublicationLedger,
}

#[derive(Serialize, Deserialize)]
struct PersistedSnapshotV28 {
    body: SnapshotBodyV28,
    payload_digest: String,
}

struct Blake3Writer(blake3::Hasher);

impl Write for Blake3Writer {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn digest_body(body: &SnapshotBody) -> Result<String, KernelError> {
    let mut w = Blake3Writer(blake3::Hasher::new());
    serde_json::to_writer(&mut w, body).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(w.0.finalize().to_hex().to_string())
}

fn digest_body_v28(body: &SnapshotBodyV28) -> Result<String, KernelError> {
    let mut w = Blake3Writer(blake3::Hasher::new());
    serde_json::to_writer(&mut w, body).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(w.0.finalize().to_hex().to_string())
}

#[derive(Deserialize)]
struct ReplaySchemaProbe {
    #[serde(default)]
    body: Option<ReplaySchemaProbeBody>,
}

#[derive(Deserialize)]
struct ReplaySchemaProbeBody {
    #[serde(default)]
    replay_records: Option<serde_json::Value>,
}

/// Detect whether raw snapshot bytes use Session 28's 5-field `replay_records` schema (`R30-01`).
/// Skips `graph`/`optional_extensions` linearly without building a multi-MB DOM tree.
/// Returns `Ok(true)` if ALL replay records lack modern envelope fields, `Ok(false)` if absent
/// or ALL carry modern fields, and `Err(UnsupportedSchema)` if mixed/ambiguous.
fn is_session28_replay_schema(bytes: &[u8]) -> Result<bool, KernelError> {
    let probe: ReplaySchemaProbe =
        serde_json::from_slice(bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
    let Some(records) = probe
        .body
        .and_then(|b| b.replay_records)
        .and_then(|v| match v {
            serde_json::Value::Object(m) => Some(m),
            _ => None,
        })
    else {
        return Ok(false);
    };
    if records.is_empty() {
        return Ok(false);
    }
    let mut v28_count = 0usize;
    let mut modern_count = 0usize;
    for val in records.values() {
        let Some(obj) = val.as_object() else {
            return Err(KernelError::UnsupportedSchema(
                "replay_records entry must be a JSON object".into(),
            ));
        };
        let has_modern = obj.contains_key("schema_version")
            || obj.contains_key("receipt_kind")
            || obj.contains_key("response_digest");
        if has_modern {
            modern_count += 1;
        } else {
            v28_count += 1;
        }
    }
    if v28_count > 0 && modern_count > 0 {
        return Err(KernelError::UnsupportedSchema(
            "mixed Session 28 and modern replay_records schemas in single snapshot".into(),
        ));
    }
    Ok(v28_count > 0)
}

const META_DIR_NAME: &str = ".hcir_meta";
const RECOVERY_RECORD_VERSION: u32 = 2;

/// Explicit recovery decision for an abandoned `Prepared` transaction (`M1-23-03`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedRecoveryChoice {
    /// Validate surviving staged candidate (`staged_file_name`) and promote it atomically.
    CommitStagedCandidate,
    /// Verify disk matches `previous_digest` (or missing on `is_initial_create`), drop
    /// only this operation's staged file, and restore previous state.
    AbortToPreviousState,
    /// Accept a strictly newer authoritative snapshot (`tx_rev > candidate_revision`)
    /// matching `expected_disk_digest` — works in a fresh process without original `Host`.
    AcceptAuthoritativeDigest,
}

#[derive(Clone, Debug)]
struct SnapshotMetaPaths {
    meta_dir: std::path::PathBuf,
    lock_path: std::path::PathBuf,
    recovery_path: std::path::PathBuf,
    tmp_prefix: String,
    storage_key: String,
    legacy_fence_path: std::path::PathBuf,
}

/// Unambiguous metadata path derivation preserving the full snapshot filename
/// inside a reserved sibling `.hcir_meta/` directory (`Session 23 §2`).
fn derive_snapshot_meta_paths(snapshot_path: &Path) -> Result<SnapshotMetaPaths, KernelError> {
    let file_name = snapshot_path
        .file_name()
        .filter(|n| !n.is_empty() && *n != "." && *n != "..")
        .ok_or(KernelError::Conflict)?;
    let parent = match snapshot_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if parent
        .components()
        .any(|c| c.as_os_str() == std::ffi::OsStr::new(META_DIR_NAME))
    {
        return Err(KernelError::Conflict);
    }
    let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    let id_hex = blake3::hash(file_name.as_encoded_bytes())
        .to_hex()
        .to_string();
    let short_id = &id_hex[..32];
    let meta_dir = parent.join(META_DIR_NAME);
    Ok(SnapshotMetaPaths {
        lock_path: meta_dir.join(format!("{short_id}.lock")),
        recovery_path: meta_dir.join(format!("{short_id}.recovery.json")),
        tmp_prefix: format!("{short_id}.tmp"),
        storage_key: canon_parent.join(file_name).to_string_lossy().to_string(),
        legacy_fence_path: snapshot_path.with_extension("fence"),
        meta_dir,
    })
}

/// Public diagnostic helper returning the authoritative recovery record path for `snapshot_path`.
pub fn recovery_record_path(snapshot_path: &Path) -> Result<std::path::PathBuf, KernelError> {
    Ok(derive_snapshot_meta_paths(snapshot_path)?.recovery_path)
}

/// OS-managed lock for `DurablePublicationStore` (retains legacy `.lock` path for
/// `hcir-fixture-runner` and `multiprocess_publish`).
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

fn ensure_meta_dir_durable(meta_dir: &Path) -> Result<(), KernelError> {
    let created = !meta_dir.exists();
    fs::create_dir_all(meta_dir).map_err(|e| KernelError::Io(e.to_string()))?;
    if created {
        sync_parent_dir(meta_dir)?;
    }
    Ok(())
}

/// Unambiguous OS-managed lock for `DurableWorkspaceStore` and `WorkspaceRuntime`
/// keyed by the full snapshot filename hash inside `.hcir_meta/` (`Session 23 §2`).
/// Public cross-process advisory OS lock bound to a durable store/manifest path.
/// Reuses the exact same lock implementation as [`acquire_snapshot_os_lock`].
pub fn acquire_file_lock(path: &Path) -> Result<File, KernelError> {
    acquire_snapshot_os_lock(path)
}

pub(crate) fn acquire_snapshot_os_lock(snapshot_path: &Path) -> Result<File, KernelError> {
    let paths = derive_snapshot_meta_paths(snapshot_path)?;
    ensure_meta_dir_durable(&paths.meta_dir)?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&paths.lock_path)
        .map_err(|e| KernelError::Io(e.to_string()))?;
    #[cfg(feature = "failpoints")]
    {
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                fire_os_lock_contention_hook(&paths.lock_path);
                file.lock().map_err(|e| KernelError::Io(e.to_string()))?;
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        }
    }
    #[cfg(not(feature = "failpoints"))]
    {
        file.lock().map_err(|e| KernelError::Io(e.to_string()))?;
    }
    Ok(file)
}

fn write_staged_exclusive_synced(
    dir: &Path,
    prefix: &str,
    bytes: &[u8],
) -> Result<std::path::PathBuf, KernelError> {
    fs::create_dir_all(dir).map_err(|e| KernelError::Io(e.to_string()))?;
    let mut attempt = 0u32;
    loop {
        let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("{prefix}.{}.{seq}", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
                    drop(file);
                    let _ = fs::remove_file(&tmp_path);
                    return Err(KernelError::Io(err.to_string()));
                }
                drop(file);
                return Ok(tmp_path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                attempt += 1;
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        }
    }
}

fn write_staged_synced(path: &Path, bytes: &[u8]) -> Result<std::path::PathBuf, KernelError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .map(|n| format!("{}.tmp", n.to_string_lossy()))
        .unwrap_or_else(|| "staged.tmp".to_string());
    write_staged_exclusive_synced(parent, &name, bytes)
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> Result<(), KernelError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(parent)
        .and_then(|f| f.sync_all())
        .map_err(|e| KernelError::Io(e.to_string()))?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> Result<(), KernelError> {
    Ok(())
}

fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> Result<(), KernelError> {
    let tmp_path = write_staged_synced(path, bytes)?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(KernelError::Io(err.to_string()));
    }
    sync_parent_dir(path)?;
    Ok(())
}

/// Write-ahead host-local recovery record phase (`Session 23 §3`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum RecoveryPhase {
    Prepared,
    Uncertain,
    Completed,
}

/// Versioned write-ahead recovery record stored in `.hcir_meta/<id>.recovery.json`.
/// Never serialized into portable `SnapshotBody` JSON.
/// `version: 2` adds stable `operation_id`, `is_initial_create`, and `staged_file_name`
/// so abandoned `Prepared` transactions recover without original in-memory `HostState`
/// (`M1-23-03`). Legacy `version: 1` records remain readable via serde defaults.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
struct RecoveryRecord {
    version: u32,
    #[serde(default)]
    operation_id: String,
    partition: Partition,
    storage_key: String,
    operation: String,
    phase: RecoveryPhase,
    #[serde(default)]
    is_initial_create: bool,
    #[serde(default)]
    staged_file_name: Option<String>,
    #[serde(default)]
    completed_outcome: Option<String>,
    previous_revision: Option<u64>,
    previous_digest: Option<String>,
    candidate_revision: u64,
    candidate_digest: String,
    base_revision: u64,
}

/// Session 22 legacy `<stem>.fence` schema kept strictly for safe upgrade detection.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
struct LegacyFenceSidecar {
    partition: Partition,
    last_verified_digest: Option<String>,
    candidate_revision: u64,
    candidate_digest: String,
    base_revision: u64,
}

enum LoadedRecovery {
    None,
    Current(RecoveryRecord),
    Legacy(LegacyFenceSidecar),
}

fn write_recovery_record(
    paths: &SnapshotMetaPaths,
    rec: &RecoveryRecord,
    is_prepare: bool,
) -> Result<(), KernelError> {
    let ser_phase = if is_prepare {
        PersistPhase::PrepareSerialize
    } else {
        PersistPhase::FinalizeWrite
    };
    let write_phase = if is_prepare {
        PersistPhase::PrepareWrite
    } else {
        PersistPhase::FinalizeWrite
    };
    let sync_phase = if is_prepare {
        PersistPhase::PrepareFileSync
    } else {
        PersistPhase::FinalizeWrite
    };
    let rename_phase = if is_prepare {
        PersistPhase::PrepareRename
    } else {
        PersistPhase::FinalizeWrite
    };
    let dir_phase = if is_prepare {
        PersistPhase::PrepareDirSync
    } else {
        PersistPhase::FinalizeDirSync
    };

    if is_prepare {
        #[cfg(feature = "failpoints")]
        if let Some(err) = injected_io_err(
            PersistFailpoint::RecoveryPrepareSerialize,
            "injected recovery serialize fault",
        ) {
            return Err(classify_phase_error(ser_phase, err));
        }
    }
    let bytes = serde_json::to_vec_pretty(rec).map_err(|e| classify_phase_error(ser_phase, e))?;

    ensure_meta_dir_durable(&paths.meta_dir)?;
    let tmp = {
        let mut attempt = 0u32;
        loop {
            let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let p = paths.meta_dir.join(format!(
                "{}.rec.{}.{seq}",
                paths.tmp_prefix,
                std::process::id()
            ));
            match OpenOptions::new().write(true).create_new(true).open(&p) {
                Ok(mut f) => {
                    if is_prepare {
                        #[cfg(feature = "failpoints")]
                        if let Some(err) = injected_io_err(
                            PersistFailpoint::RecoveryPrepareWrite,
                            "injected recovery write fault",
                        ) {
                            drop(f);
                            let _ = fs::remove_file(&p);
                            return Err(classify_phase_error(write_phase, err));
                        }
                    }
                    if let Err(err) = f.write_all(&bytes) {
                        drop(f);
                        let _ = fs::remove_file(&p);
                        return Err(classify_phase_error(write_phase, err));
                    }
                    if is_prepare {
                        #[cfg(feature = "failpoints")]
                        if let Some(err) = injected_io_err(
                            PersistFailpoint::RecoveryPrepareFileSync,
                            "injected recovery file sync fault",
                        ) {
                            drop(f);
                            let _ = fs::remove_file(&p);
                            return Err(classify_phase_error(sync_phase, err));
                        }
                    }
                    if let Err(err) = f.sync_all() {
                        drop(f);
                        let _ = fs::remove_file(&p);
                        return Err(classify_phase_error(sync_phase, err));
                    }
                    drop(f);
                    break p;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                    attempt += 1;
                }
                Err(e) => return Err(classify_phase_error(write_phase, e)),
            }
        }
    };

    if is_prepare {
        #[cfg(feature = "failpoints")]
        if let Some(err) = injected_io_err(
            PersistFailpoint::RecoveryPrepareRename,
            "injected recovery rename fault",
        ) {
            let _ = fs::remove_file(&tmp);
            return Err(classify_phase_error(rename_phase, err));
        }
    }
    if let Err(err) = fs::rename(&tmp, &paths.recovery_path) {
        let _ = fs::remove_file(&tmp);
        return Err(classify_phase_error(rename_phase, err));
    }
    if is_prepare {
        #[cfg(feature = "failpoints")]
        if let Some(err) = injected_io_err(
            PersistFailpoint::RecoveryPrepareDirSync,
            "injected recovery dir sync fault",
        ) {
            return Err(classify_phase_error(dir_phase, err));
        }
    }
    if let Err(err) = sync_parent_dir(&paths.recovery_path) {
        return Err(classify_phase_error(dir_phase, err));
    }
    Ok(())
}

fn remove_recovery_file_checked(path: &Path) -> Result<(), KernelError> {
    #[cfg(feature = "failpoints")]
    if let Some(err) = injected_io_err(
        PersistFailpoint::RecoveryRemoveFail,
        "injected recovery remove fault",
    ) {
        return Err(classify_phase_error(PersistPhase::FinalizeRemove, err));
    }
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(classify_phase_error(PersistPhase::FinalizeRemove, e)),
    }
    #[cfg(feature = "failpoints")]
    if let Some(err) = injected_io_err(
        PersistFailpoint::RecoveryRemoveDirSyncFail,
        "injected recovery remove dir sync fault",
    ) {
        return Err(classify_phase_error(PersistPhase::FinalizeDirSync, err));
    }
    if let Err(err) = sync_parent_dir(path) {
        return Err(classify_phase_error(PersistPhase::FinalizeDirSync, err));
    }
    Ok(())
}

/// Strictly validate an internally generated staging filename belonging to `paths`
/// (`M1-24-04`): single normal component, exact `<short_id>.tmp.<pid>.<seq>` format,
/// no `.rec.`, no traversal, and resolves to a regular file (not symlink/dir) inside
/// `paths.meta_dir`.
fn validate_staged_file_name(
    paths: &SnapshotMetaPaths,
    name: &str,
) -> Result<std::path::PathBuf, KernelError> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains(".rec.")
    {
        return Err(KernelError::Conflict);
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => {}
        _ => return Err(KernelError::Conflict),
    }
    let prefix = format!("{}.", paths.tmp_prefix);
    let rest = name.strip_prefix(&prefix).ok_or(KernelError::Conflict)?;
    let mut parts = rest.split('.');
    let (Some(pid), Some(seq), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(KernelError::Conflict);
    };
    if pid.is_empty()
        || seq.is_empty()
        || !pid.chars().all(|c| c.is_ascii_digit())
        || !seq.chars().all(|c| c.is_ascii_digit())
    {
        return Err(KernelError::Conflict);
    }
    let full = paths.meta_dir.join(name);
    if full.parent() != Some(paths.meta_dir.as_path()) {
        return Err(KernelError::Conflict);
    }
    match fs::symlink_metadata(&full) {
        Ok(meta) if meta.file_type().is_file() => Ok(full),
        Ok(_) => Err(KernelError::Conflict),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(KernelError::Io(e.to_string())),
        Err(e) => Err(KernelError::Io(e.to_string())),
    }
}

/// Remove only obsolete `<short_id>.tmp.<pid>.<seq>` staging files belonging strictly
/// to this snapshot while protecting `protected_file_name` (if unresolved) and never
/// touching symlinks, directories, foreign workspaces, or unknown prefixes (`M1-24-04`).
fn cleanup_obsolete_staging_locked(
    paths: &SnapshotMetaPaths,
    protected_file_name: Option<&str>,
) -> Result<usize, KernelError> {
    let entries = match fs::read_dir(&paths.meta_dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(KernelError::Io(e.to_string())),
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if protected_file_name == Some(name_str.as_ref()) {
            continue;
        }
        let Ok(full) = validate_staged_file_name(paths, &name_str) else {
            continue;
        };
        match fs::remove_file(full) {
            Ok(()) => removed += 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(KernelError::Io(e.to_string())),
        }
    }
    if removed > 0 {
        sync_parent_dir(&paths.recovery_path)?;
    }
    Ok(removed)
}

fn read_recovery_record_checked(
    snapshot_path: &Path,
    paths: &SnapshotMetaPaths,
) -> Result<LoadedRecovery, KernelError> {
    // 1. Check authoritative v1 recovery record in `.hcir_meta/<id>.recovery.json`.
    match fs::read(&paths.recovery_path) {
        Ok(bytes) => {
            let rec: RecoveryRecord =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            if rec.version != 1 && rec.version != RECOVERY_RECORD_VERSION {
                return Err(KernelError::UnsupportedSchema(format!(
                    "recovery-record/{}",
                    rec.version
                )));
            }
            if rec.storage_key != paths.storage_key {
                return Err(KernelError::Conflict);
            }
            return Ok(LoadedRecovery::Current(rec));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(KernelError::Io(e.to_string())),
    }

    // 2. Check Session 22 legacy `<stem>.fence` without deleting or ignoring it.
    if paths.legacy_fence_path != snapshot_path {
        match fs::read(&paths.legacy_fence_path) {
            Ok(bytes) => {
                // Reject ambiguous legacy markers when multiple sibling files share this stem.
                let parent = match snapshot_path.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p,
                    _ => Path::new("."),
                };
                let mut sibling_count = 0usize;
                let entries = fs::read_dir(parent).map_err(|e| KernelError::Io(e.to_string()))?;
                for entry in entries.flatten() {
                    let ep = entry.path();
                    if ep == paths.legacy_fence_path || !ep.is_file() {
                        continue;
                    }
                    if ep.with_extension("fence") == paths.legacy_fence_path {
                        let ext = ep.extension().and_then(|s| s.to_str()).unwrap_or("");
                        if ext != "lock" && ext != "fence" && !ext.starts_with("tmp") {
                            sibling_count += 1;
                        }
                    }
                }
                if sibling_count > 1 {
                    return Err(KernelError::Conflict);
                }
                let legacy: LegacyFenceSidecar = serde_json::from_slice(&bytes)
                    .map_err(|e| KernelError::Codec(e.to_string()))?;
                return Ok(LoadedRecovery::Legacy(legacy));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(KernelError::Io(e.to_string())),
        }
    }

    Ok(LoadedRecovery::None)
}

/// Fail closed if ANY unresolved recovery metadata exists for `snapshot_path`
/// (`Session 23 §4`: enforced across `open_or_init`, `save_owned`, `save_candidate_locked`,
/// and `peek_disk_digest_locked`).
fn ensure_no_unresolved_recovery(
    snapshot_path: &Path,
    paths: &SnapshotMetaPaths,
    expected_partition: &Partition,
) -> Result<(), KernelError> {
    match read_recovery_record_checked(snapshot_path, paths)? {
        LoadedRecovery::None => Ok(()),
        LoadedRecovery::Current(rec) => {
            if rec.partition != *expected_partition {
                return Err(KernelError::Denied);
            }
            Err(KernelError::UncertainCommit(format!(
                "unresolved recovery record ({:?}) for candidate rev {} — explicit recovery required",
                rec.phase, rec.candidate_revision
            )))
        }
        LoadedRecovery::Legacy(leg) => {
            if leg.partition != *expected_partition {
                return Err(KernelError::Denied);
            }
            Err(KernelError::UncertainCommit(format!(
                "unresolved legacy .fence sidecar for candidate rev {} — explicit recovery required",
                leg.candidate_revision
            )))
        }
    }
}

/// Finalize a `Prepared` recovery record after commit + install succeeded,
/// always fencing `host` with `ctx` if finalization or dir-sync fails (`M1-23-02`).
pub(crate) fn finalize_with_fence(
    snapshot_path: &Path,
    host: &Host,
    ws: &WorkspaceHandle,
    ctx: &RecoveryContext,
    expected_candidate_digest: &str,
) -> Result<(), KernelError> {
    if let Err(err) = finalize_recovery_record(
        snapshot_path,
        &ws.partition_clone(),
        expected_candidate_digest,
    ) {
        host.fence_partition_with_context(ws, ctx.clone());
        return Err(match err {
            u @ KernelError::UncertainCommit(_) => u,
            other => classify_phase_error(PersistPhase::FinalizeWrite, other),
        });
    }
    Ok(())
}

/// Finalize a `Prepared` recovery record after `WorkspaceRuntime` successfully
/// installed the candidate into live `HostState` (`Session 23 §3.4`).
pub(crate) fn finalize_recovery_record(
    snapshot_path: &Path,
    partition: &Partition,
    expected_candidate_digest: &str,
) -> Result<(), KernelError> {
    let paths = derive_snapshot_meta_paths(snapshot_path)?;
    match read_recovery_record_checked(snapshot_path, &paths)? {
        LoadedRecovery::None => Ok(()),
        LoadedRecovery::Legacy(_) => Err(KernelError::Conflict),
        LoadedRecovery::Current(mut rec) => {
            if rec.partition != *partition {
                return Err(KernelError::Denied);
            }
            if rec.candidate_digest != expected_candidate_digest {
                return Err(KernelError::Conflict);
            }
            rec.phase = RecoveryPhase::Completed;
            write_recovery_record(&paths, &rec, false)?;
            #[cfg(feature = "failpoints")]
            fire_pause_hook(PersistPausePoint::AfterRecoveryCompletedBeforeRemove);
            remove_recovery_file_checked(&paths.recovery_path)?;
            let _ = cleanup_obsolete_staging_locked(&paths, None);
            Ok(())
        }
    }
}

/// Mark a `Prepared` recovery record as `Uncertain` after post-write install failure.
pub(crate) fn mark_recovery_uncertain(
    snapshot_path: &Path,
    ctx: &RecoveryContext,
) -> Result<(), KernelError> {
    let paths = derive_snapshot_meta_paths(snapshot_path)?;
    let (op_id, prev_rev, is_init, staged) =
        match read_recovery_record_checked(snapshot_path, &paths) {
            Ok(LoadedRecovery::Current(existing)) => (
                existing.operation_id,
                existing.previous_revision,
                existing.is_initial_create,
                existing.staged_file_name,
            ),
            _ => (
                format!("uncertain-{}", std::process::id()),
                None,
                ctx.last_verified_digest.is_none(),
                None,
            ),
        };
    let rec = RecoveryRecord {
        version: RECOVERY_RECORD_VERSION,
        operation_id: op_id,
        partition: ctx.partition.clone(),
        storage_key: paths.storage_key.clone(),
        operation: "save_candidate".to_string(),
        phase: RecoveryPhase::Uncertain,
        is_initial_create: is_init,
        staged_file_name: staged,
        completed_outcome: None,
        previous_revision: prev_rev,
        previous_digest: ctx.last_verified_digest.clone(),
        candidate_revision: ctx.candidate_revision,
        candidate_digest: ctx.candidate_digest.clone(),
        base_revision: ctx.base_revision,
    };
    write_recovery_record(&paths, &rec, false)
}

/// Borrowed view over ALL authoritative persisted snapshot fields EXCLUDING
/// ancestry bookkeeping (`parent_digest`, `lineage_digests`), used to detect
/// logically unchanged saves of already current-format snapshots (`R32-01`).
#[derive(Serialize)]
struct SnapshotLogicalView<'a> {
    schema_version: &'a str,
    codec_version: &'a str,
    storage_version: &'a str,
    capability_abi_version: &'a str,
    owner_partition: &'a Partition,
    tx_revision: u64,
    graph_canonical_hash: &'a str,
    optional_extensions: &'a BTreeMap<String, String>,
    required_features: &'a BTreeSet<String>,
    node_owners: &'a BTreeMap<String, BTreeSet<NodeOwner>>,
    node_contributions: &'a BTreeMap<String, Vec<(NodeOwner, NodeContribution)>>,
    replay_records: &'a BTreeMap<String, DurableReplayRecord>,
    graph: &'a PersistedGraph,
    publication: &'a PublicationLedger,
}

fn logical_snapshot_digest(body: &SnapshotBody) -> Result<String, KernelError> {
    let view = SnapshotLogicalView {
        schema_version: &body.schema_version,
        codec_version: &body.codec_version,
        storage_version: &body.storage_version,
        capability_abi_version: &body.capability_abi_version,
        owner_partition: &body.owner_partition,
        tx_revision: body.tx_revision,
        graph_canonical_hash: &body.graph_canonical_hash,
        optional_extensions: &body.optional_extensions,
        required_features: &body.required_features,
        node_owners: &body.node_owners,
        node_contributions: &body.node_contributions,
        replay_records: &body.replay_records,
        graph: &body.graph,
        publication: &body.publication,
    };
    let mut w = Blake3Writer(blake3::Hasher::new());
    serde_json::to_writer(&mut w, &view).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(w.0.finalize().to_hex().to_string())
}

struct ValidatedSnapshot {
    snap: PersistedSnapshot,
    graph: GraphState,
    graph_hash: String,
    node_contributions: BTreeMap<String, BTreeMap<NodeOwner, NodeContribution>>,
    /// `true` when any historical format migration (S27 `turn_receipt:*`, S28 5-field
    /// replay records, S29 `legacy_turn_v0`, or pre-S19 publication ledger) ran (`R32-01`).
    was_migrated: bool,
}

/// Shared integrity, schema, ownership, and graph-hash validator used by
/// `write_capture_locked`, `peek_disk_digest_locked`, and `restore_owned_locked` (`M1-21-01`).
/// Supports genuine historical Session 27 (`turn_receipt:*`), Session 28 (5-field
/// `replay_records`), and Session 29+ (v1 envelope) snapshots by verifying each
/// generation's original historical integrity digest BEFORE semantic migration (`R30-01`).
fn validate_snapshot_bytes(
    bytes: &[u8],
    expected_partition: &Partition,
    supported_features: &BTreeSet<String>,
) -> Result<ValidatedSnapshot, KernelError> {
    let mut was_migrated = false;
    let mut snap: PersistedSnapshot = if is_session28_replay_schema(bytes)? {
        was_migrated = true;
        let s28: PersistedSnapshotV28 =
            serde_json::from_slice(bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
        // Ownership check BEFORE integrity/schema checks (`M1-21-01`).
        if s28.body.owner_partition != *expected_partition {
            return Err(KernelError::Denied);
        }
        // Verify ORIGINAL Session 28 digest BEFORE adding any v1 fields (`R30-01`).
        let computed = digest_body_v28(&s28.body)?;
        if computed != s28.payload_digest {
            return Err(KernelError::Conflict);
        }
        if s28.body.replay_records.len() > MAX_REPLAY_RECORDS {
            return Err(KernelError::ReplayCapacityExceeded);
        }
        let mut upgraded = BTreeMap::new();
        for (map_key, old) in s28.body.replay_records {
            if old.owner_partition != *expected_partition {
                return Err(KernelError::Denied);
            }
            if old.idempotency_key != map_key || map_key.is_empty() {
                return Err(KernelError::UnsupportedSchema(format!(
                    "Session 28 replay record key mismatch for {map_key:?}"
                )));
            }
            let kind = infer_historical_receipt_kind(&old.response_json)?;
            let rec = DurableReplayRecord {
                schema_version: RECEIPT_SCHEMA_VERSION,
                receipt_kind: kind.to_string(),
                idempotency_key: old.idempotency_key,
                owner_partition: old.owner_partition,
                payload_digest: old.payload_digest,
                response_digest: compute_response_digest(&old.response_json),
                response_json: old.response_json,
                revision_after: old.revision_after,
            };
            upgraded.insert(map_key, rec);
        }
        PersistedSnapshot {
            body: SnapshotBody {
                schema_version: s28.body.schema_version,
                codec_version: s28.body.codec_version,
                storage_version: s28.body.storage_version,
                capability_abi_version: s28.body.capability_abi_version,
                owner_partition: s28.body.owner_partition,
                tx_revision: s28.body.tx_revision,
                graph_canonical_hash: s28.body.graph_canonical_hash,
                optional_extensions: s28.body.optional_extensions,
                required_features: s28.body.required_features,
                node_owners: s28.body.node_owners,
                node_contributions: s28.body.node_contributions,
                replay_records: upgraded,
                parent_digest: None,
                lineage_digests: Vec::new(),
                graph: s28.body.graph,
                publication: s28.body.publication,
            },
            payload_digest: s28.payload_digest,
        }
    } else {
        let modern: PersistedSnapshot =
            serde_json::from_slice(bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
        // Check ownership BEFORE digest/schema/graph checks so foreign tenants
        // cannot probe integrity or schema details of another workspace's file.
        if modern.body.owner_partition != *expected_partition {
            return Err(KernelError::Denied);
        }
        let computed = digest_body(&modern.body)?;
        if computed != modern.payload_digest {
            return Err(KernelError::Conflict);
        }
        modern
    };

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

    let graph = GraphState::from_nodes_and_edges(
        snap.body.graph.nodes.iter().cloned().map(FastNode::from),
        snap.body.graph.edges.iter().cloned().map(FastEdge::from),
    );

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
    if snap.body.replay_records.len() > MAX_REPLAY_RECORDS {
        return Err(KernelError::ReplayCapacityExceeded);
    }
    // Verify lineage chain self-consistency when present (`R31-02`).
    if let Some(ref pd) = snap.body.parent_digest {
        if snap.body.lineage_digests.last() != Some(pd) {
            return Err(KernelError::Conflict);
        }
    } else if !snap.body.lineage_digests.is_empty() {
        return Err(KernelError::Conflict);
    }
    // 1. Explicit migration of previously persisted Session 29 `legacy_turn_v0` records (`R31-01`).
    // Runs strictly AFTER ownership and historical integrity verification; never allowed for
    // newly created modern receipts (`DurableReplayRecord::validate` rejects `legacy_turn_v0`).
    for (map_key, rec) in &mut snap.body.replay_records {
        if rec.receipt_kind == crate::receipt::LEGACY_TURN_V0_RECEIPT_KIND {
            if rec.schema_version != RECEIPT_SCHEMA_VERSION {
                return Err(KernelError::UnsupportedReceiptVersion(rec.schema_version));
            }
            if rec.owner_partition != *expected_partition {
                return Err(KernelError::Denied);
            }
            if map_key.is_empty()
                || rec.idempotency_key != *map_key
                || rec.payload_digest.is_empty()
            {
                return Err(KernelError::UnsupportedSchema(format!(
                    "legacy_turn_v0 migration failed for {map_key:?}: invalid key or payload_digest"
                )));
            }
            if rec.response_digest.is_empty()
                || rec.response_digest != compute_response_digest(&rec.response_json)
            {
                return Err(KernelError::UnsupportedSchema(format!(
                    "legacy_turn_v0 migration failed for {map_key:?}: invalid response_digest"
                )));
            }
            let inferred_kind = infer_historical_receipt_kind(&rec.response_json)?;
            rec.receipt_kind = inferred_kind.to_string();
            was_migrated = true;
        }
    }
    // 2. Strictly validate every kernel-owned durable replay record using typed contract (`R31-03`).
    for (map_key, rec) in &snap.body.replay_records {
        rec.validate(map_key, expected_partition, snap.body.tx_revision)?;
    }
    // 2. Explicit atomic migration of Session 27 legacy `turn_receipt:*` extensions (`R30-01`, `R30-02`).
    // Fails explicitly on malformed/incomplete/missing-provenance/conflicting records; never drops history.
    let legacy_keys: Vec<String> = snap
        .body
        .optional_extensions
        .keys()
        .filter(|k| k.starts_with(RESERVED_REPLAY_EXT_PREFIX))
        .cloned()
        .collect();
    for ext_key in legacy_keys {
        was_migrated = true;
        let Some(raw) = snap.body.optional_extensions.remove(&ext_key) else {
            continue;
        };
        let key = ext_key
            .strip_prefix(RESERVED_REPLAY_EXT_PREFIX)
            .unwrap_or("")
            .to_string();
        if key.is_empty() {
            return Err(KernelError::UnsupportedSchema(
                "legacy turn_receipt migration failed: empty key".to_string(),
            ));
        }
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            KernelError::UnsupportedSchema(format!(
                "legacy turn_receipt migration failed for {key:?}: {e}"
            ))
        })?;
        let payload_digest = val
            .get("payload_digest")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                KernelError::UnsupportedSchema(format!(
                    "legacy turn_receipt migration failed for {key:?}: missing payload_digest"
                ))
            })?
            .to_string();
        let resp_val = val.get("response").ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "legacy turn_receipt migration failed for {key:?}: missing response"
            ))
        })?;
        let resp_key = resp_val
            .get("idempotency_key")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if resp_key != key {
            return Err(KernelError::UnsupportedSchema(format!(
                "legacy turn_receipt migration failed for {key:?}: mismatched response idempotency_key"
            )));
        }
        let rev_after = resp_val
            .get("revision_after")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                KernelError::UnsupportedSchema(format!(
                    "legacy turn_receipt migration failed for {key:?}: missing revision_after"
                ))
            })?;
        let resp_json = serde_json::to_string(resp_val).map_err(|e| {
            KernelError::UnsupportedSchema(format!(
                "legacy turn_receipt migration failed for {key:?}: {e}"
            ))
        })?;
        let inferred_kind = infer_historical_receipt_kind(&resp_json)?;
        let migrated = DurableReplayRecord {
            schema_version: RECEIPT_SCHEMA_VERSION,
            receipt_kind: inferred_kind.to_string(),
            idempotency_key: key.clone(),
            owner_partition: expected_partition.clone(),
            payload_digest: payload_digest.clone(),
            response_digest: compute_response_digest(&resp_json),
            response_json: resp_json,
            revision_after: rev_after,
        };
        migrated.validate(&key, expected_partition, snap.body.tx_revision)?;
        if let Some(existing) = snap.body.replay_records.get(&key) {
            if existing.receipt_kind != migrated.receipt_kind
                || existing.payload_digest != migrated.payload_digest
                || existing.response_json != migrated.response_json
                || existing.revision_after != migrated.revision_after
            {
                return Err(KernelError::Conflict);
            }
        } else {
            if snap.body.replay_records.len() >= MAX_REPLAY_RECORDS {
                return Err(KernelError::ReplayCapacityExceeded);
            }
            snap.body.replay_records.insert(key, migrated);
        }
    }
    for ext_key in snap.body.optional_extensions.keys() {
        validate_extension_key(ext_key)?;
    }

    // Migrate pre-Session-19 pending_by_kind/visible_by_kind/pending_deletions_by_kind
    // losslessly into Session 19's `pending_obligations` and `materialized_targets`.
    let pub_before = serde_json::to_vec(&snap.body.publication)
        .map_err(|e| KernelError::Codec(e.to_string()))?;
    snap.body.publication.migrate_legacy_entries();
    let pub_after = serde_json::to_vec(&snap.body.publication)
        .map_err(|e| KernelError::Codec(e.to_string()))?;
    if pub_before != pub_after {
        was_migrated = true;
    }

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
        was_migrated,
    })
}

/// Atomic, integrity-checked, OS-locked, authority-scoped persistence helper (items 1, 4, 5, 8).
pub struct DurableWorkspaceStore;

/// Verified on-disk snapshot lineage metadata for automatic refresh continuity (`R31-02`).
#[derive(Clone, Debug)]
pub(crate) struct DiskLineage {
    pub(crate) payload_digest: String,
    pub(crate) tx_revision: u64,
    pub(crate) parent_digest: Option<String>,
    pub(crate) lineage_digests: Vec<String>,
    pub(crate) replay_records: BTreeMap<String, DurableReplayRecord>,
}

impl DurableWorkspaceStore {
    /// Fail closed before `open_or_init`'s missing-file branch if ANY unresolved
    /// recovery metadata or ambiguous legacy `.fence` exists (`Session 23 §4`, `S5`).
    pub(crate) fn check_recovery_before_open_locked(
        path: &Path,
        expected_partition: &Partition,
    ) -> Result<(), KernelError> {
        let paths = derive_snapshot_meta_paths(path)?;
        ensure_no_unresolved_recovery(path, &paths, expected_partition)
    }

    /// Read and validate on-disk snapshot lineage metadata using `host`'s raw-file BLAKE3
    /// cache. Always verifies absence of unresolved recovery metadata and reads raw disk bytes
    /// so any single-bit modification, replacement, or external write misses the cache and
    /// triggers full `validate_snapshot_bytes`.
    pub(crate) fn peek_disk_lineage_cached_locked(
        path: &Path,
        host: &Host,
        expected_partition: &Partition,
        supported_features: &BTreeSet<String>,
    ) -> Result<Option<DiskLineage>, KernelError> {
        let paths = derive_snapshot_meta_paths(path)?;
        ensure_no_unresolved_recovery(path, &paths, expected_partition)?;
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };
        let raw_h = *blake3::hash(&bytes).as_bytes();
        if let Some(hit) =
            host.lookup_verified_disk_cache(path, &raw_h, expected_partition, supported_features)
        {
            return Ok(Some(DiskLineage {
                payload_digest: hit.payload_digest,
                tx_revision: hit.tx_revision,
                parent_digest: hit.parent_digest,
                lineage_digests: hit.lineage_digests,
                replay_records: hit.replay_records,
            }));
        }
        let validated = validate_snapshot_bytes(&bytes, expected_partition, supported_features)?;
        let logical_digest = logical_snapshot_digest(&validated.snap.body)?;
        let entry = crate::authority::VerifiedDiskCacheEntry {
            raw_blake3: raw_h,
            partition: expected_partition.clone(),
            supported_features: supported_features.clone(),
            payload_digest: validated.snap.payload_digest.clone(),
            tx_revision: validated.snap.body.tx_revision,
            parent_digest: validated.snap.body.parent_digest.clone(),
            lineage_digests: validated.snap.body.lineage_digests.clone(),
            replay_records: validated.snap.body.replay_records.clone(),
            was_migrated: validated.was_migrated,
            logical_digest,
        };
        let lineage = DiskLineage {
            payload_digest: entry.payload_digest.clone(),
            tx_revision: entry.tx_revision,
            parent_digest: entry.parent_digest.clone(),
            lineage_digests: entry.lineage_digests.clone(),
            replay_records: entry.replay_records.clone(),
        };
        host.store_verified_disk_cache(path.to_path_buf(), entry);
        Ok(Some(lineage))
    }

    /// Read and validate the on-disk snapshot lineage metadata while holding
    /// `acquire_snapshot_os_lock` for freshness and continuity checks (`R30-04`, `R31-02`).
    pub(crate) fn peek_disk_lineage_locked(
        path: &Path,
        expected_partition: &Partition,
        supported_features: &BTreeSet<String>,
    ) -> Result<Option<DiskLineage>, KernelError> {
        let paths = derive_snapshot_meta_paths(path)?;
        ensure_no_unresolved_recovery(path, &paths, expected_partition)?;
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };
        let validated = validate_snapshot_bytes(&bytes, expected_partition, supported_features)?;
        Ok(Some(DiskLineage {
            payload_digest: validated.snap.payload_digest,
            tx_revision: validated.snap.body.tx_revision,
            parent_digest: validated.snap.body.parent_digest,
            lineage_digests: validated.snap.body.lineage_digests,
            replay_records: validated.snap.body.replay_records,
        }))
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
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        Self::save_owned_locked(path, host, ws, expected_disk_digest, None)
    }

    /// Same as `save_owned`, for callers already holding `acquire_snapshot_os_lock(path)`,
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
        let candidate_state = PartitionState {
            graph: capture.graph.clone(),
            tx_revision: capture.tx_revision,
            publication: capture.publication.clone(),
            optional_extensions: capture.optional_extensions.clone(),
            required_features: capture.required_features.clone(),
            node_owners: capture.node_owners.clone(),
            node_contributions: capture.node_contributions.clone(),
            replay_records: capture.replay_records.clone(),
            volatile_replay_records: BTreeMap::new(),
        };
        let (graph_hash, digest) = Self::write_capture_locked(
            path,
            host,
            ws,
            base_rev,
            capture,
            expected_disk_digest,
            max_snapshot_bytes,
            "save_owned",
        )?;
        // Direct save has no deferred host install: finalize through the common
        // fencing boundary so ANY cleanup/dir-sync failure fences the partition (`M1-23-02`).
        let ctx = RecoveryContext {
            partition: ws.partition_clone(),
            storage_identity: StorageIdentity::from_path(path),
            last_verified_digest: expected_disk_digest.map(str::to_string),
            candidate_revision: candidate_state.tx_revision,
            candidate_digest: digest.clone(),
            base_revision: base_rev,
            candidate_state,
        };
        finalize_with_fence(path, host, ws, &ctx, &digest)?;
        Ok((graph_hash, digest))
    }

    /// Persist a **private staged candidate** `PartitionState` without touching live
    /// `HostState` (`M1-19-02`). Concurrent readers see ONLY committed state while saving.
    /// Leaves the `Prepared` recovery record on disk until `WorkspaceRuntime` completes
    /// `commit_candidate_if_revision` and calls `finalize_recovery_record` (`Session 23 §3`).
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
            replay_records: candidate.replay_records.clone(),
        };
        Self::write_capture_locked(
            path,
            host,
            ws,
            base_rev,
            capture,
            expected_disk_digest,
            max_snapshot_bytes,
            "save_candidate",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_capture_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        base_rev: u64,
        capture: WorkspaceSnapshotCapture,
        expected_disk_digest: Option<&str>,
        max_snapshot_bytes: Option<usize>,
        operation: &str,
    ) -> Result<(String, String), KernelError> {
        let paths = derive_snapshot_meta_paths(path)?;
        if capture.owner_partition != ws.partition_clone() {
            return Err(KernelError::Denied);
        }
        // Fail closed if unpromoted volatile turn mutations exist (`R30-03`).
        host.ensure_no_volatile_turns(ws)?;
        // Fail closed on ANY unresolved recovery metadata (including legacy `.fence`)
        // before reading, staging, or replacing the snapshot (`Session 23 §4`, `S5`/`S6`).
        ensure_no_unresolved_recovery(path, &paths, &ws.partition_clone())?;

        // Distinguish NotFound from permission/metadata/corruption errors (`M1-21-01`).
        let (previous_revision, mut next_lineage, next_parent, existing_for_idempotency) =
            match fs::read(path) {
                Ok(bytes) => {
                    let expected = expected_disk_digest.ok_or(KernelError::StaleRevision)?;
                    let raw_h = *blake3::hash(&bytes).as_bytes();
                    if let Some(hit) = host.lookup_verified_disk_cache(
                        path,
                        &raw_h,
                        &ws.partition_clone(),
                        &capture.required_features,
                    ) {
                        if hit.payload_digest != expected {
                            return Err(KernelError::StaleRevision);
                        }
                        let mut chain = hit.lineage_digests;
                        chain.push(expected.to_string());
                        if chain.len() > LINEAGE_HISTORY_WINDOW {
                            let excess = chain.len() - LINEAGE_HISTORY_WINDOW;
                            chain.drain(0..excess);
                        }
                        (
                            Some(hit.tx_revision),
                            chain,
                            Some(expected.to_string()),
                            Some((hit.was_migrated, hit.logical_digest, hit.payload_digest)),
                        )
                    } else {
                        let existing = validate_snapshot_bytes(
                            &bytes,
                            &ws.partition_clone(),
                            &capture.required_features,
                        )?;
                        if existing.snap.payload_digest != expected {
                            return Err(KernelError::StaleRevision);
                        }
                        let logical_digest = logical_snapshot_digest(&existing.snap.body)?;
                        host.store_verified_disk_cache(
                            path.to_path_buf(),
                            crate::authority::VerifiedDiskCacheEntry {
                                raw_blake3: raw_h,
                                partition: ws.partition_clone(),
                                supported_features: capture.required_features.clone(),
                                payload_digest: existing.snap.payload_digest.clone(),
                                tx_revision: existing.snap.body.tx_revision,
                                parent_digest: existing.snap.body.parent_digest.clone(),
                                lineage_digests: existing.snap.body.lineage_digests.clone(),
                                replay_records: existing.snap.body.replay_records.clone(),
                                was_migrated: existing.was_migrated,
                                logical_digest: logical_digest.clone(),
                            },
                        );
                        let mut chain = existing.snap.body.lineage_digests.clone();
                        chain.push(expected.to_string());
                        if chain.len() > LINEAGE_HISTORY_WINDOW {
                            let excess = chain.len() - LINEAGE_HISTORY_WINDOW;
                            chain.drain(0..excess);
                        }
                        (
                            Some(existing.snap.body.tx_revision),
                            chain,
                            Some(expected.to_string()),
                            Some((
                                existing.was_migrated,
                                logical_digest,
                                existing.snap.payload_digest,
                            )),
                        )
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if expected_disk_digest.is_some() {
                        return Err(KernelError::StaleRevision);
                    }
                    (None, Vec::new(), None, None)
                }
                Err(e) => return Err(KernelError::Io(e.to_string())),
            };
        if next_lineage.len() > LINEAGE_HISTORY_WINDOW {
            let excess = next_lineage.len() - LINEAGE_HISTORY_WINDOW;
            next_lineage.drain(0..excess);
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
            replay_records: capture.replay_records.clone(),
            volatile_replay_records: BTreeMap::new(),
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
            replay_records: capture.replay_records,
            parent_digest: next_parent,
            lineage_digests: next_lineage,
            graph: PersistedGraph { nodes, edges },
            publication: capture.publication,
        };
        // R32-01: Idempotent unchanged save short-circuit!
        // If disk already holds a verified, current-format (non-migrated) snapshot whose
        // complete authoritative logical state (excluding ancestry bookkeeping) matches
        // `body`, return the existing verified `(graph_hash, payload_digest)` with zero
        // disk rewrite, zero digest change, zero lineage growth, and zero peer conflict.
        let body_logical_digest = logical_snapshot_digest(&body)?;
        if let Some((was_migrated, existing_logical, existing_digest)) = existing_for_idempotency {
            if !was_migrated && body_logical_digest == existing_logical {
                return Ok((graph_canonical_hash, existing_digest));
            }
        }
        let payload_digest = digest_body(&body)?;
        let cache_entry_meta = (
            body.tx_revision,
            body.parent_digest.clone(),
            body.lineage_digests.clone(),
            body.replay_records.clone(),
        );
        let snap = PersistedSnapshot {
            body,
            payload_digest: payload_digest.clone(),
        };
        let bytes = serde_json::to_vec(&snap).map_err(|e| KernelError::Codec(e.to_string()))?;
        let new_raw_blake3 = *blake3::hash(&bytes).as_bytes();
        if let Some(limit) = max_snapshot_bytes {
            if bytes.len() > limit {
                return Err(KernelError::Exhausted);
            }
        }
        let tmp_path = write_staged_exclusive_synced(&paths.meta_dir, &paths.tmp_prefix, &bytes)?;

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

        // Step 2: WRITE-AHEAD PREPARE (`Session 23 §3.2`, `M1-23-03`).
        // Atomically write & fsync `RecoveryRecord v2 { phase: Prepared }` BEFORE replacing
        // the live snapshot! Preserves `operation_id`, `is_initial_create`, and
        // `staged_file_name` so abandoned preparations recover without original `HostState`.
        let staged_file_name = tmp_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string());
        let operation_id = format!(
            "op-{}-{}-{}",
            std::process::id(),
            NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed),
            &payload_digest[..12]
        );
        let mut rec = RecoveryRecord {
            version: RECOVERY_RECORD_VERSION,
            operation_id,
            partition: ws.partition_clone(),
            storage_key: paths.storage_key.clone(),
            operation: operation.to_string(),
            phase: RecoveryPhase::Prepared,
            is_initial_create: expected_disk_digest.is_none(),
            staged_file_name,
            completed_outcome: None,
            previous_revision,
            previous_digest: expected_disk_digest.map(str::to_string),
            candidate_revision: candidate_state.tx_revision,
            candidate_digest: payload_digest.clone(),
            base_revision: base_rev,
        };
        if let Err(err) = write_recovery_record(&paths, &rec, true) {
            // Preserve staged file if PrepareDirSync is uncertain (it may still be recoverable).
            if matches!(err, KernelError::UncertainCommit(_)) {
                let ctx = RecoveryContext {
                    partition: ws.partition_clone(),
                    storage_identity: StorageIdentity::from_path(path),
                    last_verified_digest: expected_disk_digest.map(str::to_string),
                    candidate_revision: candidate_state.tx_revision,
                    candidate_digest: payload_digest.clone(),
                    base_revision: base_rev,
                    candidate_state: candidate_state.clone(),
                };
                host.fence_partition_with_context(ws, ctx);
            } else {
                let _ = fs::remove_file(&tmp_path);
            }
            return Err(err);
        }

        #[cfg(feature = "failpoints")]
        fire_pause_hook(PersistPausePoint::AfterPrepareBeforeRename);

        // Step 3: REPLACE live snapshot atomically.
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            // Rename provably did NOT occur: clean up Prepared record explicitly.
            rec.phase = RecoveryPhase::Completed;
            let update_note = write_recovery_record(&paths, &rec, false)
                .err()
                .map(|e| format!(" (secondary finalize write error: {e})"))
                .unwrap_or_default();
            let remove_note = remove_recovery_file_checked(&paths.recovery_path)
                .err()
                .map(|e| format!(" (secondary remove error: {e})"))
                .unwrap_or_default();
            return Err(classify_phase_error(
                PersistPhase::SnapshotRename,
                format!("{err}{update_note}{remove_note}"),
            ));
        }
        // Rename ALREADY succeeded! Any directory-sync failure below means the new
        // snapshot is on disk with uncertain durability: upgrade record to `Uncertain`
        // AND fence the shared partition with trusted `RecoveryContext`.
        let mk_ctx = || RecoveryContext {
            partition: ws.partition_clone(),
            storage_identity: StorageIdentity::from_path(path),
            last_verified_digest: expected_disk_digest.map(str::to_string),
            candidate_revision: candidate_state.tx_revision,
            candidate_digest: payload_digest.clone(),
            base_revision: base_rev,
            candidate_state: candidate_state.clone(),
        };
        let sync_res: Result<(), std::io::Error> = {
            #[cfg(feature = "failpoints")]
            if let Some(err) = injected_io_err(
                PersistFailpoint::AfterRenameBeforeDirSync,
                "injected snapshot dir sync fault",
            ) {
                Err(err)
            } else {
                sync_parent_dir(path).map_err(|e| std::io::Error::other(e.to_string()))
            }
            #[cfg(not(feature = "failpoints"))]
            {
                sync_parent_dir(path).map_err(|e| std::io::Error::other(e.to_string()))
            }
        };
        if let Err(err) = sync_res {
            let ctx = mk_ctx();
            rec.phase = RecoveryPhase::Uncertain;
            let note = write_recovery_record(&paths, &rec, false)
                .err()
                .map(|e| format!(" (secondary record update error: {e})"))
                .unwrap_or_default();
            host.fence_partition_with_context(ws, ctx);
            return Err(classify_phase_error(
                PersistPhase::SnapshotDirSync,
                format!("{err}{note}"),
            ));
        }
        #[cfg(feature = "failpoints")]
        fire_pause_hook(PersistPausePoint::AfterRenameBeforeHostInstall);
        host.store_verified_disk_cache(
            path.to_path_buf(),
            crate::authority::VerifiedDiskCacheEntry {
                raw_blake3: new_raw_blake3,
                partition: ws.partition_clone(),
                supported_features: candidate_state.required_features.clone(),
                payload_digest: payload_digest.clone(),
                tx_revision: cache_entry_meta.0,
                parent_digest: cache_entry_meta.1,
                lineage_digests: cache_entry_meta.2,
                replay_records: cache_entry_meta.3,
                was_migrated: false,
                logical_digest: body_logical_digest,
            },
        );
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
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        Self::restore_owned_locked(path, host, ws, expected_tx_revision, supported_features)
    }

    /// Same as `restore_owned`, for callers already holding `acquire_snapshot_os_lock(path)`.
    /// Strictly syncs snapshot dir and clears durable recovery record BEFORE clearing
    /// the in-memory partition fence (`Session 23 §5`, `S7`).
    pub(crate) fn restore_owned_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_tx_revision: Option<u64>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        host.check_handle_authorized(ws)?;
        let paths = derive_snapshot_meta_paths(path)?;
        let loaded_rec = read_recovery_record_checked(path, &paths)?;

        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let raw_h = *blake3::hash(&bytes).as_bytes();
        let validated = validate_snapshot_bytes(&bytes, &ws.partition_clone(), supported_features)?;
        if let Ok(logical_digest) = logical_snapshot_digest(&validated.snap.body) {
            host.store_verified_disk_cache(
                path.to_path_buf(),
                crate::authority::VerifiedDiskCacheEntry {
                    raw_blake3: raw_h,
                    partition: ws.partition_clone(),
                    supported_features: supported_features.clone(),
                    payload_digest: validated.snap.payload_digest.clone(),
                    tx_revision: validated.snap.body.tx_revision,
                    parent_digest: validated.snap.body.parent_digest.clone(),
                    lineage_digests: validated.snap.body.lineage_digests.clone(),
                    replay_records: validated.snap.body.replay_records.clone(),
                    was_migrated: validated.was_migrated,
                    logical_digest,
                },
            );
        }
        let source_identity = StorageIdentity::from_path(path);
        let tx_rev = validated.snap.body.tx_revision;
        let payload_digest = validated.snap.payload_digest;
        let expected_graph_hash = validated.graph_hash;

        match &loaded_rec {
            LoadedRecovery::None => {}
            LoadedRecovery::Current(rec) => {
                if rec.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                let exact_candidate =
                    payload_digest == rec.candidate_digest && tx_rev == rec.candidate_revision;
                if !exact_candidate {
                    return Err(KernelError::Conflict);
                }
            }
            LoadedRecovery::Legacy(leg) => {
                if leg.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                let exact_candidate =
                    payload_digest == leg.candidate_digest && tx_rev == leg.candidate_revision;
                if !exact_candidate {
                    return Err(KernelError::Conflict);
                }
            }
        }

        let capture = WorkspaceSnapshotCapture {
            owner_partition: validated.snap.body.owner_partition,
            graph: validated.graph,
            tx_revision: tx_rev,
            publication: validated.snap.body.publication,
            optional_extensions: validated.snap.body.optional_extensions,
            required_features: validated.snap.body.required_features,
            node_owners: validated.snap.body.node_owners,
            node_contributions: validated.node_contributions,
            replay_records: validated.snap.body.replay_records,
        };
        // Pre-validate host authority, expected_tx_revision, StorageIdentity, and lineage
        // BEFORE syncing/removing durable recovery metadata (`Session 23 §5`, `S7`/`S8`).
        host.validate_restore_preconditions(
            ws,
            &capture,
            expected_tx_revision,
            &source_identity,
            &payload_digest,
        )?;

        // Sync snapshot dir and durably clear recovery metadata BEFORE clearing live fence!
        match &loaded_rec {
            LoadedRecovery::None => {}
            LoadedRecovery::Current(rec) => {
                sync_parent_dir(path)?;
                if rec.phase != RecoveryPhase::Completed {
                    let mut done = rec.clone();
                    done.phase = RecoveryPhase::Completed;
                    write_recovery_record(&paths, &done, false)?;
                }
                #[cfg(feature = "failpoints")]
                fire_pause_hook(PersistPausePoint::AfterRecoveryCompletedBeforeRemove);
                remove_recovery_file_checked(&paths.recovery_path)?;
                let _ = cleanup_obsolete_staging_locked(&paths, None);
            }
            LoadedRecovery::Legacy(_) => {
                sync_parent_dir(path)?;
                remove_recovery_file_checked(&paths.legacy_fence_path)?;
            }
        }

        let graph_hash = host.restore_workspace_snapshot(
            ws,
            capture,
            expected_tx_revision,
            &source_identity,
            &payload_digest,
        )?;
        debug_assert_eq!(graph_hash, expected_graph_hash);
        Ok((graph_hash, payload_digest, tx_rev))
    }

    /// Explicit, auditable administrative reconciliation for a fenced partition when
    /// another writer legitimately advanced the authoritative snapshot beyond pending
    /// replay (`R5` extended write), OR in a completely fresh process using durable
    /// `RecoveryRecord v2` metadata (`M1-23-03`, `M1-24-03`).
    /// Requires explicit recovery-admin status on `ws` (ordinary workspace handles
    /// are rejected with `Err(KernelError::Denied)`).
    /// Unified authoritative recovery operation identity derivation (`A01`).
    /// Covers current recovery records, legacy `.fence` sidecars, in-memory
    /// recovery contexts, and pending-finalized abortion contexts uniformly.
    fn derive_authoritative_op_id(
        paths: &SnapshotMetaPaths,
        loaded_rec: &LoadedRecovery,
        mem_ctx: Option<&RecoveryContext>,
        pending_fin: Option<&PendingFinalizedRecovery>,
    ) -> Result<String, KernelError> {
        match loaded_rec {
            LoadedRecovery::Current(r) if !r.operation_id.is_empty() => Ok(r.operation_id.clone()),
            LoadedRecovery::Current(_) => Err(KernelError::Conflict),
            LoadedRecovery::Legacy(leg) => Ok(format!(
                "legacy-{}-rev{}-{}",
                paths.storage_key, leg.base_revision, leg.candidate_digest
            )),
            LoadedRecovery::None => {
                if let Some(pf) = pending_fin {
                    if pf.storage_key == paths.storage_key {
                        return Ok(pf.operation_id.clone());
                    }
                }
                if let Some(ctx) = mem_ctx {
                    return Ok(format!(
                        "mem-{}-rev{}-{}",
                        paths.storage_key, ctx.base_revision, ctx.candidate_digest
                    ));
                }
                Err(KernelError::Conflict)
            }
        }
    }

    /// Read-only helper returning the authoritative recovery `operation_id` (if any) for `path`,
    /// covering current, legacy, pending-finalized, and in-memory recovery contexts (`A01`).
    pub fn peek_recovery_operation_id(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<Option<String>, KernelError> {
        let paths = derive_snapshot_meta_paths(path)?;
        let loaded = read_recovery_record_checked(path, &paths)?;
        if let LoadedRecovery::Current(ref rec) = loaded {
            if rec.partition != ws.partition_clone() {
                return Err(KernelError::Denied);
            }
        }
        let mem_ctx = host.recovery_context(ws)?;
        let pending_fin = host.pending_finalized_recovery(ws);
        match Self::derive_authoritative_op_id(
            &paths,
            &loaded,
            mem_ctx.as_ref(),
            pending_fin.as_ref(),
        ) {
            Ok(id) => Ok(Some(id)),
            Err(KernelError::Conflict) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Reconcile a fenced partition to a strictly newer authoritative snapshot (`A01`, `B01`).
    /// Binds an internal single-use capability strictly to the authoritative recovery `operation_id`.
    pub fn reconcile_fenced_to_authoritative(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_base_revision: u64,
        expected_disk_digest: &str,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        let paths = derive_snapshot_meta_paths(path)?;
        let loaded = read_recovery_record_checked(path, &paths)?;
        let mem_ctx = host.recovery_context(ws)?;
        let pending_fin = host.pending_finalized_recovery(ws);
        let op_id = Self::derive_authoritative_op_id(
            &paths,
            &loaded,
            mem_ctx.as_ref(),
            pending_fin.as_ref(),
        )?;
        let cap = host.issue_recovery_capability(
            ws,
            RecoveryOp::ReconcileAuthoritative,
            path,
            Some(&op_id),
        )?;
        let (h, d, r, _receipt) = Self::reconcile_fenced_authorized_locked(
            &cap,
            path,
            host,
            ws,
            expected_base_revision,
            expected_disk_digest,
            supported_features,
        )?;
        Ok((h, d, r))
    }

    /// Privileged reconciliation enforced by a single-use host-issued `RecoveryCapability`
    /// returning a structured audit `RecoveryReceipt` (`M1-24-03`).
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_fenced_authorized(
        cap: &RecoveryCapability,
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_base_revision: u64,
        expected_disk_digest: &str,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64, RecoveryReceipt), KernelError> {
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        Self::reconcile_fenced_authorized_locked(
            cap,
            path,
            host,
            ws,
            expected_base_revision,
            expected_disk_digest,
            supported_features,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reconcile_fenced_authorized_locked(
        cap: &RecoveryCapability,
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_base_revision: u64,
        expected_disk_digest: &str,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64, RecoveryReceipt), KernelError> {
        // Validate host/partition/epoch/op/storage/used/admin BEFORE touching recovery
        // metadata so unauthorized or replayed capabilities ALWAYS receive `Denied`.
        host.validate_recovery_capability(cap, ws, RecoveryOp::ReconcileAuthoritative, path, None)?;
        let paths = derive_snapshot_meta_paths(path)?;
        let loaded_rec = read_recovery_record_checked(path, &paths)?;
        let mem_ctx = host.recovery_context(ws)?;
        let pending_fin = host.pending_finalized_recovery(ws);
        // Unconditionally bind destructive reconciliation to the exact authoritative
        // operation identity across current, legacy, pending-finalized, and in-memory contexts (`A01`).
        let expected_op_id = Self::derive_authoritative_op_id(
            &paths,
            &loaded_rec,
            mem_ctx.as_ref(),
            pending_fin.as_ref(),
        )?;
        if cap.operation_id() != Some(expected_op_id.as_str()) {
            return Err(KernelError::Denied);
        }
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let raw_h = *blake3::hash(&bytes).as_bytes();
        let validated = validate_snapshot_bytes(&bytes, &ws.partition_clone(), supported_features)?;
        if let Ok(logical_digest) = logical_snapshot_digest(&validated.snap.body) {
            host.store_verified_disk_cache(
                path.to_path_buf(),
                crate::authority::VerifiedDiskCacheEntry {
                    raw_blake3: raw_h,
                    partition: ws.partition_clone(),
                    supported_features: supported_features.clone(),
                    payload_digest: validated.snap.payload_digest.clone(),
                    tx_revision: validated.snap.body.tx_revision,
                    parent_digest: validated.snap.body.parent_digest.clone(),
                    lineage_digests: validated.snap.body.lineage_digests.clone(),
                    replay_records: validated.snap.body.replay_records.clone(),
                    was_migrated: validated.was_migrated,
                    logical_digest,
                },
            );
        }
        let source_identity = StorageIdentity::from_path(path);
        let tx_rev = validated.snap.body.tx_revision;
        let payload_digest = validated.snap.payload_digest;

        if payload_digest != expected_disk_digest {
            return Err(KernelError::StaleRevision);
        }

        let durable_bounds = match &loaded_rec {
            LoadedRecovery::Current(rec) => {
                if rec.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                Some((rec.base_revision, rec.candidate_revision))
            }
            LoadedRecovery::Legacy(leg) => {
                if leg.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                Some((leg.base_revision, leg.candidate_revision))
            }
            LoadedRecovery::None => None,
        };
        let (req_base, req_cand) = if let Some(ctx) = host.recovery_context(ws)? {
            if source_identity != ctx.storage_identity {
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
        if tx_rev <= req_cand {
            return Err(KernelError::Conflict);
        }

        match &loaded_rec {
            LoadedRecovery::None => {}
            LoadedRecovery::Current(rec) => {
                sync_parent_dir(path)?;
                let mut done = rec.clone();
                done.phase = RecoveryPhase::Completed;
                done.completed_outcome = Some("reconciled_authoritative".to_string());
                write_recovery_record(&paths, &done, false)?;
                #[cfg(feature = "failpoints")]
                fire_pause_hook(PersistPausePoint::AfterPrepareBeforeReconcileCleanup);
                remove_recovery_file_checked(&paths.recovery_path)?;
                let _ = cleanup_obsolete_staging_locked(&paths, None);
            }
            LoadedRecovery::Legacy(_) => {
                sync_parent_dir(path)?;
                remove_recovery_file_checked(&paths.legacy_fence_path)?;
            }
        }

        host.consume_recovery_capability(cap)?;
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
                replay_records: validated.snap.body.replay_records,
            },
            expected_base_revision,
            expected_disk_digest,
            &source_identity,
            &payload_digest,
            durable_bounds,
        )?;
        let receipt = RecoveryReceipt {
            operation_id: expected_op_id,
            op: RecoveryOp::ReconcileAuthoritative,
            previous_revision: Some(req_base),
            resulting_revision: tx_rev,
            outcome: "reconciled_authoritative".to_string(),
            authorized_principal: cap.principal_id().to_string(),
        };
        Ok((graph_hash, payload_digest, tx_rev, receipt))
    }

    /// Recover an abandoned `Prepared` transaction in a completely fresh process
    /// without requiring the original in-memory `Host` (`M1-23-03`, `M1-24-01`–`03`).
    /// Requires explicit recovery-admin status on `ws` (ordinary handles rejected).
    pub fn recover_abandoned_prepared(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        choice: PreparedRecoveryChoice,
        expected_disk_digest: Option<&str>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(Option<String>, Option<String>, u64), KernelError> {
        let op = match choice {
            PreparedRecoveryChoice::CommitStagedCandidate => RecoveryOp::CommitStaged,
            PreparedRecoveryChoice::AbortToPreviousState => RecoveryOp::AbortPrevious,
            PreparedRecoveryChoice::AcceptAuthoritativeDigest => RecoveryOp::ReconcileAuthoritative,
        };
        let op_id =
            Self::peek_recovery_operation_id(path, host, ws)?.ok_or(KernelError::Conflict)?;
        let cap = host.issue_recovery_capability(ws, op, path, Some(&op_id))?;
        let (h, d, r, _receipt) = Self::recover_abandoned_prepared_authorized(
            &cap,
            path,
            host,
            ws,
            choice,
            expected_disk_digest,
            supported_features,
        )?;
        Ok((h, d, r))
    }

    /// Privileged abandoned-preparation recovery enforced by a single-use host-issued
    /// `RecoveryCapability`, validating all `M1-24-01` preconditions BEFORE any
    /// irreversible rename or metadata removal (`M1-24-02`).
    #[allow(clippy::too_many_arguments)]
    pub fn recover_abandoned_prepared_authorized(
        cap: &RecoveryCapability,
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        choice: PreparedRecoveryChoice,
        expected_disk_digest: Option<&str>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(Option<String>, Option<String>, u64, RecoveryReceipt), KernelError> {
        let expected_op = match choice {
            PreparedRecoveryChoice::CommitStagedCandidate => RecoveryOp::CommitStaged,
            PreparedRecoveryChoice::AbortToPreviousState => RecoveryOp::AbortPrevious,
            PreparedRecoveryChoice::AcceptAuthoritativeDigest => RecoveryOp::ReconcileAuthoritative,
        };
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        // Validate host/partition/epoch/op/storage/used/admin BEFORE reading recovery
        // metadata so unauthorized or replayed capabilities ALWAYS receive `Denied`.
        host.validate_recovery_capability(cap, ws, expected_op, path, None)?;
        let paths = derive_snapshot_meta_paths(path)?;
        let rec = match read_recovery_record_checked(path, &paths)? {
            LoadedRecovery::Current(r) => r,
            LoadedRecovery::None if choice == PreparedRecoveryChoice::AbortToPreviousState => {
                // Allow retry ONLY when this fenced Host already durably wrote
                // `Completed("aborted_*")` and only the post-unlink `sync_parent_dir`
                // failed (`M1-25-02`). External deletion of an unresolved record
                // still fails closed with `Err(Conflict)`.
                let Some(pf) = host.pending_finalized_recovery(ws) else {
                    return Err(KernelError::Conflict);
                };
                let Some(ctx) = host.recovery_context(ws)? else {
                    return Err(KernelError::Conflict);
                };
                if pf.storage_key != paths.storage_key
                    || ctx.storage_identity != StorageIdentity::from_path(path)
                {
                    return Err(KernelError::Conflict);
                }
                RecoveryRecord {
                    version: RECOVERY_RECORD_VERSION,
                    operation_id: pf.operation_id,
                    partition: ctx.partition,
                    storage_key: pf.storage_key,
                    operation: "save_candidate".to_string(),
                    phase: RecoveryPhase::Completed,
                    is_initial_create: pf.is_initial_create,
                    staged_file_name: None,
                    completed_outcome: Some(pf.outcome),
                    previous_revision: pf.previous_revision,
                    previous_digest: pf.previous_digest,
                    candidate_revision: ctx.candidate_revision,
                    candidate_digest: ctx.candidate_digest,
                    base_revision: ctx.base_revision,
                }
            }
            _ => return Err(KernelError::Conflict),
        };
        if rec.partition != ws.partition_clone() {
            return Err(KernelError::Denied);
        }
        // Destructive recovery MUST match the exact recovery operation_id (`B01`).
        if rec.operation_id.is_empty() || cap.operation_id() != Some(rec.operation_id.as_str()) {
            return Err(KernelError::Denied);
        }

        match choice {
            PreparedRecoveryChoice::CommitStagedCandidate => {
                // Reject Completed records from incompatible outcomes (`M1-25-01`).
                if rec.phase == RecoveryPhase::Completed
                    && rec
                        .completed_outcome
                        .as_deref()
                        .is_some_and(|o| o != "committed_staged_candidate")
                {
                    return Err(KernelError::Conflict);
                }
                // Read current disk snapshot strictly, validating M1-24-01 preconditions!
                enum DiskState {
                    Missing,
                    MatchesCandidate(Box<ValidatedSnapshot>),
                    MatchesPrevious,
                }
                let disk_state = match fs::read(path) {
                    Ok(bytes) => {
                        let v = validate_snapshot_bytes(
                            &bytes,
                            &ws.partition_clone(),
                            supported_features,
                        )?;
                        let cur_digest = v.snap.payload_digest.clone();
                        let cur_rev = v.snap.body.tx_revision;
                        if let Some(exp) = expected_disk_digest {
                            if cur_digest != exp {
                                return Err(KernelError::StaleRevision);
                            }
                        }
                        if cur_digest == rec.candidate_digest && cur_rev == rec.candidate_revision {
                            DiskState::MatchesCandidate(Box::new(v))
                        } else if rec.phase == RecoveryPhase::Completed {
                            // Completed records must NEVER authorize replacement or rollback!
                            return Err(KernelError::Conflict);
                        } else if rec.previous_digest.as_deref() == Some(cur_digest.as_str())
                            && rec.previous_revision.is_none_or(|pr| pr == cur_rev)
                        {
                            DiskState::MatchesPrevious
                        } else {
                            // Newer, divergent same-revision, or unexpected previous snapshot -> REJECT!
                            return Err(KernelError::Conflict);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        if expected_disk_digest.is_some() {
                            return Err(KernelError::StaleRevision);
                        }
                        if !rec.is_initial_create || rec.phase == RecoveryPhase::Completed {
                            return Err(KernelError::Conflict);
                        }
                        DiskState::Missing
                    }
                    Err(e) => return Err(KernelError::Io(e.to_string())),
                };

                // Prevalidate candidate BEFORE touching disk or removing metadata!
                let (staged_to_promote, cand_validated) = match disk_state {
                    DiskState::MatchesCandidate(v) => (None, *v),
                    DiskState::MatchesPrevious | DiskState::Missing => {
                        let staged_name = rec
                            .staged_file_name
                            .as_deref()
                            .ok_or(KernelError::Conflict)?;
                        let staged_path = validate_staged_file_name(&paths, staged_name)?;
                        let staged_bytes =
                            fs::read(&staged_path).map_err(|e| KernelError::Io(e.to_string()))?;
                        let v = validate_snapshot_bytes(
                            &staged_bytes,
                            &ws.partition_clone(),
                            supported_features,
                        )?;
                        if v.snap.payload_digest != rec.candidate_digest
                            || v.snap.body.tx_revision != rec.candidate_revision
                        {
                            return Err(KernelError::Conflict);
                        }
                        (Some(staged_path), v)
                    }
                };

                // Prevalidate host install preconditions BEFORE irreversible rename/cleanup!
                let source_identity = StorageIdentity::from_path(path);
                let tx_rev = cand_validated.snap.body.tx_revision;
                let digest = cand_validated.snap.payload_digest.clone();
                let exp_rev = host.recovery_context(ws)?.map(|c| c.base_revision);
                let capture = WorkspaceSnapshotCapture {
                    owner_partition: cand_validated.snap.body.owner_partition,
                    graph: cand_validated.graph,
                    tx_revision: tx_rev,
                    publication: cand_validated.snap.body.publication,
                    optional_extensions: cand_validated.snap.body.optional_extensions,
                    required_features: cand_validated.snap.body.required_features,
                    node_owners: cand_validated.snap.body.node_owners,
                    node_contributions: cand_validated.node_contributions,
                    replay_records: cand_validated.snap.body.replay_records,
                };
                host.validate_restore_preconditions(
                    ws,
                    &capture,
                    exp_rev,
                    &source_identity,
                    &digest,
                )?;

                if let Some(staged_path) = staged_to_promote {
                    if let Err(err) = fs::rename(&staged_path, path) {
                        return Err(classify_phase_error(PersistPhase::SnapshotRename, err));
                    }
                }
                sync_parent_dir(path)?;
                let mut done = rec.clone();
                done.phase = RecoveryPhase::Completed;
                done.completed_outcome = Some("committed_staged_candidate".to_string());
                write_recovery_record(&paths, &done, false)?;
                #[cfg(feature = "failpoints")]
                fire_pause_hook(PersistPausePoint::AfterPrepareBeforeReconcileCleanup);
                remove_recovery_file_checked(&paths.recovery_path)?;
                let _ = cleanup_obsolete_staging_locked(&paths, None);

                host.consume_recovery_capability(cap)?;
                let hash = host.restore_workspace_snapshot(
                    ws,
                    capture,
                    exp_rev,
                    &source_identity,
                    &digest,
                )?;
                let receipt = RecoveryReceipt {
                    operation_id: rec.operation_id,
                    op: RecoveryOp::CommitStaged,
                    previous_revision: rec.previous_revision,
                    resulting_revision: tx_rev,
                    outcome: "committed_staged_candidate".to_string(),
                    authorized_principal: cap.principal_id().to_string(),
                };
                Ok((Some(hash), Some(digest), tx_rev, receipt))
            }
            PreparedRecoveryChoice::AbortToPreviousState => {
                if rec.is_initial_create {
                    if rec.phase == RecoveryPhase::Completed
                        && rec.completed_outcome.as_deref() != Some("aborted_initial_create")
                    {
                        return Err(KernelError::Conflict);
                    }
                    if rec.phase != RecoveryPhase::Prepared && rec.phase != RecoveryPhase::Completed
                    {
                        return Err(KernelError::Conflict);
                    }
                    if expected_disk_digest.is_some() {
                        return Err(KernelError::StaleRevision);
                    }
                    match fs::metadata(path) {
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Ok(_) => return Err(KernelError::Conflict),
                        Err(e) => return Err(KernelError::Io(e.to_string())),
                    }
                    // Step 1: Strictly NON-MUTATING prevalidation (`M1-25-01`, `B02`).
                    // Live partition and fence remain untouched until durable metadata completes!
                    let source_identity = StorageIdentity::from_path(path);
                    host.validate_aborted_initial_create(
                        ws,
                        &source_identity,
                        &rec.candidate_digest,
                        rec.candidate_revision,
                        rec.base_revision,
                    )?;
                    // Step 2: Durably record unambiguous Completed("aborted_initial_create").
                    if rec.phase != RecoveryPhase::Completed {
                        let mut done = rec.clone();
                        done.phase = RecoveryPhase::Completed;
                        done.completed_outcome = Some("aborted_initial_create".to_string());
                        write_recovery_record(&paths, &done, false)?;
                    }
                    host.set_pending_finalized_recovery(
                        ws,
                        crate::authority::PendingFinalizedRecovery {
                            operation_id: rec.operation_id.clone(),
                            is_initial_create: true,
                            outcome: "aborted_initial_create".to_string(),
                            previous_revision: None,
                            previous_digest: None,
                            storage_key: paths.storage_key.clone(),
                        },
                    );
                    #[cfg(feature = "failpoints")]
                    fire_pause_hook(PersistPausePoint::AfterAbortCompletedBeforeRemove);
                    // Step 3: Remove recovery record + sync dir BEFORE clearing live fence!
                    remove_recovery_file_checked(&paths.recovery_path)?;
                    let _ = cleanup_obsolete_staging_locked(&paths, None);
                    // Step 4: Consume capability and apply live state transition (cannot fail).
                    host.consume_recovery_capability(cap)?;
                    host.install_aborted_initial_create(
                        ws,
                        &source_identity,
                        &rec.candidate_digest,
                        rec.candidate_revision,
                        rec.base_revision,
                    )?;
                    let receipt = RecoveryReceipt {
                        operation_id: rec.operation_id,
                        op: RecoveryOp::AbortPrevious,
                        previous_revision: None,
                        resulting_revision: 0,
                        outcome: "aborted_initial_create".to_string(),
                        authorized_principal: cap.principal_id().to_string(),
                    };
                    Ok((None, None, 0, receipt))
                } else {
                    if rec.phase == RecoveryPhase::Completed
                        && rec.completed_outcome.as_deref() != Some("aborted_to_previous_state")
                    {
                        return Err(KernelError::Conflict);
                    }
                    if rec.phase != RecoveryPhase::Prepared && rec.phase != RecoveryPhase::Completed
                    {
                        return Err(KernelError::Conflict);
                    }
                    let expected = expected_disk_digest.ok_or(KernelError::StaleRevision)?;
                    if rec.previous_digest.as_deref() != Some(expected) {
                        return Err(KernelError::Conflict);
                    }
                    let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
                    let v =
                        validate_snapshot_bytes(&bytes, &ws.partition_clone(), supported_features)?;
                    if v.snap.payload_digest != expected {
                        return Err(KernelError::Conflict);
                    }
                    if let Some(prev_rev) = rec.previous_revision {
                        if v.snap.body.tx_revision != prev_rev {
                            return Err(KernelError::Conflict);
                        }
                    }
                    let source_identity = StorageIdentity::from_path(path);
                    let tx_rev = v.snap.body.tx_revision;
                    let digest = v.snap.payload_digest;
                    let exp_rev = host.recovery_context(ws)?.map(|c| c.base_revision);
                    let capture = WorkspaceSnapshotCapture {
                        owner_partition: v.snap.body.owner_partition,
                        graph: v.graph,
                        tx_revision: tx_rev,
                        publication: v.snap.body.publication,
                        optional_extensions: v.snap.body.optional_extensions,
                        required_features: v.snap.body.required_features,
                        node_owners: v.snap.body.node_owners,
                        node_contributions: v.node_contributions,
                        replay_records: v.snap.body.replay_records,
                    };
                    // Step 1: Strictly NON-MUTATING prevalidation (`M1-25-02`).
                    // Rejects populated secondary hosts BEFORE removing recovery evidence!
                    host.validate_aborted_previous_state(ws, &capture, exp_rev, &source_identity)?;
                    // Step 2: Durably record unambiguous Completed("aborted_to_previous_state").
                    if rec.phase != RecoveryPhase::Completed {
                        let mut done = rec.clone();
                        done.phase = RecoveryPhase::Completed;
                        done.completed_outcome = Some("aborted_to_previous_state".to_string());
                        write_recovery_record(&paths, &done, false)?;
                    }
                    host.set_pending_finalized_recovery(
                        ws,
                        crate::authority::PendingFinalizedRecovery {
                            operation_id: rec.operation_id.clone(),
                            is_initial_create: false,
                            outcome: "aborted_to_previous_state".to_string(),
                            previous_revision: rec.previous_revision,
                            previous_digest: rec.previous_digest.clone(),
                            storage_key: paths.storage_key.clone(),
                        },
                    );
                    #[cfg(feature = "failpoints")]
                    fire_pause_hook(PersistPausePoint::AfterAbortCompletedBeforeRemove);
                    // Step 3: Remove recovery record + sync dir BEFORE clearing live fence!
                    remove_recovery_file_checked(&paths.recovery_path)?;
                    let _ = cleanup_obsolete_staging_locked(&paths, None);
                    // Step 4: Consume capability and install previous state.
                    host.consume_recovery_capability(cap)?;
                    let hash = host.install_aborted_previous_state(
                        ws,
                        capture,
                        exp_rev,
                        &source_identity,
                    )?;
                    let receipt = RecoveryReceipt {
                        operation_id: rec.operation_id,
                        op: RecoveryOp::AbortPrevious,
                        previous_revision: rec.previous_revision,
                        resulting_revision: tx_rev,
                        outcome: "aborted_to_previous_state".to_string(),
                        authorized_principal: cap.principal_id().to_string(),
                    };
                    Ok((Some(hash), Some(digest), tx_rev, receipt))
                }
            }
            PreparedRecoveryChoice::AcceptAuthoritativeDigest => {
                // Keep OS lock and partition_tx_lock continuously held (zero lock gap!).
                let expected = expected_disk_digest.ok_or(KernelError::StaleRevision)?;
                let (h, d, r, receipt) = Self::reconcile_fenced_authorized_locked(
                    cap,
                    path,
                    host,
                    ws,
                    rec.base_revision,
                    expected,
                    supported_features,
                )?;
                Ok((Some(h), Some(d), r, receipt))
            }
        }
    }

    /// Safely remove abandoned `<short_id>.tmp.<pid>.<seq>` staging files owned by
    /// `path`'s snapshot under the snapshot OS lock, protecting any file referenced
    /// by an active/unresolved recovery record (`Session 24 §5`, `M1-24-04`).
    /// Requires explicit recovery-admin status on `ws`.
    pub fn cleanup_abandoned_staging(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<usize, KernelError> {
        let cap = host.issue_recovery_capability(ws, RecoveryOp::CleanupStaging, path, None)?;
        let (removed, _receipt) = Self::cleanup_abandoned_staging_authorized(&cap, path, host, ws)?;
        Ok(removed)
    }

    /// Privileged abandoned-staging cleanup enforced by a single-use `RecoveryCapability`.
    pub fn cleanup_abandoned_staging_authorized(
        cap: &RecoveryCapability,
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<(usize, RecoveryReceipt), KernelError> {
        let _lock = acquire_snapshot_os_lock(path)?;
        let tx_lock = host.partition_tx_lock(ws)?;
        let _tx_guard = tx_lock.lock();
        // Validate capability BEFORE reading recovery metadata (`Denied` > `Conflict`).
        host.validate_recovery_capability(cap, ws, RecoveryOp::CleanupStaging, path, None)?;
        let paths = derive_snapshot_meta_paths(path)?;
        let loaded = read_recovery_record_checked(path, &paths)?;
        let rec_op_id = match &loaded {
            LoadedRecovery::Current(r) if !r.operation_id.is_empty() => {
                Some(r.operation_id.as_str())
            }
            _ => None,
        };
        if cap.operation_id().is_some() && cap.operation_id() != rec_op_id {
            return Err(KernelError::Denied);
        }

        // When no active recovery record exists, still verify snapshot ownership!
        let protected = match &loaded {
            LoadedRecovery::Current(rec) => {
                if rec.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                rec.staged_file_name.as_deref()
            }
            LoadedRecovery::Legacy(leg) => {
                if leg.partition != ws.partition_clone() {
                    return Err(KernelError::Denied);
                }
                None
            }
            LoadedRecovery::None => {
                match fs::read(path) {
                    Ok(bytes) => {
                        let _ = validate_snapshot_bytes(
                            &bytes,
                            &ws.partition_clone(),
                            &BTreeSet::new(),
                        )?;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(KernelError::Io(e.to_string())),
                }
                None
            }
        };
        let removed = cleanup_obsolete_staging_locked(&paths, protected)?;
        host.consume_recovery_capability(cap)?;
        let receipt = RecoveryReceipt {
            operation_id: rec_op_id.unwrap_or("cleanup").to_string(),
            op: RecoveryOp::CleanupStaging,
            previous_revision: None,
            resulting_revision: removed as u64,
            outcome: format!("cleaned_{removed}_staging_files"),
            authorized_principal: cap.principal_id().to_string(),
        };
        Ok((removed, receipt))
    }

    /// Return the current on-disk `payload_digest` without modifying state (for CAS saves).
    pub fn peek_disk_digest(path: &Path) -> Result<String, KernelError> {
        let _lock = acquire_snapshot_os_lock(path)?;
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

#[cfg(test)]
mod float_roundtrip_tests {
    use super::*;
    use crate::authority::Host;
    use crate::runtime::WorkspaceRuntime;
    use std::collections::HashMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn f64_edge_weight_roundtrip_preserves_snapshot_digest() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("hbllm_f64_rt_{}_{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let snap = dir.join("ws.snap");

        let host = Host::new();
        host.set_access("t", "w", "p", true).unwrap();
        let (mut rt, _) =
            WorkspaceRuntime::open_or_init(host, "t", "w", "p", &snap, vec![], &BTreeSet::new())
                .unwrap();

        for (i, w) in [0.9551727390289307_f64, 0.1_f64 + 0.2_f64]
            .into_iter()
            .enumerate()
        {
            rt.transact_graph_and_extension("ext.f64", |g, _| {
                *g = g.with_edge_added(FastEdge {
                    id: format!("e-{i}"),
                    edge_type: "SIM".to_string(),
                    sources: vec!["a".to_string()],
                    targets: vec!["b".to_string()],
                    weight: w,
                    properties: HashMap::new(),
                    created_at: 1.0,
                });
                Ok((None, ()))
            })
            .unwrap();
        }
        drop(rt);

        let host2 = Host::new();
        host2.set_access("t", "w", "p", true).unwrap();
        let (mut rt2, _) =
            WorkspaceRuntime::open_or_init(host2, "t", "w", "p", &snap, vec![], &BTreeSet::new())
                .unwrap();
        let g = rt2.workspace().read_view().snapshot().unwrap();
        assert_eq!(
            g.edges.get("e-0").unwrap().weight.to_bits(),
            0.9551727390289307_f64.to_bits()
        );
        rt2.transact_graph_and_extension("ext.f64", |g, _| {
            *g = g.with_node_added(FastNode {
                id: "after".to_string(),
                node_type: "n".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: HashMap::new(),
                created_at: 2.0,
            });
            Ok((None, ()))
        })
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
