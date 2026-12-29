//! `STATE-001`–`STATE-006` and `G21`: Tiered workspace views, hash-chained durable
//! event journal, partition-scoped span store with tombstone/erasure fencing, and
//! ontology store supporting reversible symbol split/merge redirects.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hbllm_hcir_graph::{FastNode, GraphState};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::authority::{Host, KernelError, Partition, WorkspaceHandle};
use crate::contracts::ErasureFence;
use crate::ontology::{EvidenceId, SupportSnapshot, SymbolId};

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn write_atomic_json<T: Serialize>(path: &Path, value: &T) -> Result<(), KernelError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| KernelError::Codec(e.to_string()))?;
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("store"),
        std::process::id(),
        seq
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| KernelError::Io(e.to_string()))?;
        f.write_all(&bytes)
            .and_then(|()| f.sync_all())
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                KernelError::Io(e.to_string())
            })?;
    }
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        KernelError::Io(e.to_string())
    })?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let dir = fs::File::open(parent).map_err(|e| KernelError::Io(e.to_string()))?;
            dir.sync_all().map_err(|e| KernelError::Io(e.to_string()))?;
        }
    }
    Ok(())
}

// ── STATE-001..004 · Tiered workspace views ─────────────────────────────────

/// Logical retention tier within a scoped workspace (`STATE-001`–`STATE-004`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum TierKind {
    Working,
    Brain,
    Persistent,
    Meta,
}

/// Narrow read-only port over [`TierKind::Working`] (`STATE-001`). Zero mutation methods.
pub struct WorkingView<'a> {
    host: &'a Host,
    ws: &'a WorkspaceHandle,
    store: &'a TieredWorkspaceStore,
}

impl<'a> WorkingView<'a> {
    pub fn get_node(&self, id: &str) -> Result<Option<FastNode>, KernelError> {
        self.store
            .get_in_tier(self.host, self.ws, TierKind::Working, id)
    }

    pub fn node_ids(&self) -> Result<Vec<String>, KernelError> {
        self.store
            .list_in_tier(self.host, self.ws, TierKind::Working)
    }
}

/// Narrow read-only port over [`TierKind::Brain`] (`STATE-002`). Zero mutation methods.
pub struct BrainView<'a> {
    host: &'a Host,
    ws: &'a WorkspaceHandle,
    store: &'a TieredWorkspaceStore,
}

impl<'a> BrainView<'a> {
    pub fn get_node(&self, id: &str) -> Result<Option<FastNode>, KernelError> {
        self.store
            .get_in_tier(self.host, self.ws, TierKind::Brain, id)
    }

    pub fn node_ids(&self) -> Result<Vec<String>, KernelError> {
        self.store.list_in_tier(self.host, self.ws, TierKind::Brain)
    }
}

/// Narrow read-only port over [`TierKind::Persistent`] (`STATE-003`). Zero mutation methods.
pub struct PersistentGraph<'a> {
    host: &'a Host,
    ws: &'a WorkspaceHandle,
    store: &'a TieredWorkspaceStore,
}

impl<'a> PersistentGraph<'a> {
    pub fn get_node(&self, id: &str) -> Result<Option<FastNode>, KernelError> {
        self.store
            .get_in_tier(self.host, self.ws, TierKind::Persistent, id)
    }

    pub fn node_ids(&self) -> Result<Vec<String>, KernelError> {
        self.store
            .list_in_tier(self.host, self.ws, TierKind::Persistent)
    }
}

/// Narrow read-only port over [`TierKind::Meta`] (`STATE-004`). Zero mutation methods.
pub struct MetadataView<'a> {
    host: &'a Host,
    ws: &'a WorkspaceHandle,
    store: &'a TieredWorkspaceStore,
}

impl<'a> MetadataView<'a> {
    pub fn get_node(&self, id: &str) -> Result<Option<FastNode>, KernelError> {
        self.store
            .get_in_tier(self.host, self.ws, TierKind::Meta, id)
    }

    pub fn node_ids(&self) -> Result<Vec<String>, KernelError> {
        self.store.list_in_tier(self.host, self.ws, TierKind::Meta)
    }
}

/// Reserved node property storing durable tier membership inside `GraphState` (`STATE-001`–`004`).
pub const TIER_PROPERTY_KEY: &str = "hcir.tier";

impl TierKind {
    fn as_tag(self) -> &'static str {
        match self {
            TierKind::Working => "Working",
            TierKind::Brain => "Brain",
            TierKind::Persistent => "Persistent",
            TierKind::Meta => "Meta",
        }
    }

    fn from_tag(s: &str) -> Option<Self> {
        match s {
            "Working" => Some(TierKind::Working),
            "Brain" => Some(TierKind::Brain),
            "Persistent" => Some(TierKind::Persistent),
            "Meta" => Some(TierKind::Meta),
            _ => None,
        }
    }
}

/// Partition-scoped tier view over the single authoritative `Host` graph.
/// Persists tier membership directly as [`TIER_PROPERTY_KEY`] on each `FastNode`
/// inside the same atomic graph transaction (zero split-brain across restarts;
/// untagged legacy nodes remain unclassified).
#[derive(Default)]
pub struct TieredWorkspaceStore {
    _cache: Mutex<BTreeMap<(Partition, String), TierKind>>,
}

impl TieredWorkspaceStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Upsert a node into `Host`'s graph with durable tier tag `tier` in one transaction.
    pub fn upsert_in_tier(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        tier: TierKind,
        mut node: FastNode,
    ) -> Result<u64, KernelError> {
        host.check_handle_live(ws)?;
        node.properties
            .insert(TIER_PROPERTY_KEY.to_string(), tier.as_tag().to_string());
        let node_id = node.id.clone();
        ws.commit_port().upsert_node(node)?;
        self._cache
            .lock()
            .insert((ws.partition_clone(), node_id), tier);
        host.tx_revision(ws)
    }

    /// Atomically drop all `Working`-tier nodes directly from the live `GraphState`
    /// inside one `in_branch` transaction while preserving `Brain`, `Persistent`,
    /// `Meta`, and untagged nodes (`STATE-001`–`STATE-004`).
    pub fn discard_working(&self, host: &Host, ws: &WorkspaceHandle) -> Result<usize, KernelError> {
        host.check_handle_live(ws)?;
        let rev = host.tx_revision(ws)?;
        let mut dropped = Vec::new();
        ws.commit_port()
            .in_branch_if_revision(rev, |g: &mut GraphState| {
                let drop_set: BTreeSet<String> = g
                    .nodes
                    .keys()
                    .filter(|id| {
                        g.get_node(id)
                            .and_then(|n| n.properties.get(TIER_PROPERTY_KEY))
                            .and_then(|t| TierKind::from_tag(t))
                            == Some(TierKind::Working)
                    })
                    .cloned()
                    .collect();
                if drop_set.is_empty() {
                    return Ok(());
                }
                let mut next = GraphState::new();
                for id in g.nodes.keys() {
                    if !drop_set.contains(id) {
                        if let Some(n) = g.get_node(id) {
                            next = next.with_node_added(n.clone());
                        }
                    }
                }
                for eid in g.edges.keys() {
                    if let Some(e) = g.get_edge(eid) {
                        let touches_dropped = e
                            .sources
                            .iter()
                            .chain(e.targets.iter())
                            .any(|ep| drop_set.contains(ep));
                        if !touches_dropped {
                            next = next.with_edge_added(e.clone());
                        }
                    }
                }
                dropped = drop_set.into_iter().collect();
                *g = next;
                Ok(())
            })?;
        if !dropped.is_empty() {
            let part = ws.partition_clone();
            let mut map = self._cache.lock();
            for id in &dropped {
                map.remove(&(part.clone(), id.clone()));
            }
        }
        Ok(dropped.len())
    }

    pub fn working_view<'a>(&'a self, host: &'a Host, ws: &'a WorkspaceHandle) -> WorkingView<'a> {
        WorkingView {
            host,
            ws,
            store: self,
        }
    }

    pub fn brain_view<'a>(&'a self, host: &'a Host, ws: &'a WorkspaceHandle) -> BrainView<'a> {
        BrainView {
            host,
            ws,
            store: self,
        }
    }

    pub fn persistent_graph<'a>(
        &'a self,
        host: &'a Host,
        ws: &'a WorkspaceHandle,
    ) -> PersistentGraph<'a> {
        PersistentGraph {
            host,
            ws,
            store: self,
        }
    }

    pub fn metadata_view<'a>(
        &'a self,
        host: &'a Host,
        ws: &'a WorkspaceHandle,
    ) -> MetadataView<'a> {
        MetadataView {
            host,
            ws,
            store: self,
        }
    }

    fn get_in_tier(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        tier: TierKind,
        id: &str,
    ) -> Result<Option<FastNode>, KernelError> {
        host.check_handle_live(ws)?;
        let Some(node) = ws.read_view().get_node(id)? else {
            return Ok(None);
        };
        let node_tier = node
            .properties
            .get(TIER_PROPERTY_KEY)
            .and_then(|t| TierKind::from_tag(t));
        if node_tier == Some(tier) {
            Ok(Some(node))
        } else {
            Ok(None)
        }
    }

    fn list_in_tier(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        tier: TierKind,
    ) -> Result<Vec<String>, KernelError> {
        host.check_handle_live(ws)?;
        let snap = ws.read_view().snapshot()?;
        let mut ids: Vec<String> = snap
            .nodes
            .keys()
            .filter(|id| {
                snap.get_node(id)
                    .and_then(|n| n.properties.get(TIER_PROPERTY_KEY))
                    .and_then(|t| TierKind::from_tag(t))
                    == Some(tier)
            })
            .cloned()
            .collect();
        ids.sort();
        Ok(ids)
    }
}

// ── Append-only hash-chained durable event journal ──────────────────────────

/// Single hash-chained durable journal entry bound to a [`Partition`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct JournalEntry {
    pub partition: Partition,
    pub seq: u64,
    pub parent_revision: u64,
    pub op_kind: String,
    pub payload_json: String,
    pub prev_digest: String,
    pub entry_digest: String,
}

impl JournalEntry {
    fn compute_digest(
        partition: &Partition,
        seq: u64,
        parent_revision: u64,
        op_kind: &str,
        payload_json: &str,
        prev_digest: &str,
    ) -> String {
        let mut h = blake3::Hasher::new();
        let cid = partition.canonical_id();
        for s in [cid.as_str(), op_kind, payload_json, prev_digest] {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update(&seq.to_le_bytes());
        h.update(&parent_revision.to_le_bytes());
        h.finalize().to_hex().to_string()
    }
}

const JOURNAL_GENESIS_DIGEST: &str = "GENESIS";

/// Append-only, `fsync`-backed, BLAKE3 hash-chained event journal.
pub struct DurableEventJournal {
    path: PathBuf,
    partition: Partition,
    next_seq: u64,
    last_digest: String,
}

impl DurableEventJournal {
    pub fn open(path: impl Into<PathBuf>, partition: Partition) -> Result<Self, KernelError> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
            }
        }
        let entries = if path.exists() {
            Self::load_verified(&path, &partition)?
        } else {
            Vec::new()
        };
        let (next_seq, last_digest) = match entries.last() {
            Some(last) => (
                last.seq.checked_add(1).ok_or(KernelError::Exhausted)?,
                last.entry_digest.clone(),
            ),
            None => (1, JOURNAL_GENESIS_DIGEST.to_string()),
        };
        Ok(Self {
            path,
            partition,
            next_seq,
            last_digest,
        })
    }

    pub fn append(
        &mut self,
        parent_revision: u64,
        op_kind: impl Into<String>,
        payload_json: impl Into<String>,
    ) -> Result<JournalEntry, KernelError> {
        let op_kind = op_kind.into();
        let payload_json = payload_json.into();
        if op_kind.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        // Serialize independent journal handles/processes via OS lock & reload tail.
        let _lock = crate::store::acquire_snapshot_os_lock(&self.path)?;
        if self.path.exists() {
            let entries = Self::load_verified(&self.path, &self.partition)?;
            if let Some(last) = entries.last() {
                self.next_seq = last.seq.checked_add(1).ok_or(KernelError::Exhausted)?;
                self.last_digest = last.entry_digest.clone();
            } else {
                self.next_seq = 1;
                self.last_digest = JOURNAL_GENESIS_DIGEST.to_string();
            }
        }
        let seq = self.next_seq;
        let prev_digest = self.last_digest.clone();
        let entry_digest = JournalEntry::compute_digest(
            &self.partition,
            seq,
            parent_revision,
            &op_kind,
            &payload_json,
            &prev_digest,
        );
        let entry = JournalEntry {
            partition: self.partition.clone(),
            seq,
            parent_revision,
            op_kind,
            payload_json,
            prev_digest,
            entry_digest: entry_digest.clone(),
        };
        let mut line = serde_json::to_vec(&entry).map_err(|e| KernelError::Codec(e.to_string()))?;
        line.push(b'\n');
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| KernelError::Io(e.to_string()))?;
        f.write_all(&line)
            .and_then(|()| f.sync_all())
            .map_err(|e| KernelError::Io(e.to_string()))?;
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                let dir = fs::File::open(parent).map_err(|e| KernelError::Io(e.to_string()))?;
                dir.sync_all().map_err(|e| KernelError::Io(e.to_string()))?;
            }
        }
        self.next_seq = seq.checked_add(1).ok_or(KernelError::Exhausted)?;
        self.last_digest = entry_digest;
        Ok(entry)
    }

    /// Read and verify every entry's partition ownership, sequence monotonicity,
    /// and hash-chain integrity.
    pub fn load_verified(
        path: &Path,
        expected_partition: &Partition,
    ) -> Result<Vec<JournalEntry>, KernelError> {
        let raw = fs::read_to_string(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let mut out = Vec::new();
        let mut expected_seq = 1u64;
        let mut expected_prev = JOURNAL_GENESIS_DIGEST.to_string();
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let entry: JournalEntry =
                serde_json::from_str(line).map_err(|e| KernelError::Codec(e.to_string()))?;
            if entry.partition != *expected_partition {
                return Err(KernelError::Denied);
            }
            if entry.seq != expected_seq {
                return Err(KernelError::Conflict);
            }
            if entry.prev_digest != expected_prev {
                return Err(KernelError::Conflict);
            }
            let recomputed = JournalEntry::compute_digest(
                &entry.partition,
                entry.seq,
                entry.parent_revision,
                &entry.op_kind,
                &entry.payload_json,
                &entry.prev_digest,
            );
            if entry.entry_digest != recomputed {
                return Err(KernelError::Conflict);
            }
            expected_prev = entry.entry_digest.clone();
            expected_seq = expected_seq.checked_add(1).ok_or(KernelError::Exhausted)?;
            out.push(entry);
        }
        Ok(out)
    }
}

// ── STATE-005 · Partition-scoped native span store ──────────────────────────

/// Immutable versioned document manifest (`STATE-005`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DocumentManifest {
    pub doc_id: String,
    pub owner_partition: Partition,
    pub revision: u64,
    pub content_digest: String,
    pub span_ids: Vec<String>,
    pub tombstoned: bool,
}

/// Verbatim source text span bound to a document manifest (`STATE-005`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerbatimSpan {
    pub span_id: String,
    pub doc_id: String,
    pub owner_partition: Partition,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub span_digest: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SpanStoreState {
    manifests: BTreeMap<String, DocumentManifest>,
    spans: BTreeMap<String, VerbatimSpan>,
    erasure_fence: ErasureFence,
}

/// Durable, partition-scoped span store enforcing ACL filtering before lookup,
/// revision immutability, atomic tombstones, erasure-fence restoration blocks,
/// and generation-fresh locked reads across handles and OS processes (`M1`).
pub struct NativeSpanStore {
    path: PathBuf,
    state: Mutex<SpanStoreState>,
    has_persisted_file: AtomicBool,
}

impl NativeSpanStore {
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, KernelError> {
        let path = path.into();
        let (state, persisted) = if path.exists() {
            let bytes = fs::read(&path).map_err(|e| KernelError::Io(e.to_string()))?;
            let decoded: SpanStoreState =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            (decoded, true)
        } else {
            (SpanStoreState::default(), false)
        };
        Ok(Self {
            path,
            state: Mutex::new(state),
            has_persisted_file: AtomicBool::new(persisted),
        })
    }

    fn load_fresh_state(&self) -> Result<SpanStoreState, KernelError> {
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        self.load_fresh_state_locked()
    }

    fn load_fresh_state_locked(&self) -> Result<SpanStoreState, KernelError> {
        if self.path.exists() {
            let bytes = fs::read(&self.path).map_err(|e| KernelError::Io(e.to_string()))?;
            let decoded: SpanStoreState =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            self.has_persisted_file.store(true, Ordering::Release);
            *self.state.lock() = decoded.clone();
            Ok(decoded)
        } else if self.has_persisted_file.load(Ordering::Acquire) {
            Err(KernelError::Io(format!(
                "span store file vanished after persistence: {}",
                self.path.display()
            )))
        } else {
            Ok(SpanStoreState::default())
        }
    }

    fn scoped_key(partition: &Partition, doc_id: &str) -> String {
        let cid = partition.canonical_id();
        let mut h = blake3::Hasher::new();
        h.update(&(cid.len() as u64).to_le_bytes());
        h.update(cid.as_bytes());
        h.update(&(doc_id.len() as u64).to_le_bytes());
        h.update(doc_id.as_bytes());
        format!("doc:{}", h.finalize().to_hex())
    }

    fn scoped_span_key(doc_key: &str, span_id: &str) -> String {
        format!("{doc_key}:{}", blake3::hash(span_id.as_bytes()).to_hex())
    }

    /// Validate, digest, and stage a document candidate without mutating durable state (`A03`/`A04`).
    fn validate_document_candidate(
        partition: &Partition,
        doc_id: &str,
        revision: u64,
        raw_spans: &[(String, usize, usize, String)],
    ) -> Result<(DocumentManifest, Vec<VerbatimSpan>), KernelError> {
        if doc_id.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        let mut h = blake3::Hasher::new();
        let mut seen_span_ids = BTreeSet::new();
        let mut span_ids = Vec::with_capacity(raw_spans.len());
        let mut new_spans = Vec::with_capacity(raw_spans.len());
        for (sid, bstart, bend, text) in raw_spans {
            if sid.is_empty() || bstart > bend || !seen_span_ids.insert(sid.as_str()) {
                return Err(KernelError::InvalidRoles);
            }
            let sdigest = blake3::hash(text.as_bytes()).to_hex().to_string();
            h.update(&(sid.len() as u64).to_le_bytes());
            h.update(sid.as_bytes());
            h.update(&(*bstart as u64).to_le_bytes());
            h.update(&(*bend as u64).to_le_bytes());
            h.update(sdigest.as_bytes());
            span_ids.push(sid.clone());
            new_spans.push(VerbatimSpan {
                span_id: sid.clone(),
                doc_id: doc_id.to_string(),
                owner_partition: partition.clone(),
                byte_start: *bstart,
                byte_end: *bend,
                text: text.clone(),
                span_digest: sdigest,
            });
        }
        let manifest = DocumentManifest {
            doc_id: doc_id.to_string(),
            owner_partition: partition.clone(),
            revision,
            content_digest: h.finalize().to_hex().to_string(),
            span_ids,
            tombstoned: false,
        };
        Ok((manifest, new_spans))
    }

    /// Apply validated document replacement against the latest state under lock (`A03`–`A05`).
    /// Returns `Ok(None)` when the candidate is an idempotent no-op matching the active revision.
    fn stage_validated_document(
        state: &mut SpanStoreState,
        partition: &Partition,
        key: &str,
        manifest: &DocumentManifest,
        new_spans: Vec<VerbatimSpan>,
    ) -> Result<bool, KernelError> {
        if !state.erasure_fence.allow_restore(key) {
            return Err(KernelError::Denied);
        }
        if let Some(existing) = state.manifests.get(key) {
            if existing.owner_partition != *partition {
                return Err(KernelError::Denied);
            }
            if manifest.revision < existing.revision {
                return Err(KernelError::StaleRevision);
            }
            if manifest.revision == existing.revision {
                return if !existing.tombstoned
                    && !manifest.tombstoned
                    && existing.content_digest == manifest.content_digest
                {
                    Ok(false)
                } else {
                    Err(KernelError::Conflict)
                };
            }
        }
        state
            .spans
            .retain(|_, sp| !(sp.owner_partition == *partition && sp.doc_id == manifest.doc_id));
        for span in new_spans {
            let skey = Self::scoped_span_key(key, &span.span_id);
            state.spans.insert(skey, span);
        }
        state.manifests.insert(key.to_string(), manifest.clone());
        Ok(true)
    }

    /// Put an immutable document revision and its verbatim spans atomically.
    /// Acquires cross-handle lock, reloads latest disk state, validates revisions,
    /// persists + dir-syncs BEFORE updating live state, and retires obsolete spans.
    pub fn put_document(
        &mut self,
        partition: &Partition,
        doc_id: &str,
        revision: u64,
        raw_spans: &[(String, usize, usize, String)],
    ) -> Result<DocumentManifest, KernelError> {
        let (manifest, new_spans) =
            Self::validate_document_candidate(partition, doc_id, revision, raw_spans)?;
        let key = Self::scoped_key(partition, doc_id);
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        if Self::stage_validated_document(&mut next, partition, &key, &manifest, new_spans)? {
            write_atomic_json(&self.path, &next)?;
            self.has_persisted_file.store(true, Ordering::Release);
        }
        *self.state.lock() = next;
        Ok(manifest)
    }

    /// Atomically tombstone `doc_id` and record it in the durable [`ErasureFence`].
    /// Acquires lock, reloads latest state, and persists + dir-syncs BEFORE mutating live cache.
    pub fn tombstone_document(
        &mut self,
        partition: &Partition,
        doc_id: &str,
        revision: u64,
    ) -> Result<(), KernelError> {
        let key = Self::scoped_key(partition, doc_id);
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        let manifest = next.manifests.get_mut(&key).ok_or(KernelError::Denied)?;
        if manifest.owner_partition != *partition {
            return Err(KernelError::Denied);
        }
        if revision < manifest.revision {
            return Err(KernelError::StaleRevision);
        }
        manifest.revision = revision;
        manifest.tombstoned = true;
        manifest.span_ids.clear();
        next.erasure_fence.forget(key);
        next.spans
            .retain(|_, sp| !(sp.owner_partition == *partition && sp.doc_id == doc_id));
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(())
    }

    /// Fetch active-revision spans matching `needle`, reloading live durable state under lock
    /// so erasures and updates committed by other handles or OS processes take effect immediately.
    /// Fails closed with `Err` if the durable file is corrupt or vanished (never returns empty).
    pub fn search_spans(
        &self,
        partition: &Partition,
        needle: &str,
    ) -> Result<Vec<VerbatimSpan>, KernelError> {
        let state = self.load_fresh_state()?;
        let active_membership: BTreeMap<&str, BTreeSet<&str>> = state
            .manifests
            .iter()
            .filter_map(|(k, m)| {
                if m.owner_partition == *partition && !m.tombstoned {
                    Some((
                        k.as_str(),
                        m.span_ids
                            .iter()
                            .map(String::as_str)
                            .collect::<BTreeSet<_>>(),
                    ))
                } else {
                    None
                }
            })
            .collect();
        Ok(state
            .spans
            .values()
            .filter(|span| {
                if span.owner_partition != *partition {
                    return false;
                }
                let doc_key = Self::scoped_key(partition, &span.doc_id);
                let Some(members) = active_membership.get(doc_key.as_str()) else {
                    return false;
                };
                if !members.contains(span.span_id.as_str())
                    || !state.erasure_fence.allow_restore(&doc_key)
                {
                    return false;
                }
                span.text.contains(needle)
            })
            .cloned()
            .collect())
    }

    /// Attempt to restore a backed-up manifest using full revision, membership, digest,
    /// erasure, and cross-handle lock validation (`A03`–`A05`).
    ///
    /// Canonicalization contract (`M1`): unordered input `spans` are canonicalized strictly
    /// into `manifest.span_ids` order before recomputing `content_digest`. Duplicate span IDs,
    /// missing/extra spans, reversed byte ranges, tampered span digests, and reordered
    /// `manifest.span_ids` (whose digest diverges from `manifest.content_digest`) are rejected
    /// before any durable write occurs.
    pub fn restore_manifest_checked(
        &mut self,
        partition: &Partition,
        manifest: DocumentManifest,
        spans: Vec<VerbatimSpan>,
    ) -> Result<(), KernelError> {
        if manifest.owner_partition != *partition || manifest.tombstoned {
            return Err(KernelError::Denied);
        }
        if manifest.doc_id.is_empty() || spans.len() != manifest.span_ids.len() {
            return Err(KernelError::InvalidRoles);
        }
        let mut by_id: BTreeMap<String, VerbatimSpan> = BTreeMap::new();
        for span in spans {
            if span.owner_partition != *partition || span.doc_id != manifest.doc_id {
                return Err(KernelError::Denied);
            }
            if span.span_id.is_empty() || span.byte_start > span.byte_end {
                return Err(KernelError::InvalidRoles);
            }
            let recomputed_sd = blake3::hash(span.text.as_bytes()).to_hex().to_string();
            if span.span_digest != recomputed_sd {
                return Err(KernelError::Conflict);
            }
            if by_id.insert(span.span_id.clone(), span).is_some() {
                return Err(KernelError::InvalidRoles);
            }
        }
        // Canonicalize input spans by exact `manifest.span_ids` order (reject missing/extra/reordered manifest).
        let mut ordered_raw = Vec::with_capacity(manifest.span_ids.len());
        for sid in &manifest.span_ids {
            let sp = by_id.remove(sid).ok_or(KernelError::Conflict)?;
            ordered_raw.push((sp.span_id, sp.byte_start, sp.byte_end, sp.text));
        }
        if !by_id.is_empty() {
            return Err(KernelError::Conflict);
        }
        let (validated, new_spans) = Self::validate_document_candidate(
            partition,
            &manifest.doc_id,
            manifest.revision,
            &ordered_raw,
        )?;
        if validated.content_digest != manifest.content_digest {
            return Err(KernelError::Conflict);
        }

        let key = Self::scoped_key(partition, &manifest.doc_id);
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        if Self::stage_validated_document(&mut next, partition, &key, &validated, new_spans)? {
            write_atomic_json(&self.path, &next)?;
            self.has_persisted_file.store(true, Ordering::Release);
        }
        *self.state.lock() = next;
        Ok(())
    }

    pub fn get_manifest(
        &self,
        partition: &Partition,
        doc_id: &str,
    ) -> Result<Option<DocumentManifest>, KernelError> {
        let state = self.load_fresh_state()?;
        let key = Self::scoped_key(partition, doc_id);
        Ok(state
            .manifests
            .get(&key)
            .filter(|m| m.owner_partition == *partition)
            .cloned())
    }
}

// ── STATE-006 & G21 · Ontology store with reversible split/merge redirects ──

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SymbolLifecycle {
    Active,
    Split,
    Merged,
    Retired,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RedirectEntry {
    pub partition: Partition,
    pub target: SymbolId,
    pub event_id: String,
    pub active: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SymbolRecord {
    pub id: SymbolId,
    pub namespace: String,
    pub kind: String,
    pub revision: u64,
    pub lifecycle: SymbolLifecycle,
    pub redirects: Vec<RedirectEntry>,
    pub support: SupportSnapshot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SplitMergeKind {
    Split,
    Merge,
    Reverse,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SplitMergeEvent {
    pub event_id: String,
    pub partition: Partition,
    pub kind: SplitMergeKind,
    pub sources: Vec<SymbolId>,
    pub targets: Vec<SymbolId>,
    pub evidence: EvidenceId,
    pub reversed_by: Option<String>,
}

/// Persisted audit record linking an imported symbol to its authorized caller provenance (§5).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ImportAuditRecord {
    pub partition: Partition,
    pub symbol_id: SymbolId,
    pub import_provenance: String,
    pub revision: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct OntologyStoreState {
    symbols: BTreeMap<String, SymbolRecord>,
    events: Vec<SplitMergeEvent>,
    next_event_seq: u64,
    #[serde(default)]
    import_audits: Vec<ImportAuditRecord>,
}

/// Detailed outcome for redirect resolution distinguishing missing, ambiguous, and cyclic states (`A06`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RedirectResolution {
    Resolved(SymbolId),
    Missing,
    Ambiguous(Vec<SymbolId>),
    Cycle,
}

/// Durable, partition-scoped ontology store supporting R20A support snapshots,
/// reversible G21 symbol split/merge operations with scoped redirects, generation-fresh
/// locked reads across handles/processes (`M1`), and strict mutation validation (`M2`).
pub struct NativeOntologyStore {
    path: PathBuf,
    state: Mutex<OntologyStoreState>,
    has_persisted_file: AtomicBool,
}

impl NativeOntologyStore {
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, KernelError> {
        let path = path.into();
        let (state, persisted) = if path.exists() {
            let bytes = fs::read(&path).map_err(|e| KernelError::Io(e.to_string()))?;
            let decoded: OntologyStoreState =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            (decoded, true)
        } else {
            (OntologyStoreState::default(), false)
        };
        Ok(Self {
            path,
            state: Mutex::new(state),
            has_persisted_file: AtomicBool::new(persisted),
        })
    }

    fn load_fresh_state(&self) -> Result<OntologyStoreState, KernelError> {
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        self.load_fresh_state_locked()
    }

    fn load_fresh_state_locked(&self) -> Result<OntologyStoreState, KernelError> {
        if self.path.exists() {
            let bytes = fs::read(&self.path).map_err(|e| KernelError::Io(e.to_string()))?;
            let decoded: OntologyStoreState =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            self.has_persisted_file.store(true, Ordering::Release);
            *self.state.lock() = decoded.clone();
            Ok(decoded)
        } else if self.has_persisted_file.load(Ordering::Acquire) {
            Err(KernelError::Io(format!(
                "ontology store file vanished after persistence: {}",
                self.path.display()
            )))
        } else {
            Ok(OntologyStoreState::default())
        }
    }

    fn active_evidence_in_use(
        events: &[SplitMergeEvent],
        partition: &Partition,
        evidence: &EvidenceId,
    ) -> bool {
        events.iter().any(|e| {
            e.partition == *partition && e.reversed_by.is_none() && e.evidence == *evidence
        })
    }

    fn sym_key(partition: &Partition, id: SymbolId) -> String {
        format!(
            "{}::{}",
            partition.canonical_id(),
            blake3::hash(&id.0).to_hex()
        )
    }

    fn can_reach(
        symbols: &BTreeMap<String, SymbolRecord>,
        partition: &Partition,
        start: SymbolId,
        targets: &BTreeSet<SymbolId>,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if targets.contains(&cur) {
                return true;
            }
            if let Some(rec) = symbols.get(&Self::sym_key(partition, cur)) {
                for r in &rec.redirects {
                    if r.active && r.partition == *partition {
                        stack.push(r.target);
                    }
                }
            }
        }
        false
    }

    fn lifecycle_from_active_events(
        events: &[SplitMergeEvent],
        partition: &Partition,
        sym_id: SymbolId,
    ) -> SymbolLifecycle {
        let mut has_active_split = false;
        let mut has_active_merge = false;
        for ev in events {
            if ev.partition != *partition || ev.reversed_by.is_some() {
                continue;
            }
            if ev.sources.contains(&sym_id) {
                match ev.kind {
                    SplitMergeKind::Split => has_active_split = true,
                    SplitMergeKind::Merge => has_active_merge = true,
                    SplitMergeKind::Reverse => {}
                }
            }
        }
        if has_active_split {
            SymbolLifecycle::Split
        } else if has_active_merge {
            SymbolLifecycle::Merged
        } else {
            SymbolLifecycle::Active
        }
    }

    /// Normal validated symbol update (`M2`). Rejects stale revisions, equal-revision
    /// divergence, namespace/kind mutation, direct redirect tampering, and bypassing
    /// split/merge/reverse lifecycle transitions. Use [`Self::import_symbol_record`]
    /// for initial migration/import authority.
    pub fn upsert_symbol(
        &mut self,
        partition: &Partition,
        record: SymbolRecord,
    ) -> Result<(), KernelError> {
        if record.namespace.is_empty() || record.kind.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        let key = Self::sym_key(partition, record.id);
        if let Some(existing) = next.symbols.get(&key) {
            if record.revision < existing.revision {
                return Err(KernelError::StaleRevision);
            }
            if record.revision == existing.revision {
                return if *existing == record {
                    Ok(())
                } else {
                    Err(KernelError::Conflict)
                };
            }
            if record.namespace != existing.namespace
                || record.kind != existing.kind
                || record.redirects != existing.redirects
            {
                return Err(KernelError::Conflict);
            }
            if record.lifecycle != existing.lifecycle
                && (matches!(
                    record.lifecycle,
                    SymbolLifecycle::Split | SymbolLifecycle::Merged
                ) || matches!(
                    existing.lifecycle,
                    SymbolLifecycle::Split | SymbolLifecycle::Merged
                ))
            {
                return Err(KernelError::Conflict);
            }
        } else if !record.redirects.is_empty()
            || matches!(
                record.lifecycle,
                SymbolLifecycle::Split | SymbolLifecycle::Merged
            )
        {
            return Err(KernelError::Conflict);
        }
        next.symbols.insert(key, record);
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(())
    }

    /// Separate import authority for initial seeding/migration (`M2`).
    /// Never overwrites an existing divergent symbol record and forbids unvalidated redirects.
    pub fn import_symbol_record(
        &mut self,
        partition: &Partition,
        record: SymbolRecord,
        import_provenance: &str,
    ) -> Result<bool, KernelError> {
        if import_provenance.trim().is_empty()
            || record.namespace.is_empty()
            || record.kind.is_empty()
        {
            return Err(KernelError::InvalidRoles);
        }
        if !record.redirects.is_empty()
            || matches!(
                record.lifecycle,
                SymbolLifecycle::Split | SymbolLifecycle::Merged
            )
        {
            return Err(KernelError::Conflict);
        }
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        let key = Self::sym_key(partition, record.id);
        if let Some(existing) = next.symbols.get(&key) {
            return if *existing == record {
                Ok(false)
            } else {
                Err(KernelError::Conflict)
            };
        }
        let rev = record.revision;
        let sym_id = record.id;
        next.symbols.insert(key, record);
        next.import_audits.push(ImportAuditRecord {
            partition: partition.clone(),
            symbol_id: sym_id,
            import_provenance: import_provenance.trim().to_string(),
            revision: rev,
        });
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(true)
    }

    /// Return persisted import provenance audit records from live durable state (§5).
    pub fn import_audits(&self) -> Result<Vec<ImportAuditRecord>, KernelError> {
        Ok(self.load_fresh_state()?.import_audits)
    }

    pub fn get_symbol(
        &self,
        partition: &Partition,
        id: SymbolId,
    ) -> Result<Option<SymbolRecord>, KernelError> {
        let state = self.load_fresh_state()?;
        Ok(state.symbols.get(&Self::sym_key(partition, id)).cloned())
    }

    /// Split `source` into distinct successor symbols, staging + persisting atomically
    /// under lock and enforcing retired-source, reused-evidence, compatibility, duplicate,
    /// and reachability cycle checks BEFORE allocating an event ID (`A05`, `A07`, `M2`).
    pub fn split_symbol(
        &mut self,
        partition: &Partition,
        source: SymbolId,
        successors: Vec<(SymbolId, String)>,
        evidence: EvidenceId,
    ) -> Result<SplitMergeEvent, KernelError> {
        if successors.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        let mut seen = BTreeSet::new();
        for &(succ_id, _) in &successors {
            if succ_id == source || !seen.insert(succ_id) {
                return Err(KernelError::InvalidRoles);
            }
        }
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        if Self::active_evidence_in_use(&next.events, partition, &evidence) {
            return Err(KernelError::Conflict);
        }
        let src_key = Self::sym_key(partition, source);
        let src_rec = next.symbols.get(&src_key).ok_or(KernelError::Denied)?;
        if src_rec.lifecycle == SymbolLifecycle::Retired {
            return Err(KernelError::Conflict);
        }
        let src_ns = src_rec.namespace.clone();
        let src_targets: BTreeSet<SymbolId> = BTreeSet::from([source]);
        // M2/A07: Validate compatibility, duplicate redirects, and cycle reachability BEFORE allocating event seq.
        for (succ_id, kind) in &successors {
            if src_rec
                .redirects
                .iter()
                .any(|r| r.active && r.partition == *partition && r.target == *succ_id)
            {
                return Err(KernelError::Conflict);
            }
            let succ_key = Self::sym_key(partition, *succ_id);
            if let Some(existing) = next.symbols.get(&succ_key) {
                if existing.namespace != src_ns
                    || existing.kind != *kind
                    || existing.lifecycle == SymbolLifecycle::Retired
                {
                    return Err(KernelError::Conflict);
                }
            }
            if Self::can_reach(&next.symbols, partition, *succ_id, &src_targets) {
                return Err(KernelError::Conflict);
            }
        }
        next.next_event_seq = next
            .next_event_seq
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let event_id = format!("split-{}", next.next_event_seq);
        let mut target_ids = Vec::with_capacity(successors.len());
        for (succ_id, kind) in successors {
            target_ids.push(succ_id);
            let succ_key = Self::sym_key(partition, succ_id);
            next.symbols.entry(succ_key).or_insert(SymbolRecord {
                id: succ_id,
                namespace: src_ns.clone(),
                kind,
                revision: 1,
                lifecycle: SymbolLifecycle::Active,
                redirects: Vec::new(),
                support: SupportSnapshot::default(),
            });
        }
        if let Some(src) = next.symbols.get_mut(&src_key) {
            src.lifecycle = SymbolLifecycle::Split;
            src.revision = src.revision.checked_add(1).ok_or(KernelError::Exhausted)?;
            for &t in &target_ids {
                src.redirects.push(RedirectEntry {
                    partition: partition.clone(),
                    target: t,
                    event_id: event_id.clone(),
                    active: true,
                });
            }
        }
        let ev = SplitMergeEvent {
            event_id,
            partition: partition.clone(),
            kind: SplitMergeKind::Split,
            sources: vec![source],
            targets: target_ids,
            evidence,
            reversed_by: None,
        };
        next.events.push(ev.clone());
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(ev)
    }

    /// Merge distinct `sources` into `target`, rejecting retired endpoints, incompatible
    /// namespace/kind targets, reused evidence, redirect cycles, and duplicate active
    /// redirects atomically under lock BEFORE allocating an event ID (`A05`, `A06`, `M2`).
    pub fn merge_symbols(
        &mut self,
        partition: &Partition,
        sources: Vec<SymbolId>,
        target: SymbolId,
        evidence: EvidenceId,
    ) -> Result<SplitMergeEvent, KernelError> {
        if sources.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        let mut seen = BTreeSet::new();
        for &src in &sources {
            if src == target || !seen.insert(src) {
                return Err(KernelError::InvalidRoles);
            }
        }
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        if Self::active_evidence_in_use(&next.events, partition, &evidence) {
            return Err(KernelError::Conflict);
        }
        let target_key = Self::sym_key(partition, target);
        let target_rec = next.symbols.get(&target_key).ok_or(KernelError::Denied)?;
        if target_rec.lifecycle == SymbolLifecycle::Retired {
            return Err(KernelError::Conflict);
        }
        let target_ns = target_rec.namespace.clone();
        let target_kind = target_rec.kind.clone();
        for &src in &sources {
            let rec = next
                .symbols
                .get(&Self::sym_key(partition, src))
                .ok_or(KernelError::Denied)?;
            if rec.lifecycle == SymbolLifecycle::Retired
                || rec.namespace != target_ns
                || rec.kind != target_kind
            {
                return Err(KernelError::Conflict);
            }
            // A06: reject duplicate active redirect to the exact same target.
            if rec
                .redirects
                .iter()
                .any(|r| r.active && r.partition == *partition && r.target == target)
            {
                return Err(KernelError::Conflict);
            }
        }
        // A06: reject cycles of any hop length before allocating event sequence.
        if Self::can_reach(&next.symbols, partition, target, &seen) {
            return Err(KernelError::Conflict);
        }
        next.next_event_seq = next
            .next_event_seq
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let event_id = format!("merge-{}", next.next_event_seq);
        for &src in &sources {
            if let Some(rec) = next.symbols.get_mut(&Self::sym_key(partition, src)) {
                rec.lifecycle = SymbolLifecycle::Merged;
                rec.revision = rec.revision.checked_add(1).ok_or(KernelError::Exhausted)?;
                rec.redirects.push(RedirectEntry {
                    partition: partition.clone(),
                    target,
                    event_id: event_id.clone(),
                    active: true,
                });
            }
        }
        let ev = SplitMergeEvent {
            event_id,
            partition: partition.clone(),
            kind: SplitMergeKind::Merge,
            sources,
            targets: vec![target],
            evidence,
            reversed_by: None,
        };
        next.events.push(ev.clone());
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(ev)
    }

    /// Resolve a symbol through active scoped redirects from live durable state,
    /// distinguishing missing, ambiguous, and cyclic states (`A06`, `M1`).
    pub fn resolve_redirect_detailed(
        &self,
        partition: &Partition,
        id: SymbolId,
    ) -> Result<RedirectResolution, KernelError> {
        let state = self.load_fresh_state()?;
        let mut current = id;
        let mut visited = BTreeSet::new();
        while visited.insert(current) {
            let Some(rec) = state.symbols.get(&Self::sym_key(partition, current)) else {
                return Ok(RedirectResolution::Missing);
            };
            let active_targets: Vec<SymbolId> = rec
                .redirects
                .iter()
                .filter(|r| r.active && r.partition == *partition)
                .map(|r| r.target)
                .collect();
            match active_targets.as_slice() {
                [] => return Ok(RedirectResolution::Resolved(current)),
                [single] => current = *single,
                many => return Ok(RedirectResolution::Ambiguous(many.to_vec())),
            }
        }
        Ok(RedirectResolution::Cycle)
    }

    /// Resolve a symbol through active scoped redirects. Returns `Ok(None)` when missing,
    /// ambiguous (split), or cyclic (use [`Self::resolve_redirect_detailed`] to distinguish).
    pub fn resolve_redirect(
        &self,
        partition: &Partition,
        id: SymbolId,
    ) -> Result<Option<SymbolId>, KernelError> {
        match self.resolve_redirect_detailed(partition, id)? {
            RedirectResolution::Resolved(sym) => Ok(Some(sym)),
            RedirectResolution::Missing
            | RedirectResolution::Ambiguous(_)
            | RedirectResolution::Cycle => Ok(None),
        }
    }

    /// Reverse a prior split/merge event by emitting a new compensating event, deactivating
    /// its redirects, and reconstructing lifecycle strictly from remaining active events (`A05`, `A07`).
    pub fn reverse_event(
        &mut self,
        partition: &Partition,
        event_id: &str,
        evidence: EvidenceId,
    ) -> Result<SplitMergeEvent, KernelError> {
        let _lock = crate::store::acquire_file_lock(&self.path)?;
        let mut next = self.load_fresh_state_locked()?;
        let idx = next
            .events
            .iter()
            .position(|e| e.event_id == event_id && e.partition == *partition)
            .ok_or(KernelError::Denied)?;
        if next.events[idx].reversed_by.is_some()
            || next.events[idx].kind == SplitMergeKind::Reverse
        {
            return Err(KernelError::Conflict);
        }
        if Self::active_evidence_in_use(&next.events, partition, &evidence) {
            return Err(KernelError::Conflict);
        }
        next.next_event_seq = next
            .next_event_seq
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let rev_id = format!("reverse-{}", next.next_event_seq);
        let orig_sources = next.events[idx].sources.clone();
        let orig_targets = next.events[idx].targets.clone();
        next.events[idx].reversed_by = Some(rev_id.clone());

        for &src in &orig_sources {
            let reconstructed = Self::lifecycle_from_active_events(&next.events, partition, src);
            if let Some(rec) = next.symbols.get_mut(&Self::sym_key(partition, src)) {
                for r in &mut rec.redirects {
                    if r.event_id == event_id && r.partition == *partition {
                        r.active = false;
                    }
                }
                rec.lifecycle = reconstructed;
                rec.revision = rec.revision.checked_add(1).ok_or(KernelError::Exhausted)?;
            }
        }

        let rev_ev = SplitMergeEvent {
            event_id: rev_id,
            partition: partition.clone(),
            kind: SplitMergeKind::Reverse,
            sources: orig_targets,
            targets: orig_sources,
            evidence,
            reversed_by: None,
        };
        next.events.push(rev_ev.clone());
        write_atomic_json(&self.path, &next)?;
        self.has_persisted_file.store(true, Ordering::Release);
        *self.state.lock() = next;
        Ok(rev_ev)
    }

    pub fn events(&self) -> Result<Vec<SplitMergeEvent>, KernelError> {
        Ok(self.load_fresh_state()?.events)
    }
}

// ── STATE-012 · ScopedPreferenceStore (CU-016) ──────────────────────────────

/// Reserved metadata keys that user preference writes MUST NOT overwrite (`CU-016`).
pub const RESERVED_PREFERENCE_METADATA_KEYS: &[&str] = &["owner_principal_id", "min_trust_tier"];

/// Single preference entry scoped strictly to `(Partition, exact_key)`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PreferenceEntry {
    pub partition: Partition,
    pub key: String,
    pub value: String,
    pub metadata: BTreeMap<String, String>,
    pub revision: u64,
}

/// Exact-key scoped preference store preventing lossy slug collisions (`a-b` != `a_b`)
/// and blocking reserved authority metadata overwrites (`STATE-012`, `CU-016`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScopedPreferenceStore {
    entries: BTreeMap<(Partition, String), PreferenceEntry>,
}

impl ScopedPreferenceStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_preference(
        &mut self,
        partition: Partition,
        key: impl Into<String>,
        value: impl Into<String>,
        metadata: BTreeMap<String, String>,
    ) -> Result<PreferenceEntry, KernelError> {
        let key = key.into();
        if key.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        for reserved in RESERVED_PREFERENCE_METADATA_KEYS {
            if metadata.contains_key(*reserved) {
                return Err(KernelError::Denied);
            }
        }
        let map_key = (partition.clone(), key.clone());
        let next_rev = self
            .entries
            .get(&map_key)
            .map(|e| e.revision.checked_add(1).ok_or(KernelError::Exhausted))
            .transpose()?
            .unwrap_or(1);
        let entry = PreferenceEntry {
            partition,
            key,
            value: value.into(),
            metadata,
            revision: next_rev,
        };
        self.entries.insert(map_key, entry.clone());
        Ok(entry)
    }

    pub fn get_preference(&self, partition: &Partition, key: &str) -> Option<&PreferenceEntry> {
        self.entries.get(&(partition.clone(), key.to_string()))
    }

    pub fn export_entries(&self) -> Vec<(Partition, String, PreferenceEntry)> {
        self.entries
            .iter()
            .map(|((p, k), v)| (p.clone(), k.clone(), v.clone()))
            .collect()
    }

    pub fn import_entries(&mut self, rows: Vec<(Partition, String, PreferenceEntry)>) {
        self.entries = rows.into_iter().map(|(p, k, v)| ((p, k), v)).collect();
    }
}
