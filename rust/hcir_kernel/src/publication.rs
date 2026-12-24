//! G20 · Generation-checked derived-state publication, durable obligations, and
//! verified deletion receipts.
//!
//! Guarantees:
//! - Every source commit, correction, or tombstone advances a monotonic
//!   `generation` and records durable obligations in `pending_obligations` keyed by
//!   `(operation, projection_kind, adapter_id, target_id, transform_version)` so
//!   distinct destinations or versions for the same kind never overwrite each other.
//! - Deletion approval (`begin_deletion`) and confirmation (`confirm_deletion`) share
//!   the exact same ticket predicate.
//! - Recreation is blocked (`KernelError::Conflict`) while cleanup obligations remain
//!   outstanding for that document; unrelated documents proceed independently.
//! - `DurableDeletionReceipt` requires verified durable absence — a bare `Ok(())`
//!   or file hash alone cannot prove a document disappeared.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::authority::KernelError;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum ProjectionKind {
    SearchIndex,
    GraphMaterialization,
    EmbeddingCache,
    DerivedSensory,
    SkillConsolidation,
}

#[derive(
    Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum TicketOperation {
    #[default]
    Publish,
    Delete,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DerivedWorkTicket {
    pub partition_key: String,
    pub doc_id: String,
    pub incarnation: u64,
    pub generation: u64,
    pub input_digest: String,
    pub transform_version: String,
    pub projection_kind: ProjectionKind,
    #[serde(default)]
    pub operation: TicketOperation,
    #[serde(default)]
    pub adapter_id: String,
    #[serde(default)]
    pub target_id: String,
}

impl DerivedWorkTicket {
    /// Length-framed stable obligation key independent of Rust layout or pointers.
    pub fn obligation_key(&self) -> String {
        let op = match self.operation {
            TicketOperation::Publish => "P",
            TicketOperation::Delete => "D",
        };
        format!(
            "{op}|{:?}|{}:{}|{}:{}|{}:{}",
            self.projection_kind,
            self.adapter_id.len(),
            self.adapter_id,
            self.target_id.len(),
            self.target_id,
            self.transform_version.len(),
            self.transform_version
        )
    }

    /// Physical destination key independent of operation (publish vs delete).
    pub fn destination_key(&self) -> String {
        format!(
            "{:?}|{}:{}|{}:{}|{}:{}",
            self.projection_kind,
            self.adapter_id.len(),
            self.adapter_id,
            self.target_id.len(),
            self.target_id,
            self.transform_version.len(),
            self.transform_version
        )
    }

    /// Physical storage namespace key independent of `adapter_id` and `transform_version` (`M1-19-01`).
    /// Two versions writing into the same `(projection_kind, target_id)` share one namespace
    /// and MUST replace in place via upsert rather than issuing an unconditional delete.
    pub fn physical_namespace_key(&self) -> String {
        ns_key(&self.projection_kind, &self.target_id)
    }

    /// Stable key identifying a completed deletion at a specific `(gen, inc, destination)`.
    fn completed_deletion_key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.generation,
            self.incarnation,
            self.obligation_key()
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishedProjection {
    pub generation: u64,
    pub incarnation: u64,
    pub input_digest: String,
    pub transform_version: String,
    pub output_digest: String,
    pub payload: String,
    #[serde(default)]
    pub adapter_id: String,
    #[serde(default)]
    pub target_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DocumentState {
    pub incarnation: u64,
    pub generation: u64,
    pub live_digest: Option<String>,
    pub live_payload: Option<String>,
    pub pending: Option<DerivedWorkTicket>,
    pub visible: Option<PublishedProjection>,
    /// Legacy per-kind views kept for pre-Session-19 snapshot compatibility.
    #[serde(default)]
    pub pending_by_kind: BTreeMap<ProjectionKind, DerivedWorkTicket>,
    #[serde(default)]
    pub visible_by_kind: BTreeMap<ProjectionKind, PublishedProjection>,
    #[serde(default)]
    pub pending_deletions_by_kind: BTreeMap<ProjectionKind, DerivedWorkTicket>,
    /// Authoritative Session 19 obligations keyed by `DerivedWorkTicket::obligation_key`.
    #[serde(default)]
    pub pending_obligations: BTreeMap<String, DerivedWorkTicket>,
    /// Authoritative materialized physical targets keyed by destination key.
    #[serde(default)]
    pub materialized_targets: BTreeMap<String, PublishedProjection>,
    /// Exact `(gen, inc, obligation_key)` entries already verified deleted.
    #[serde(default)]
    pub completed_deletions: BTreeSet<String>,
}

impl DocumentState {
    fn empty() -> Self {
        Self {
            incarnation: 0,
            generation: 0,
            live_digest: None,
            live_payload: None,
            pending: None,
            visible: None,
            pending_by_kind: BTreeMap::new(),
            visible_by_kind: BTreeMap::new(),
            pending_deletions_by_kind: BTreeMap::new(),
            pending_obligations: BTreeMap::new(),
            materialized_targets: BTreeMap::new(),
            completed_deletions: BTreeSet::new(),
        }
    }

    fn has_pending_deletions(&self) -> bool {
        !self.pending_deletions_by_kind.is_empty()
            || self
                .pending_obligations
                .values()
                .any(|t| t.operation == TicketOperation::Delete)
    }

    fn refresh_legacy_mirrors(&mut self) {
        self.pending_by_kind.clear();
        self.pending_deletions_by_kind.clear();
        for t in self.pending_obligations.values() {
            match t.operation {
                TicketOperation::Publish => {
                    self.pending_by_kind
                        .insert(t.projection_kind.clone(), t.clone());
                }
                TicketOperation::Delete => {
                    self.pending_deletions_by_kind
                        .insert(t.projection_kind.clone(), t.clone());
                }
            }
        }
        self.pending = self
            .pending_obligations
            .values()
            .find(|t| t.operation == TicketOperation::Publish)
            .cloned();
    }

    fn migrate_legacy_if_needed(&mut self, partition_key: &str, doc_id: &str) {
        if self.pending_obligations.is_empty() {
            for t in self.pending_by_kind.values() {
                let mut cloned = t.clone();
                cloned.operation = TicketOperation::Publish;
                self.pending_obligations
                    .insert(cloned.obligation_key(), cloned);
            }
            for t in self.pending_deletions_by_kind.values() {
                let mut cloned = t.clone();
                cloned.operation = TicketOperation::Delete;
                self.pending_obligations
                    .insert(cloned.obligation_key(), cloned);
            }
        }
        if self.materialized_targets.is_empty() {
            for (kind, vis) in &self.visible_by_kind {
                let key = format!(
                    "{:?}|{}:{}|{}:{}|{}:{}",
                    kind,
                    vis.adapter_id.len(),
                    vis.adapter_id,
                    vis.target_id.len(),
                    vis.target_id,
                    vis.transform_version.len(),
                    vis.transform_version
                );
                let _ = (partition_key, doc_id);
                self.materialized_targets.insert(key, vis.clone());
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PublishOutcome {
    Published,
    DuplicateReceipt,
    Conflict,
    Superseded,
}

/// Typed durable persistence receipt required to confirm a coordinated publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DurableIndexReceipt {
    adapter_id: String,
    target_id: String,
    ticket: DerivedWorkTicket,
    output_digest: String,
    artifact_path: Option<PathBuf>,
    persisted_bytes_len: usize,
    persisted_digest: String,
}

impl DurableIndexReceipt {
    /// Construct a verified receipt bound to storage adapter AND physical target ID
    /// by reading and hashing the actual durable file on disk.
    pub fn from_persisted_target_file(
        adapter_id: impl Into<String>,
        target_id: impl Into<String>,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        path: &Path,
    ) -> Result<Self, KernelError> {
        if ticket.operation != TicketOperation::Publish {
            return Err(KernelError::Denied);
        }
        let adapter_id = adapter_id.into();
        let target_id = target_id.into();
        if adapter_id.is_empty() {
            return Err(KernelError::Conflict);
        }
        let meta = std::fs::metadata(path).map_err(|e| KernelError::Io(e.to_string()))?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(KernelError::Conflict);
        }
        let persisted_bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        Ok(Self {
            adapter_id,
            target_id,
            ticket: ticket.clone(),
            output_digest: blake3::hash(rendered_payload.as_bytes())
                .to_hex()
                .to_string(),
            artifact_path: Some(path.to_path_buf()),
            persisted_bytes_len: persisted_bytes.len(),
            persisted_digest: blake3::hash(&persisted_bytes).to_hex().to_string(),
        })
    }

    /// Construct a verified receipt bound to a specific storage adapter ID by reading
    /// and hashing the **actual durable file on disk**. Rejects missing, empty, or
    /// unreadable files.
    pub fn from_persisted_file_for_adapter(
        adapter_id: impl Into<String>,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        path: &Path,
    ) -> Result<Self, KernelError> {
        Self::from_persisted_target_file(adapter_id, "", ticket, rendered_payload, path)
    }

    /// Construct a verified receipt by reading and hashing the **actual durable file on disk**.
    pub fn from_persisted_file(
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        path: &Path,
    ) -> Result<Self, KernelError> {
        Self::from_persisted_file_for_adapter("file-backed/1.0", ticket, rendered_payload, path)
    }

    /// Strict persistent verification including target ID binding.
    pub fn verify_persistent_target(
        &self,
        expected_adapter_id: &str,
        expected_target_id: &str,
        expected_ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<(), KernelError> {
        if expected_ticket.operation != TicketOperation::Publish
            || self.ticket.operation != TicketOperation::Publish
        {
            return Err(KernelError::Denied);
        }
        let Some(ref path) = self.artifact_path else {
            return Err(KernelError::Conflict);
        };
        if self.adapter_id != expected_adapter_id
            || (!expected_target_id.is_empty() && self.target_id != expected_target_id)
            || &self.ticket != expected_ticket
        {
            return Err(KernelError::Conflict);
        }
        let expected_out = blake3::hash(rendered_payload.as_bytes())
            .to_hex()
            .to_string();
        if self.output_digest != expected_out {
            return Err(KernelError::Conflict);
        }
        let bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        if bytes.len() != self.persisted_bytes_len
            || blake3::hash(&bytes).to_hex().as_str() != self.persisted_digest.as_str()
        {
            return Err(KernelError::Conflict);
        }
        Ok(())
    }

    /// Strict persistent verification: requires an on-disk `artifact_path`, exact
    /// `expected_adapter_id`, matching `ticket` and `output_digest`, and matching
    /// on-disk file length + BLAKE3 digest. Unbacked byte-only receipts are rejected.
    pub fn verify_persistent(
        &self,
        expected_adapter_id: &str,
        expected_ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<(), KernelError> {
        self.verify_persistent_target(expected_adapter_id, "", expected_ticket, rendered_payload)
    }

    /// Re-verify that this receipt is backed by an actual on-disk artifact whose
    /// current length and BLAKE3 digest still match before ledger confirmation.
    /// Rejects unbacked byte-only receipts (`artifact_path == None`).
    pub fn verify_on_disk(&self) -> Result<(), KernelError> {
        let Some(ref path) = self.artifact_path else {
            return Err(KernelError::Conflict);
        };
        let bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        if bytes.len() != self.persisted_bytes_len
            || blake3::hash(&bytes).to_hex().as_str() != self.persisted_digest.as_str()
        {
            return Err(KernelError::Conflict);
        }
        Ok(())
    }

    /// Test-only constructor for ephemeral byte-only receipts. Never exposed in
    /// production builds; rejected by both `verify_on_disk` and `verify_persistent`.
    #[cfg(test)]
    pub(crate) fn from_persisted_bytes(
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        persisted_bytes: &[u8],
    ) -> Result<Self, KernelError> {
        if persisted_bytes.is_empty() {
            return Err(KernelError::Conflict);
        }
        Ok(Self {
            adapter_id: "ephemeral-bytes/1.0".to_string(),
            target_id: String::new(),
            ticket: ticket.clone(),
            output_digest: blake3::hash(rendered_payload.as_bytes())
                .to_hex()
                .to_string(),
            artifact_path: None,
            persisted_bytes_len: persisted_bytes.len(),
            persisted_digest: blake3::hash(persisted_bytes).to_hex().to_string(),
        })
    }

    pub fn adapter_id(&self) -> &str {
        &self.adapter_id
    }

    pub fn target_id(&self) -> &str {
        &self.target_id
    }

    pub fn artifact_path(&self) -> Option<&Path> {
        self.artifact_path.as_deref()
    }

    pub fn ticket(&self) -> &DerivedWorkTicket {
        &self.ticket
    }

    pub fn output_digest(&self) -> &str {
        &self.output_digest
    }

    pub fn persisted_bytes_len(&self) -> usize {
        self.persisted_bytes_len
    }

    pub fn persisted_digest(&self) -> &str {
        &self.persisted_digest
    }
}

/// Typed durable deletion receipt proving a tombstoned document is actually absent
/// from the target persistent artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DurableDeletionReceipt {
    adapter_id: String,
    target_id: String,
    ticket: DerivedWorkTicket,
    artifact_path: Option<PathBuf>,
    artifact_existed: bool,
    persisted_bytes_len: usize,
    persisted_digest: String,
    absence_verified: bool,
}

impl DurableDeletionReceipt {
    /// Construct a verified deletion receipt bound to `adapter_id`, `target_id`,
    /// `ticket` (`operation == Delete`), and the persisted artifact.
    /// Fails closed if `absence_verified` is `false` or if the ticket is not a deletion.
    pub fn from_verified_absence(
        adapter_id: impl Into<String>,
        target_id: impl Into<String>,
        ticket: &DerivedWorkTicket,
        artifact_path: Option<&Path>,
        absence_verified: bool,
    ) -> Result<Self, KernelError> {
        if ticket.operation != TicketOperation::Delete {
            return Err(KernelError::Denied);
        }
        let adapter_id = adapter_id.into();
        let target_id = target_id.into();
        if adapter_id.is_empty() || target_id.is_empty() {
            return Err(KernelError::Conflict);
        }
        if !absence_verified {
            return Err(KernelError::Conflict);
        }
        let (artifact_existed, persisted_bytes_len, persisted_digest) = match artifact_path {
            Some(path) if path.exists() => {
                let meta = std::fs::metadata(path).map_err(|e| KernelError::Io(e.to_string()))?;
                if !meta.is_file() {
                    return Err(KernelError::Conflict);
                }
                let bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
                (true, bytes.len(), blake3::hash(&bytes).to_hex().to_string())
            }
            Some(_) => (false, 0, String::new()),
            None => return Err(KernelError::Conflict),
        };
        Ok(Self {
            adapter_id,
            target_id,
            ticket: ticket.clone(),
            artifact_path: artifact_path.map(Path::to_path_buf),
            artifact_existed,
            persisted_bytes_len,
            persisted_digest,
            absence_verified,
        })
    }

    /// Re-verify adapter binding, target binding, ticket identity, verified absence,
    /// and on-disk artifact state before confirming deletion.
    pub fn verify_persistent(
        &self,
        expected_adapter_id: &str,
        expected_target_id: &str,
        expected_ticket: &DerivedWorkTicket,
    ) -> Result<(), KernelError> {
        if expected_ticket.operation != TicketOperation::Delete
            || self.ticket.operation != TicketOperation::Delete
        {
            return Err(KernelError::Denied);
        }
        if !self.absence_verified
            || self.adapter_id != expected_adapter_id
            || self.target_id != expected_target_id
            || &self.ticket != expected_ticket
        {
            return Err(KernelError::Conflict);
        }
        let Some(ref path) = self.artifact_path else {
            return Err(KernelError::Conflict);
        };
        if self.artifact_existed {
            let bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
            if bytes.len() != self.persisted_bytes_len
                || blake3::hash(&bytes).to_hex().as_str() != self.persisted_digest.as_str()
            {
                return Err(KernelError::Conflict);
            }
        } else if path.exists() {
            return Err(KernelError::Conflict);
        }
        Ok(())
    }

    pub fn artifact_path(&self) -> Option<&Path> {
        self.artifact_path.as_deref()
    }
}

/// Durable, serializable ledger enforcing G20 across restarts.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublicationLedger {
    /// Length-framed string key `"{pkey.len()}:{pkey}:{doc_id}"` for JSON compatibility.
    docs: BTreeMap<String, DocumentState>,
}

fn doc_key(partition_key: &str, doc_id: &str) -> String {
    format!("{}:{}:{}", partition_key.len(), partition_key, doc_id)
}

fn split_doc_key(key: &str) -> Option<(&str, &str)> {
    let colon1 = key.find(':')?;
    let pkey_len: usize = key[..colon1].parse().ok()?;
    let rest = &key[colon1 + 1..];
    if rest.len() < pkey_len + 1 || rest.as_bytes()[pkey_len] != b':' {
        return None;
    }
    Some((&rest[..pkey_len], &rest[pkey_len + 1..]))
}

fn ns_key(kind: &ProjectionKind, target_id: &str) -> String {
    format!("{kind:?}|{}:{}", target_id.len(), target_id)
}

fn dest_key(kind: &ProjectionKind, adapter_id: &str, target_id: &str, tv: &str) -> String {
    format!(
        "{kind:?}|{}:{}|{}:{}|{}:{}",
        adapter_id.len(),
        adapter_id,
        target_id.len(),
        target_id,
        tv.len(),
        tv
    )
}

impl PublicationLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Migrate legacy pre-Session-19 snapshot fields into `pending_obligations` and
    /// `materialized_targets` without losing any uncleaned work.
    pub fn migrate_legacy_entries(&mut self) {
        let keys: Vec<String> = self.docs.keys().cloned().collect();
        for key in keys {
            if let Some((pkey, did)) = split_doc_key(&key) {
                let pkey = pkey.to_string();
                let did = did.to_string();
                if let Some(entry) = self.docs.get_mut(&key) {
                    entry.migrate_legacy_if_needed(&pkey, &did);
                }
            }
        }
    }

    /// Commit a document revision with explicit physical targets `(kind, adapter_id, target_id, transform_version)`.
    ///
    /// - Blocks recreation with `KernelError::Conflict` while pending deletions exist for `doc_id`.
    /// - Automatically schedules durable `Delete` obligations for any previously materialized or
    ///   pending target NOT replaced by the new target set (never silently drops old physical copies).
    pub fn commit_document_with_targets(
        &mut self,
        partition_key: impl Into<String>,
        doc_id: impl Into<String>,
        payload: impl Into<String>,
        targets: &[(ProjectionKind, String, String, String)],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let pkey = partition_key.into();
        let did = doc_id.into();
        let body = payload.into();
        let digest = blake3::hash(body.as_bytes()).to_hex().to_string();

        let entry = self
            .docs
            .entry(doc_key(&pkey, &did))
            .or_insert_with(DocumentState::empty);
        entry.migrate_legacy_if_needed(&pkey, &did);

        // Block recreation while cleanup obligations remain outstanding for this document.
        if entry.has_pending_deletions() {
            return Err(KernelError::Conflict);
        }

        let new_namespaces: BTreeSet<String> =
            targets.iter().map(|(k, _a, t, _v)| ns_key(k, t)).collect();

        // Capture any prior materialized or pending publish targets whose physical
        // namespace `(kind, target_id)` is NOT replaced in-place by the new target set.
        // Same-file version upgrades share a namespace and replace via upsert — never delete!
        let mut stale_to_delete: BTreeMap<String, (ProjectionKind, String, String, String)> =
            BTreeMap::new();
        for (k, vis) in &entry.visible_by_kind {
            if !new_namespaces.contains(&ns_key(k, &vis.target_id)) {
                let dk = dest_key(k, &vis.adapter_id, &vis.target_id, &vis.transform_version);
                stale_to_delete.insert(
                    dk,
                    (
                        k.clone(),
                        vis.adapter_id.clone(),
                        vis.target_id.clone(),
                        vis.transform_version.clone(),
                    ),
                );
            }
        }
        for (dk, vis) in &entry.materialized_targets {
            if let Some(k) = parse_kind_from_dest_key(dk) {
                if !new_namespaces.contains(&ns_key(&k, &vis.target_id)) {
                    stale_to_delete.insert(
                        dk.clone(),
                        (
                            k,
                            vis.adapter_id.clone(),
                            vis.target_id.clone(),
                            vis.transform_version.clone(),
                        ),
                    );
                }
            }
        }
        for t in entry.pending_obligations.values() {
            if t.operation == TicketOperation::Publish
                && !new_namespaces.contains(&t.physical_namespace_key())
            {
                stale_to_delete.insert(
                    t.destination_key(),
                    (
                        t.projection_kind.clone(),
                        t.adapter_id.clone(),
                        t.target_id.clone(),
                        t.transform_version.clone(),
                    ),
                );
            }
        }

        let was_absent = entry.live_digest.is_none();
        let next_inc = if was_absent {
            entry
                .incarnation
                .checked_add(1)
                .ok_or(KernelError::Exhausted)?
        } else {
            entry.incarnation
        };
        let next_gen = entry
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;

        entry.incarnation = next_inc;
        entry.generation = next_gen;
        entry.live_digest = Some(digest.clone());
        entry.live_payload = Some(body);
        entry.visible = None;
        entry.visible_by_kind.clear();
        entry.pending_obligations.clear();

        let mut tickets = Vec::with_capacity(targets.len() + stale_to_delete.len());
        for (kind, adapter_id, target_id, tv) in targets {
            let ticket = DerivedWorkTicket {
                partition_key: pkey.clone(),
                doc_id: did.clone(),
                incarnation: next_inc,
                generation: next_gen,
                input_digest: digest.clone(),
                transform_version: tv.clone(),
                projection_kind: kind.clone(),
                operation: TicketOperation::Publish,
                adapter_id: adapter_id.clone(),
                target_id: target_id.clone(),
            };
            entry
                .pending_obligations
                .insert(ticket.obligation_key(), ticket.clone());
            tickets.push(ticket);
        }
        for (kind, adapter_id, target_id, tv) in stale_to_delete.into_values() {
            let del_ticket = DerivedWorkTicket {
                partition_key: pkey.clone(),
                doc_id: did.clone(),
                incarnation: next_inc,
                generation: next_gen,
                input_digest: "tombstone".to_string(),
                transform_version: tv,
                projection_kind: kind,
                operation: TicketOperation::Delete,
                adapter_id,
                target_id,
            };
            entry
                .pending_obligations
                .insert(del_ticket.obligation_key(), del_ticket.clone());
            tickets.push(del_ticket);
        }
        entry.refresh_legacy_mirrors();
        Ok(tickets)
    }

    /// Commit a new document revision and schedule one or more projections under the
    /// **same** authoritative source `generation`.
    pub fn commit_document_with_projections(
        &mut self,
        partition_key: impl Into<String>,
        doc_id: impl Into<String>,
        payload: impl Into<String>,
        transform_version: impl Into<String>,
        projection_kinds: &[ProjectionKind],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let tv = transform_version.into();
        let targets: Vec<(ProjectionKind, String, String, String)> = projection_kinds
            .iter()
            .map(|k| (k.clone(), String::new(), String::new(), tv.clone()))
            .collect();
        self.commit_document_with_targets(partition_key, doc_id, payload, &targets)
    }

    /// Commit a new document revision and its pending derived-work ticket atomically.
    pub fn commit_document(
        &mut self,
        partition_key: impl Into<String>,
        doc_id: impl Into<String>,
        payload: impl Into<String>,
        transform_version: impl Into<String>,
        projection_kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let mut tickets = self.commit_document_with_projections(
            partition_key,
            doc_id,
            payload,
            transform_version,
            &[projection_kind],
        )?;
        Ok(tickets.remove(0))
    }

    /// Derive ALL deletion obligations strictly from durable state (never from the
    /// transformer registry). Preserves prior unresolved deletions across repeated tombstones.
    pub fn commit_tombstone_derived(
        &mut self,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<(u64, Vec<DerivedWorkTicket>), KernelError> {
        let key = doc_key(partition_key, doc_id);
        let entry = self.docs.entry(key).or_insert_with(DocumentState::empty);
        entry.migrate_legacy_if_needed(partition_key, doc_id);

        let mut derived: BTreeMap<String, (ProjectionKind, String, String, String)> =
            BTreeMap::new();
        for (kind, vis) in &entry.visible_by_kind {
            let dk = dest_key(
                kind,
                &vis.adapter_id,
                &vis.target_id,
                &vis.transform_version,
            );
            derived.insert(
                dk,
                (
                    kind.clone(),
                    vis.adapter_id.clone(),
                    vis.target_id.clone(),
                    vis.transform_version.clone(),
                ),
            );
        }
        for (dk, vis) in &entry.materialized_targets {
            if !derived.contains_key(dk) {
                if let Some(kind) = parse_kind_from_dest_key(dk) {
                    derived.insert(
                        dk.clone(),
                        (
                            kind,
                            vis.adapter_id.clone(),
                            vis.target_id.clone(),
                            vis.transform_version.clone(),
                        ),
                    );
                }
            }
        }
        for t in entry.pending_obligations.values() {
            let dk = t.destination_key();
            derived.insert(
                dk,
                (
                    t.projection_kind.clone(),
                    t.adapter_id.clone(),
                    t.target_id.clone(),
                    t.transform_version.clone(),
                ),
            );
        }

        // Repeated tombstone on an already-tombstoned doc with existing pending deletions
        // and no new live/materialized content preserves those exact pending obligations.
        if entry.live_digest.is_none()
            && entry.visible_by_kind.is_empty()
            && entry.materialized_targets.is_empty()
            && entry.has_pending_deletions()
            && entry
                .pending_obligations
                .values()
                .all(|t| t.operation == TicketOperation::Delete)
        {
            let existing: Vec<DerivedWorkTicket> =
                entry.pending_obligations.values().cloned().collect();
            return Ok((entry.generation, existing));
        }

        let next_gen = entry
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        entry.generation = next_gen;
        entry.live_digest = None;
        entry.live_payload = None;
        entry.visible = None;
        entry.visible_by_kind.clear();
        entry.materialized_targets.clear();
        entry.pending_obligations.clear();

        let mut tickets = Vec::with_capacity(derived.len());
        for (kind, adapter_id, target_id, tv) in derived.into_values() {
            let ticket = DerivedWorkTicket {
                partition_key: partition_key.to_string(),
                doc_id: doc_id.to_string(),
                incarnation: entry.incarnation,
                generation: next_gen,
                input_digest: "tombstone".to_string(),
                transform_version: tv,
                projection_kind: kind,
                operation: TicketOperation::Delete,
                adapter_id,
                target_id,
            };
            entry
                .pending_obligations
                .insert(ticket.obligation_key(), ticket.clone());
            tickets.push(ticket);
        }
        entry.refresh_legacy_mirrors();
        Ok((next_gen, tickets))
    }

    /// Commit a durable tombstone, deriving all deletion obligations from durable state.
    pub fn commit_tombstone_with_projections(
        &mut self,
        partition_key: &str,
        doc_id: &str,
        _targets: &[(ProjectionKind, String)],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let (_gen, tickets) = self.commit_tombstone_derived(partition_key, doc_id)?;
        Ok(tickets)
    }

    /// Commit a durable tombstone routing through `commit_tombstone_derived` so
    /// lower-level calls can never silently discard owed cleanup obligations.
    pub fn commit_tombstone(
        &mut self,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let (gen, _tickets) = self.commit_tombstone_derived(partition_key, doc_id)?;
        Ok(gen)
    }

    /// Shared deletion ticket predicate used identically by BOTH `begin_deletion`
    /// and `confirm_deletion`.
    fn check_deletion_ticket(&self, ticket: &DerivedWorkTicket) -> PublishOutcome {
        if ticket.operation != TicketOperation::Delete {
            return PublishOutcome::Superseded;
        }
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get(&key) else {
            return PublishOutcome::Superseded;
        };
        // Check generation/incarnation FIRST so replaying an old completed deletion
        // after recreation ALWAYS returns `Superseded`, never `DuplicateReceipt`.
        let gen_matches =
            entry.generation == ticket.generation && entry.incarnation == ticket.incarnation;
        if !gen_matches {
            return PublishOutcome::Superseded;
        }
        let done_key = ticket.completed_deletion_key();
        if entry.completed_deletions.contains(&done_key) {
            return PublishOutcome::DuplicateReceipt;
        }
        let ob_key = ticket.obligation_key();
        let is_pending = entry.pending_obligations.get(&ob_key) == Some(ticket)
            || entry.pending_deletions_by_kind.get(&ticket.projection_kind) == Some(ticket);
        if is_pending {
            PublishOutcome::Published
        } else {
            PublishOutcome::Superseded
        }
    }

    /// Non-mutating deletion approval check (phase 1).
    pub fn begin_deletion(&self, ticket: &DerivedWorkTicket) -> PublishOutcome {
        self.check_deletion_ticket(ticket)
    }

    /// Confirm durable completion of a pending deletion ticket.
    /// Uses the exact same predicate as `begin_deletion`.
    pub fn confirm_deletion(&mut self, ticket: &DerivedWorkTicket) -> PublishOutcome {
        let outcome = self.check_deletion_ticket(ticket);
        if outcome != PublishOutcome::Published {
            return outcome;
        }
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get_mut(&key) else {
            return PublishOutcome::Superseded;
        };
        let ob_key = ticket.obligation_key();
        let done_key = ticket.completed_deletion_key();
        entry.pending_obligations.remove(&ob_key);
        entry.materialized_targets.remove(&ticket.destination_key());
        entry.completed_deletions.insert(done_key);
        entry.refresh_legacy_mirrors();
        PublishOutcome::Published
    }

    /// Phase 1 of two-phase coordinated publication: validate that `ticket` is still
    /// live and authorized to write to the derived index, **without** clearing `pending`
    /// or exposing `visible` yet.
    pub fn begin_publish(
        &self,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> PublishOutcome {
        if ticket.operation != TicketOperation::Publish {
            return PublishOutcome::Superseded;
        }
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get(&key) else {
            return PublishOutcome::Superseded;
        };
        let output_digest = blake3::hash(rendered_payload.as_bytes())
            .to_hex()
            .to_string();

        let ob_key = ticket.obligation_key();
        let dk = ticket.destination_key();
        let already_pending = entry.pending_obligations.get(&ob_key) == Some(ticket)
            || entry.pending_by_kind.get(&ticket.projection_kind) == Some(ticket);

        if !already_pending {
            if let Some(vis) = entry
                .materialized_targets
                .get(&dk)
                .or_else(|| entry.visible_by_kind.get(&ticket.projection_kind))
            {
                if vis.generation == ticket.generation
                    && vis.incarnation == ticket.incarnation
                    && vis.input_digest == ticket.input_digest
                    && vis.transform_version == ticket.transform_version
                    && vis.adapter_id == ticket.adapter_id
                    && vis.target_id == ticket.target_id
                {
                    return if vis.output_digest == output_digest {
                        PublishOutcome::DuplicateReceipt
                    } else {
                        PublishOutcome::Conflict
                    };
                }
            }
        }

        let matches_live = entry.generation == ticket.generation
            && entry.incarnation == ticket.incarnation
            && entry.live_digest.as_deref() == Some(ticket.input_digest.as_str())
            && already_pending;

        if matches_live {
            PublishOutcome::Published
        } else {
            PublishOutcome::Superseded
        }
    }

    /// Attempt to publish a candidate projection bound to `ticket`.
    /// Rejects stale/superseded/tombstoned/delete tickets without mutating visible state.
    pub fn publish_projection(
        &mut self,
        ticket: &DerivedWorkTicket,
        rendered_payload: impl Into<String>,
    ) -> PublishOutcome {
        let rendered = rendered_payload.into();
        let approval = self.begin_publish(ticket, &rendered);
        if approval != PublishOutcome::Published {
            return approval;
        }
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get_mut(&key) else {
            return PublishOutcome::Superseded;
        };
        let output_digest = blake3::hash(rendered.as_bytes()).to_hex().to_string();

        let proj = PublishedProjection {
            generation: ticket.generation,
            incarnation: ticket.incarnation,
            input_digest: ticket.input_digest.clone(),
            transform_version: ticket.transform_version.clone(),
            output_digest,
            payload: rendered,
            adapter_id: ticket.adapter_id.clone(),
            target_id: ticket.target_id.clone(),
        };
        // Replace any older version/adapter entries sharing the exact same physical
        // namespace `(kind, target_id)` so stale v1 metadata cannot trigger cleanup later.
        let new_ns = ticket.physical_namespace_key();
        let new_dk = ticket.destination_key();
        entry.materialized_targets.retain(|dk, existing| {
            dk == &new_dk
                || parse_kind_from_dest_key(dk)
                    .is_none_or(|k| ns_key(&k, &existing.target_id) != new_ns)
        });
        entry
            .visible_by_kind
            .insert(ticket.projection_kind.clone(), proj.clone());
        entry.materialized_targets.insert(new_dk, proj.clone());
        entry.pending_obligations.remove(&ticket.obligation_key());
        entry.visible = Some(proj);
        entry.refresh_legacy_mirrors();
        PublishOutcome::Published
    }

    /// Return the visible projection for a specific kind only when it matches
    /// the live document's exact incarnation, generation, and input digest.
    pub fn get_visible_kind(
        &self,
        partition_key: &str,
        doc_id: &str,
        kind: &ProjectionKind,
    ) -> Option<&PublishedProjection> {
        let doc = self.docs.get(&doc_key(partition_key, doc_id))?;
        let vis = doc.visible_by_kind.get(kind)?;
        if vis.generation == doc.generation
            && vis.incarnation == doc.incarnation
            && doc.live_digest.as_deref() == Some(vis.input_digest.as_str())
        {
            Some(vis)
        } else {
            None
        }
    }

    /// Return the visible projection only when it matches the live document's
    /// exact incarnation, generation, and input digest.
    pub fn get_visible(&self, partition_key: &str, doc_id: &str) -> Option<&PublishedProjection> {
        let doc = self.docs.get(&doc_key(partition_key, doc_id))?;
        let vis = doc.visible.as_ref()?;
        if vis.generation == doc.generation
            && vis.incarnation == doc.incarnation
            && doc.live_digest.as_deref() == Some(vis.input_digest.as_str())
        {
            Some(vis)
        } else {
            None
        }
    }

    pub fn get(&self, partition_key: &str, doc_id: &str) -> Option<&DocumentState> {
        self.docs.get(&doc_key(partition_key, doc_id))
    }

    pub fn pending_count(&self, partition_key: &str) -> usize {
        let prefix = format!("{}:{}:", partition_key.len(), partition_key);
        self.docs
            .iter()
            .filter(|(k, s)| {
                k.starts_with(&prefix)
                    && s.pending_obligations
                        .values()
                        .any(|t| t.operation == TicketOperation::Publish)
            })
            .count()
    }

    /// Return all pending publish tickets belonging exclusively to `partition_key`.
    pub fn pending_tickets_for(&self, partition_key: &str) -> Vec<DerivedWorkTicket> {
        let prefix = format!("{}:{}:", partition_key.len(), partition_key);
        self.docs
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .flat_map(|(_, s)| {
                s.pending_obligations
                    .values()
                    .filter(|t| t.operation == TicketOperation::Publish)
                    .cloned()
            })
            .collect()
    }

    /// Also removes from `materialized_targets` once `confirm_deletion` succeeds.
    pub fn has_pending_deletions_for(&self, partition_key: &str, doc_id: &str) -> bool {
        self.docs
            .get(&doc_key(partition_key, doc_id))
            .is_some_and(DocumentState::has_pending_deletions)
    }

    /// Return all pending deletion tickets belonging exclusively to `partition_key`.
    pub fn pending_deletion_tickets_for(&self, partition_key: &str) -> Vec<DerivedWorkTicket> {
        let prefix = format!("{}:{}:", partition_key.len(), partition_key);
        self.docs
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .flat_map(|(_, s)| {
                s.pending_obligations
                    .values()
                    .filter(|t| t.operation == TicketOperation::Delete)
                    .cloned()
            })
            .collect()
    }

    /// Verify every document entry in this ledger belongs to `allowed_partition_key`.
    pub fn verify_all_belong_to(&self, allowed_partition_key: &str) -> bool {
        let prefix = format!("{}:{}:", allowed_partition_key.len(), allowed_partition_key);
        self.docs.keys().all(|k| k.starts_with(&prefix))
    }

    /// Return `Some(completed_count)` iff `next` is a strictly monotonic replay of
    /// pending publish/delete obligations already present in `self`, with zero new
    /// documents, zero altered live payloads/generations/incarnations, zero new
    /// pending obligations, and exact structural equality after replaying each
    /// resolved obligation (`M1-21-03` / `R5`).
    pub(crate) fn is_valid_recovery_successor(&self, next: &PublicationLedger) -> Option<u64> {
        if self.docs.len() != next.docs.len() {
            return None;
        }
        let mut expected = self.clone();
        let mut completed = 0u64;
        for (dk, base_doc) in &self.docs {
            let next_doc = next.docs.get(dk)?;
            if base_doc.incarnation != next_doc.incarnation
                || base_doc.generation != next_doc.generation
                || base_doc.live_digest != next_doc.live_digest
                || base_doc.live_payload != next_doc.live_payload
            {
                return None;
            }
            // Every obligation still pending in `next_doc` must already be identical in `base_doc`.
            for (ok, nt) in &next_doc.pending_obligations {
                if base_doc.pending_obligations.get(ok) != Some(nt) {
                    return None;
                }
            }
            // Replay every resolved obligation onto `expected`.
            for (ok, bt) in &base_doc.pending_obligations {
                if next_doc.pending_obligations.contains_key(ok) {
                    continue;
                }
                let outcome = match bt.operation {
                    TicketOperation::Publish => {
                        let payload = base_doc.live_payload.as_deref()?;
                        expected.publish_projection(bt, payload)
                    }
                    TicketOperation::Delete => expected.confirm_deletion(bt),
                };
                if outcome != PublishOutcome::Published {
                    return None;
                }
                completed = completed.checked_add(1)?;
            }
        }
        if completed == 0 || &expected != next {
            return None;
        }
        Some(completed)
    }
}

fn parse_kind_from_dest_key(dk: &str) -> Option<ProjectionKind> {
    let prefix = dk.split('|').next()?;
    match prefix {
        "SearchIndex" => Some(ProjectionKind::SearchIndex),
        "GraphMaterialization" => Some(ProjectionKind::GraphMaterialization),
        "EmbeddingCache" => Some(ProjectionKind::EmbeddingCache),
        "DerivedSensory" => Some(ProjectionKind::DerivedSensory),
        "SkillConsolidation" => Some(ProjectionKind::SkillConsolidation),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_only_receipt_rejected_by_on_disk_and_persistent_verification() {
        let ticket = DerivedWorkTicket {
            partition_key: "2:t12:w15:alice".to_string(),
            doc_id: "doc1".to_string(),
            incarnation: 1,
            generation: 1,
            input_digest: "abc".to_string(),
            transform_version: "v1".to_string(),
            projection_kind: ProjectionKind::SearchIndex,
            operation: TicketOperation::Publish,
            adapter_id: String::new(),
            target_id: String::new(),
        };
        assert_eq!(
            DurableIndexReceipt::from_persisted_bytes(&ticket, "out", b""),
            Err(KernelError::Conflict)
        );
        let fake = DurableIndexReceipt::from_persisted_bytes(&ticket, "out", b"arbitrary").unwrap();
        assert_eq!(fake.verify_on_disk(), Err(KernelError::Conflict));
        assert_eq!(
            fake.verify_persistent("ephemeral-bytes/1.0", &ticket, "out"),
            Err(KernelError::Conflict)
        );
    }
}
