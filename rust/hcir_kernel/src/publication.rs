//! G20 · Generation-checked derived-state publication and durable pending work.
//!
//! Guarantees:
//! - Every source commit, correction, or tombstone advances a monotonic
//!   `generation` and records its `DerivedWorkTicket` atomically.
//! - A stale worker holding an older ticket is reported `Superseded` and can
//!   never overwrite visible projections or clear current pending work.
//! - Delete followed by recreate increments `incarnation` and `generation`;
//!   old tickets are never reused.

use std::collections::BTreeMap;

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

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DerivedWorkTicket {
    pub partition_key: String,
    pub doc_id: String,
    pub incarnation: u64,
    pub generation: u64,
    pub input_digest: String,
    pub transform_version: String,
    pub projection_kind: ProjectionKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishedProjection {
    pub generation: u64,
    pub incarnation: u64,
    pub input_digest: String,
    pub transform_version: String,
    pub output_digest: String,
    pub payload: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DocumentState {
    pub incarnation: u64,
    pub generation: u64,
    pub live_digest: Option<String>,
    pub live_payload: Option<String>,
    pub pending: Option<DerivedWorkTicket>,
    pub visible: Option<PublishedProjection>,
    /// M03: Per-projection independent pending tickets and visible outputs
    /// sharing the same authoritative source `generation`.
    #[serde(default)]
    pub pending_by_kind: BTreeMap<ProjectionKind, DerivedWorkTicket>,
    #[serde(default)]
    pub visible_by_kind: BTreeMap<ProjectionKind, PublishedProjection>,
    /// Durable pending deletion operations for every affected persistent projection.
    #[serde(default)]
    pub pending_deletions_by_kind: BTreeMap<ProjectionKind, DerivedWorkTicket>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PublishOutcome {
    Published,
    DuplicateReceipt,
    Conflict,
    Superseded,
}

/// Typed durable persistence receipt required to confirm a coordinated publication (item 1).
/// Proves the derived output bytes were actually computed and committed before clearing `pending`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DurableIndexReceipt {
    adapter_id: String,
    ticket: DerivedWorkTicket,
    output_digest: String,
    artifact_path: Option<std::path::PathBuf>,
    persisted_bytes_len: usize,
    persisted_digest: String,
}

impl DurableIndexReceipt {
    /// Construct a verified receipt bound to a specific storage adapter ID by reading
    /// and hashing the **actual durable file on disk**. Rejects missing, empty, or
    /// unreadable files (items 3, 4, 5).
    pub fn from_persisted_file_for_adapter(
        adapter_id: impl Into<String>,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        path: &std::path::Path,
    ) -> Result<Self, KernelError> {
        let adapter_id = adapter_id.into();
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
            ticket: ticket.clone(),
            output_digest: blake3::hash(rendered_payload.as_bytes())
                .to_hex()
                .to_string(),
            artifact_path: Some(path.to_path_buf()),
            persisted_bytes_len: persisted_bytes.len(),
            persisted_digest: blake3::hash(&persisted_bytes).to_hex().to_string(),
        })
    }

    /// Construct a verified receipt by reading and hashing the **actual durable file on disk**.
    /// Rejects missing, empty, or unreadable files.
    pub fn from_persisted_file(
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        path: &std::path::Path,
    ) -> Result<Self, KernelError> {
        Self::from_persisted_file_for_adapter("file-backed/1.0", ticket, rendered_payload, path)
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
        let Some(ref path) = self.artifact_path else {
            return Err(KernelError::Conflict);
        };
        if self.adapter_id != expected_adapter_id || &self.ticket != expected_ticket {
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

    pub fn artifact_path(&self) -> Option<&std::path::Path> {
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

/// Durable, serializable ledger enforcing G20 across restarts.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublicationLedger {
    /// Length-framed string key `"{pkey.len()}:{pkey}:{doc_id}"` for JSON compatibility.
    docs: BTreeMap<String, DocumentState>,
}

fn doc_key(partition_key: &str, doc_id: &str) -> String {
    format!("{}:{}:{}", partition_key.len(), partition_key, doc_id)
}

impl PublicationLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Commit a new document revision and schedule one or more projections under the
    /// **same** authoritative source `generation` (M03).
    pub fn commit_document_with_projections(
        &mut self,
        partition_key: impl Into<String>,
        doc_id: impl Into<String>,
        payload: impl Into<String>,
        transform_version: impl Into<String>,
        projection_kinds: &[ProjectionKind],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let pkey = partition_key.into();
        let did = doc_id.into();
        let body = payload.into();
        let tv = transform_version.into();
        let digest = blake3::hash(body.as_bytes()).to_hex().to_string();

        let entry = self
            .docs
            .entry(doc_key(&pkey, &did))
            .or_insert_with(|| DocumentState {
                incarnation: 0,
                generation: 0,
                live_digest: None,
                live_payload: None,
                pending: None,
                visible: None,
                pending_by_kind: BTreeMap::new(),
                visible_by_kind: BTreeMap::new(),
                pending_deletions_by_kind: BTreeMap::new(),
            });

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
        entry.pending_by_kind.clear();
        entry.pending_deletions_by_kind.clear();

        let mut tickets = Vec::with_capacity(projection_kinds.len());
        for kind in projection_kinds {
            let ticket = DerivedWorkTicket {
                partition_key: pkey.clone(),
                doc_id: did.clone(),
                incarnation: next_inc,
                generation: next_gen,
                input_digest: digest.clone(),
                transform_version: tv.clone(),
                projection_kind: kind.clone(),
            };
            entry.pending_by_kind.insert(kind.clone(), ticket.clone());
            tickets.push(ticket);
        }
        entry.pending = tickets.first().cloned();
        Ok(tickets)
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

    /// Commit a durable tombstone, invalidating visible projection and pending work,
    /// and recording durable pending deletion tickets for every affected projection.
    pub fn commit_tombstone_with_projections(
        &mut self,
        partition_key: &str,
        doc_id: &str,
        targets: &[(ProjectionKind, String)],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let key = doc_key(partition_key, doc_id);
        let entry = self.docs.entry(key).or_insert_with(|| DocumentState {
            incarnation: 0,
            generation: 0,
            live_digest: None,
            live_payload: None,
            pending: None,
            visible: None,
            pending_by_kind: BTreeMap::new(),
            visible_by_kind: BTreeMap::new(),
            pending_deletions_by_kind: BTreeMap::new(),
        });
        let prior_versions: BTreeMap<ProjectionKind, String> = entry
            .visible_by_kind
            .iter()
            .map(|(k, v)| (k.clone(), v.transform_version.clone()))
            .chain(
                entry
                    .pending_by_kind
                    .iter()
                    .map(|(k, v)| (k.clone(), v.transform_version.clone())),
            )
            .collect();
        let next_gen = entry
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        entry.generation = next_gen;
        entry.live_digest = None;
        entry.live_payload = None;
        entry.pending = None;
        entry.visible = None;
        entry.pending_by_kind.clear();
        entry.visible_by_kind.clear();
        entry.pending_deletions_by_kind.clear();

        let mut tickets = Vec::with_capacity(targets.len());
        for (kind, tv) in targets {
            let effective_tv = prior_versions
                .get(kind)
                .cloned()
                .unwrap_or_else(|| tv.clone());
            let ticket = DerivedWorkTicket {
                partition_key: partition_key.to_string(),
                doc_id: doc_id.to_string(),
                incarnation: entry.incarnation,
                generation: next_gen,
                input_digest: "tombstone".to_string(),
                transform_version: effective_tv,
                projection_kind: kind.clone(),
            };
            entry
                .pending_deletions_by_kind
                .insert(kind.clone(), ticket.clone());
            tickets.push(ticket);
        }
        Ok(tickets)
    }

    /// Commit a durable tombstone, invalidating visible projection and pending work.
    pub fn commit_tombstone(
        &mut self,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _ = self.commit_tombstone_with_projections(partition_key, doc_id, &[])?;
        let key = doc_key(partition_key, doc_id);
        Ok(self.docs.get(&key).map_or(0, |d| d.generation))
    }

    /// Confirm durable completion of a pending deletion ticket.
    /// Rejects stale tickets if a newer commit/recreate/tombstone superseded it.
    pub fn confirm_deletion(&mut self, ticket: &DerivedWorkTicket) -> PublishOutcome {
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get_mut(&key) else {
            return PublishOutcome::Superseded;
        };
        if entry.pending_deletions_by_kind.get(&ticket.projection_kind) == Some(ticket) {
            entry
                .pending_deletions_by_kind
                .remove(&ticket.projection_kind);
            PublishOutcome::Published
        } else {
            PublishOutcome::Superseded
        }
    }

    /// Phase 1 of two-phase coordinated publication: validate that `ticket` is still
    /// live and authorized to write to the derived index, **without** clearing `pending`
    /// or exposing `visible` yet. If the worker crashes before `confirm_publish`,
    /// the ticket remains pending for automatic recovery.
    pub fn begin_publish(
        &self,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> PublishOutcome {
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get(&key) else {
            return PublishOutcome::Superseded;
        };
        let output_digest = blake3::hash(rendered_payload.as_bytes())
            .to_hex()
            .to_string();

        if let Some(vis) = entry.visible_by_kind.get(&ticket.projection_kind) {
            if vis.generation == ticket.generation
                && vis.incarnation == ticket.incarnation
                && vis.input_digest == ticket.input_digest
                && vis.transform_version == ticket.transform_version
                && !entry.pending_by_kind.contains_key(&ticket.projection_kind)
            {
                return if vis.output_digest == output_digest {
                    PublishOutcome::DuplicateReceipt
                } else {
                    PublishOutcome::Conflict
                };
            }
        }

        let matches_live = entry.generation == ticket.generation
            && entry.incarnation == ticket.incarnation
            && entry.live_digest.as_deref() == Some(ticket.input_digest.as_str())
            && entry.pending_by_kind.get(&ticket.projection_kind) == Some(ticket);

        if matches_live {
            PublishOutcome::Published
        } else {
            PublishOutcome::Superseded
        }
    }

    /// Attempt to publish a candidate projection bound to `ticket`.
    /// Rejects stale/superseded/tombstoned tickets without mutating visible state.
    pub fn publish_projection(
        &mut self,
        ticket: &DerivedWorkTicket,
        rendered_payload: impl Into<String>,
    ) -> PublishOutcome {
        let key = doc_key(&ticket.partition_key, &ticket.doc_id);
        let Some(entry) = self.docs.get_mut(&key) else {
            return PublishOutcome::Superseded;
        };
        let rendered = rendered_payload.into();
        let output_digest = blake3::hash(rendered.as_bytes()).to_hex().to_string();

        if let Some(vis) = entry.visible_by_kind.get(&ticket.projection_kind) {
            if vis.generation == ticket.generation
                && vis.incarnation == ticket.incarnation
                && vis.input_digest == ticket.input_digest
                && vis.transform_version == ticket.transform_version
                && !entry.pending_by_kind.contains_key(&ticket.projection_kind)
            {
                return if vis.output_digest == output_digest {
                    PublishOutcome::DuplicateReceipt
                } else {
                    PublishOutcome::Conflict
                };
            }
        }

        let matches_live = entry.generation == ticket.generation
            && entry.incarnation == ticket.incarnation
            && entry.live_digest.as_deref() == Some(ticket.input_digest.as_str())
            && entry.pending_by_kind.get(&ticket.projection_kind) == Some(ticket);

        if !matches_live {
            return PublishOutcome::Superseded;
        }

        let proj = PublishedProjection {
            generation: ticket.generation,
            incarnation: ticket.incarnation,
            input_digest: ticket.input_digest.clone(),
            transform_version: ticket.transform_version.clone(),
            output_digest,
            payload: rendered,
        };
        entry
            .visible_by_kind
            .insert(ticket.projection_kind.clone(), proj.clone());
        entry.pending_by_kind.remove(&ticket.projection_kind);
        entry.visible = Some(proj);
        entry.pending = entry.pending_by_kind.values().next().cloned();
        PublishOutcome::Published
    }

    /// M03: Return the visible projection for a specific kind only when it matches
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

    /// M03: Return the visible projection only when it matches the live document's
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
            .filter(|(k, s)| k.starts_with(&prefix) && s.pending.is_some())
            .count()
    }

    /// Return all pending tickets belonging exclusively to `partition_key` (item 4).
    pub fn pending_tickets_for(&self, partition_key: &str) -> Vec<DerivedWorkTicket> {
        let prefix = format!("{}:{}:", partition_key.len(), partition_key);
        self.docs
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .flat_map(|(_, s)| s.pending_by_kind.values().cloned())
            .collect()
    }

    /// Return all pending deletion tickets belonging exclusively to `partition_key`.
    pub fn pending_deletion_tickets_for(&self, partition_key: &str) -> Vec<DerivedWorkTicket> {
        let prefix = format!("{}:{}:", partition_key.len(), partition_key);
        self.docs
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .flat_map(|(_, s)| s.pending_deletions_by_kind.values().cloned())
            .collect()
    }

    /// Item 2: Verify every document entry in this ledger belongs to `allowed_partition_key`.
    pub fn verify_all_belong_to(&self, allowed_partition_key: &str) -> bool {
        let prefix = format!("{}:{}:", allowed_partition_key.len(), allowed_partition_key);
        self.docs.keys().all(|k| k.starts_with(&prefix))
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
