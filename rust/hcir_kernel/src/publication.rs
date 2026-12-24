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
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PublishOutcome {
    Published,
    DuplicateReceipt,
    Conflict,
    Superseded,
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

    /// Commit a new document revision and its pending derived-work ticket atomically.
    pub fn commit_document(
        &mut self,
        partition_key: impl Into<String>,
        doc_id: impl Into<String>,
        payload: impl Into<String>,
        transform_version: impl Into<String>,
        projection_kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let pkey = partition_key.into();
        let did = doc_id.into();
        let body = payload.into();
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

        let ticket = DerivedWorkTicket {
            partition_key: pkey,
            doc_id: did,
            incarnation: next_inc,
            generation: next_gen,
            input_digest: digest.clone(),
            transform_version: transform_version.into(),
            projection_kind,
        };

        entry.incarnation = next_inc;
        entry.generation = next_gen;
        entry.live_digest = Some(digest);
        entry.live_payload = Some(body);
        entry.pending = Some(ticket.clone());
        // M03: immediately invalidate prior visible projection on commit so readers
        // never observe stale r1 while r2 is pending.
        entry.visible = None;
        Ok(ticket)
    }

    /// Commit a durable tombstone, invalidating visible projection and pending work.
    pub fn commit_tombstone(
        &mut self,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let key = doc_key(partition_key, doc_id);
        let entry = self.docs.entry(key).or_insert_with(|| DocumentState {
            incarnation: 0,
            generation: 0,
            live_digest: None,
            live_payload: None,
            pending: None,
            visible: None,
        });
        let next_gen = entry
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        entry.generation = next_gen;
        entry.live_digest = None;
        entry.live_payload = None;
        entry.pending = None;
        entry.visible = None;
        Ok(next_gen)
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

        if let Some(vis) = &entry.visible {
            if vis.generation == ticket.generation
                && vis.incarnation == ticket.incarnation
                && vis.input_digest == ticket.input_digest
                && entry.pending.is_none()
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
            && entry.pending.as_ref() == Some(ticket);

        if !matches_live {
            return PublishOutcome::Superseded;
        }

        entry.visible = Some(PublishedProjection {
            generation: ticket.generation,
            incarnation: ticket.incarnation,
            input_digest: ticket.input_digest.clone(),
            output_digest,
            payload: rendered,
        });
        entry.pending = None;
        PublishOutcome::Published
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
}
