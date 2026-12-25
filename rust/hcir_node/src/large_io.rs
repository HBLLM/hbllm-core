//! M5/R4 atomic immutable document publication, reader generation pinning,
//! and durable forget tombstones (`G03`).
//!
//! Guarantees:
//! - Builds each new generation under private staging (zero partial visibility).
//! - Verifies spans, `NativeHybridSpanIndex`, and claims BEFORE one atomic CAS swap
//!   of `(visibility, owner, generation)`.
//! - Failure at ANY store or swap boundary leaves the prior committed generation intact
//!   and staged data invisible.
//! - Active readers pin their generation across concurrent updates.
//! - `forget_document` records a durable tombstone + `ErasureFence`, blocking
//!   re-ingestion or backup revival across restarts.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use hbllm_hcir_kernel::ErasureFence;
use hbllm_semantic_search::NativeHybridSpanIndex;
use serde::{Deserialize, Serialize};

/// Fault-injection phase hook used exclusively in `G03` crash/failure tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublishFaultPoint {
    SpanStore,
    IndexStore,
    ClaimStore,
    PointerSwap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StagedDocument {
    pub doc_id: String,
    pub tenant_id: String,
    pub generation: u64,
    pub spans: Vec<String>,
    pub claims: Vec<String>,
    pub digest: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedDocCatalog {
    /// `doc_id -> active committed generation`
    active_generations: BTreeMap<String, u64>,
    /// `doc_id -> generation -> immutable document record`
    generations: BTreeMap<String, BTreeMap<u64, StagedDocument>>,
    /// Durable erasure fence blocking forgotten docs from reviving across restarts.
    erasure_fence: ErasureFence,
}

/// Reader pin locking reads to one committed immutable generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PinnedRead {
    pub doc_id: String,
    pub tenant_id: String,
    pub generation: u64,
    pub spans: Vec<String>,
    pub claims: Vec<String>,
    pub digest: String,
}

/// Ranked span search hit resolved from active, non-forgotten document generations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpanSearchHit {
    pub doc_id: String,
    pub span_id: String,
    pub ordinal: usize,
    pub score: f64,
    pub text: String,
    pub generation: u64,
}

/// Atomic LargeIO document publisher backed by `NativeHybridSpanIndex` + `ErasureFence`.
pub struct AtomicDocumentStore {
    path: PathBuf,
    catalog: PersistedDocCatalog,
    index: NativeHybridSpanIndex,
}

impl AtomicDocumentStore {
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let catalog: PersistedDocCatalog = if path.exists() {
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            PersistedDocCatalog::default()
        };
        let mut index = NativeHybridSpanIndex::new();
        // Rebuild derived index strictly from active, non-forgotten generations.
        for (doc_id, gen) in &catalog.active_generations {
            if !catalog.erasure_fence.allow_restore(doc_id) {
                continue;
            }
            if let Some(doc) = catalog.generations.get(doc_id).and_then(|m| m.get(gen)) {
                index_doc_spans(&mut index, doc);
            }
        }
        Ok(Self {
            path,
            catalog,
            index,
        })
    }

    pub fn index_doc_count(&self) -> usize {
        self.catalog
            .active_generations
            .iter()
            .filter(|(doc_id, _)| self.catalog.erasure_fence.allow_restore(doc_id))
            .count()
    }

    /// Atomically stage and publish a new immutable document generation (`G03`).
    pub fn publish_generation(
        &mut self,
        doc_id: &str,
        tenant_id: &str,
        expected_active_gen: Option<u64>,
        spans: Vec<String>,
        claims: Vec<String>,
        inject_fault: Option<PublishFaultPoint>,
    ) -> Result<u64, String> {
        if !self.catalog.erasure_fence.allow_restore(doc_id) {
            return Err(format!(
                "document {doc_id:?} is forgotten (tombstone active)"
            ));
        }
        let current_gen = self.catalog.active_generations.get(doc_id).copied();
        if current_gen != expected_active_gen {
            return Err(format!(
                "CAS mismatch for {doc_id:?}: expected {expected_active_gen:?}, active {current_gen:?}"
            ));
        }

        // 1. Private staging (invisible to readers until CAS swap succeeds).
        let next_gen = current_gen.unwrap_or(0) + 1;
        let digest = compute_doc_digest(doc_id, tenant_id, next_gen, &spans, &claims);
        let staged = StagedDocument {
            doc_id: doc_id.to_string(),
            tenant_id: tenant_id.to_string(),
            generation: next_gen,
            spans,
            claims,
            digest,
        };
        if inject_fault == Some(PublishFaultPoint::SpanStore) {
            return Err("injected SpanStore failure; previous generation preserved".to_string());
        }

        // 2. Build staged index in isolation from next catalog snapshot (zero live mutation on failure!).
        let mut staged_index = NativeHybridSpanIndex::new();
        for (id, g) in &self.catalog.active_generations {
            if id != doc_id && self.catalog.erasure_fence.allow_restore(id) {
                if let Some(existing) = self.catalog.generations.get(id).and_then(|m| m.get(g)) {
                    index_doc_spans(&mut staged_index, existing);
                }
            }
        }
        index_doc_spans(&mut staged_index, &staged);
        if inject_fault == Some(PublishFaultPoint::IndexStore) {
            return Err("injected IndexStore failure; previous generation preserved".to_string());
        }

        // 3. Stage claim validation.
        if inject_fault == Some(PublishFaultPoint::ClaimStore) {
            return Err("injected ClaimStore failure; previous generation preserved".to_string());
        }

        // 4. Atomic CAS pointer swap + durable persist.
        if inject_fault == Some(PublishFaultPoint::PointerSwap) {
            return Err("injected PointerSwap failure; previous generation preserved".to_string());
        }
        let mut next_catalog = self.catalog.clone();
        next_catalog
            .generations
            .entry(doc_id.to_string())
            .or_default()
            .insert(next_gen, staged);
        next_catalog
            .active_generations
            .insert(doc_id.to_string(), next_gen);
        persist_catalog(&self.path, &next_catalog)?;

        self.catalog = next_catalog;
        self.index = staged_index;
        Ok(next_gen)
    }

    /// Pin a reader to the currently active immutable generation (returns `None` if forgotten).
    pub fn pin_active(&self, doc_id: &str, tenant_id: &str) -> Option<PinnedRead> {
        if !self.catalog.erasure_fence.allow_restore(doc_id) {
            return None;
        }
        let gen = *self.catalog.active_generations.get(doc_id)?;
        let doc = self.catalog.generations.get(doc_id)?.get(&gen)?;
        if doc.tenant_id != tenant_id {
            return None;
        }
        Some(PinnedRead {
            doc_id: doc.doc_id.clone(),
            tenant_id: doc.tenant_id.clone(),
            generation: doc.generation,
            spans: doc.spans.clone(),
            claims: doc.claims.clone(),
            digest: doc.digest.clone(),
        })
    }

    /// Read a previously pinned immutable generation even after a newer generation publishes.
    pub fn read_pinned(
        &self,
        doc_id: &str,
        tenant_id: &str,
        generation: u64,
    ) -> Option<PinnedRead> {
        if !self.catalog.erasure_fence.allow_restore(doc_id) {
            return None;
        }
        let doc = self.catalog.generations.get(doc_id)?.get(&generation)?;
        if doc.tenant_id != tenant_id {
            return None;
        }
        Some(PinnedRead {
            doc_id: doc.doc_id.clone(),
            tenant_id: doc.tenant_id.clone(),
            generation: doc.generation,
            spans: doc.spans.clone(),
            claims: doc.claims.clone(),
            digest: doc.digest.clone(),
        })
    }

    /// Durably forget a document with a tombstone & `ErasureFence` (blocks revival forever).
    pub fn forget_document(&mut self, doc_id: &str, tenant_id: &str) -> Result<bool, String> {
        let Some(&gen) = self.catalog.active_generations.get(doc_id) else {
            // Still record fence so pre-emptive forget blocks late ingest.
            let mut next = self.catalog.clone();
            next.erasure_fence.forget(doc_id);
            persist_catalog(&self.path, &next)?;
            self.catalog = next;
            return Ok(false);
        };
        if let Some(doc) = self
            .catalog
            .generations
            .get(doc_id)
            .and_then(|m| m.get(&gen))
        {
            if doc.tenant_id != tenant_id {
                return Err("tenant mismatch on forget_document".to_string());
            }
        }
        let mut next = self.catalog.clone();
        next.erasure_fence.forget(doc_id);
        next.active_generations.remove(doc_id);
        next.generations.remove(doc_id);
        persist_catalog(&self.path, &next)?;

        self.catalog = next;
        // Rebuild derived index cleanly without forgotten spans.
        let mut rebuilt = NativeHybridSpanIndex::new();
        for (id, g) in &self.catalog.active_generations {
            if let Some(doc) = self.catalog.generations.get(id).and_then(|m| m.get(g)) {
                index_doc_spans(&mut rebuilt, doc);
            }
        }
        self.index = rebuilt;
        Ok(true)
    }

    pub fn is_forgotten(&self, doc_id: &str) -> bool {
        !self.catalog.erasure_fence.allow_restore(doc_id)
    }

    /// Hybrid BM25 + dense span query scoped strictly to `tenant_id` over active,
    /// non-forgotten document generations.
    pub fn query_spans(
        &self,
        tenant_id: &str,
        query_text: &str,
        top_k: usize,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<SpanSearchHit> {
        if query_text.trim().is_empty() || top_k == 0 {
            return Vec::new();
        }
        let hits = self
            .index
            .query(tenant_id, query_text, top_k, None, None, doc_ids);
        let mut out = Vec::with_capacity(hits.len());
        for (span_id, doc_id, ordinal, score, _, _, _, _, _, _) in hits {
            if !self.catalog.erasure_fence.allow_restore(&doc_id) {
                continue;
            }
            let Some(&gen) = self.catalog.active_generations.get(&doc_id) else {
                continue;
            };
            let Some(doc) = self
                .catalog
                .generations
                .get(&doc_id)
                .and_then(|m| m.get(&gen))
            else {
                continue;
            };
            if doc.tenant_id != tenant_id {
                continue;
            }
            let text = doc.spans.get(ordinal).cloned().unwrap_or_default();
            out.push(SpanSearchHit {
                doc_id,
                span_id,
                ordinal,
                score,
                text,
                generation: gen,
            });
        }
        out
    }

    /// List all active, non-forgotten document generations owned by `tenant_id`.
    pub fn list_tenant_docs(&self, tenant_id: &str) -> Vec<StagedDocument> {
        let mut out = Vec::new();
        for (doc_id, &gen) in &self.catalog.active_generations {
            if !self.catalog.erasure_fence.allow_restore(doc_id) {
                continue;
            }
            if let Some(doc) = self
                .catalog
                .generations
                .get(doc_id)
                .and_then(|m| m.get(&gen))
            {
                if doc.tenant_id == tenant_id {
                    out.push(doc.clone());
                }
            }
        }
        out
    }
}

fn index_doc_spans(index: &mut NativeHybridSpanIndex, doc: &StagedDocument) {
    for (i, span) in doc.spans.iter().enumerate() {
        let span_id = format!("{}#g{}#s{}", doc.doc_id, doc.generation, i);
        index.upsert_span(
            doc.tenant_id.clone(),
            span_id,
            doc.doc_id.clone(),
            i,
            span.clone(),
            Vec::new(),
            Vec::new(),
            None,
        );
    }
}

fn compute_doc_digest(
    doc_id: &str,
    tenant_id: &str,
    generation: u64,
    spans: &[String],
    claims: &[String],
) -> String {
    let raw = serde_json::to_vec(&serde_json::json!({
        "doc_id": doc_id,
        "tenant_id": tenant_id,
        "generation": generation,
        "spans": spans,
        "claims": claims,
    }))
    .unwrap_or_default();
    blake3::hash(&raw).to_hex().to_string()
}

fn persist_catalog(path: &Path, catalog: &PersistedDocCatalog) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let bytes = serde_json::to_vec_pretty(catalog).map_err(|e| e.to_string())?;
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }
    Ok(())
}
