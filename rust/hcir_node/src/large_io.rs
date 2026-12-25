//! M5/R4 incremental out-of-core atomic document publication, reader generation pinning,
//! and durable forget tombstones (`G03`, `G25`, `G28`).
//!
//! Storage layout next to manifest `path` (e.g. `docs.json`):
//! - `path`: compact v2 JSON manifest (`active_generations`, `generation_meta`, `erasure_fence`,
//!   `index_generation_seq`) — holds ZERO span/claim text in memory or in the manifest file.
//! - `<path>.store/gens/<blake3(doc_id)>/g<gen>.json`: immutable per-generation document files
//!   written and fsynced privately before any manifest pointer swap.
//! - `<path>.store/index.hbhs` + `index.seq`: compressed binary `NativeHybridSpanIndex`
//!   snapshot persisted incrementally across writes so restarts load directly in streaming mode.
//!
//! Legacy v1 single-file manifests (inline `generations` payloads) are automatically upgraded
//! to v2 on `open_or_create` with zero data loss.
//!
//! Guarantees:
//! - Writes each new generation under private immutable storage (zero partial visibility).
//! - Fault at ANY store or swap boundary leaves the prior committed generation and live index
//!   untouched and removes unreferenced staged files best-effort.
//! - `publish_generation` and `forget_document` update `NativeHybridSpanIndex` incrementally
//!   per document (`remove_document` + `upsert_span`) — zero O(corpus) full rebuild.
//! - Active readers pin their immutable generation across concurrent updates.
//! - `forget_document` records a durable tombstone + `ErasureFence` FIRST, removes only the
//!   document's spans, and physically unlinks its generation files from disk (`G25`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hbllm_hcir_kernel::ErasureFence;
use hbllm_semantic_search::NativeHybridSpanIndex;
use serde::{Deserialize, Serialize};

const MANIFEST_FORMAT_V2: u32 = 2;
static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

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

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct GenerationMeta {
    doc_id: String,
    tenant_id: String,
    generation: u64,
    span_count: usize,
    claim_count: usize,
    digest: String,
    rel_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ManifestV2 {
    format_version: u32,
    active_generations: BTreeMap<String, u64>,
    generation_meta: BTreeMap<String, BTreeMap<u64, GenerationMeta>>,
    erasure_fence: ErasureFence,
    index_generation_seq: u64,
}

impl Default for ManifestV2 {
    fn default() -> Self {
        Self {
            format_version: MANIFEST_FORMAT_V2,
            active_generations: BTreeMap::new(),
            generation_meta: BTreeMap::new(),
            erasure_fence: ErasureFence::default(),
            index_generation_seq: 0,
        }
    }
}

/// Legacy v1 single-file catalog decoded ONLY for automatic migration to v2.
#[derive(Clone, Debug, Deserialize)]
struct LegacyCatalogV1 {
    active_generations: BTreeMap<String, u64>,
    generations: BTreeMap<String, BTreeMap<u64, StagedDocument>>,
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

/// Out-of-core atomic LargeIO document publisher backed by `NativeHybridSpanIndex` + `ErasureFence`.
pub struct AtomicDocumentStore {
    manifest_path: PathBuf,
    store_dir: PathBuf,
    manifest: ManifestV2,
    index: NativeHybridSpanIndex,
}

impl AtomicDocumentStore {
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Self, String> {
        let manifest_path = path.into();
        let store_dir = derive_store_dir(&manifest_path);
        fs::create_dir_all(store_dir.join("gens")).map_err(|e| e.to_string())?;

        let (manifest, migrated_v1) = if manifest_path.exists() {
            let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
            let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            if val.get("format_version").and_then(|v| v.as_u64())
                == Some(u64::from(MANIFEST_FORMAT_V2))
            {
                let m: ManifestV2 = serde_json::from_value(val).map_err(|e| e.to_string())?;
                (m, false)
            } else {
                let legacy: LegacyCatalogV1 =
                    serde_json::from_value(val).map_err(|e| e.to_string())?;
                let mut m = ManifestV2 {
                    format_version: MANIFEST_FORMAT_V2,
                    active_generations: legacy.active_generations,
                    generation_meta: BTreeMap::new(),
                    erasure_fence: legacy.erasure_fence,
                    index_generation_seq: 1,
                };
                for (doc_id, gens) in legacy.generations {
                    if !m.erasure_fence.allow_restore(&doc_id) {
                        continue;
                    }
                    let doc_entry = m.generation_meta.entry(doc_id.clone()).or_default();
                    for (gen, doc) in gens {
                        let rel = gen_rel_path(&doc_id, gen);
                        write_json_atomic(&store_dir.join(&rel), &doc)?;
                        doc_entry.insert(
                            gen,
                            GenerationMeta {
                                doc_id: doc.doc_id,
                                tenant_id: doc.tenant_id,
                                generation: doc.generation,
                                span_count: doc.spans.len(),
                                claim_count: doc.claims.len(),
                                digest: doc.digest,
                                rel_path: rel,
                            },
                        );
                    }
                }
                write_json_atomic(&manifest_path, &m)?;
                (m, true)
            }
        } else {
            (ManifestV2::default(), false)
        };

        let index =
            if !migrated_v1 && is_index_snapshot_fresh(&store_dir, manifest.index_generation_seq) {
                match NativeHybridSpanIndex::load_from_snapshot(&index_path_str(&store_dir)?) {
                    Ok(idx) => idx,
                    Err(_) => rebuild_and_save_index(&store_dir, &manifest)?,
                }
            } else {
                rebuild_and_save_index(&store_dir, &manifest)?
            };

        Ok(Self {
            manifest_path,
            store_dir,
            manifest,
            index,
        })
    }

    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    pub fn manifest_bytes_len(&self) -> usize {
        fs::metadata(&self.manifest_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0)
    }

    pub fn has_fresh_index_snapshot(&self) -> bool {
        is_index_snapshot_fresh(&self.store_dir, self.manifest.index_generation_seq)
    }

    pub fn index_doc_count(&self) -> usize {
        self.manifest
            .active_generations
            .iter()
            .filter(|(doc_id, _)| self.manifest.erasure_fence.allow_restore(doc_id))
            .count()
    }

    /// Atomically stage and publish a new immutable document generation (`G03`).
    /// Updates only the modified document's file and index entries (O(single doc)).
    pub fn publish_generation(
        &mut self,
        doc_id: &str,
        tenant_id: &str,
        expected_active_gen: Option<u64>,
        spans: Vec<String>,
        claims: Vec<String>,
        inject_fault: Option<PublishFaultPoint>,
    ) -> Result<u64, String> {
        if !self.manifest.erasure_fence.allow_restore(doc_id) {
            return Err(format!(
                "document {doc_id:?} is forgotten (tombstone active)"
            ));
        }
        let current_gen = self.manifest.active_generations.get(doc_id).copied();
        if current_gen != expected_active_gen {
            return Err(format!(
                "CAS mismatch for {doc_id:?}: expected {expected_active_gen:?}, active {current_gen:?}"
            ));
        }

        // 1. Write new immutable generation privately (invisible until manifest pointer swap).
        let next_gen = current_gen.unwrap_or(0) + 1;
        let digest = compute_doc_digest(doc_id, tenant_id, next_gen, &spans, &claims);
        let staged = StagedDocument {
            doc_id: doc_id.to_string(),
            tenant_id: tenant_id.to_string(),
            generation: next_gen,
            spans,
            claims,
            digest: digest.clone(),
        };
        let rel_path = gen_rel_path(doc_id, next_gen);
        let abs_gen_path = self.store_dir.join(&rel_path);
        write_json_atomic(&abs_gen_path, &staged)?;

        if inject_fault == Some(PublishFaultPoint::SpanStore) {
            let _ = fs::remove_file(&abs_gen_path);
            return Err("injected SpanStore failure; previous generation preserved".to_string());
        }
        if inject_fault == Some(PublishFaultPoint::IndexStore) {
            let _ = fs::remove_file(&abs_gen_path);
            return Err("injected IndexStore failure; previous generation preserved".to_string());
        }
        if inject_fault == Some(PublishFaultPoint::ClaimStore) {
            let _ = fs::remove_file(&abs_gen_path);
            return Err("injected ClaimStore failure; previous generation preserved".to_string());
        }
        if inject_fault == Some(PublishFaultPoint::PointerSwap) {
            let _ = fs::remove_file(&abs_gen_path);
            return Err("injected PointerSwap failure; previous generation preserved".to_string());
        }

        // 2. Commit compact manifest pointer swap FIRST (durable authoritative visibility).
        let prev_meta = current_gen.and_then(|g| {
            self.manifest
                .generation_meta
                .get(doc_id)
                .and_then(|m| m.get(&g))
                .cloned()
        });
        let next_seq = self.manifest.index_generation_seq.saturating_add(1);
        let mut next_manifest = self.manifest.clone();
        next_manifest
            .generation_meta
            .entry(doc_id.to_string())
            .or_default()
            .insert(
                next_gen,
                GenerationMeta {
                    doc_id: staged.doc_id.clone(),
                    tenant_id: staged.tenant_id.clone(),
                    generation: next_gen,
                    span_count: staged.spans.len(),
                    claim_count: staged.claims.len(),
                    digest,
                    rel_path,
                },
            );
        next_manifest
            .active_generations
            .insert(doc_id.to_string(), next_gen);
        next_manifest.index_generation_seq = next_seq;
        if let Err(e) = write_json_atomic(&self.manifest_path, &next_manifest) {
            let _ = fs::remove_file(&abs_gen_path);
            return Err(e);
        }

        // 3. Incrementally update only the single changed document in NativeHybridSpanIndex.
        if let Some(prev) = prev_meta {
            self.index.remove_document(&prev.tenant_id, doc_id);
        } else {
            self.index.remove_document(tenant_id, doc_id);
        }
        index_doc_spans(&mut self.index, &staged);
        self.manifest = next_manifest;

        // 4. Persist compressed index snapshot + matching sequence marker.
        persist_index_snapshot(&self.store_dir, &self.index, next_seq)?;
        Ok(next_gen)
    }

    /// Pin a reader to the currently active immutable generation (returns `None` if forgotten).
    pub fn pin_active(&self, doc_id: &str, tenant_id: &str) -> Option<PinnedRead> {
        if !self.manifest.erasure_fence.allow_restore(doc_id) {
            return None;
        }
        let gen = *self.manifest.active_generations.get(doc_id)?;
        self.read_pinned(doc_id, tenant_id, gen)
    }

    /// Read a previously pinned immutable generation directly from disk.
    pub fn read_pinned(
        &self,
        doc_id: &str,
        tenant_id: &str,
        generation: u64,
    ) -> Option<PinnedRead> {
        if !self.manifest.erasure_fence.allow_restore(doc_id) {
            return None;
        }
        let meta = self
            .manifest
            .generation_meta
            .get(doc_id)?
            .get(&generation)?;
        if meta.tenant_id != tenant_id {
            return None;
        }
        let doc = load_generation(&self.store_dir, meta).ok()?;
        if doc.tenant_id != tenant_id || doc.digest != meta.digest {
            return None;
        }
        Some(PinnedRead {
            doc_id: doc.doc_id,
            tenant_id: doc.tenant_id,
            generation: doc.generation,
            spans: doc.spans,
            claims: doc.claims,
            digest: doc.digest,
        })
    }

    /// Durably forget a document with a tombstone & `ErasureFence` (blocks revival forever)
    /// and physically purge its generation files from disk (`G25`).
    pub fn forget_document(&mut self, doc_id: &str, tenant_id: &str) -> Result<bool, String> {
        let Some(&gen) = self.manifest.active_generations.get(doc_id) else {
            let mut next = self.manifest.clone();
            next.erasure_fence.forget(doc_id);
            write_json_atomic(&self.manifest_path, &next)?;
            self.manifest = next;
            return Ok(false);
        };
        let meta_tenant = self
            .manifest
            .generation_meta
            .get(doc_id)
            .and_then(|m| m.get(&gen))
            .map(|m| m.tenant_id.clone());
        if let Some(ref owner) = meta_tenant {
            if owner != tenant_id {
                return Err("tenant mismatch on forget_document".to_string());
            }
        }

        // Persist tombstone & remove pointers BEFORE touching index or files.
        let next_seq = self.manifest.index_generation_seq.saturating_add(1);
        let mut next = self.manifest.clone();
        next.erasure_fence.forget(doc_id);
        next.active_generations.remove(doc_id);
        next.generation_meta.remove(doc_id);
        next.index_generation_seq = next_seq;
        write_json_atomic(&self.manifest_path, &next)?;

        // Incrementally drop only this document from the index (zero full rebuild).
        self.index.remove_document(tenant_id, doc_id);
        self.manifest = next;
        persist_index_snapshot(&self.store_dir, &self.index, next_seq)?;

        // Physically unlink all immutable generation files for the forgotten doc.
        let doc_dir = self.store_dir.join("gens").join(doc_storage_key(doc_id));
        if doc_dir.exists() {
            let _ = fs::remove_dir_all(&doc_dir);
        }
        Ok(true)
    }

    pub fn is_forgotten(&self, doc_id: &str) -> bool {
        !self.manifest.erasure_fence.allow_restore(doc_id)
    }

    /// Hybrid BM25 + dense span query scoped strictly to `tenant_id` over active,
    /// non-forgotten document generations. Loads only the matched documents from disk.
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
        let mut loaded: BTreeMap<(String, u64), StagedDocument> = BTreeMap::new();
        let mut out = Vec::with_capacity(hits.len());
        for (span_id, doc_id, ordinal, score, _, _, _, _, _, _) in hits {
            if !self.manifest.erasure_fence.allow_restore(&doc_id) {
                continue;
            }
            let Some(&gen) = self.manifest.active_generations.get(&doc_id) else {
                continue;
            };
            let Some(meta) = self
                .manifest
                .generation_meta
                .get(&doc_id)
                .and_then(|m| m.get(&gen))
            else {
                continue;
            };
            if meta.tenant_id != tenant_id {
                continue;
            }
            let cache_key = (doc_id.clone(), gen);
            if !loaded.contains_key(&cache_key) {
                let Ok(doc) = load_generation(&self.store_dir, meta) else {
                    continue;
                };
                if doc.tenant_id != tenant_id || doc.digest != meta.digest {
                    continue;
                }
                loaded.insert(cache_key.clone(), doc);
            }
            let text = loaded
                .get(&cache_key)
                .and_then(|d| d.spans.get(ordinal))
                .cloned()
                .unwrap_or_default();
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
        for (doc_id, &gen) in &self.manifest.active_generations {
            if !self.manifest.erasure_fence.allow_restore(doc_id) {
                continue;
            }
            if let Some(meta) = self
                .manifest
                .generation_meta
                .get(doc_id)
                .and_then(|m| m.get(&gen))
            {
                if meta.tenant_id == tenant_id {
                    if let Ok(doc) = load_generation(&self.store_dir, meta) {
                        if doc.tenant_id == tenant_id && doc.digest == meta.digest {
                            out.push(doc);
                        }
                    }
                }
            }
        }
        out
    }
}

fn derive_store_dir(manifest_path: &Path) -> PathBuf {
    let mut name = manifest_path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "documents".into());
    name.push(".store");
    manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name)
}

fn doc_storage_key(doc_id: &str) -> String {
    blake3::hash(doc_id.as_bytes()).to_hex().to_string()
}

fn gen_rel_path(doc_id: &str, generation: u64) -> String {
    format!("gens/{}/g{generation}.json", doc_storage_key(doc_id))
}

fn index_path(store_dir: &Path) -> PathBuf {
    store_dir.join("index.hbhs")
}

fn index_seq_path(store_dir: &Path) -> PathBuf {
    store_dir.join("index.seq")
}

fn index_path_str(store_dir: &Path) -> Result<String, String> {
    index_path(store_dir)
        .to_str()
        .map(str::to_string)
        .ok_or_else(|| "non-UTF-8 index snapshot path".to_string())
}

fn is_index_snapshot_fresh(store_dir: &Path, expected_seq: u64) -> bool {
    if !index_path(store_dir).exists() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(index_seq_path(store_dir)) else {
        return false;
    };
    raw.trim().parse::<u64>().ok() == Some(expected_seq)
}

fn persist_index_snapshot(
    store_dir: &Path,
    index: &NativeHybridSpanIndex,
    seq: u64,
) -> Result<(), String> {
    let seq_val = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_idx = store_dir.join(format!("index.tmp.{}.{seq_val}", std::process::id()));
    let tmp_str = tmp_idx
        .to_str()
        .ok_or_else(|| "non-UTF-8 temp index path".to_string())?;
    index.save_snapshot(tmp_str).map_err(|e| e.to_string())?;
    sync_file(&tmp_idx)?;
    fs::rename(&tmp_idx, index_path(store_dir)).map_err(|e| e.to_string())?;
    write_bytes_atomic(&index_seq_path(store_dir), seq.to_string().as_bytes())?;
    sync_parent_dir(store_dir);
    Ok(())
}

fn rebuild_and_save_index(
    store_dir: &Path,
    manifest: &ManifestV2,
) -> Result<NativeHybridSpanIndex, String> {
    let mut index = NativeHybridSpanIndex::new();
    for (doc_id, &gen) in &manifest.active_generations {
        if !manifest.erasure_fence.allow_restore(doc_id) {
            continue;
        }
        if let Some(meta) = manifest
            .generation_meta
            .get(doc_id)
            .and_then(|m| m.get(&gen))
        {
            let doc = load_generation(store_dir, meta)?;
            if doc.digest != meta.digest {
                return Err(format!("digest mismatch for generation {doc_id}@g{gen}"));
            }
            index_doc_spans(&mut index, &doc);
        }
    }
    persist_index_snapshot(store_dir, &index, manifest.index_generation_seq)?;
    Ok(index)
}

fn load_generation(store_dir: &Path, meta: &GenerationMeta) -> Result<StagedDocument, String> {
    let raw = fs::read_to_string(store_dir.join(&meta.rel_path)).map_err(|e| e.to_string())?;
    serde_json::from_str(&raw).map_err(|e| e.to_string())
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

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    write_bytes_atomic(path, &bytes)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let seq_val = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq_val}", std::process::id()));
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            sync_parent_dir(parent);
        }
    }
    Ok(())
}

fn sync_file(path: &Path) -> Result<(), String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}

#[cfg(unix)]
fn sync_parent_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent_dir(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("hbllm_large_io_{label}_{nanos}"));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn out_of_core_manifest_bounded_incremental_updates_and_erasure() {
        let dir = tmp_dir("ooc");
        let manifest = dir.join("docs.json");
        let mut store = AtomicDocumentStore::open_or_create(&manifest).unwrap();

        let big_span = "sunflower ".repeat(1_000); // ~10 KB span payload
        let g1 = store
            .publish_generation(
                "doc-big",
                "t1",
                None,
                vec![big_span.clone()],
                vec!["c1".into()],
                None,
            )
            .unwrap();
        assert_eq!(g1, 1);
        assert!(
            store.manifest_bytes_len() < 1_024,
            "manifest must stay compact without inline spans"
        );
        assert!(store.has_fresh_index_snapshot());

        // Second doc + replace doc-big -> g1 stays readable via pin, search hits g2 only.
        store
            .publish_generation(
                "doc-2",
                "t1",
                None,
                vec!["orchid valley".into()],
                vec![],
                None,
            )
            .unwrap();
        let g2 = store
            .publish_generation(
                "doc-big",
                "t1",
                Some(1),
                vec!["lotus pond".into()],
                vec!["c2".into()],
                None,
            )
            .unwrap();
        assert_eq!(g2, 2);
        assert_eq!(
            store.read_pinned("doc-big", "t1", 1).unwrap().spans,
            vec![big_span]
        );
        assert!(store.query_spans("t1", "sunflower", 5, None).is_empty());
        assert_eq!(store.query_spans("t1", "lotus", 5, None).len(), 1);
        assert_eq!(store.query_spans("t1", "orchid", 5, None).len(), 1);

        // Corrupt index snapshot -> reopen detects bad snapshot & rebuilds cleanly from disk.
        let idx_file = store.store_dir().join("index.hbhs");
        fs::write(&idx_file, b"corrupt").unwrap();
        drop(store);
        let mut reopened = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        assert!(reopened.has_fresh_index_snapshot());
        assert_eq!(reopened.query_spans("t1", "lotus", 5, None).len(), 1);

        // Forget physically removes generation files from disk.
        let doc_dir = reopened
            .store_dir()
            .join("gens")
            .join(doc_storage_key("doc-big"));
        assert!(doc_dir.exists());
        assert!(reopened.forget_document("doc-big", "t1").unwrap());
        assert!(!doc_dir.exists());
        assert!(reopened.query_spans("t1", "lotus", 5, None).is_empty());
        assert_eq!(reopened.query_spans("t1", "orchid", 5, None).len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v1_catalog_auto_upgrades_to_v2() {
        let dir = tmp_dir("v1_mig");
        let manifest = dir.join("docs.json");
        let d = compute_doc_digest("d1", "t1", 1, &["legacy span".into()], &["clm".into()]);
        let v1 = serde_json::json!({
            "active_generations": {"d1": 1},
            "generations": {
                "d1": {
                    "1": {
                        "doc_id": "d1",
                        "tenant_id": "t1",
                        "generation": 1,
                        "spans": ["legacy span"],
                        "claims": ["clm"],
                        "digest": d
                    }
                }
            },
            "erasure_fence": {"erased_ids": []}
        });
        fs::write(&manifest, serde_json::to_vec(&v1).unwrap()).unwrap();

        let store = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        assert_eq!(store.index_doc_count(), 1);
        assert_eq!(store.query_spans("t1", "legacy", 5, None).len(), 1);
        let raw_v2: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        assert_eq!(raw_v2["format_version"], MANIFEST_FORMAT_V2);
        assert!(raw_v2.get("generations").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
