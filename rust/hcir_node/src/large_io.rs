//! M5/R4 tenant-isolated, incremental out-of-core atomic document publication,
//! reader generation pinning, and durable forget tombstones (`G03`, `G15`, `G25`, `G28`).
//!
//! Storage layout next to manifest `path` (e.g. `docs.json`):
//! - `path`: compact v3 JSON manifest (`format_version: 3`, `active_generations`,
//!   `generation_meta`, `erasure_fence`, `index_generation_seq`) keyed strictly by
//!   length-prefixed `scoped_doc_key(tenant_id, doc_id)` so identical local `doc_id`s
//!   across distinct tenants NEVER collide on pointers, files, or tombstones.
//! - `<path>.store/gens/<blake3(scoped_key)>/g<gen>.json`: immutable per-generation files
//!   written and fsynced privately before any manifest pointer swap.
//! - `<path>.store/index.<seq>.hbhs`: compressed binary `NativeHybridSpanIndex` snapshot
//!   written and fsynced BEFORE the manifest pointer swap (previous sequence stays intact
//!   until the manifest rename succeeds; single-doc index rollback on any write failure).
//!
//! Legacy v1 (inline) and v2 (bare `doc_id`) manifests auto-upgrade to v3 on open.
//! Production callers obtain narrow zero-`tenant_id` ports via:
//! - [`AtomicDocumentStore::scoped`] (`&WorkspaceHandle`) -> [`ScopedDocumentPort`]
//! - [`AtomicDocumentStore::read_scoped`] (`&ReadView`) -> [`ScopedDocumentReader`]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hbllm_hcir_kernel::{ErasureFence, ReadView, WorkspaceHandle};
use hbllm_semantic_search::NativeHybridSpanIndex;
use serde::{Deserialize, Serialize};

const MANIFEST_FORMAT_V2: u32 = 2;
const MANIFEST_FORMAT_V3: u32 = 3;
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
struct ManifestV3 {
    format_version: u32,
    /// `scoped_doc_key(tenant_id, doc_id) -> active generation`
    active_generations: BTreeMap<String, u64>,
    /// `scoped_doc_key(tenant_id, doc_id) -> generation -> metadata`
    generation_meta: BTreeMap<String, BTreeMap<u64, GenerationMeta>>,
    /// Tenant-scoped erasure fence keyed strictly by `scoped_doc_key(tenant_id, doc_id)`.
    erasure_fence: ErasureFence,
    /// Diagnostic-only index for legacy single-arg `AtomicDocumentStore::is_forgotten(doc_id)`.
    /// NEVER used to block publish/pin/query for another tenant (`G15`).
    #[serde(default)]
    forgotten_doc_ids_any_tenant: BTreeSet<String>,
    index_generation_seq: u64,
    #[serde(default)]
    store_revision: u64,
    #[serde(default)]
    sealed: bool,
    #[serde(default)]
    manifest_digest: String,
    #[serde(default)]
    quarantined_legacy: BTreeMap<String, Vec<StagedDocument>>,
}

/// Explicit trusted ownership mapping for upgrading legacy tenant-keyed V1/V2
/// documents into canonical full-partition scopes (Changeset 2).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MigrationOwnershipMap {
    /// Maps `scoped_doc_key(legacy_tenant_id, doc_id)` (or fallback `doc_id`) -> canonical partition ID.
    pub owners: BTreeMap<String, String>,
}

/// Non-mutating or completed report emitted by legacy document upgrade routines.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UpgradeReport {
    pub source_format: String,
    pub dry_run: bool,
    pub migrated_docs: usize,
    pub quarantined_docs: usize,
    pub forgotten_fences_preserved: usize,
    pub backup_path: Option<String>,
}

impl ManifestV3 {
    fn compute_digest(&self) -> String {
        let mut copy = self.clone();
        copy.manifest_digest = String::new();
        let bytes = serde_json::to_vec(&copy).unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
    }

    fn verify_digest(&self) -> Result<(), String> {
        if self.sealed {
            if self.manifest_digest.is_empty() {
                return Err(
                    "sealed ManifestV3 missing required manifest_digest (fail closed)".to_string(),
                );
            }
            let expected = self.compute_digest();
            if self.manifest_digest != expected {
                return Err(format!(
                    "manifest integrity check failed: expected {expected}, got {}",
                    self.manifest_digest
                ));
            }
            return Ok(());
        }
        // Historical unsealed V3: still reject tampered non-empty digests.
        if !self.manifest_digest.is_empty() {
            let expected = self.compute_digest();
            if self.manifest_digest != expected {
                return Err(format!(
                    "unsealed manifest integrity check failed: expected {expected}, got {}",
                    self.manifest_digest
                ));
            }
        }
        Ok(())
    }

    fn seal_digest(&mut self) {
        self.sealed = true;
        self.manifest_digest = self.compute_digest();
    }
}

impl Default for ManifestV3 {
    fn default() -> Self {
        Self {
            format_version: MANIFEST_FORMAT_V3,
            active_generations: BTreeMap::new(),
            generation_meta: BTreeMap::new(),
            erasure_fence: ErasureFence::default(),
            forgotten_doc_ids_any_tenant: BTreeSet::new(),
            index_generation_seq: 0,
            store_revision: 0,
            sealed: false,
            manifest_digest: String::new(),
            quarantined_legacy: BTreeMap::new(),
        }
    }
}

/// Exact historical `221a2c50` V3 manifest layout (lacks `store_revision`, `sealed`,
/// and `quarantined_legacy`). Decoded strictly to verify its ORIGINAL digest before upgrading.
#[derive(Clone, Debug, Deserialize)]
struct LegacyManifestV3_221a2c50 {
    format_version: u32,
    active_generations: BTreeMap<String, u64>,
    generation_meta: BTreeMap<String, BTreeMap<u64, GenerationMeta>>,
    erasure_fence: ErasureFence,
    #[serde(default)]
    forgotten_doc_ids_any_tenant: BTreeSet<String>,
    index_generation_seq: u64,
    #[serde(default)]
    manifest_digest: String,
}

impl LegacyManifestV3_221a2c50 {
    fn compute_digest(&self) -> String {
        #[derive(Serialize)]
        struct Canonical<'a> {
            format_version: u32,
            active_generations: &'a BTreeMap<String, u64>,
            generation_meta: &'a BTreeMap<String, BTreeMap<u64, GenerationMeta>>,
            erasure_fence: &'a ErasureFence,
            forgotten_doc_ids_any_tenant: &'a BTreeSet<String>,
            index_generation_seq: u64,
            manifest_digest: &'a str,
        }
        let body = Canonical {
            format_version: self.format_version,
            active_generations: &self.active_generations,
            generation_meta: &self.generation_meta,
            erasure_fence: &self.erasure_fence,
            forgotten_doc_ids_any_tenant: &self.forgotten_doc_ids_any_tenant,
            index_generation_seq: self.index_generation_seq,
            manifest_digest: "",
        };
        let bytes = serde_json::to_vec(&body).unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
    }

    fn verify_original_digest(&self) -> Result<(), String> {
        if !self.manifest_digest.is_empty() {
            let expected = self.compute_digest();
            if self.manifest_digest != expected {
                return Err(format!(
                    "historical 221a2c50 V3 manifest integrity check failed: expected {expected}, got {}",
                    self.manifest_digest
                ));
            }
        }
        Ok(())
    }
}

/// Legacy v2 manifest decoded ONLY for automatic migration to v3.
#[derive(Clone, Debug, Deserialize)]
struct LegacyManifestV2 {
    active_generations: BTreeMap<String, u64>,
    generation_meta: BTreeMap<String, BTreeMap<u64, GenerationMeta>>,
    erasure_fence: ErasureFence,
}

/// Legacy v1 single-file catalog decoded ONLY for automatic migration to v3.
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

/// Unambiguous, injective tenant-scoped key preventing cross-tenant `doc_id` collisions.
pub fn scoped_doc_key(tenant_id: &str, doc_id: &str) -> String {
    format!("{}:{}:{}", tenant_id.len(), tenant_id, doc_id)
}

/// Length-prefixed canonical BLAKE3 digest over ordered document spans and claims (`S2`).
pub fn compute_canonical_span_digest(spans: &[String], claims: &[String]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(&(spans.len() as u64).to_le_bytes());
    for s in spans {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update(&(claims.len() as u64).to_le_bytes());
    for c in claims {
        h.update(&(c.len() as u64).to_le_bytes());
        h.update(c.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Read-only scoped document view bound to a kernel [`ReadView`]'s FULL canonical
/// [`Partition`] (`tenant_id + workspace_id + principal_id`; `B4`).
/// Zero `tenant_id` args; distinct workspaces and principals never share private documents.
pub struct ScopedDocumentReader<'a> {
    store: &'a AtomicDocumentStore,
    scope_id: String,
}

impl<'a> ScopedDocumentReader<'a> {
    pub fn pin_active(&self, doc_id: &str) -> Option<PinnedRead> {
        self.store.pin_active(doc_id, &self.scope_id)
    }

    pub fn active_generation(&self, doc_id: &str) -> Option<u64> {
        let skey = scoped_doc_key(&self.scope_id, doc_id);
        let live = self.store.refresh_and_lock().ok()?;
        if !live.manifest.erasure_fence.allow_restore(&skey) {
            return None;
        }
        live.manifest.active_generations.get(&skey).copied()
    }

    pub fn expected_doc_digest(
        &self,
        doc_id: &str,
        generation: u64,
        spans: &[String],
        claims: &[String],
    ) -> String {
        compute_doc_digest(doc_id, &self.scope_id, generation, spans, claims)
    }

    pub fn read_pinned(&self, doc_id: &str, generation: u64) -> Option<PinnedRead> {
        self.store.read_pinned(doc_id, &self.scope_id, generation)
    }

    pub fn is_forgotten(&self, doc_id: &str) -> bool {
        let skey = scoped_doc_key(&self.scope_id, doc_id);
        let Ok(live) = self.store.refresh_and_lock() else {
            // Fail closed on corrupt/unavailable manifest: never claim an unverified doc is live.
            return true;
        };
        !live.manifest.erasure_fence.allow_restore(&skey)
    }

    pub fn query_spans(
        &self,
        query_text: &str,
        top_k: usize,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<SpanSearchHit> {
        self.store
            .query_spans(&self.scope_id, query_text, top_k, doc_ids)
    }

    pub fn list_docs(&self) -> Vec<StagedDocument> {
        self.store.list_tenant_docs(&self.scope_id)
    }

    pub fn doc_count(&self) -> usize {
        let Ok(live) = self.store.refresh_and_lock() else {
            return 0;
        };
        let prefix = format!("{}:{}:", self.scope_id.len(), self.scope_id);
        live.manifest
            .active_generations
            .keys()
            .filter(|skey| {
                skey.starts_with(&prefix) && live.manifest.erasure_fence.allow_restore(skey)
            })
            .count()
    }
}

/// Read/write scoped document port bound to a kernel [`WorkspaceHandle`]'s FULL canonical
/// [`Partition`] (`tenant_id + workspace_id + principal_id`; `B4`).
pub struct ScopedDocumentPort<'a> {
    store: &'a mut AtomicDocumentStore,
    scope_id: String,
}

impl<'a> ScopedDocumentPort<'a> {
    pub fn publish(
        &mut self,
        doc_id: &str,
        expected_active_gen: Option<u64>,
        spans: Vec<String>,
        claims: Vec<String>,
        inject_fault: Option<PublishFaultPoint>,
    ) -> Result<u64, String> {
        self.store.publish_generation(
            doc_id,
            &self.scope_id,
            expected_active_gen,
            spans,
            claims,
            inject_fault,
        )
    }

    pub fn forget(&mut self, doc_id: &str) -> Result<bool, String> {
        self.store.forget_document(doc_id, &self.scope_id)
    }

    pub fn pin_active(&self, doc_id: &str) -> Option<PinnedRead> {
        self.store.pin_active(doc_id, &self.scope_id)
    }

    pub fn active_generation(&self, doc_id: &str) -> Option<u64> {
        let skey = scoped_doc_key(&self.scope_id, doc_id);
        let live = self.store.refresh_and_lock().ok()?;
        if !live.manifest.erasure_fence.allow_restore(&skey) {
            return None;
        }
        live.manifest.active_generations.get(&skey).copied()
    }

    pub fn expected_doc_digest(
        &self,
        doc_id: &str,
        generation: u64,
        spans: &[String],
        claims: &[String],
    ) -> String {
        compute_doc_digest(doc_id, &self.scope_id, generation, spans, claims)
    }

    pub fn read_pinned(&self, doc_id: &str, generation: u64) -> Option<PinnedRead> {
        self.store.read_pinned(doc_id, &self.scope_id, generation)
    }

    pub fn is_forgotten(&self, doc_id: &str) -> bool {
        let skey = scoped_doc_key(&self.scope_id, doc_id);
        let Ok(live) = self.store.refresh_and_lock() else {
            return true;
        };
        !live.manifest.erasure_fence.allow_restore(&skey)
    }

    pub fn query_spans(
        &self,
        query_text: &str,
        top_k: usize,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<SpanSearchHit> {
        self.store
            .query_spans(&self.scope_id, query_text, top_k, doc_ids)
    }

    pub fn list_docs(&self) -> Vec<StagedDocument> {
        self.store.list_tenant_docs(&self.scope_id)
    }
}

/// Out-of-core atomic LargeIO document publisher backed by `NativeHybridSpanIndex` + `ErasureFence`.
struct AtomicDocLiveState {
    manifest: ManifestV3,
    index: NativeHybridSpanIndex,
    has_persisted_file: bool,
}

pub struct AtomicDocumentStore {
    manifest_path: PathBuf,
    store_dir: PathBuf,
    live: std::sync::Mutex<AtomicDocLiveState>,
}

impl AtomicDocumentStore {
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Self, String> {
        Self::open_internal(path, None)
    }

    /// Non-mutating dry-run analyzing a legacy V1/V2/unsealed-V3 manifest against an
    /// explicit trusted [`MigrationOwnershipMap`] without writing any files.
    pub fn dry_run_upgrade(
        path: impl Into<PathBuf>,
        ownership: &MigrationOwnershipMap,
    ) -> Result<UpgradeReport, String> {
        let manifest_path = path.into();
        let store_dir = derive_store_dir(&manifest_path);
        if !manifest_path.exists() {
            return Ok(UpgradeReport {
                source_format: "absent".into(),
                dry_run: true,
                migrated_docs: 0,
                quarantined_docs: 0,
                forgotten_fences_preserved: 0,
                backup_path: None,
            });
        }
        let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        match val.get("format_version") {
            Some(v) if v.as_u64() == Some(u64::from(MANIFEST_FORMAT_V3)) => {
                if val.get("sealed").is_some() {
                    let m: ManifestV3 = serde_json::from_value(val).map_err(|e| e.to_string())?;
                    m.verify_digest()?;
                    Ok(UpgradeReport {
                        source_format: if m.sealed { "v3_sealed" } else { "v3_unsealed" }.into(),
                        dry_run: true,
                        migrated_docs: m.active_generations.len(),
                        quarantined_docs: m.quarantined_legacy.len(),
                        forgotten_fences_preserved: m.forgotten_doc_ids_any_tenant.len(),
                        backup_path: None,
                    })
                } else {
                    let leg: LegacyManifestV3_221a2c50 =
                        serde_json::from_value(val).map_err(|e| e.to_string())?;
                    leg.verify_original_digest()?;
                    Ok(UpgradeReport {
                        source_format: if leg.manifest_digest.is_empty() {
                            "v3_unsealed_undigested"
                        } else {
                            "v3_221a2c50_digested"
                        }
                        .into(),
                        dry_run: true,
                        migrated_docs: leg.active_generations.len(),
                        quarantined_docs: 0,
                        forgotten_fences_preserved: leg.forgotten_doc_ids_any_tenant.len(),
                        backup_path: None,
                    })
                }
            }
            Some(v) if v.as_u64() == Some(u64::from(MANIFEST_FORMAT_V2)) => {
                let legacy: LegacyManifestV2 =
                    serde_json::from_value(val).map_err(|e| e.to_string())?;
                let (m, mig, quar) = plan_v2_to_v3(&store_dir, legacy, Some(ownership), true)?;
                Ok(UpgradeReport {
                    source_format: "v2".into(),
                    dry_run: true,
                    migrated_docs: mig,
                    quarantined_docs: quar,
                    forgotten_fences_preserved: m.forgotten_doc_ids_any_tenant.len(),
                    backup_path: None,
                })
            }
            None => {
                if !val.get("generations").is_some_and(|g| g.is_object())
                    || !val.get("active_generations").is_some_and(|g| g.is_object())
                {
                    return Err(
                        "unknown manifest format (missing format_version and v1 keys)".into(),
                    );
                }
                let legacy: LegacyCatalogV1 =
                    serde_json::from_value(val).map_err(|e| e.to_string())?;
                let (m, mig, quar) = plan_v1_to_v3(&store_dir, legacy, Some(ownership), true)?;
                Ok(UpgradeReport {
                    source_format: "v1".into(),
                    dry_run: true,
                    migrated_docs: mig,
                    quarantined_docs: quar,
                    forgotten_fences_preserved: m.forgotten_doc_ids_any_tenant.len(),
                    backup_path: None,
                })
            }
            Some(other) => Err(format!("unsupported manifest format_version: {other}")),
        }
    }

    /// Upgrade a legacy V1/V2/unsealed-V3 manifest using explicit ownership evidence,
    /// quarantining ambiguous docs instead of assigning them to the first opener,
    /// and backing up the original manifest to `<manifest>.bak` before replacement.
    pub fn open_or_upgrade_with_ownership(
        path: impl Into<PathBuf>,
        ownership: &MigrationOwnershipMap,
    ) -> Result<(Self, UpgradeReport), String> {
        let manifest_path = path.into();
        let report = Self::dry_run_upgrade(&manifest_path, ownership)?;
        let bak_path = backup_manifest_path(&manifest_path);
        let store = Self::open_internal(&manifest_path, Some(ownership))?;
        let mut final_report = report;
        final_report.dry_run = false;
        if bak_path.exists() {
            final_report.backup_path = Some(bak_path.display().to_string());
        }
        Ok((store, final_report))
    }

    /// Roll back a manifest upgrade from `<manifest>.bak` atomically (Changeset 2 / R02).
    /// Refuses rollback if the current manifest contains erasure tombstones absent from
    /// the backup, or newer post-upgrade generations that would be silently lost.
    pub fn rollback_upgrade(path: impl Into<PathBuf>) -> Result<(), String> {
        let manifest_path = path.into();
        let _lock = hbllm_hcir_kernel::acquire_file_lock(&manifest_path)
            .map_err(|e| format!("lock manifest: {e:?}"))?;
        let bak = backup_manifest_path(&manifest_path);
        if !bak.exists() {
            return Err("no manifest backup found for rollback".into());
        }
        let bak_bytes = fs::read(&bak).map_err(|e| e.to_string())?;
        if manifest_path.exists() {
            let cur_raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
            if let Ok(cur_m) = serde_json::from_str::<ManifestV3>(&cur_raw) {
                let bak_val: serde_json::Value =
                    serde_json::from_slice(&bak_bytes).unwrap_or(serde_json::Value::Null);
                let bak_erased: BTreeSet<String> = bak_val
                    .get("erasure_fence")
                    .and_then(|ef| ef.get("erased_ids"))
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let cur_erased: BTreeSet<String> = serde_json::to_value(&cur_m.erasure_fence)
                    .ok()
                    .and_then(|v| {
                        v.get("erased_ids").and_then(|a| a.as_array()).map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        })
                    })
                    .unwrap_or_default();
                if cur_erased.iter().any(|id| !bak_erased.contains(id)) {
                    return Err(
                        "refusing rollback: stale backup would revive post-upgrade erasure tombstones"
                            .into(),
                    );
                }
                let bak_rev = bak_val
                    .get("store_revision")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                if cur_m.store_revision > bak_rev.saturating_add(1) {
                    return Err(format!(
                        "refusing rollback: post-upgrade commits exist (current rev {} > backup rev {bak_rev} + 1)",
                        cur_m.store_revision
                    ));
                }
            }
        }
        write_bytes_atomic(&manifest_path, &bak_bytes)
    }

    pub fn quarantined_legacy_count(&self) -> usize {
        let live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        live.manifest.quarantined_legacy.len()
    }

    pub fn store_revision(&self) -> u64 {
        self.refresh_and_lock()
            .map(|live| live.manifest.store_revision)
            .unwrap_or(0)
    }

    fn open_internal(
        path: impl Into<PathBuf>,
        ownership: Option<&MigrationOwnershipMap>,
    ) -> Result<Self, String> {
        let manifest_path = path.into();
        let store_dir = derive_store_dir(&manifest_path);
        fs::create_dir_all(store_dir.join("gens")).map_err(|e| e.to_string())?;
        let _lock = hbllm_hcir_kernel::acquire_file_lock(&manifest_path)
            .map_err(|e| format!("lock manifest: {e:?}"))?;

        let (manifest, migrated) = if manifest_path.exists() {
            let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
            let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            match val.get("format_version") {
                Some(v) if v.as_u64() == Some(u64::from(MANIFEST_FORMAT_V3)) => {
                    if val.get("sealed").is_some() {
                        let m: ManifestV3 =
                            serde_json::from_value(val).map_err(|e| e.to_string())?;
                        m.verify_digest()?;
                        if !m.sealed {
                            return Err(
                                "unsealed ManifestV3 with explicit sealed=false rejected; use explicit migration"
                                    .into(),
                            );
                        }
                        (m, false)
                    } else {
                        // Exact historical 221a2c50 unsealed V3 decode + original digest verification!
                        let leg: LegacyManifestV3_221a2c50 =
                            serde_json::from_value(val).map_err(|e| e.to_string())?;
                        leg.verify_original_digest()?;
                        for (skey, &gen) in &leg.active_generations {
                            if !leg.erasure_fence.allow_restore(skey) {
                                continue;
                            }
                            let meta = leg
                                .generation_meta
                                .get(skey)
                                .and_then(|g| g.get(&gen))
                                .ok_or_else(|| {
                                    format!("missing generation meta for {skey}@g{gen}")
                                })?;
                            let _ =
                                load_generation_verified(&store_dir, meta, &meta.tenant_id, gen)?;
                        }
                        write_bytes_atomic(&backup_manifest_path(&manifest_path), raw.as_bytes())?;
                        let mut m = ManifestV3 {
                            format_version: MANIFEST_FORMAT_V3,
                            active_generations: leg.active_generations,
                            generation_meta: leg.generation_meta,
                            erasure_fence: leg.erasure_fence,
                            forgotten_doc_ids_any_tenant: leg.forgotten_doc_ids_any_tenant,
                            index_generation_seq: leg.index_generation_seq,
                            store_revision: 1,
                            sealed: true,
                            manifest_digest: String::new(),
                            quarantined_legacy: BTreeMap::new(),
                        };
                        m.seal_digest();
                        write_json_atomic(&manifest_path, &m)?;
                        (m, true)
                    }
                }
                Some(v) if v.as_u64() == Some(u64::from(MANIFEST_FORMAT_V2)) => {
                    let legacy: LegacyManifestV2 =
                        serde_json::from_value(val).map_err(|e| e.to_string())?;
                    write_bytes_atomic(&backup_manifest_path(&manifest_path), raw.as_bytes())?;
                    let (mut m, _mig, _quar) = plan_v2_to_v3(&store_dir, legacy, ownership, false)?;
                    m.store_revision = 1;
                    m.seal_digest();
                    write_json_atomic(&manifest_path, &m)?;
                    (m, true)
                }
                None => {
                    if !val.get("generations").is_some_and(|g| g.is_object())
                        || !val.get("active_generations").is_some_and(|g| g.is_object())
                    {
                        return Err(
                            "unknown manifest format (missing format_version and v1 keys)".into(),
                        );
                    }
                    let legacy: LegacyCatalogV1 =
                        serde_json::from_value(val).map_err(|e| e.to_string())?;
                    write_bytes_atomic(&backup_manifest_path(&manifest_path), raw.as_bytes())?;
                    let (mut m, _mig, _quar) = plan_v1_to_v3(&store_dir, legacy, ownership, false)?;
                    m.store_revision = 1;
                    m.seal_digest();
                    write_json_atomic(&manifest_path, &m)?;
                    (m, true)
                }
                Some(other) => {
                    return Err(format!("unsupported manifest format_version: {other}"));
                }
            }
        } else {
            (ManifestV3::default(), false)
        };

        let index_file = index_seq_file(&store_dir, manifest.index_generation_seq);
        let index = if !migrated && index_file.exists() {
            match NativeHybridSpanIndex::load_from_snapshot(path_to_str(&index_file)?) {
                Ok(idx) => idx,
                Err(_) => rebuild_and_save_index(&store_dir, &manifest)?,
            }
        } else {
            rebuild_and_save_index(&store_dir, &manifest)?
        };

        let has_persisted_file = manifest_path.exists();
        Ok(Self {
            manifest_path,
            store_dir,
            live: std::sync::Mutex::new(AtomicDocLiveState {
                manifest,
                index,
                has_persisted_file,
            }),
        })
    }

    fn reload_if_disk_newer_under_os_lock(
        &self,
        live: &mut AtomicDocLiveState,
    ) -> Result<(), String> {
        if !self.manifest_path.exists() {
            if live.has_persisted_file {
                return Err(format!(
                    "manifest file vanished after persistence: {}",
                    self.manifest_path.display()
                ));
            }
            return Ok(());
        }
        let raw = fs::read_to_string(&self.manifest_path).map_err(|e| e.to_string())?;
        let disk_m: ManifestV3 = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        disk_m.verify_digest()?;
        live.has_persisted_file = true;
        if disk_m.store_revision == live.manifest.store_revision
            && disk_m.manifest_digest != live.manifest.manifest_digest
            && !live.manifest.manifest_digest.is_empty()
        {
            return Err("equal store_revision with divergent manifest_digest".into());
        }
        if disk_m.store_revision > live.manifest.store_revision
            || disk_m.manifest_digest != live.manifest.manifest_digest
        {
            let idx_file = index_seq_file(&self.store_dir, disk_m.index_generation_seq);
            let idx = if idx_file.exists() {
                NativeHybridSpanIndex::load_from_snapshot(path_to_str(&idx_file)?)
                    .map_err(|e| format!("failed to load newer index: {e}"))?
            } else {
                rebuild_and_save_index(&self.store_dir, &disk_m)?
            };
            live.manifest = disk_m;
            live.index = idx;
        }
        Ok(())
    }

    fn refresh_and_lock(&self) -> Result<std::sync::MutexGuard<'_, AtomicDocLiveState>, String> {
        let _os_lock = hbllm_hcir_kernel::acquire_file_lock(&self.manifest_path)
            .map_err(|e| format!("lock manifest: {e:?}"))?;
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_if_disk_newer_under_os_lock(&mut live)?;
        Ok(live)
    }

    /// Explicitly refresh manifest and hybrid index from disk (fails closed on corruption/removal).
    pub fn refresh_from_disk(&self) -> Result<u64, String> {
        let live = self.refresh_and_lock()?;
        Ok(live.manifest.store_revision)
    }

    /// Obtain a zero-`tenant_id` read-only view bound to a verified kernel [`ReadView`]'s
    /// FULL canonical [`Partition`] (`tenant_id + workspace_id + principal_id`; `B4`).
    pub fn read_scoped<'a>(&'a self, view: &'a ReadView) -> ScopedDocumentReader<'a> {
        ScopedDocumentReader {
            store: self,
            scope_id: view.partition().canonical_id(),
        }
    }

    /// Obtain a zero-`tenant_id` read/write port bound to a verified kernel [`WorkspaceHandle`]'s
    /// FULL canonical [`Partition`] (`tenant_id + workspace_id + principal_id`; `B4`).
    pub fn scoped<'a>(&'a mut self, ws: &'a WorkspaceHandle) -> ScopedDocumentPort<'a> {
        ScopedDocumentPort {
            store: self,
            scope_id: ws.partition().canonical_id(),
        }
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
        let live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        index_seq_file(&self.store_dir, live.manifest.index_generation_seq).exists()
    }

    pub fn index_doc_count(&self) -> usize {
        let Ok(live) = self.refresh_and_lock() else {
            return 0;
        };
        live.manifest
            .active_generations
            .keys()
            .filter(|skey| live.manifest.erasure_fence.allow_restore(skey))
            .count()
    }

    /// Atomically stage and publish a new immutable document generation (`G03`, `G15`).
    /// Writes and fsyncs `index.<next_seq>.hbhs` BEFORE the manifest pointer swap so crashes
    /// never expose a manifest pointing to a missing/stale index; rolls back the single
    /// modified document in `live.index` on any write failure.
    pub fn publish_generation(
        &mut self,
        doc_id: &str,
        tenant_id: &str,
        expected_active_gen: Option<u64>,
        spans: Vec<String>,
        claims: Vec<String>,
        inject_fault: Option<PublishFaultPoint>,
    ) -> Result<u64, String> {
        let _lock = hbllm_hcir_kernel::acquire_file_lock(&self.manifest_path)
            .map_err(|e| format!("lock manifest: {e:?}"))?;
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_if_disk_newer_under_os_lock(&mut live)?;

        let skey = scoped_doc_key(tenant_id, doc_id);
        if !live.manifest.erasure_fence.allow_restore(&skey) {
            return Err(format!(
                "document {doc_id:?} is forgotten (tombstone active)"
            ));
        }
        let current_gen = live.manifest.active_generations.get(&skey).copied();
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
        let rel_path = gen_rel_path(tenant_id, doc_id, next_gen);
        let abs_gen_path = self.store_dir.join(&rel_path);
        write_json_atomic(&abs_gen_path, &staged)?;

        if let Some(fault) = inject_fault {
            let _ = fs::remove_file(&abs_gen_path);
            return Err(format!(
                "injected {fault:?} failure; previous generation preserved"
            ));
        }

        // 2. Stage delta into a PRIVATE candidate index (live `live.index` stays untouched
        //    until durable manifest commit succeeds — zero partial reader visibility; `B4`).
        let prev_seq = live.manifest.index_generation_seq;
        let next_seq = prev_seq.saturating_add(1);
        let mut candidate_index = self.stage_candidate_index(&live.manifest, prev_seq)?;
        candidate_index.remove_document(tenant_id, doc_id);
        index_doc_spans(&mut candidate_index, &staged);
        let next_idx_path = index_seq_file(&self.store_dir, next_seq);
        if let Err(e) =
            persist_index_snapshot_file(&self.store_dir, &candidate_index, &next_idx_path)
        {
            let _ = fs::remove_file(&abs_gen_path);
            return Err(e);
        }

        // 3. Atomically swap sealed compact manifest pointer referencing `next_seq`.
        let mut next_manifest = live.manifest.clone();
        next_manifest
            .generation_meta
            .entry(skey.clone())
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
        next_manifest.active_generations.insert(skey, next_gen);
        next_manifest.index_generation_seq = next_seq;
        next_manifest.store_revision = next_manifest.store_revision.saturating_add(1);
        next_manifest.seal_digest();
        if let Err(err) = write_json_atomic_phased(&self.manifest_path, &next_manifest) {
            match err {
                WriteAtomicErr::BeforeRename(msg) => {
                    let _ = fs::remove_file(&next_idx_path);
                    let _ = fs::remove_file(&abs_gen_path);
                    return Err(msg);
                }
                WriteAtomicErr::AfterRenameDirSync(msg) => {
                    // Rename already committed the new manifest pointing at next_seq/next_gen;
                    // NEVER delete referenced generation/index files. Surface explicit error
                    // so retry/reopen cleanly observes the complete new generation.
                    return Err(format!(
                        "manifest renamed but parent directory sync failed (files preserved for recovery): {msg}"
                    ));
                }
            }
        }

        // 4. Publish into live memory ONLY after durable manifest swap + dir-sync succeeded.
        live.index = candidate_index;
        live.manifest = next_manifest;
        live.has_persisted_file = true;
        if prev_seq != next_seq {
            let _ = fs::remove_file(index_seq_file(&self.store_dir, prev_seq));
        }
        Ok(next_gen)
    }

    fn stage_candidate_index(
        &self,
        manifest: &ManifestV3,
        prev_seq: u64,
    ) -> Result<NativeHybridSpanIndex, String> {
        let prev_path = index_seq_file(&self.store_dir, prev_seq);
        if prev_seq > 0 && prev_path.exists() {
            NativeHybridSpanIndex::load_from_snapshot(path_to_str(&prev_path)?)
                .map_err(|e| format!("failed to load prior index snapshot: {e}"))
        } else {
            let mut rebuilt = NativeHybridSpanIndex::new();
            for (skey, &gen) in &manifest.active_generations {
                if !manifest.erasure_fence.allow_restore(skey) {
                    continue;
                }
                let meta = manifest
                    .generation_meta
                    .get(skey)
                    .and_then(|m| m.get(&gen))
                    .ok_or_else(|| format!("missing generation metadata for {skey}@g{gen}"))?;
                let doc = load_generation_verified(&self.store_dir, meta, &meta.tenant_id, gen)?;
                index_doc_spans(&mut rebuilt, &doc);
            }
            Ok(rebuilt)
        }
    }

    /// Pin a reader to the currently active immutable generation after refreshing from disk
    /// (returns `None` if forgotten, absent, or disk verification fails).
    pub fn pin_active(&self, doc_id: &str, tenant_id: &str) -> Option<PinnedRead> {
        let live = self.refresh_and_lock().ok()?;
        let skey = scoped_doc_key(tenant_id, doc_id);
        if !live.manifest.erasure_fence.allow_restore(&skey) {
            return None;
        }
        let gen = *live.manifest.active_generations.get(&skey)?;
        Self::read_pinned_from_manifest(&self.store_dir, &live.manifest, doc_id, tenant_id, gen)
    }

    /// Read a previously pinned immutable generation directly from disk after refreshing
    /// live erasure fences (never exposes a forgotten document through a stale handle).
    pub fn read_pinned(
        &self,
        doc_id: &str,
        tenant_id: &str,
        generation: u64,
    ) -> Option<PinnedRead> {
        let live = self.refresh_and_lock().ok()?;
        Self::read_pinned_from_manifest(
            &self.store_dir,
            &live.manifest,
            doc_id,
            tenant_id,
            generation,
        )
    }

    fn read_pinned_from_manifest(
        store_dir: &Path,
        manifest: &ManifestV3,
        doc_id: &str,
        tenant_id: &str,
        generation: u64,
    ) -> Option<PinnedRead> {
        let skey = scoped_doc_key(tenant_id, doc_id);
        if !manifest.erasure_fence.allow_restore(&skey) {
            return None;
        }
        let meta = manifest.generation_meta.get(&skey)?.get(&generation)?;
        if meta.tenant_id != tenant_id {
            return None;
        }
        let doc = load_generation_verified(store_dir, meta, tenant_id, generation).ok()?;
        Some(PinnedRead {
            doc_id: doc.doc_id,
            tenant_id: doc.tenant_id,
            generation: doc.generation,
            spans: doc.spans,
            claims: doc.claims,
            digest: doc.digest,
        })
    }

    /// Durably forget `(tenant_id, doc_id)` with a tenant-scoped tombstone & `ErasureFence`
    /// and physically purge ONLY that tenant's generation files from disk (`G15`, `G25`).
    pub fn forget_document(&mut self, doc_id: &str, tenant_id: &str) -> Result<bool, String> {
        let _lock = hbllm_hcir_kernel::acquire_file_lock(&self.manifest_path)
            .map_err(|e| format!("lock manifest: {e:?}"))?;
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_if_disk_newer_under_os_lock(&mut live)?;
        let skey = scoped_doc_key(tenant_id, doc_id);
        let Some(&_gen) = live.manifest.active_generations.get(&skey) else {
            let mut next = live.manifest.clone();
            next.erasure_fence.forget(&skey);
            next.forgotten_doc_ids_any_tenant.insert(doc_id.to_string());
            next.store_revision = next.store_revision.saturating_add(1);
            next.seal_digest();
            write_json_atomic(&self.manifest_path, &next)?;
            live.manifest = next;
            live.has_persisted_file = true;
            return Ok(false);
        };

        // Stage removal in a PRIVATE candidate index BEFORE durable manifest swap (`B4`).
        let prev_seq = live.manifest.index_generation_seq;
        let next_seq = prev_seq.saturating_add(1);
        let mut candidate_index = self.stage_candidate_index(&live.manifest, prev_seq)?;
        candidate_index.remove_document(tenant_id, doc_id);
        let next_idx_path = index_seq_file(&self.store_dir, next_seq);
        persist_index_snapshot_file(&self.store_dir, &candidate_index, &next_idx_path)?;

        let mut next = live.manifest.clone();
        next.erasure_fence.forget(&skey);
        next.forgotten_doc_ids_any_tenant.insert(doc_id.to_string());
        next.active_generations.remove(&skey);
        next.generation_meta.remove(&skey);
        next.index_generation_seq = next_seq;
        next.store_revision = next.store_revision.saturating_add(1);
        next.seal_digest();
        if let Err(err) = write_json_atomic_phased(&self.manifest_path, &next) {
            match err {
                WriteAtomicErr::BeforeRename(msg) => {
                    let _ = fs::remove_file(&next_idx_path);
                    return Err(msg);
                }
                WriteAtomicErr::AfterRenameDirSync(msg) => {
                    return Err(format!(
                        "forget manifest renamed but parent directory sync failed (index preserved for recovery): {msg}"
                    ));
                }
            }
        }
        live.index = candidate_index;
        live.manifest = next;
        live.has_persisted_file = true;
        if prev_seq != next_seq {
            let _ = fs::remove_file(index_seq_file(&self.store_dir, prev_seq));
        }

        // Physically unlink all immutable generation files for this scoped document.
        let doc_dir = self.store_dir.join("gens").join(doc_storage_key(&skey));
        if doc_dir.exists() {
            let _ = fs::remove_dir_all(&doc_dir);
        }
        Ok(true)
    }

    /// Legacy diagnostic check across any tenant. Production callers MUST use
    /// `ScopedDocumentReader::is_forgotten` / `ScopedDocumentPort::is_forgotten`.
    pub fn is_forgotten(&self, doc_id: &str) -> bool {
        let Ok(live) = self.refresh_and_lock() else {
            return true;
        };
        live.manifest.forgotten_doc_ids_any_tenant.contains(doc_id)
    }

    /// Hybrid BM25 + dense span query scoped strictly to `tenant_id` over active,
    /// non-forgotten document generations after refreshing live manifest/erasure state.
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
        let Ok(live) = self.refresh_and_lock() else {
            return Vec::new();
        };
        let hits = live
            .index
            .query(tenant_id, query_text, top_k, None, None, doc_ids);
        let mut loaded: BTreeMap<(String, u64), StagedDocument> = BTreeMap::new();
        let mut out = Vec::with_capacity(hits.len());
        for (span_id, doc_id, ordinal, score, _, _, _, _, _, _) in hits {
            let skey = scoped_doc_key(tenant_id, &doc_id);
            if !live.manifest.erasure_fence.allow_restore(&skey) {
                continue;
            }
            let Some(&gen) = live.manifest.active_generations.get(&skey) else {
                continue;
            };
            let Some(meta) = live
                .manifest
                .generation_meta
                .get(&skey)
                .and_then(|m| m.get(&gen))
            else {
                continue;
            };
            if meta.tenant_id != tenant_id {
                continue;
            }
            let cache_key = (skey.clone(), gen);
            if !loaded.contains_key(&cache_key) {
                let Ok(doc) = load_generation_verified(&self.store_dir, meta, tenant_id, gen)
                else {
                    continue;
                };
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
        let Ok(live) = self.refresh_and_lock() else {
            return Vec::new();
        };
        let prefix = format!("{}:{}:", tenant_id.len(), tenant_id);
        let mut out = Vec::new();
        for (skey, &gen) in &live.manifest.active_generations {
            if !skey.starts_with(&prefix) || !live.manifest.erasure_fence.allow_restore(skey) {
                continue;
            }
            if let Some(meta) = live
                .manifest
                .generation_meta
                .get(skey)
                .and_then(|m| m.get(&gen))
            {
                if meta.tenant_id == tenant_id {
                    if let Ok(doc) = load_generation_verified(&self.store_dir, meta, tenant_id, gen)
                    {
                        out.push(doc);
                    }
                }
            }
        }
        out
    }
}

fn backup_manifest_path(manifest_path: &Path) -> PathBuf {
    let mut name = manifest_path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "documents.json".into());
    name.push(".bak");
    manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name)
}

fn resolve_legacy_owner(
    legacy_tenant: &str,
    doc_id: &str,
    ownership: Option<&MigrationOwnershipMap>,
    ambiguous_doc_ids: &BTreeSet<String>,
) -> Option<String> {
    let map = ownership?;
    let skey = scoped_doc_key(legacy_tenant, doc_id);
    if let Some(mapped) = map.owners.get(&skey) {
        return Some(mapped.clone());
    }
    if ambiguous_doc_ids.contains(doc_id) {
        return None;
    }
    map.owners.get(doc_id).cloned()
}

fn plan_v1_to_v3(
    store_dir: &Path,
    legacy: LegacyCatalogV1,
    ownership: Option<&MigrationOwnershipMap>,
    dry_run: bool,
) -> Result<(ManifestV3, usize, usize), String> {
    let mut m = ManifestV3 {
        format_version: MANIFEST_FORMAT_V3,
        index_generation_seq: 1,
        ..ManifestV3::default()
    };
    let mut migrated = 0usize;
    let mut quarantined = 0usize;
    let mut tenants_by_doc: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (doc_id, gens) in &legacy.generations {
        for doc in gens.values() {
            tenants_by_doc
                .entry(doc_id.clone())
                .or_default()
                .insert(doc.tenant_id.clone());
        }
    }
    let ambiguous_doc_ids: BTreeSet<String> = tenants_by_doc
        .into_iter()
        .filter(|(_, ts)| ts.len() > 1)
        .map(|(d, _)| d)
        .collect();
    for (doc_id, gens) in legacy.generations {
        if !legacy.erasure_fence.allow_restore(&doc_id) {
            m.forgotten_doc_ids_any_tenant.insert(doc_id.clone());
            if let Some(first_doc) = gens.values().next() {
                if let Some(resolved_owner) = resolve_legacy_owner(
                    &first_doc.tenant_id,
                    &first_doc.doc_id,
                    ownership,
                    &ambiguous_doc_ids,
                ) {
                    m.erasure_fence
                        .forget(scoped_doc_key(&resolved_owner, &doc_id));
                } else {
                    m.erasure_fence.forget(&doc_id);
                }
            } else {
                m.erasure_fence.forget(&doc_id);
            }
            continue;
        }
        for (gen, mut doc) in gens {
            let Some(resolved_owner) =
                resolve_legacy_owner(&doc.tenant_id, &doc.doc_id, ownership, &ambiguous_doc_ids)
            else {
                let qkey = scoped_doc_key(&doc.tenant_id, &doc.doc_id);
                m.quarantined_legacy.entry(qkey).or_default().push(doc);
                quarantined += 1;
                continue;
            };
            let expected_d = compute_doc_digest(
                &doc.doc_id,
                &doc.tenant_id,
                doc.generation,
                &doc.spans,
                &doc.claims,
            );
            if doc.digest != expected_d {
                return Err(format!(
                    "legacy v1 generation digest mismatch for {}@g{}",
                    doc.doc_id, doc.generation
                ));
            }
            doc.tenant_id = resolved_owner;
            doc.digest = compute_doc_digest(
                &doc.doc_id,
                &doc.tenant_id,
                doc.generation,
                &doc.spans,
                &doc.claims,
            );
            let skey = scoped_doc_key(&doc.tenant_id, &doc.doc_id);
            let rel = gen_rel_path(&doc.tenant_id, &doc.doc_id, gen);
            if !dry_run {
                write_json_atomic(&store_dir.join(&rel), &doc)?;
            }
            if legacy.active_generations.get(&doc_id).copied() == Some(gen) {
                m.active_generations.insert(skey.clone(), gen);
                migrated += 1;
            }
            m.generation_meta.entry(skey).or_default().insert(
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
    Ok((m, migrated, quarantined))
}

fn plan_v2_to_v3(
    store_dir: &Path,
    legacy: LegacyManifestV2,
    ownership: Option<&MigrationOwnershipMap>,
    dry_run: bool,
) -> Result<(ManifestV3, usize, usize), String> {
    let mut m = ManifestV3 {
        format_version: MANIFEST_FORMAT_V3,
        index_generation_seq: 1,
        ..ManifestV3::default()
    };
    let mut migrated = 0usize;
    let mut quarantined = 0usize;
    let mut tenants_by_doc: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (doc_id, gens) in &legacy.generation_meta {
        for meta in gens.values() {
            tenants_by_doc
                .entry(doc_id.clone())
                .or_default()
                .insert(meta.tenant_id.clone());
        }
    }
    let ambiguous_doc_ids: BTreeSet<String> = tenants_by_doc
        .into_iter()
        .filter(|(_, ts)| ts.len() > 1)
        .map(|(d, _)| d)
        .collect();
    for (doc_id, gens) in legacy.generation_meta {
        if !legacy.erasure_fence.allow_restore(&doc_id) {
            m.forgotten_doc_ids_any_tenant.insert(doc_id.clone());
            if let Some(first_meta) = gens.values().next() {
                if let Some(resolved_owner) = resolve_legacy_owner(
                    &first_meta.tenant_id,
                    &first_meta.doc_id,
                    ownership,
                    &ambiguous_doc_ids,
                ) {
                    m.erasure_fence
                        .forget(scoped_doc_key(&resolved_owner, &doc_id));
                } else {
                    m.erasure_fence.forget(&doc_id);
                }
            } else {
                m.erasure_fence.forget(&doc_id);
            }
            continue;
        }
        for (gen, old_meta) in gens {
            let mut doc = load_generation_verified(store_dir, &old_meta, &old_meta.tenant_id, gen)?;
            let Some(resolved_owner) =
                resolve_legacy_owner(&doc.tenant_id, &doc.doc_id, ownership, &ambiguous_doc_ids)
            else {
                let qkey = scoped_doc_key(&doc.tenant_id, &doc.doc_id);
                m.quarantined_legacy.entry(qkey).or_default().push(doc);
                quarantined += 1;
                continue;
            };
            doc.tenant_id = resolved_owner;
            doc.digest = compute_doc_digest(
                &doc.doc_id,
                &doc.tenant_id,
                doc.generation,
                &doc.spans,
                &doc.claims,
            );
            let skey = scoped_doc_key(&doc.tenant_id, &doc.doc_id);
            let rel = gen_rel_path(&doc.tenant_id, &doc.doc_id, gen);
            if !dry_run {
                write_json_atomic(&store_dir.join(&rel), &doc)?;
            }
            if legacy.active_generations.get(&doc_id).copied() == Some(gen) {
                m.active_generations.insert(skey.clone(), gen);
                migrated += 1;
            }
            m.generation_meta.entry(skey).or_default().insert(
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
    Ok((m, migrated, quarantined))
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

fn doc_storage_key(scoped_key: &str) -> String {
    blake3::hash(scoped_key.as_bytes()).to_hex().to_string()
}

fn gen_rel_path(tenant_id: &str, doc_id: &str, generation: u64) -> String {
    let skey = scoped_doc_key(tenant_id, doc_id);
    format!("gens/{}/g{generation}.json", doc_storage_key(&skey))
}

fn index_seq_file(store_dir: &Path, seq: u64) -> PathBuf {
    store_dir.join(format!("index.{seq}.hbhs"))
}

fn path_to_str(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| "non-UTF-8 index snapshot path".to_string())
}

fn persist_index_snapshot_file(
    store_dir: &Path,
    index: &NativeHybridSpanIndex,
    dst: &Path,
) -> Result<(), String> {
    let seq_val = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_idx = store_dir.join(format!("index.tmp.{}.{seq_val}", std::process::id()));
    index
        .save_snapshot(path_to_str(&tmp_idx)?)
        .map_err(|e| e.to_string())?;
    sync_file(&tmp_idx)?;
    fs::rename(&tmp_idx, dst).map_err(|e| e.to_string())?;
    sync_parent_dir(store_dir)?;
    Ok(())
}

fn rebuild_and_save_index(
    store_dir: &Path,
    manifest: &ManifestV3,
) -> Result<NativeHybridSpanIndex, String> {
    let mut index = NativeHybridSpanIndex::new();
    for (skey, &gen) in &manifest.active_generations {
        if !manifest.erasure_fence.allow_restore(skey) {
            continue;
        }
        if let Some(meta) = manifest.generation_meta.get(skey).and_then(|m| m.get(&gen)) {
            let doc = load_generation_verified(store_dir, meta, &meta.tenant_id, gen)?;
            index_doc_spans(&mut index, &doc);
        }
    }
    let dst = index_seq_file(store_dir, manifest.index_generation_seq);
    persist_index_snapshot_file(store_dir, &index, &dst)?;
    Ok(index)
}

/// Centralized generation reader verifying owner, doc_id, generation number, metadata
/// digest, AND recomputed BLAKE3 digest over the actual loaded spans & claims (`R02`).
fn load_generation_verified(
    store_dir: &Path,
    meta: &GenerationMeta,
    expected_owner: &str,
    expected_gen: u64,
) -> Result<StagedDocument, String> {
    let raw = fs::read_to_string(store_dir.join(&meta.rel_path)).map_err(|e| e.to_string())?;
    let doc: StagedDocument = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    if doc.doc_id != meta.doc_id {
        return Err(format!(
            "generation doc_id mismatch: content={} meta={}",
            doc.doc_id, meta.doc_id
        ));
    }
    if doc.tenant_id != expected_owner || meta.tenant_id != expected_owner {
        return Err(format!(
            "generation owner mismatch for {}@g{expected_gen}",
            meta.doc_id
        ));
    }
    if doc.generation != expected_gen || meta.generation != expected_gen {
        return Err(format!(
            "generation number mismatch for {}: content={} meta={} expected={expected_gen}",
            meta.doc_id, doc.generation, meta.generation
        ));
    }
    let recomputed = compute_doc_digest(
        &doc.doc_id,
        &doc.tenant_id,
        doc.generation,
        &doc.spans,
        &doc.claims,
    );
    if doc.digest != meta.digest || recomputed != meta.digest {
        return Err(format!(
            "generation content digest mismatch for {}@g{expected_gen}",
            meta.doc_id
        ));
    }
    Ok(doc)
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

enum WriteAtomicErr {
    BeforeRename(String),
    AfterRenameDirSync(String),
}

#[cfg(test)]
std::thread_local! {
    static FAIL_NEXT_MANIFEST_DIR_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    write_bytes_atomic_inner(path, &bytes, false).map_err(|e| match e {
        WriteAtomicErr::BeforeRename(m) | WriteAtomicErr::AfterRenameDirSync(m) => m,
    })
}

fn write_json_atomic_phased<T: Serialize>(path: &Path, value: &T) -> Result<(), WriteAtomicErr> {
    let bytes =
        serde_json::to_vec(value).map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
    write_bytes_atomic_inner(path, &bytes, true)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_bytes_atomic_inner(path, bytes, false).map_err(|e| match e {
        WriteAtomicErr::BeforeRename(m) | WriteAtomicErr::AfterRenameDirSync(m) => m,
    })
}

fn write_bytes_atomic_inner(
    path: &Path,
    bytes: &[u8],
    _is_manifest_swap: bool,
) -> Result<(), WriteAtomicErr> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
        }
    }
    let seq_val = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq_val}", std::process::id()));
    {
        let mut f = File::create(&tmp).map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
        f.write_all(bytes)
            .map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
        f.sync_all()
            .map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
    }
    fs::rename(&tmp, path).map_err(|e| WriteAtomicErr::BeforeRename(e.to_string()))?;
    #[cfg(test)]
    if _is_manifest_swap && FAIL_NEXT_MANIFEST_DIR_SYNC.with(|c| c.replace(false)) {
        return Err(WriteAtomicErr::AfterRenameDirSync(
            "injected post-rename parent dir sync failure".to_string(),
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            sync_parent_dir(parent).map_err(WriteAtomicErr::AfterRenameDirSync)?;
        }
    }
    Ok(())
}

fn sync_file(path: &Path) -> Result<(), String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}

#[cfg(unix)]
fn sync_parent_dir(dir: &Path) -> Result<(), String> {
    let d = File::open(dir).map_err(|e| format!("open parent dir {dir:?}: {e}"))?;
    d.sync_all()
        .map_err(|e| format!("sync parent dir {dir:?}: {e}"))
}

#[cfg(not(unix))]
fn sync_parent_dir(_dir: &Path) -> Result<(), String> {
    Ok(())
}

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
    fn out_of_core_manifest_v3_tenant_isolation_and_erasure() {
        let dir = tmp_dir("ooc_v3");
        let manifest = dir.join("docs.json");
        let mut store = AtomicDocumentStore::open_or_create(&manifest).unwrap();

        let big_span = "sunflower ".repeat(1_000);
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

        // Same doc_id in another tenant MUST remain completely isolated!
        let g1_t2 = store
            .publish_generation(
                "doc-big",
                "t2",
                None,
                vec!["tenant two exclusive".into()],
                vec![],
                None,
            )
            .unwrap();
        assert_eq!(g1_t2, 1);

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
        assert_eq!(
            store.pin_active("doc-big", "t2").unwrap().spans,
            vec!["tenant two exclusive"]
        );
        assert!(store.query_spans("t1", "sunflower", 5, None).is_empty());
        assert_eq!(store.query_spans("t1", "lotus", 5, None).len(), 1);
        assert_eq!(store.query_spans("t1", "orchid", 5, None).len(), 1);
        assert_eq!(store.query_spans("t2", "exclusive", 5, None).len(), 1);

        // Corrupt index.<seq>.hbhs snapshot -> reopen rebuilds cleanly from disk.
        let seq = store
            .refresh_and_lock()
            .unwrap()
            .manifest
            .index_generation_seq;
        let idx_file = index_seq_file(store.store_dir(), seq);
        fs::write(&idx_file, b"corrupt").unwrap();
        drop(store);
        let mut reopened = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        assert!(reopened.has_fresh_index_snapshot());
        assert_eq!(reopened.query_spans("t1", "lotus", 5, None).len(), 1);

        // Forget in t1 physically deletes ONLY t1's files; t2 stays untouched and publishable!
        let t1_key = scoped_doc_key("t1", "doc-big");
        let t1_dir = reopened
            .store_dir()
            .join("gens")
            .join(doc_storage_key(&t1_key));
        assert!(t1_dir.exists());
        assert!(reopened.forget_document("doc-big", "t1").unwrap());
        assert!(!t1_dir.exists());
        assert!(reopened.query_spans("t1", "lotus", 5, None).is_empty());
        assert_eq!(reopened.query_spans("t1", "orchid", 5, None).len(), 1);
        assert_eq!(reopened.query_spans("t2", "exclusive", 5, None).len(), 1);
        assert_eq!(
            reopened
                .publish_generation(
                    "doc-big",
                    "t2",
                    Some(1),
                    vec!["tenant two updated".into()],
                    vec![],
                    None,
                )
                .unwrap(),
            2
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v1_catalog_auto_upgrades_to_v3() {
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

        let ownership = MigrationOwnershipMap {
            owners: BTreeMap::from([(scoped_doc_key("t1", "d1"), "t1".to_string())]),
        };
        let (store, _) =
            AtomicDocumentStore::open_or_upgrade_with_ownership(&manifest, &ownership).unwrap();
        assert_eq!(store.index_doc_count(), 1);
        assert_eq!(store.query_spans("t1", "legacy", 5, None).len(), 1);
        let raw_v3: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        assert_eq!(raw_v3["format_version"], MANIFEST_FORMAT_V3);
        assert!(raw_v3.get("generations").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn b4_full_partition_isolation_manifest_digest_tamper_and_private_index_staging() {
        let dir = tmp_dir("b4_acl_digest");
        let manifest = dir.join("docs.json");
        let mut store = AtomicDocumentStore::open_or_create(&manifest).unwrap();

        let host = hbllm_hcir_kernel::Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        host.set_access("t1", "w1", "bob", true).unwrap();
        host.set_access("t1", "w2", "alice", true).unwrap();
        let ws_w1_a = host.open("t1", "w1", "alice").unwrap();
        let ws_w1_b = host.open("t1", "w1", "bob").unwrap();
        let ws_w2_a = host.open("t1", "w2", "alice").unwrap();

        // Publish identical doc_id into three distinct partitions of the same tenant.
        store
            .scoped(&ws_w1_a)
            .publish("doc-same", None, vec!["zephyr".into()], vec![], None)
            .unwrap();
        store
            .scoped(&ws_w1_b)
            .publish("doc-same", None, vec!["quasar".into()], vec![], None)
            .unwrap();
        store
            .scoped(&ws_w2_a)
            .publish("doc-same", None, vec!["cobalt".into()], vec![], None)
            .unwrap();

        // Each partition sees strictly its own document.
        let rv_w1_a = ws_w1_a.read_view();
        let rv_w1_b = ws_w1_b.read_view();
        let rv_w2_a = ws_w2_a.read_view();
        assert_eq!(
            store
                .read_scoped(&rv_w1_a)
                .pin_active("doc-same")
                .unwrap()
                .spans,
            vec!["zephyr"]
        );
        assert_eq!(
            store
                .read_scoped(&rv_w1_b)
                .pin_active("doc-same")
                .unwrap()
                .spans,
            vec!["quasar"]
        );
        assert_eq!(
            store
                .read_scoped(&rv_w2_a)
                .pin_active("doc-same")
                .unwrap()
                .spans,
            vec!["cobalt"]
        );
        assert_eq!(
            store
                .read_scoped(&rv_w1_a)
                .query_spans("zephyr", 5, None)
                .len(),
            1
        );
        assert_eq!(
            store
                .read_scoped(&rv_w1_b)
                .query_spans("zephyr", 5, None)
                .len(),
            0
        );
        assert_eq!(
            store
                .read_scoped(&rv_w2_a)
                .query_spans("zephyr", 5, None)
                .len(),
            0
        );

        // Failed staged publish leaves live index and manifest untouched.
        assert!(store
            .scoped(&ws_w1_a)
            .publish(
                "doc-same",
                Some(1),
                vec!["failed update".into()],
                vec![],
                Some(PublishFaultPoint::IndexStore),
            )
            .is_err());
        assert_eq!(
            store
                .read_scoped(&rv_w1_a)
                .pin_active("doc-same")
                .unwrap()
                .spans,
            vec!["zephyr"]
        );

        // Forget in w1/alice leaves w1/bob and w2/alice intact.
        assert!(store.scoped(&ws_w1_a).forget("doc-same").unwrap());
        assert!(store.read_scoped(&rv_w1_a).pin_active("doc-same").is_none());
        assert!(store.read_scoped(&rv_w1_b).pin_active("doc-same").is_some());
        assert!(store.read_scoped(&rv_w2_a).pin_active("doc-same").is_some());

        // Tampered manifest fails closed on reopen.
        let mut raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        raw["index_generation_seq"] = serde_json::json!(999);
        fs::write(&manifest, serde_json::to_vec(&raw).unwrap()).unwrap();
        assert!(AtomicDocumentStore::open_or_create(&manifest).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn changeset2_sealed_digest_unknown_format_ownership_quarantine_rollback_and_multiwriter() {
        let dir = tmp_dir("cs2_upgrade");
        let manifest = dir.join("docs.json");

        // 1. Sealed manifest with empty/missing digest MUST fail closed.
        let mut s = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        s.publish_generation("d1", "t1", None, vec!["seed".into()], vec![], None)
            .unwrap();
        drop(s);
        let mut sealed_empty: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
        assert_eq!(sealed_empty["sealed"], true);
        sealed_empty["manifest_digest"] = serde_json::json!("");
        fs::write(&manifest, serde_json::to_vec(&sealed_empty).unwrap()).unwrap();
        assert!(AtomicDocumentStore::open_or_create(&manifest).is_err());

        // 2. Unknown format_version MUST fail closed (never fall into v1 decoder).
        let bad_fmt = serde_json::json!({"format_version": 99, "active_generations": {}});
        fs::write(&manifest, serde_json::to_vec(&bad_fmt).unwrap()).unwrap();
        assert!(AtomicDocumentStore::open_or_create(&manifest).is_err());

        // 3. Historical unsealed V3 upgrades cleanly to sealed V3 with backup.
        let dir_u = tmp_dir("cs2_unsealed");
        let man_u = dir_u.join("docs.json");
        let unsealed_v3 = serde_json::json!({
            "format_version": 3,
            "active_generations": {},
            "generation_meta": {},
            "erasure_fence": {"erased_ids": []},
            "index_generation_seq": 0
        });
        fs::write(&man_u, serde_json::to_vec(&unsealed_v3).unwrap()).unwrap();
        let reopened_u = AtomicDocumentStore::open_or_create(&man_u).unwrap();
        {
            let live_u = reopened_u.refresh_and_lock().unwrap();
            assert!(live_u.manifest.sealed);
            assert!(!live_u.manifest.manifest_digest.is_empty());
        }
        assert!(backup_manifest_path(&man_u).exists());
        let _ = fs::remove_dir_all(&dir_u);

        // 4. Legacy V1 explicit ownership dry-run, quarantine of unmapped doc, upgrade & rollback.
        let dir_m = tmp_dir("cs2_mig");
        let man_m = dir_m.join("docs.json");
        let d_own = compute_doc_digest("d_own", "t1", 1, &["owned span".into()], &[]);
        let d_amb = compute_doc_digest("d_amb", "t1", 1, &["ambiguous span".into()], &[]);
        let v1 = serde_json::json!({
            "active_generations": {"d_own": 1, "d_amb": 1},
            "generations": {
                "d_own": {"1": {"doc_id": "d_own", "tenant_id": "t1", "generation": 1, "spans": ["owned span"], "claims": [], "digest": d_own}},
                "d_amb": {"1": {"doc_id": "d_amb", "tenant_id": "t1", "generation": 1, "spans": ["ambiguous span"], "claims": [], "digest": d_amb}}
            },
            "erasure_fence": {"erased_ids": []}
        });
        fs::write(&man_m, serde_json::to_vec(&v1).unwrap()).unwrap();
        let ownership = MigrationOwnershipMap {
            owners: BTreeMap::from([(scoped_doc_key("t1", "d_own"), "t1/w1/alice".to_string())]),
        };
        let dry = AtomicDocumentStore::dry_run_upgrade(&man_m, &ownership).unwrap();
        assert!(dry.dry_run);
        assert_eq!(dry.migrated_docs, 1);
        assert_eq!(dry.quarantined_docs, 1);
        // Dry-run must not rewrite manifest.
        let raw_after_dry: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&man_m).unwrap()).unwrap();
        assert!(raw_after_dry.get("format_version").is_none());

        let (mut upg, rep) =
            AtomicDocumentStore::open_or_upgrade_with_ownership(&man_m, &ownership).unwrap();
        assert_eq!(rep.migrated_docs, 1);
        assert_eq!(upg.quarantined_legacy_count(), 1);
        assert!(upg.pin_active("d_own", "t1/w1/alice").is_some());
        assert!(upg.pin_active("d_amb", "t1/w1/alice").is_none());
        assert!(upg.pin_active("d_amb", "t1").is_none());

        // 5. Two independent AtomicDocumentStore writers sharing manifest coordinate via OS lock.
        let mut w2 = AtomicDocumentStore::open_or_create(&man_m).unwrap();
        w2.publish_generation(
            "d_peer",
            "t1/w1/bob",
            None,
            vec!["peer".into()],
            vec![],
            None,
        )
        .unwrap();
        upg.publish_generation(
            "d_own",
            "t1/w1/alice",
            Some(1),
            vec!["updated".into()],
            vec![],
            None,
        )
        .unwrap();
        assert!(upg.pin_active("d_peer", "t1/w1/bob").is_some());
        assert_eq!(
            upg.pin_active("d_own", "t1/w1/alice").unwrap().spans,
            vec!["updated"]
        );

        // Post-upgrade commits exist (rev 3 > backup rev 0 + 1): stale rollback MUST be refused!
        drop(w2);
        drop(upg);
        assert!(AtomicDocumentStore::rollback_upgrade(&man_m).is_err());

        // Immediate rollback (no post-upgrade commits) restores original V1 bytes cleanly.
        let dir_rb = tmp_dir("cs2_rb_ok");
        let man_rb = dir_rb.join("docs.json");
        fs::write(&man_rb, serde_json::to_vec(&v1).unwrap()).unwrap();
        let (st_rb, _) =
            AtomicDocumentStore::open_or_upgrade_with_ownership(&man_rb, &ownership).unwrap();
        drop(st_rb);
        AtomicDocumentStore::rollback_upgrade(&man_rb).unwrap();
        let rolled_back: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&man_rb).unwrap()).unwrap();
        assert!(rolled_back.get("format_version").is_none());
        let _ = fs::remove_dir_all(&dir_rb);

        // 6. V2 upgrade preserves erased legacy fences and isolates same doc_id across workspaces.
        let dir_v2 = tmp_dir("cs2_v2");
        let man_v2 = dir_v2.join("docs.json");
        let sd_v2 = derive_store_dir(&man_v2);
        fs::create_dir_all(sd_v2.join("gens")).unwrap();
        let d_er = compute_doc_digest("d_erased", "t1", 1, &["gone".into()], &[]);
        let rel_er = gen_rel_path("t1", "d_erased", 1);
        write_json_atomic(
            &sd_v2.join(&rel_er),
            &StagedDocument {
                doc_id: "d_erased".into(),
                tenant_id: "t1".into(),
                generation: 1,
                spans: vec!["gone".into()],
                claims: vec![],
                digest: d_er.clone(),
            },
        )
        .unwrap();
        let d_sh = compute_doc_digest("d_shared", "t1", 1, &["alpha".into()], &[]);
        let rel_sh = gen_rel_path("t1", "d_shared", 1);
        write_json_atomic(
            &sd_v2.join(&rel_sh),
            &StagedDocument {
                doc_id: "d_shared".into(),
                tenant_id: "t1".into(),
                generation: 1,
                spans: vec!["alpha".into()],
                claims: vec![],
                digest: d_sh.clone(),
            },
        )
        .unwrap();
        let v2 = serde_json::json!({
            "format_version": 2,
            "active_generations": {"d_erased": 1, "d_shared": 1},
            "generation_meta": {
                "d_erased": {"1": {"doc_id": "d_erased", "tenant_id": "t1", "generation": 1, "span_count": 1, "claim_count": 0, "digest": d_er, "rel_path": rel_er}},
                "d_shared": {"1": {"doc_id": "d_shared", "tenant_id": "t1", "generation": 1, "span_count": 1, "claim_count": 0, "digest": d_sh, "rel_path": rel_sh}}
            },
            "erasure_fence": {"erased_ids": ["d_erased"]}
        });
        fs::write(&man_v2, serde_json::to_vec(&v2).unwrap()).unwrap();
        let own_v2 = MigrationOwnershipMap {
            owners: BTreeMap::from([
                (scoped_doc_key("t1", "d_erased"), "t1/w1/alice".to_string()),
                (scoped_doc_key("t1", "d_shared"), "t1/w1/alice".to_string()),
            ]),
        };
        let (mut st_v2, rep_v2) =
            AtomicDocumentStore::open_or_upgrade_with_ownership(&man_v2, &own_v2).unwrap();
        assert_eq!(rep_v2.source_format, "v2");
        assert_eq!(rep_v2.migrated_docs, 1);
        assert!(st_v2
            .publish_generation(
                "d_erased",
                "t1/w1/alice",
                None,
                vec!["revive".into()],
                vec![],
                None
            )
            .is_err());
        st_v2
            .publish_generation(
                "d_shared",
                "t1/w2/bob",
                None,
                vec!["beta".into()],
                vec![],
                None,
            )
            .unwrap();
        assert_eq!(
            st_v2.pin_active("d_shared", "t1/w1/alice").unwrap().spans,
            vec!["alpha"]
        );
        assert_eq!(
            st_v2.pin_active("d_shared", "t1/w2/bob").unwrap().spans,
            vec!["beta"]
        );

        // 7. Post-rename dir-sync failure MUST preserve newly referenced gen & index files.
        FAIL_NEXT_MANIFEST_DIR_SYNC.with(|c| c.set(true));
        let err = st_v2
            .publish_generation(
                "d_shared",
                "t1/w1/alice",
                Some(1),
                vec!["after_rename_sync_fail".into()],
                vec![],
                None,
            )
            .unwrap_err();
        assert!(err.contains("directory sync failed"));
        drop(st_v2);
        let recovered = AtomicDocumentStore::open_or_create(&man_v2).unwrap();
        let rec_doc = recovered.pin_active("d_shared", "t1/w1/alice").unwrap();
        assert_eq!(rec_doc.generation, 2);
        assert_eq!(rec_doc.spans, vec!["after_rename_sync_fail"]);
        assert_eq!(
            recovered
                .query_spans("t1/w1/alice", "after_rename_sync_fail", 5, None)
                .len(),
            1
        );

        let _ = fs::remove_dir_all(&dir_v2);
        let _ = fs::remove_dir_all(&dir_m);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r02_historical_221a2c50_populated_v3_recomputed_digest_ambiguity_and_rollback_fence() {
        let dir = tmp_dir("r02_221a2c50");
        let manifest = dir.join("docs.json");
        let sd = derive_store_dir(&manifest);
        fs::create_dir_all(sd.join("gens")).unwrap();

        // Build exact 221a2c50 populated V3 layout (2 docs, 2 gens, claims, erased ID, non-empty digest).
        let d1g1 = compute_doc_digest(
            "doc-a",
            "t1/w1/alice",
            1,
            &["alpha v1".into()],
            &["c1".into()],
        );
        let d1g2 = compute_doc_digest(
            "doc-a",
            "t1/w1/alice",
            2,
            &["alpha v2".into()],
            &["c2".into()],
        );
        let d2g1 = compute_doc_digest("doc-b", "t1/w1/bob", 1, &["beta v1".into()], &["c3".into()]);
        let rel1g1 = gen_rel_path("t1/w1/alice", "doc-a", 1);
        let rel1g2 = gen_rel_path("t1/w1/alice", "doc-a", 2);
        let rel2g1 = gen_rel_path("t1/w1/bob", "doc-b", 1);
        for (rel, did, owner, gen, spans, claims, dig) in [
            (
                &rel1g1,
                "doc-a",
                "t1/w1/alice",
                1u64,
                vec!["alpha v1".into()],
                vec!["c1".into()],
                &d1g1,
            ),
            (
                &rel1g2,
                "doc-a",
                "t1/w1/alice",
                2u64,
                vec!["alpha v2".into()],
                vec!["c2".into()],
                &d1g2,
            ),
            (
                &rel2g1,
                "doc-b",
                "t1/w1/bob",
                1u64,
                vec!["beta v1".into()],
                vec!["c3".into()],
                &d2g1,
            ),
        ] {
            write_json_atomic(
                &sd.join(rel),
                &StagedDocument {
                    doc_id: did.into(),
                    tenant_id: owner.into(),
                    generation: gen,
                    spans,
                    claims,
                    digest: dig.clone(),
                },
            )
            .unwrap();
        }
        let s1 = scoped_doc_key("t1/w1/alice", "doc-a");
        let s2 = scoped_doc_key("t1/w1/bob", "doc-b");
        let s_er = scoped_doc_key("t1/w1/alice", "doc-gone");
        let mut ef = ErasureFence::default();
        ef.forget(s_er);
        let mut leg = LegacyManifestV3_221a2c50 {
            format_version: 3,
            active_generations: BTreeMap::from([(s1.clone(), 2), (s2.clone(), 1)]),
            generation_meta: BTreeMap::from([
                (
                    s1,
                    BTreeMap::from([
                        (
                            1,
                            GenerationMeta {
                                doc_id: "doc-a".into(),
                                tenant_id: "t1/w1/alice".into(),
                                generation: 1,
                                span_count: 1,
                                claim_count: 1,
                                digest: d1g1,
                                rel_path: rel1g1,
                            },
                        ),
                        (
                            2,
                            GenerationMeta {
                                doc_id: "doc-a".into(),
                                tenant_id: "t1/w1/alice".into(),
                                generation: 2,
                                span_count: 1,
                                claim_count: 1,
                                digest: d1g2.clone(),
                                rel_path: rel1g2.clone(),
                            },
                        ),
                    ]),
                ),
                (
                    s2,
                    BTreeMap::from([(
                        1,
                        GenerationMeta {
                            doc_id: "doc-b".into(),
                            tenant_id: "t1/w1/bob".into(),
                            generation: 1,
                            span_count: 1,
                            claim_count: 1,
                            digest: d2g1,
                            rel_path: rel2g1,
                        },
                    )]),
                ),
            ]),
            erasure_fence: ef,
            forgotten_doc_ids_any_tenant: BTreeSet::from(["doc-gone".into()]),
            index_generation_seq: 1,
            manifest_digest: String::new(),
        };
        leg.manifest_digest = leg.compute_digest();
        let leg_json = serde_json::json!({
            "format_version": 3,
            "active_generations": leg.active_generations,
            "generation_meta": leg.generation_meta,
            "erasure_fence": leg.erasure_fence,
            "forgotten_doc_ids_any_tenant": leg.forgotten_doc_ids_any_tenant,
            "index_generation_seq": leg.index_generation_seq,
            "manifest_digest": leg.manifest_digest,
        });
        fs::write(&manifest, serde_json::to_vec(&leg_json).unwrap()).unwrap();

        // Dry run identifies exact 221a2c50 digested format without mutating disk.
        let dry =
            AtomicDocumentStore::dry_run_upgrade(&manifest, &MigrationOwnershipMap::default())
                .unwrap();
        assert_eq!(dry.source_format, "v3_221a2c50_digested");
        assert_eq!(dry.migrated_docs, 2);

        // Open upgrades & seals while verifying original 7-field digest and all active gens.
        let mut st = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        assert!(st.refresh_and_lock().unwrap().manifest.sealed);
        assert_eq!(
            st.pin_active("doc-a", "t1/w1/alice").unwrap().spans,
            vec!["alpha v2"]
        );
        assert_eq!(
            st.read_pinned("doc-a", "t1/w1/alice", 1).unwrap().spans,
            vec!["alpha v1"]
        );
        assert_eq!(
            st.pin_active("doc-b", "t1/w1/bob").unwrap().spans,
            vec!["beta v1"]
        );
        assert!(st
            .publish_generation(
                "doc-gone",
                "t1/w1/alice",
                None,
                vec!["revive".into()],
                vec![],
                None
            )
            .is_err());

        // Rollback MUST fail after a post-upgrade tombstone erasure (cannot revive doc-b!).
        st.forget_document("doc-b", "t1/w1/bob").unwrap();
        drop(st);
        assert!(AtomicDocumentStore::rollback_upgrade(&manifest).is_err());

        // Recompute-digest check catches tampered spans even when doc.digest matches meta.digest!
        let mut tampered: StagedDocument =
            serde_json::from_str(&fs::read_to_string(sd.join(&rel1g2)).unwrap()).unwrap();
        tampered.spans = vec!["TAMPERED CONTENT".into()];
        tampered.digest = d1g2; // keep old digest string matching meta.digest!
        write_json_atomic(&sd.join(&rel1g2), &tampered).unwrap();
        let reopened = AtomicDocumentStore::open_or_create(&manifest).unwrap();
        assert!(reopened.pin_active("doc-a", "t1/w1/alice").is_none());

        // Multi-tenant V1 doc_id ambiguity MUST quarantine when ownership map uses bare doc_id.
        let dir_amb = tmp_dir("r02_amb");
        let man_amb = dir_amb.join("docs.json");
        let dt1 = compute_doc_digest("shared", "t1", 1, &["t1".into()], &[]);
        let dt2 = compute_doc_digest("shared", "t2", 1, &["t2".into()], &[]);
        let v1_amb = serde_json::json!({
            "active_generations": {"shared": 1},
            "generations": {
                "shared": {
                    "1": {"doc_id": "shared", "tenant_id": "t1", "generation": 1, "spans": ["t1"], "claims": [], "digest": dt1},
                    "2": {"doc_id": "shared", "tenant_id": "t2", "generation": 1, "spans": ["t2"], "claims": [], "digest": dt2}
                }
            },
            "erasure_fence": {"erased_ids": []}
        });
        fs::write(&man_amb, serde_json::to_vec(&v1_amb).unwrap()).unwrap();
        let amb_map = MigrationOwnershipMap {
            owners: BTreeMap::from([("shared".into(), "t1/w1/alice".into())]),
        };
        let (st_amb, rep_amb) =
            AtomicDocumentStore::open_or_upgrade_with_ownership(&man_amb, &amb_map).unwrap();
        assert_eq!(rep_amb.quarantined_docs, 2);
        assert_eq!(st_amb.quarantined_legacy_count(), 2);
        assert!(st_amb.pin_active("shared", "t1/w1/alice").is_none());

        let _ = fs::remove_dir_all(&dir_amb);
        let _ = fs::remove_dir_all(&dir);
    }
}
