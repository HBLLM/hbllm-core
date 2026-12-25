//! G25–G30 · Retention/forgetting, bootstrap profiles, provider contract,
//! resource ceilings, learning isolation, and metacognitive diagnostics.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::authority::KernelError;

// ── G25 · Retention and forgetting ──────────────────────────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum RetentionClass {
    EphemeralBuffer,
    RawExperience,
    DurableClaim,
    DerivedCache,
    ExecutableSkill,
    AuditRecord,
}

/// Durable erasure fence preventing forgotten records from reviving on restore.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ErasureFence {
    erased_ids: BTreeSet<String>,
}

impl ErasureFence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn forget(&mut self, record_id: impl Into<String>) {
        self.erased_ids.insert(record_id.into());
    }

    pub fn is_erased(&self, record_id: &str) -> bool {
        self.erased_ids.contains(record_id)
    }

    /// Filter backup records against the durable erasure fence before restore.
    pub fn allow_restore(&self, record_id: &str) -> bool {
        !self.is_erased(record_id)
    }
}

/// Action taken when a retention window expires (distinct semantics: cache eviction != forgetting).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ExpirationAction {
    Retain,
    EvictCache,
    Tombstone,
    ForgetErase,
}

/// Per-class retention policy governing lifecycle and backup restoration rules.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RetentionPolicy {
    pub class: RetentionClass,
    pub max_age_ms: Option<u64>,
    pub expiration_action: ExpirationAction,
    pub allow_backup_restore_after_forget: bool,
}

/// Wired G25 registry separating transient cache eviction from durable forgetting
/// and tracking quarantined derived models/indexes.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RetentionRegistry {
    policies: Vec<RetentionPolicy>,
    evicted_cache_ids: BTreeSet<String>,
    erasure_fence: ErasureFence,
    quarantined_models: BTreeSet<String>,
}

impl RetentionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_policy(&mut self, policy: RetentionPolicy) {
        self.policies.retain(|p| p.class != policy.class);
        self.policies.push(policy);
    }

    pub fn policy_for(&self, class: RetentionClass) -> Option<&RetentionPolicy> {
        self.policies.iter().find(|p| p.class == class)
    }

    /// Evict a derived cache entry WITHOUT forgetting or erasing its underlying record.
    pub fn evict_cache(&mut self, cache_id: impl Into<String>) {
        self.evicted_cache_ids.insert(cache_id.into());
    }

    pub fn is_cache_evicted(&self, cache_id: &str) -> bool {
        self.evicted_cache_ids.contains(cache_id)
    }

    /// Durably forget a record and quarantine any derived model tainted by it.
    pub fn forget_record(&mut self, record_id: impl Into<String>, dependent_models: &[&str]) {
        self.erasure_fence.forget(record_id);
        for model_id in dependent_models {
            self.quarantined_models.insert((*model_id).to_string());
        }
    }

    pub fn is_forgotten(&self, record_id: &str) -> bool {
        self.erasure_fence.is_erased(record_id)
    }

    pub fn quarantined_models(&self) -> &BTreeSet<String> {
        &self.quarantined_models
    }

    pub fn is_model_quarantined(&self, model_id: &str) -> bool {
        self.quarantined_models.contains(model_id)
    }

    /// A forgotten record cannot be resurrected from backup, even if its cache was only evicted.
    pub fn can_restore_from_backup(&self, record_id: &str) -> bool {
        self.erasure_fence.allow_restore(record_id)
    }

    /// Cache-evicted records remain eligible for backup restore unless also forgotten.
    pub fn erasure_fence(&self) -> &ErasureFence {
        &self.erasure_fence
    }
}

// ── G26 · Bootstrap profiles & origin attribution ───────────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BootstrapProfile {
    Developmental,
    Educated,
    Experienced,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OriginTag {
    Mechanism,
    Imported,
    Observed,
    Inferred,
    Learned,
}

pub fn validate_bootstrap_asset(
    profile: BootstrapProfile,
    origin: OriginTag,
) -> Result<(), KernelError> {
    match (profile, origin) {
        (BootstrapProfile::Developmental, OriginTag::Mechanism) => Ok(()),
        (BootstrapProfile::Developmental, _) => Err(KernelError::Denied),
        (BootstrapProfile::Educated, OriginTag::Mechanism | OriginTag::Imported) => Ok(()),
        (BootstrapProfile::Educated, _) => Err(KernelError::Denied),
        (BootstrapProfile::Experienced, _) => Ok(()),
    }
}

/// Asset descriptor inspected during G26 bootstrap negative scanning.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BootstrapAsset {
    pub asset_id: String,
    pub origin: OriginTag,
    #[serde(default)]
    pub target_mapping_leak: bool,
    #[serde(default)]
    pub prior_checkpoint_lineage: Option<String>,
}

/// Complete manifest scanned prior to initializing a runtime under a `BootstrapProfile`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BootstrapManifest {
    pub profile: BootstrapProfile,
    #[serde(default)]
    pub assets: Vec<BootstrapAsset>,
    #[serde(default)]
    pub prior_checkpoint_lineage: Option<String>,
}

/// Negative scanner enforcing G26 bootstrap purity invariants:
/// - Rejects any asset flagged with `target_mapping_leak`.
/// - `Developmental`: only `OriginTag::Mechanism` allowed.
/// - `Educated`: only `OriginTag::Mechanism | OriginTag::Imported` allowed.
/// - `Experienced`: requires a non-empty `prior_checkpoint_lineage`.
pub fn scan_bootstrap_manifest(manifest: &BootstrapManifest) -> Result<(), KernelError> {
    if manifest.profile == BootstrapProfile::Experienced {
        let lineage = manifest
            .prior_checkpoint_lineage
            .as_deref()
            .unwrap_or("")
            .trim();
        if lineage.is_empty() {
            return Err(KernelError::Denied);
        }
    }
    for asset in &manifest.assets {
        if asset.target_mapping_leak {
            return Err(KernelError::Denied);
        }
        validate_bootstrap_asset(manifest.profile, asset.origin)?;
    }
    Ok(())
}

// ── G27 · Compute provider contract ─────────────────────────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderError {
    UnsupportedOperation,
    DeviceUnavailable,
}

pub trait ComputeProvider {
    fn id(&self) -> &'static str;
    fn dot_f64(&self, a: &[f64], b: &[f64]) -> Result<f64, ProviderError>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuReferenceProvider;

impl ComputeProvider for CpuReferenceProvider {
    fn id(&self) -> &'static str {
        "cpu-reference/1.0"
    }

    fn dot_f64(&self, a: &[f64], b: &[f64]) -> Result<f64, ProviderError> {
        if a.len() != b.len() {
            return Err(ProviderError::UnsupportedOperation);
        }
        Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
    }
}

// ── G28 · Resource ceilings ─────────────────────────────────────────────────

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionBudget {
    pub remaining_steps: u64,
    pub remaining_expansions: u64,
    pub max_output_bytes: usize,
}

impl ExecutionBudget {
    pub fn new(steps: u64, expansions: u64, max_output_bytes: usize) -> Self {
        Self {
            remaining_steps: steps,
            remaining_expansions: expansions,
            max_output_bytes,
        }
    }

    pub fn consume_step(&mut self) -> Result<(), KernelError> {
        self.remaining_steps = self
            .remaining_steps
            .checked_sub(1)
            .ok_or(KernelError::Exhausted)?;
        Ok(())
    }

    pub fn consume_expansion(&mut self, count: u64) -> Result<(), KernelError> {
        self.remaining_expansions = self
            .remaining_expansions
            .checked_sub(count)
            .ok_or(KernelError::Exhausted)?;
        Ok(())
    }

    /// Child budgets inherit strictly no more than the parent's remaining limits.
    pub fn derive_child(&self, max_steps: u64, max_expansions: u64) -> Self {
        Self {
            remaining_steps: self.remaining_steps.min(max_steps),
            remaining_expansions: self.remaining_expansions.min(max_expansions),
            max_output_bytes: self.max_output_bytes,
        }
    }
}

// ── G29 · Learning isolation & revalidated promotion ────────────────────────

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidatePromotion {
    pub candidate_id: String,
    pub base_generation: u64,
    pub synthetic_only: bool,
    pub approved: bool,
}

/// Promote a candidate from an experimental branch only when approved,
/// non-synthetic-as-fact, and bound to the exact live generation.
pub fn validate_promotion(
    candidate: &CandidatePromotion,
    live_generation: u64,
) -> Result<(), KernelError> {
    if !candidate.approved {
        return Err(KernelError::Denied);
    }
    if candidate.synthetic_only {
        return Err(KernelError::Conflict);
    }
    if candidate.base_generation != live_generation {
        return Err(KernelError::StaleRevision);
    }
    Ok(())
}

// ── G30 · Metacognition & distinct epistemic conditions ─────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EpistemicCondition {
    Sufficient,
    Unknown,
    Conflict,
    Unavailable,
    MissingModality,
    LowConfidence,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetacognitiveAction {
    Answer,
    Abstain,
    Clarify,
    ObserveAgain,
    RequestVerification,
}

pub fn select_metacognitive_action(condition: EpistemicCondition) -> MetacognitiveAction {
    match condition {
        EpistemicCondition::Sufficient => MetacognitiveAction::Answer,
        EpistemicCondition::Unknown => MetacognitiveAction::Abstain,
        EpistemicCondition::Conflict => MetacognitiveAction::RequestVerification,
        EpistemicCondition::Unavailable => MetacognitiveAction::Abstain,
        EpistemicCondition::MissingModality => MetacognitiveAction::ObserveAgain,
        EpistemicCondition::LowConfidence => MetacognitiveAction::Clarify,
    }
}
