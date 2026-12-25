//! M3/R2 Cognitive ABI v1: 16 canonical status codes, `BranchMode`/`CognitiveMode`
//! separation, typed `CapabilityCompiler`, wired `G27` `ProviderRegistry`, and
//! wired `G28` `ScopedBudgetEnforcer` (`A04`, `G27`, `G28`).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_kernel::{
    ComputeProvider, CpuReferenceProvider, ExecutionBudget, KernelError, ProviderError,
};
use serde::{Deserialize, Serialize};

/// Distinct branch execution mode (`BranchMode` != `CognitiveMode`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchMode {
    Live,
    Simulation,
    Replay,
    Training,
}

/// Distinct cognitive operation mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CognitiveMode {
    ReadOnly,
    Propose,
    Execute,
    Learn,
}

/// Typed capability effect classification (mixed pure+effectful descriptors are rejected).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityClass {
    PureAlu,
    ScopedRead,
    Proposal,
    StateWrite,
    ExternalAction,
    LearningPromotion,
}

impl CapabilityClass {
    pub fn is_effectful(self) -> bool {
        matches!(
            self,
            Self::StateWrite | Self::ExternalAction | Self::LearningPromotion
        )
    }

    pub fn is_external(self) -> bool {
        matches!(self, Self::ExternalAction)
    }
}

/// Exact 16-variant Cognitive ABI status enum (zero string guessing).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CognitiveStatus {
    Ok,
    Accepted,
    ProposalOnly,
    Denied,
    InvalidInput,
    UnsupportedMode,
    UnsupportedSchema,
    UnavailableProvider,
    Timeout,
    Cancelled,
    BudgetExhausted,
    StaleRevision,
    Conflict,
    PendingIntervention,
    UnknownOutcome,
    Failed,
}

impl CognitiveStatus {
    /// Complete ordered list of all 16 ABI statuses.
    pub const ALL: [CognitiveStatus; 16] = [
        Self::Ok,
        Self::Accepted,
        Self::ProposalOnly,
        Self::Denied,
        Self::InvalidInput,
        Self::UnsupportedMode,
        Self::UnsupportedSchema,
        Self::UnavailableProvider,
        Self::Timeout,
        Self::Cancelled,
        Self::BudgetExhausted,
        Self::StaleRevision,
        Self::Conflict,
        Self::PendingIntervention,
        Self::UnknownOutcome,
        Self::Failed,
    ];
}

/// Compute the conservative intersection of `(BranchMode, CognitiveMode)`.
/// Returns `UnsupportedMode` when the combination is forbidden.
pub fn intersect_modes(branch: BranchMode, cog: CognitiveMode) -> Result<(), CognitiveStatus> {
    match (branch, cog) {
        (_, CognitiveMode::ReadOnly | CognitiveMode::Propose) => Ok(()),
        (BranchMode::Live, CognitiveMode::Execute) => Ok(()),
        (BranchMode::Simulation, CognitiveMode::Execute) => Ok(()), // isolated branch only
        (BranchMode::Replay, CognitiveMode::Execute) => Err(CognitiveStatus::UnsupportedMode),
        (BranchMode::Training, CognitiveMode::Learn) => Ok(()),
        (BranchMode::Live, CognitiveMode::Learn) => Ok(()), // gated by verifier + promotion policy
        (BranchMode::Simulation | BranchMode::Replay, CognitiveMode::Learn) => {
            Err(CognitiveStatus::UnsupportedMode)
        }
        (BranchMode::Training, CognitiveMode::Execute) => Err(CognitiveStatus::UnsupportedMode),
    }
}

/// Declarative capability manifest submitted to [`CapabilityCompiler`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub capability_id: String,
    pub schema_version: String,
    pub class: CapabilityClass,
    pub allowed_branches: BTreeSet<BranchMode>,
    pub allowed_modes: BTreeSet<CognitiveMode>,
    pub required_scopes: BTreeSet<String>,
    pub deterministic: bool,
    pub idempotent: bool,
    pub max_steps: u64,
    pub max_output_bytes: usize,
    pub available: bool,
    /// Explicitly reject mixed descriptors combining pure ALU & external/state effects.
    #[serde(default)]
    pub declares_mixed_effects: bool,
}

/// Validated, immutable route produced by [`CapabilityCompiler::compile`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledCapabilityRoute {
    pub capability_id: String,
    pub schema_version: String,
    pub class: CapabilityClass,
    pub required_scopes: BTreeSet<String>,
    pub max_steps: u64,
    pub max_output_bytes: usize,
    pub deterministic: bool,
    pub idempotent: bool,
    pub route_digest: String,
}

/// Validates capability manifests into closed, typed native routes (`A04`).
pub struct CapabilityCompiler {
    supported_schema_major: String,
}

impl CapabilityCompiler {
    pub fn new(supported_schema_major: impl Into<String>) -> Self {
        Self {
            supported_schema_major: supported_schema_major.into(),
        }
    }

    pub fn compile(
        &self,
        manifest: &CapabilityManifest,
        branch: BranchMode,
        mode: CognitiveMode,
        granted_scopes: &BTreeSet<String>,
    ) -> Result<CompiledCapabilityRoute, (CognitiveStatus, String)> {
        if manifest.capability_id.trim().is_empty() {
            return Err((
                CognitiveStatus::InvalidInput,
                "capability_id must not be empty".to_string(),
            ));
        }
        if manifest.declares_mixed_effects {
            return Err((
                CognitiveStatus::InvalidInput,
                format!(
                    "capability {:?} mixes pure and effectful actions; split into separate descriptors",
                    manifest.capability_id
                ),
            ));
        }
        let major = manifest.schema_version.split('.').next().unwrap_or("");
        if major != self.supported_schema_major {
            return Err((
                CognitiveStatus::UnsupportedSchema,
                format!(
                    "capability {:?} schema {} does not match supported major {}",
                    manifest.capability_id, manifest.schema_version, self.supported_schema_major
                ),
            ));
        }
        if !manifest.available {
            return Err((
                CognitiveStatus::UnavailableProvider,
                format!("capability {:?} is unavailable", manifest.capability_id),
            ));
        }
        intersect_modes(branch, mode).map_err(|st| {
            (
                st,
                format!("mode intersection forbidden: {branch:?} x {mode:?}"),
            )
        })?;
        if !manifest.allowed_branches.contains(&branch) || !manifest.allowed_modes.contains(&mode) {
            return Err((
                CognitiveStatus::UnsupportedMode,
                format!(
                    "capability {:?} forbids {branch:?}/{mode:?}",
                    manifest.capability_id
                ),
            ));
        }
        // External device actions are strictly forbidden in non-LIVE branches.
        if manifest.class.is_external() && branch != BranchMode::Live {
            return Err((
                CognitiveStatus::UnsupportedMode,
                format!(
                    "external action {:?} forbidden in {branch:?}",
                    manifest.capability_id
                ),
            ));
        }
        for req in &manifest.required_scopes {
            if !granted_scopes.contains(req) {
                return Err((
                    CognitiveStatus::Denied,
                    format!(
                        "missing required scope {req:?} for capability {:?}",
                        manifest.capability_id
                    ),
                ));
            }
        }
        let bytes = serde_json::to_vec(&serde_json::json!({
            "id": manifest.capability_id,
            "schema": manifest.schema_version,
            "class": manifest.class,
            "max_steps": manifest.max_steps,
            "max_output_bytes": manifest.max_output_bytes,
            "deterministic": manifest.deterministic,
            "idempotent": manifest.idempotent,
        }))
        .map_err(|e| (CognitiveStatus::Failed, e.to_string()))?;
        Ok(CompiledCapabilityRoute {
            capability_id: manifest.capability_id.clone(),
            schema_version: manifest.schema_version.clone(),
            class: manifest.class,
            required_scopes: manifest.required_scopes.clone(),
            max_steps: manifest.max_steps,
            max_output_bytes: manifest.max_output_bytes,
            deterministic: manifest.deterministic,
            idempotent: manifest.idempotent,
            route_digest: blake3::hash(&bytes).to_hex().to_string(),
        })
    }
}

/// Wired `G27` compute provider registry enforcing explicit failure and numeric tolerance.
pub struct ProviderRegistry {
    providers: BTreeMap<String, Box<dyn ComputeProvider + Send + Sync>>,
    reference: CpuReferenceProvider,
    max_abs_tolerance: f64,
}

impl ProviderRegistry {
    pub fn new(max_abs_tolerance: f64) -> Self {
        let mut providers: BTreeMap<String, Box<dyn ComputeProvider + Send + Sync>> =
            BTreeMap::new();
        let cpu = CpuReferenceProvider;
        providers.insert(cpu.id().to_string(), Box::new(cpu));
        Self {
            providers,
            reference: CpuReferenceProvider,
            max_abs_tolerance,
        }
    }

    pub fn register(&mut self, provider: Box<dyn ComputeProvider + Send + Sync>) {
        self.providers.insert(provider.id().to_string(), provider);
    }

    /// Execute `dot_f64` strictly on the selected provider — ZERO silent fallback.
    pub fn dot_f64(&self, provider_id: &str, a: &[f64], b: &[f64]) -> Result<f64, CognitiveStatus> {
        let Some(p) = self.providers.get(provider_id) else {
            return Err(CognitiveStatus::UnavailableProvider);
        };
        match p.dot_f64(a, b) {
            Ok(val) if val.is_finite() => Ok(val),
            Ok(_) => Err(CognitiveStatus::Failed),
            Err(ProviderError::UnsupportedOperation) => Err(CognitiveStatus::InvalidInput),
            Err(ProviderError::DeviceUnavailable) => Err(CognitiveStatus::UnavailableProvider),
        }
    }

    /// Verify a candidate provider against the CPU reference within `max_abs_tolerance`.
    pub fn verify_equivalence(
        &self,
        provider_id: &str,
        a: &[f64],
        b: &[f64],
    ) -> Result<f64, CognitiveStatus> {
        let ref_val = self
            .reference
            .dot_f64(a, b)
            .map_err(|_| CognitiveStatus::InvalidInput)?;
        let got = self.dot_f64(provider_id, a, b)?;
        let drift = (got - ref_val).abs();
        if !drift.is_finite() || drift > self.max_abs_tolerance {
            return Err(CognitiveStatus::Conflict);
        }
        Ok(drift)
    }
}

/// Wired `G28` resource-ceiling enforcer covering steps, expansions, bytes, deadline, and cycles.
#[derive(Clone, Debug)]
pub struct ScopedBudgetEnforcer {
    budget: ExecutionBudget,
    deadline_ms: u64,
    used_output_bytes: usize,
    visited_nodes: BTreeSet<String>,
    allow_cycles: bool,
}

impl ScopedBudgetEnforcer {
    pub fn new(
        max_steps: u64,
        max_expansions: u64,
        max_output_bytes: usize,
        deadline_ms: u64,
        allow_cycles: bool,
    ) -> Self {
        Self {
            budget: ExecutionBudget::new(max_steps, max_expansions, max_output_bytes),
            deadline_ms,
            used_output_bytes: 0,
            visited_nodes: BTreeSet::new(),
            allow_cycles,
        }
    }

    pub fn remaining_steps(&self) -> u64 {
        self.budget.remaining_steps
    }

    pub fn remaining_expansions(&self) -> u64 {
        self.budget.remaining_expansions
    }

    pub fn check_deadline(&self, now_ms: u64) -> Result<(), CognitiveStatus> {
        if now_ms > self.deadline_ms {
            return Err(CognitiveStatus::Timeout);
        }
        Ok(())
    }

    pub fn enter_node(&mut self, node_id: &str, now_ms: u64) -> Result<(), CognitiveStatus> {
        self.check_deadline(now_ms)?;
        self.budget
            .consume_step()
            .map_err(|_: KernelError| CognitiveStatus::BudgetExhausted)?;
        if !self.allow_cycles && !self.visited_nodes.insert(node_id.to_string()) {
            return Err(CognitiveStatus::BudgetExhausted);
        }
        Ok(())
    }

    pub fn consume_expansion(&mut self, count: u64) -> Result<(), CognitiveStatus> {
        self.budget
            .consume_expansion(count)
            .map_err(|_: KernelError| CognitiveStatus::BudgetExhausted)
    }

    pub fn charge_output_bytes(&mut self, bytes: usize) -> Result<(), CognitiveStatus> {
        let next = self
            .used_output_bytes
            .checked_add(bytes)
            .ok_or(CognitiveStatus::BudgetExhausted)?;
        if next > self.budget.max_output_bytes {
            return Err(CognitiveStatus::BudgetExhausted);
        }
        self.used_output_bytes = next;
        Ok(())
    }

    /// Derive a strictly narrower child budget (child cannot exceed parent ceilings).
    pub fn derive_child(
        &self,
        max_steps: u64,
        max_expansions: u64,
        max_output_bytes: usize,
        deadline_ms: u64,
    ) -> Self {
        let child_budget = self.budget.derive_child(max_steps, max_expansions);
        let capped_bytes = self
            .budget
            .max_output_bytes
            .saturating_sub(self.used_output_bytes)
            .min(max_output_bytes);
        Self {
            budget: ExecutionBudget::new(
                child_budget.remaining_steps,
                child_budget.remaining_expansions,
                capped_bytes,
            ),
            deadline_ms: self.deadline_ms.min(deadline_ms),
            used_output_bytes: 0,
            visited_nodes: BTreeSet::new(),
            allow_cycles: self.allow_cycles,
        }
    }
}
