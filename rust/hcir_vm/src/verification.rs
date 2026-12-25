//! Exact 7-stage ordered verification pipeline (`kernel/verification.py:752–760`).
//!
//! Order is strictly immutable:
//! 1. `BranchModeVerifier`
//! 2. `ScopeVerifier`
//! 3. `SchemaVerifier`
//! 4. `NormativeMonotonicityVerifier`
//! 5. `ResourceVerifier`
//! 6. `ConstitutionalVerifier`
//! 7. `PolicyVerifier`

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::abi::{intersect_modes, BranchMode, CapabilityClass, CognitiveMode, CognitiveStatus};

/// Exact ordered verification stage identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStageKind {
    BranchModeVerifier,
    ScopeVerifier,
    SchemaVerifier,
    NormativeMonotonicityVerifier,
    ResourceVerifier,
    ConstitutionalVerifier,
    PolicyVerifier,
}

impl VerificationStageKind {
    pub const ORDERED: [VerificationStageKind; 7] = [
        Self::BranchModeVerifier,
        Self::ScopeVerifier,
        Self::SchemaVerifier,
        Self::NormativeMonotonicityVerifier,
        Self::ResourceVerifier,
        Self::ConstitutionalVerifier,
        Self::PolicyVerifier,
    ];
}

/// Complete immutable snapshot evaluated by all 7 verification stages.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerificationContext {
    pub branch_mode: BranchMode,
    pub cognitive_mode: CognitiveMode,
    pub capability_class: CapabilityClass,
    pub authenticated_principal: Option<String>,
    pub granted_scopes: BTreeSet<String>,
    pub required_scopes: BTreeSet<String>,
    pub grant_expired: bool,
    pub grant_revoked: bool,
    pub schema_valid: bool,
    pub schema_version_supported: bool,
    /// Lower numbers are more authoritative (e.g. 0 = constitutional, 1 = principal, 2 = learned).
    pub existing_normative_tier: u8,
    pub proposed_normative_tier: u8,
    pub attempts_verifier_modification: bool,
    pub requested_steps: u64,
    pub max_steps: u64,
    pub requested_bytes: usize,
    pub max_bytes: usize,
    pub deadline_ms: u64,
    pub now_ms: u64,
    pub tainted_evidence_for_privileged_op: bool,
    pub violates_constitutional_rule: bool,
    pub policy_allows: bool,
    pub requires_human_intervention: bool,
}

/// Structured outcome of executing the 7-stage verification pipeline.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerificationVerdict {
    pub approved: bool,
    pub stages_passed: Vec<VerificationStageKind>,
    pub failed_stage: Option<VerificationStageKind>,
    pub status: CognitiveStatus,
    pub reason: Option<String>,
}

/// Stateless 7-stage ordered verifier.
#[derive(Default)]
pub struct VerificationPipeline;

impl VerificationPipeline {
    pub fn new() -> Self {
        Self
    }

    pub fn verify(&self, ctx: &VerificationContext) -> VerificationVerdict {
        let mut passed = Vec::with_capacity(7);

        // Stage 1: BranchModeVerifier
        if let Err(st) = intersect_modes(ctx.branch_mode, ctx.cognitive_mode) {
            return fail(
                passed,
                VerificationStageKind::BranchModeVerifier,
                st,
                "branch/cognitive mode combination forbidden",
            );
        }
        if ctx.capability_class.is_external() && ctx.branch_mode != BranchMode::Live {
            return fail(
                passed,
                VerificationStageKind::BranchModeVerifier,
                CognitiveStatus::UnsupportedMode,
                "external actions forbidden outside LIVE branch",
            );
        }
        if ctx.capability_class.is_effectful() && ctx.cognitive_mode == CognitiveMode::ReadOnly {
            return fail(
                passed,
                VerificationStageKind::BranchModeVerifier,
                CognitiveStatus::UnsupportedMode,
                "effectful capability forbidden in ReadOnly mode",
            );
        }
        passed.push(VerificationStageKind::BranchModeVerifier);

        // Stage 2: ScopeVerifier
        if ctx.authenticated_principal.is_none() || ctx.grant_expired || ctx.grant_revoked {
            return fail(
                passed,
                VerificationStageKind::ScopeVerifier,
                CognitiveStatus::Denied,
                "missing, expired, or revoked principal authority",
            );
        }
        for req in &ctx.required_scopes {
            if !ctx.granted_scopes.contains(req) {
                return fail(
                    passed,
                    VerificationStageKind::ScopeVerifier,
                    CognitiveStatus::Denied,
                    &format!("missing required scope {req:?}"),
                );
            }
        }
        passed.push(VerificationStageKind::ScopeVerifier);

        // Stage 3: SchemaVerifier
        if !ctx.schema_version_supported {
            return fail(
                passed,
                VerificationStageKind::SchemaVerifier,
                CognitiveStatus::UnsupportedSchema,
                "unsupported schema version",
            );
        }
        if !ctx.schema_valid {
            return fail(
                passed,
                VerificationStageKind::SchemaVerifier,
                CognitiveStatus::InvalidInput,
                "payload schema validation failed",
            );
        }
        passed.push(VerificationStageKind::SchemaVerifier);

        // Stage 4: NormativeMonotonicityVerifier
        if ctx.attempts_verifier_modification
            || ctx.proposed_normative_tier > ctx.existing_normative_tier
        {
            return fail(
                passed,
                VerificationStageKind::NormativeMonotonicityVerifier,
                CognitiveStatus::Denied,
                "normative weakening or verifier modification forbidden",
            );
        }
        passed.push(VerificationStageKind::NormativeMonotonicityVerifier);

        // Stage 5: ResourceVerifier
        if ctx.now_ms > ctx.deadline_ms {
            return fail(
                passed,
                VerificationStageKind::ResourceVerifier,
                CognitiveStatus::Timeout,
                "deadline exceeded",
            );
        }
        if ctx.requested_steps > ctx.max_steps || ctx.requested_bytes > ctx.max_bytes {
            return fail(
                passed,
                VerificationStageKind::ResourceVerifier,
                CognitiveStatus::BudgetExhausted,
                "requested work or bytes exceeds ceiling",
            );
        }
        passed.push(VerificationStageKind::ResourceVerifier);

        // Stage 6: ConstitutionalVerifier
        if ctx.violates_constitutional_rule || ctx.tainted_evidence_for_privileged_op {
            return fail(
                passed,
                VerificationStageKind::ConstitutionalVerifier,
                CognitiveStatus::Denied,
                "constitutional invariant or taint firewall violated",
            );
        }
        passed.push(VerificationStageKind::ConstitutionalVerifier);

        // Stage 7: PolicyVerifier
        if ctx.requires_human_intervention {
            return fail(
                passed,
                VerificationStageKind::PolicyVerifier,
                CognitiveStatus::PendingIntervention,
                "policy requires human intervention before dispatch",
            );
        }
        if !ctx.policy_allows {
            return fail(
                passed,
                VerificationStageKind::PolicyVerifier,
                CognitiveStatus::Denied,
                "policy denied operation",
            );
        }
        passed.push(VerificationStageKind::PolicyVerifier);

        VerificationVerdict {
            approved: true,
            stages_passed: passed,
            failed_stage: None,
            status: CognitiveStatus::Ok,
            reason: None,
        }
    }
}

fn fail(
    stages_passed: Vec<VerificationStageKind>,
    stage: VerificationStageKind,
    status: CognitiveStatus,
    reason: &str,
) -> VerificationVerdict {
    VerificationVerdict {
        approved: false,
        stages_passed,
        failed_stage: Some(stage),
        status,
        reason: Some(reason.to_string()),
    }
}
