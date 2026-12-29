//! Closed pure-Rust 84-capability descriptor registry & governed dispatcher
//! covering every entry in `capability_contract_matrix.tsv`.
//!
//! Guarantees:
//! - Every dispatch compiles through [`CapabilityCompiler`] and runs all 7 stages of
//!   [`VerificationPipeline`].
//! - `code.python_ast` is marked `available: false` (zero Python fallback ->
//!   `CognitiveStatus::UnavailableProvider`).
//! - `math.discover` is strictly `CapabilityClass::Proposal` (`CU-006`).
//! - All 7 `motor.*` capabilities are `CapabilityClass::ExternalAction` (`Live` + `Execute` only).
//! - All `StateWrite`/`ExternalAction`/`LearningPromotion` capabilities are forbidden in `ReadOnly`.
//! - Every denied or unsupported dispatch guarantees `effects_committed == 0`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::abi::{
    BranchMode, CapabilityClass, CapabilityCompiler, CapabilityManifest, CognitiveMode,
    CognitiveStatus,
};
use crate::capability_context::{
    estimate_requested_steps, CapabilityAuthoritySnapshot, ScopedCapabilityPort,
};
use crate::capability_handlers::execute_non_math_handler_with_mode;
use crate::verification::{VerificationContext, VerificationPipeline, VerificationStageKind};
use crate::vm::{SyscallRouter, VmError};

/// Exact ordered list of all 84 capability names in `capability_contract_matrix.tsv`.
pub const ALL_84_CAPABILITY_NAMES: [&str; 84] = [
    "agents.delegate",
    "agents.list",
    "agents.register",
    "agents.remove",
    "agents.status",
    "audio.clear",
    "audio.emit_patch",
    "audio.project_graph",
    "canvas.clear",
    "canvas.emit_patch",
    "canvas.project_graph",
    "code.python_ast",
    "discourse.compose",
    "execution.sandbox_run",
    "fs.list",
    "fs.read",
    "fs.search",
    "git.status",
    "knowledge.explain",
    "knowledge.explain_how",
    "knowledge.explain_why",
    "knowledge.ingest",
    "math.bayesian_posterior_update",
    "math.bellman_risk_backup",
    "math.cardinality_propagate",
    "math.collision_cone",
    "math.connected_components",
    "math.discover",
    "math.eval",
    "math.fuzzy.bipolar",
    "math.fuzzy.compose",
    "math.fuzzy.eval",
    "math.fuzzy.hedge",
    "math.fuzzy.membership",
    "math.geodesic_field",
    "math.set_cardinality",
    "math.symmetry_score",
    "math.term_eval",
    "math.term_unify",
    "math.topology_cuts",
    "memory.forget",
    "memory.recall",
    "memory.store",
    "motion.clear",
    "motion.emit_patch",
    "motion.project_graph",
    "motor.activate",
    "motor.align",
    "motor.drop",
    "motor.interact",
    "motor.manipulate",
    "motor.navigate",
    "motor.pickup",
    "multimodal.bind_book_knowledge",
    "multimodal.correlate_scene",
    "multimodal.dialogue",
    "multimodal.learn_speech",
    "multimodal.learn_visual",
    "multimodal.resolve_curiosity",
    "multimodal.synthesize_speech",
    "multimodal.verify_book_beliefs",
    "planning.expand",
    "planning.generate_candidates",
    "planning.validate",
    "routing.resolve_route",
    "sensory.clear",
    "sensory.emit_patch",
    "sensory.project_graph",
    "web.fetch",
    "web.search",
    "world.assess_metacognitive_agency",
    "world.evaluate_error",
    "world.evaluate_prediction_error",
    "world.path_integrate_odometry",
    "world.predict",
    "world.predict_outcome",
    "world.predictive_coding_cycle",
    "world.query_state",
    "world.select_action",
    "world.superposition_rollout",
    "world.sync_digital_twin",
    "world.sync_twin",
    "world.synthesize_skills",
    "world_prediction",
];

/// Terminal outcome emitted by [`NativeCapabilityRegistry::dispatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityOutcome {
    pub capability_id: String,
    pub status: CognitiveStatus,
    pub class: Option<CapabilityClass>,
    pub failed_stage: Option<VerificationStageKind>,
    pub effects_committed: u64,
    pub payload: serde_json::Value,
    pub detail: Option<String>,
}

/// Authoritative native registry holding validated manifests for all 84 capabilities.
///
/// Stateless with respect to tenant/workspace memory: stateful capabilities MUST be
/// invoked via [`Self::dispatch_scoped`] with a caller-bound [`ScopedCapabilityPort`]
/// (zero hidden process-local fallback maps).
pub struct NativeCapabilityRegistry {
    manifests: BTreeMap<String, CapabilityManifest>,
    compiler: CapabilityCompiler,
    verifier: VerificationPipeline,
}

impl NativeCapabilityRegistry {
    pub fn with_all_84() -> Self {
        let mut manifests = BTreeMap::new();
        for name in ALL_84_CAPABILITY_NAMES {
            manifests.insert(name.to_string(), build_manifest(name));
        }
        Self {
            manifests,
            compiler: CapabilityCompiler::new("1"),
            verifier: VerificationPipeline::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.manifests.len()
    }

    pub fn is_empty(&self) -> bool {
        self.manifests.is_empty()
    }

    pub fn get(&self, capability_id: &str) -> Option<&CapabilityManifest> {
        self.manifests.get(capability_id)
    }

    pub fn names(&self) -> Vec<&str> {
        self.manifests.keys().map(String::as_str).collect()
    }

    /// Derive the default least-privilege [`CognitiveMode`] from a capability's manifest.
    pub fn preferred_mode(&self, capability_id: &str) -> Option<CognitiveMode> {
        let m = self.manifests.get(capability_id)?;
        Some(match m.class {
            CapabilityClass::PureAlu | CapabilityClass::ScopedRead => CognitiveMode::ReadOnly,
            CapabilityClass::Proposal => CognitiveMode::Propose,
            CapabilityClass::StateWrite | CapabilityClass::ExternalAction => CognitiveMode::Execute,
            CapabilityClass::LearningPromotion => CognitiveMode::Learn,
        })
    }

    /// Compile, 7-stage verify, and execute a stateless capability request.
    /// Stateful capabilities fail closed with `UnavailableProvider` unless invoked
    /// via [`Self::dispatch_scoped`] with a live [`ScopedCapabilityPort`].
    /// Any denied, unavailable, or invalid call guarantees `effects_committed == 0`.
    pub fn dispatch(
        &self,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        principal: Option<&str>,
        granted_scopes: &BTreeSet<String>,
        args: &serde_json::Value,
    ) -> CapabilityOutcome {
        let now = current_wall_ms();
        let auth = CapabilityAuthoritySnapshot::stateless(
            principal,
            granted_scopes,
            now,
            now.saturating_add(30_000),
        );
        self.dispatch_internal(capability_id, branch, mode, &auth, args, None, None)
    }

    /// Compile, 7-stage verify, and execute a capability request backed by a
    /// live caller-scoped [`ScopedCapabilityPort`] (`W01`).
    ///
    /// Guarantees:
    /// - Measured `requested_bytes` & `requested_steps` passed to `ResourceVerifier`.
    /// - Live authority snapshot (`now_ms`, `deadline_ms`, `grant_expired`, `grant_revoked`,
    ///   `policy_allows`, `tainted_evidence_for_privileged_op`, `requires_human_intervention`).
    /// - Fresh `recheck_authority` immediately before executing any handler.
    /// - `BranchMode::Simulation` refuses non-simulation ports (zero accidental live writes).
    pub fn dispatch_scoped(
        &self,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        port: &mut dyn ScopedCapabilityPort,
        args: &serde_json::Value,
    ) -> CapabilityOutcome {
        let auth = port.authority();
        self.dispatch_internal(capability_id, branch, mode, &auth, args, Some(port), None)
    }

    /// Compile, 7-stage verify, and execute a capability request with an optional
    /// authoritative [`hbllm_hcir_kernel::WorkspaceHandle`] for graph-only operations.
    /// Operational non-graph state (`agents.*`, modality buffers, prototypes, twin)
    /// requires [`Self::dispatch_scoped`] and fails closed here with `UnavailableProvider`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_with_workspace(
        &self,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        principal: Option<&str>,
        granted_scopes: &BTreeSet<String>,
        args: &serde_json::Value,
        ws: Option<&hbllm_hcir_kernel::WorkspaceHandle>,
    ) -> CapabilityOutcome {
        let now = current_wall_ms();
        let auth = CapabilityAuthoritySnapshot::stateless(
            principal,
            granted_scopes,
            now,
            now.saturating_add(30_000),
        );
        self.dispatch_internal(capability_id, branch, mode, &auth, args, None, ws)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_internal(
        &self,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        auth: &CapabilityAuthoritySnapshot,
        args: &serde_json::Value,
        port: Option<&mut dyn ScopedCapabilityPort>,
        ws: Option<&hbllm_hcir_kernel::WorkspaceHandle>,
    ) -> CapabilityOutcome {
        let Some(manifest) = self.manifests.get(capability_id) else {
            return CapabilityOutcome {
                capability_id: capability_id.to_string(),
                status: CognitiveStatus::InvalidInput,
                class: None,
                failed_stage: Some(VerificationStageKind::SchemaVerifier),
                effects_committed: 0,
                payload: serde_json::json!(null),
                detail: Some("unknown capability".to_string()),
            };
        };

        let requested_bytes = serde_json::to_vec(args).map_or(usize::MAX, |b| b.len());
        let requested_steps = estimate_requested_steps(capability_id, args);
        let schema_valid = (args.is_object() || args.is_null())
            && validate_capability_args_shape(capability_id, args);

        // 1. Run 7-stage verifier BEFORE invoking any handler using real measured fields.
        let vctx = VerificationContext {
            branch_mode: branch,
            cognitive_mode: mode,
            capability_class: manifest.class,
            authenticated_principal: auth.principal_id.clone(),
            granted_scopes: auth.granted_scopes.clone(),
            required_scopes: manifest.required_scopes.clone(),
            grant_expired: auth.grant_expired || auth.now_ms > auth.deadline_ms,
            grant_revoked: auth.grant_revoked,
            schema_valid,
            schema_version_supported: auth.schema_version_supported,
            existing_normative_tier: auth.existing_normative_tier,
            proposed_normative_tier: auth.proposed_normative_tier,
            attempts_verifier_modification: auth.attempts_verifier_modification,
            requested_steps,
            max_steps: manifest.max_steps,
            requested_bytes,
            max_bytes: manifest.max_output_bytes,
            deadline_ms: auth.deadline_ms,
            now_ms: auth.now_ms,
            tainted_evidence_for_privileged_op: auth.tainted_evidence_for_privileged_op
                && manifest.class.is_effectful(),
            violates_constitutional_rule: auth.violates_constitutional_rule,
            policy_allows: auth.policy_allows,
            requires_human_intervention: auth.requires_human_intervention,
        };
        let verdict = self.verifier.verify(&vctx);
        if !verdict.approved {
            return CapabilityOutcome {
                capability_id: capability_id.to_string(),
                status: verdict.status,
                class: Some(manifest.class),
                failed_stage: verdict.failed_stage,
                effects_committed: 0,
                payload: serde_json::json!(null),
                detail: verdict.reason,
            };
        }

        // 2. Compile manifest into closed native route (enforces availability & mode intersection).
        let route = match self
            .compiler
            .compile(manifest, branch, mode, &auth.granted_scopes)
        {
            Ok(r) => r,
            Err((status, msg)) => {
                return CapabilityOutcome {
                    capability_id: capability_id.to_string(),
                    status,
                    class: Some(manifest.class),
                    failed_stage: None,
                    effects_committed: 0,
                    payload: serde_json::json!(null),
                    detail: Some(msg),
                };
            }
        };

        // 3. Enforce simulation isolation & recheck live authority immediately before dispatch.
        if let Some(p) = port.as_deref() {
            if branch == BranchMode::Simulation
                && manifest.class.is_effectful()
                && !p.is_simulation()
            {
                return CapabilityOutcome {
                    capability_id: capability_id.to_string(),
                    status: CognitiveStatus::UnsupportedMode,
                    class: Some(route.class),
                    failed_stage: Some(VerificationStageKind::BranchModeVerifier),
                    effects_committed: 0,
                    payload: serde_json::json!(null),
                    detail: Some("simulation branch requires an isolated simulation port".into()),
                };
            }
            if let Err((status, msg)) = p.recheck_authority(&route.required_scopes) {
                return CapabilityOutcome {
                    capability_id: capability_id.to_string(),
                    status,
                    class: Some(route.class),
                    failed_stage: Some(VerificationStageKind::ScopeVerifier),
                    effects_committed: 0,
                    payload: serde_json::json!(null),
                    detail: Some(msg),
                };
            }
        }

        // 4. Execute pure-Rust handler with fail-closed validation on missing/invalid inputs.
        let handler_res = execute_native_handler(
            capability_id,
            route.class,
            mode,
            auth.principal_id.as_deref(),
            args,
            port,
            ws,
        );
        match handler_res {
            Ok((status, effects_committed, payload)) => CapabilityOutcome {
                capability_id: capability_id.to_string(),
                status,
                class: Some(route.class),
                failed_stage: None,
                effects_committed,
                payload,
                detail: None,
            },
            Err((status, msg)) => CapabilityOutcome {
                capability_id: capability_id.to_string(),
                status,
                class: Some(route.class),
                failed_stage: None,
                effects_committed: 0,
                payload: serde_json::json!(null),
                detail: Some(msg),
            },
        }
    }
}

fn current_wall_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn validate_capability_args_shape(name: &str, args: &serde_json::Value) -> bool {
    if name == "world.evaluate_error" || name == "world.evaluate_prediction_error" {
        return true;
    }
    if let Some(obj) = args.as_object() {
        if let Some(id) = obj.get("id").or_else(|| obj.get("key")) {
            if !id.is_string() {
                return false;
            }
        }
    }
    true
}

fn classify_capability(name: &str) -> (CapabilityClass, bool, &'static str) {
    match name {
        // Python AST interpreter retired from pure-Rust runtime (zero Python fallback).
        "code.python_ast" => (CapabilityClass::PureAlu, false, "code.read"),
        // CU-006: math.discover emits proposals only, never mutates state as PureAlu.
        "math.discover" => (CapabilityClass::Proposal, true, "math.propose"),
        // All other math.* are pure ALUs.
        n if n.starts_with("math.") => (CapabilityClass::PureAlu, true, "math.read"),
        // Motor actuators require ExternalAction (Live + Execute only).
        n if n.starts_with("motor.") => (CapabilityClass::ExternalAction, true, "motor.actuate"),
        // Learning promotions require Learn mode (Training or Live).
        "multimodal.bind_book_knowledge"
        | "multimodal.learn_speech"
        | "multimodal.learn_visual"
        | "world.synthesize_skills" => (CapabilityClass::LearningPromotion, true, "learning.write"),
        // State writes forbidden in ReadOnly mode.
        "agents.delegate"
        | "agents.register"
        | "agents.remove"
        | "audio.clear"
        | "audio.emit_patch"
        | "canvas.clear"
        | "canvas.emit_patch"
        | "motion.clear"
        | "motion.emit_patch"
        | "sensory.clear"
        | "sensory.emit_patch"
        | "knowledge.ingest"
        | "memory.store"
        | "memory.forget"
        | "world.sync_digital_twin"
        | "world.sync_twin" => (CapabilityClass::StateWrite, true, "state.write"),
        // Sandboxed external/IO reads.
        "execution.sandbox_run"
        | "web.fetch"
        | "web.search"
        | "fs.list"
        | "fs.read"
        | "fs.search"
        | "git.status" => (CapabilityClass::ScopedRead, true, "io.read"),
        // Proposals (no state mutation).
        "planning.expand" | "planning.generate_candidates" | "planning.validate" => {
            (CapabilityClass::Proposal, true, "planning.read")
        }
        // Remaining scoped read/query/project operations.
        _ => (CapabilityClass::ScopedRead, true, "kb.read"),
    }
}

fn build_manifest(name: &str) -> CapabilityManifest {
    let (class, available, scope) = classify_capability(name);
    let (allowed_branches, allowed_modes) = match class {
        CapabilityClass::PureAlu | CapabilityClass::ScopedRead => (
            BTreeSet::from([
                BranchMode::Live,
                BranchMode::Simulation,
                BranchMode::Replay,
                BranchMode::Training,
            ]),
            BTreeSet::from([
                CognitiveMode::ReadOnly,
                CognitiveMode::Propose,
                CognitiveMode::Execute,
                CognitiveMode::Learn,
            ]),
        ),
        CapabilityClass::Proposal => (
            BTreeSet::from([
                BranchMode::Live,
                BranchMode::Simulation,
                BranchMode::Replay,
                BranchMode::Training,
            ]),
            BTreeSet::from([
                CognitiveMode::ReadOnly,
                CognitiveMode::Propose,
                CognitiveMode::Execute,
            ]),
        ),
        CapabilityClass::StateWrite => (
            BTreeSet::from([BranchMode::Live, BranchMode::Simulation]),
            BTreeSet::from([CognitiveMode::Execute]),
        ),
        CapabilityClass::ExternalAction => (
            BTreeSet::from([BranchMode::Live]),
            BTreeSet::from([CognitiveMode::Execute]),
        ),
        CapabilityClass::LearningPromotion => (
            BTreeSet::from([BranchMode::Live, BranchMode::Training]),
            BTreeSet::from([CognitiveMode::Learn]),
        ),
    };

    CapabilityManifest {
        capability_id: name.to_string(),
        schema_version: "1.0.0".to_string(),
        class,
        allowed_branches,
        allowed_modes,
        required_scopes: BTreeSet::from([scope.to_string()]),
        deterministic: class != CapabilityClass::ExternalAction,
        idempotent: !matches!(
            class,
            CapabilityClass::ExternalAction | CapabilityClass::StateWrite
        ),
        max_steps: 100,
        max_output_bytes: 65_536,
        available,
        declares_mixed_effects: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_native_handler(
    name: &str,
    class: CapabilityClass,
    mode: CognitiveMode,
    principal: Option<&str>,
    args: &serde_json::Value,
    port: Option<&mut dyn ScopedCapabilityPort>,
    ws: Option<&hbllm_hcir_kernel::WorkspaceHandle>,
) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
    match name {
        "math.eval" => {
            let a = args.get("a").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let b = args.get("b").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if !a.is_finite() || !b.is_finite() {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "non-finite math.eval operand".to_string(),
                ));
            }
            Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({"value": a + b, "exact": false}),
            ))
        }
        "math.fuzzy.eval" | "math.fuzzy.membership" => {
            let a = args.get("a").and_then(|v| v.as_f64()).unwrap_or(0.5);
            let b = args.get("b").and_then(|v| v.as_f64()).unwrap_or(1.0);
            if !a.is_finite() || !b.is_finite() {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "non-finite fuzzy operand".to_string(),
                ));
            }
            Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({"grade": (a * b).clamp(0.0, 1.0)}),
            ))
        }
        "math.fuzzy.hedge" => math_fuzzy_hedge(args),
        "math.fuzzy.compose" => math_fuzzy_compose(args),
        "math.fuzzy.bipolar" => math_fuzzy_bipolar(args),
        "math.bayesian_posterior_update" => math_bayesian_posterior_update(args),
        "math.bellman_risk_backup" => math_bellman_risk_backup(args),
        "math.set_cardinality" => math_set_cardinality(args),
        "math.cardinality_propagate" => math_cardinality_propagate(args),
        "math.connected_components" => math_connected_components(args),
        "math.geodesic_field" => math_geodesic_field(args),
        "math.collision_cone" => math_collision_cone(args),
        "math.symmetry_score" => math_symmetry_score(args),
        "math.topology_cuts" => math_topology_cuts(args),
        "math.term_eval" => math_term_eval(args),
        "math.term_unify" => math_term_unify(args),
        "math.discover" => math_discover(args),
        "planning.validate" => {
            if let Some(p) = port {
                return p.plan_capability(name, args);
            }
            if args.get("steps").is_some() {
                return Err((
                    CognitiveStatus::UnavailableProvider,
                    "DAG planner backend requires a scoped workspace port".to_string(),
                ));
            }
            let cost = args.get("cost").and_then(|v| v.as_u64()).unwrap_or(0);
            let limit = args
                .get("budget_limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(100);
            if cost > limit {
                return Err((
                    CognitiveStatus::BudgetExhausted,
                    format!("plan cost {cost} exceeds budget {limit}"),
                ));
            }
            Ok((
                CognitiveStatus::ProposalOnly,
                0,
                serde_json::json!({"valid": true, "cost": cost}),
            ))
        }
        "planning.generate_candidates" => {
            if args
                .get("fail_closed_missing_solver")
                .and_then(|v| v.as_bool())
                == Some(true)
            {
                return Err((
                    CognitiveStatus::UnavailableProvider,
                    "solver unavailable; zero fabricated candidates (CU-007)".to_string(),
                ));
            }
            if let Some(p) = port {
                return p.plan_capability(name, args);
            }
            Ok((
                CognitiveStatus::ProposalOnly,
                0,
                serde_json::json!({"candidates": []}),
            ))
        }
        "world.evaluate_error" | "world.evaluate_prediction_error" => {
            if args.get("expected").is_some() || args.get("actual").is_some() {
                return score_world_states(args);
            }
            let pred = args.get("predicted").and_then(|v| v.as_f64());
            let obs = args.get("observed").and_then(|v| v.as_f64());
            match (pred, obs) {
                (Some(p), Some(o)) if p.is_finite() && o.is_finite() => Ok((
                    CognitiveStatus::Ok,
                    0,
                    serde_json::json!({"abs_error": (o - p).abs()}),
                )),
                _ => Err((
                    CognitiveStatus::InvalidInput,
                    "predicted and observed finite numbers required (CU-008)".to_string(),
                )),
            }
        }
        "world.predict" | "world.predict_outcome" | "world_prediction" => {
            if args.get("kernel_present").and_then(|v| v.as_bool()) == Some(false) {
                return Err((
                    CognitiveStatus::UnavailableProvider,
                    "world kernel absent; failing closed (CU-008)".to_string(),
                ));
            }
            if let Some(p) = port {
                return p.world_predict(name, args);
            }
            Err((
                CognitiveStatus::UnavailableProvider,
                "world prediction requires a workspace-backed model (fail closed, W05)".to_string(),
            ))
        }
        _ => execute_non_math_handler_with_mode(name, class, mode, principal, args, port, ws),
    }
}

// ── CapabilitySyscallRouter: bridges VM EXECUTE -> 7-stage verified registry ─

/// [`SyscallRouter`] implementation dispatching every VM `Opcode::Execute`
/// through [`NativeCapabilityRegistry::dispatch`] (compiler + 7-stage verifier).
pub struct CapabilitySyscallRouter {
    registry: Arc<NativeCapabilityRegistry>,
    branch: BranchMode,
    mode: CognitiveMode,
    principal: Option<String>,
    granted_scopes: BTreeSet<String>,
}

impl CapabilitySyscallRouter {
    pub fn new(
        registry: Arc<NativeCapabilityRegistry>,
        branch: BranchMode,
        mode: CognitiveMode,
        principal: Option<String>,
        granted_scopes: BTreeSet<String>,
    ) -> Self {
        Self {
            registry,
            branch,
            mode,
            principal,
            granted_scopes,
        }
    }
}

impl SyscallRouter for CapabilitySyscallRouter {
    fn execute(
        &self,
        capability: &str,
        params: &BTreeMap<String, serde_json::Value>,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
    ) -> Result<serde_json::Value, VmError> {
        let mut obj = serde_json::Map::new();
        for (k, v) in params {
            if k != "capability" && k != "bind" {
                obj.insert(k.clone(), v.clone());
            }
        }
        // Also unwrap nested `params.args` object if caller passed one.
        let args_val = if let Some(inner) = obj.get("args").and_then(|v| v.as_object()) {
            serde_json::Value::Object(inner.clone())
        } else {
            serde_json::Value::Object(obj)
        };
        let outcome = self.registry.dispatch_with_workspace(
            capability,
            self.branch,
            self.mode,
            self.principal.as_deref(),
            &self.granted_scopes,
            &args_val,
            Some(ws),
        );
        match outcome.status {
            CognitiveStatus::Ok | CognitiveStatus::Accepted | CognitiveStatus::ProposalOnly => {
                Ok(outcome.payload)
            }
            CognitiveStatus::Denied
            | CognitiveStatus::UnsupportedMode
            | CognitiveStatus::UnavailableProvider => Err(VmError::SyscallDenied(format!(
                "{capability}: {:?} ({})",
                outcome.status,
                outcome.detail.unwrap_or_default()
            ))),
            other => Err(VmError::SyscallFailed(format!(
                "{capability}: {other:?} ({})",
                outcome.detail.unwrap_or_default()
            ))),
        }
    }
}

// ── Deterministic Pure-Rust Math & Fuzzy ALUs (14 additional handlers) ───────

type AluRes = Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

fn inv(msg: impl Into<String>) -> (CognitiveStatus, String) {
    (CognitiveStatus::InvalidInput, msg.into())
}

fn require_finite(
    args: &serde_json::Value,
    key: &str,
    default: Option<f64>,
) -> Result<f64, (CognitiveStatus, String)> {
    let v = match args.get(key) {
        Some(x) => x
            .as_f64()
            .ok_or_else(|| inv(format!("{key} must be numeric")))?,
        None => default.ok_or_else(|| inv(format!("missing required numeric field {key}")))?,
    };
    if !v.is_finite() {
        return Err(inv(format!("{key} must be finite")));
    }
    Ok(v)
}

fn math_fuzzy_hedge(args: &serde_json::Value) -> AluRes {
    let g = require_finite(args, "grade", None)?;
    if !(0.0..=1.0).contains(&g) {
        return Err(inv("grade must be in [0.0, 1.0]"));
    }
    let hedge = args
        .get("hedge")
        .and_then(|v| v.as_str())
        .unwrap_or("identity");
    let out = match hedge {
        "identity" => g,
        "very" => g * g,
        "extremely" => g * g * g,
        "somewhat" | "more_or_less" => g.sqrt(),
        "slightly" => g.powf(1.5),
        "not" => 1.0 - g,
        other => return Err(inv(format!("unsupported hedge {other:?}"))),
    };
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"grade": out.clamp(0.0, 1.0), "hedge": hedge}),
    ))
}

fn math_fuzzy_compose(args: &serde_json::Value) -> AluRes {
    let parse_mat = |key: &str| -> Result<Vec<Vec<f64>>, (CognitiveStatus, String)> {
        let rows = args
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| inv(format!("{key} matrix required")))?;
        if rows.is_empty() || rows.len() > 128 {
            return Err(inv(format!("{key} row count out of bounds [1..=128]")));
        }
        let mut mat = Vec::with_capacity(rows.len());
        let mut cols = None;
        for r in rows {
            let arr = r
                .as_array()
                .ok_or_else(|| inv(format!("{key} rows must be arrays")))?;
            if arr.is_empty() || arr.len() > 128 {
                return Err(inv(format!("{key} col count out of bounds [1..=128]")));
            }
            if cols.is_some_and(|c| c != arr.len()) {
                return Err(inv(format!("{key} must be rectangular")));
            }
            cols = Some(arr.len());
            let mut row = Vec::with_capacity(arr.len());
            for x in arr {
                let f = x
                    .as_f64()
                    .ok_or_else(|| inv("matrix element must be numeric"))?;
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    return Err(inv("fuzzy matrix entries must be finite in [0.0, 1.0]"));
                }
                row.push(f);
            }
            mat.push(row);
        }
        Ok(mat)
    };
    let a = parse_mat("relation_a")?;
    let b = parse_mat("relation_b")?;
    let inner = a[0].len();
    if b.len() != inner {
        return Err(inv("relation dimension mismatch for composition"));
    }
    let mode = args
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("max_min");
    if mode != "max_min" && mode != "max_prod" {
        return Err(inv("mode must be max_min or max_prod"));
    }
    let n = b[0].len();
    let mut out = Vec::with_capacity(a.len());
    for row in &a {
        let mut orow = vec![0.0f64; n];
        for (&aik, bk_row) in row.iter().zip(b.iter()) {
            for (best, &bkj) in orow.iter_mut().zip(bk_row.iter()) {
                let comb = if mode == "max_prod" {
                    aik * bkj
                } else {
                    aik.min(bkj)
                };
                if comb > *best {
                    *best = comb;
                }
            }
        }
        out.push(orow);
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"matrix": out, "mode": mode}),
    ))
}

fn math_fuzzy_bipolar(args: &serde_json::Value) -> AluRes {
    let pos = require_finite(args, "positive", None)?;
    let neg = require_finite(args, "negative", None)?;
    if !(0.0..=1.0).contains(&pos) || !(0.0..=1.0).contains(&neg) {
        return Err(inv("bipolar degrees must be in [0.0, 1.0]"));
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "positive": pos,
            "negative": neg,
            "net": pos - neg,
            "tension": pos.min(neg),
            "total": (pos + neg).min(1.0),
            "coherent": (pos + neg) <= 1.0 + 1e-9,
        }),
    ))
}

fn math_bayesian_posterior_update(args: &serde_json::Value) -> AluRes {
    if let (Some(ps), Some(ls)) = (
        args.get("priors").and_then(|v| v.as_array()),
        args.get("likelihoods").and_then(|v| v.as_array()),
    ) {
        if ps.is_empty() || ps.len() != ls.len() {
            return Err(inv(
                "priors and likelihoods must be non-empty equal-length arrays",
            ));
        }
        let mut unnorm = Vec::with_capacity(ps.len());
        let mut sum = 0.0f64;
        for (p, l) in ps.iter().zip(ls.iter()) {
            let pv = p.as_f64().ok_or_else(|| inv("prior must be numeric"))?;
            let lv = l
                .as_f64()
                .ok_or_else(|| inv("likelihood must be numeric"))?;
            if !pv.is_finite() || !lv.is_finite() || pv < 0.0 || lv < 0.0 {
                return Err(inv("priors and likelihoods must be finite non-negative"));
            }
            let u = pv * lv;
            unnorm.push(u);
            sum += u;
        }
        if sum <= 0.0 {
            return Err(inv("zero Bayes normalization evidence"));
        }
        let posteriors: Vec<f64> = unnorm.into_iter().map(|u| u / sum).collect();
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"posteriors": posteriors, "evidence": sum}),
        ));
    }
    let prior = require_finite(args, "prior", None)?;
    let likelihood = require_finite(args, "likelihood", None)?;
    if !(0.0..=1.0).contains(&prior) || likelihood < 0.0 {
        return Err(inv("prior must be in [0,1] and likelihood >= 0"));
    }
    let fp = require_finite(args, "false_positive", Some((1.0 - likelihood).max(0.0)))?;
    if fp < 0.0 {
        return Err(inv("false_positive must be >= 0"));
    }
    let num = prior * likelihood;
    let denom = num + (1.0 - prior) * fp;
    if denom <= 0.0 {
        return Err(inv("zero Bayes normalization evidence"));
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"posterior": num / denom, "evidence": denom}),
    ))
}

fn math_bellman_risk_backup(args: &serde_json::Value) -> AluRes {
    let vals_arr = args
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv("values array required"))?;
    if vals_arr.is_empty() {
        return Err(inv("values must be non-empty"));
    }
    let mut vals = Vec::with_capacity(vals_arr.len());
    for v in vals_arr {
        let f = v
            .as_f64()
            .ok_or_else(|| inv("values entries must be numeric"))?;
        if !f.is_finite() {
            return Err(inv("values must be finite"));
        }
        vals.push(f);
    }
    let n = vals.len();
    let gamma = require_finite(args, "gamma", Some(0.95))?;
    if !(0.0..=1.0).contains(&gamma) {
        return Err(inv("gamma must be in [0.0, 1.0]"));
    }
    let risk_aversion = require_finite(args, "risk_aversion", Some(0.0))?;
    let probs = if let Some(arr) = args.get("transitions").and_then(|v| v.as_array()) {
        if arr.len() != n {
            return Err(inv("transitions length must match values"));
        }
        let mut p = Vec::with_capacity(n);
        let mut s = 0.0f64;
        for x in arr {
            let f = x
                .as_f64()
                .ok_or_else(|| inv("transition prob must be numeric"))?;
            if !f.is_finite() || f < 0.0 {
                return Err(inv("transition prob must be finite non-negative"));
            }
            p.push(f);
            s += f;
        }
        if s <= 0.0 {
            return Err(inv("transition probabilities must sum > 0"));
        }
        p.into_iter().map(|x| x / s).collect::<Vec<_>>()
    } else {
        vec![1.0 / n as f64; n]
    };
    let rewards = if let Some(arr) = args.get("rewards").and_then(|v| v.as_array()) {
        if arr.len() != n {
            return Err(inv("rewards length must match values"));
        }
        let mut r = Vec::with_capacity(n);
        for x in arr {
            let f = x.as_f64().ok_or_else(|| inv("reward must be numeric"))?;
            if !f.is_finite() {
                return Err(inv("reward must be finite"));
            }
            r.push(f);
        }
        r
    } else {
        vec![0.0; n]
    };
    let expected: f64 = probs
        .iter()
        .zip(rewards.iter().zip(vals.iter()))
        .map(|(&p, (&r, &v))| p * (r + gamma * v))
        .sum();
    let var: f64 = probs
        .iter()
        .zip(rewards.iter().zip(vals.iter()))
        .map(|(&p, (&r, &v))| {
            let diff = (r + gamma * v) - expected;
            p * diff * diff
        })
        .sum();
    let backed_up = expected - risk_aversion * var.sqrt();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"backed_up_value": backed_up, "expected": expected, "std_dev": var.sqrt()}),
    ))
}

fn math_set_cardinality(args: &serde_json::Value) -> AluRes {
    let to_set = |arr: &[serde_json::Value]| -> BTreeSet<String> {
        arr.iter()
            .map(|v| serde_json::to_string(v).unwrap_or_default())
            .collect()
    };
    if let (Some(a), Some(b)) = (
        args.get("a").and_then(|v| v.as_array()),
        args.get("b").and_then(|v| v.as_array()),
    ) {
        let sa = to_set(a);
        let sb = to_set(b);
        let op = args.get("op").and_then(|v| v.as_str()).unwrap_or("union");
        let card = match op {
            "union" => sa.union(&sb).count(),
            "intersection" => sa.intersection(&sb).count(),
            "difference" => sa.difference(&sb).count(),
            other => return Err(inv(format!("unsupported set op {other:?}"))),
        };
        return Ok((
            CognitiveStatus::Ok,
            0,
            serde_json::json!({"cardinality": card, "op": op}),
        ));
    }
    let elems = args
        .get("elements")
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv("elements array or (a, b) arrays required"))?;
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"cardinality": to_set(elems).len()}),
    ))
}

fn math_cardinality_propagate(args: &serde_json::Value) -> AluRes {
    let lmin = args
        .get("lhs_min")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| inv("lhs_min required"))?;
    let lmax = args
        .get("lhs_max")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| inv("lhs_max required"))?;
    let rmin = args
        .get("rhs_min")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| inv("rhs_min required"))?;
    let rmax = args
        .get("rhs_max")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| inv("rhs_max required"))?;
    if lmin > lmax || rmin > rmax || lmin < 0 || rmin < 0 {
        return Err(inv("invalid cardinality bounds"));
    }
    let op = args.get("op").and_then(|v| v.as_str()).unwrap_or("add");
    let (min_v, max_v) = match op {
        "add" => (lmin.saturating_add(rmin), lmax.saturating_add(rmax)),
        "sub" => ((lmin - rmax).max(0), (lmax - rmin).max(0)),
        "intersect" => (lmin.max(rmin), lmax.min(rmax)),
        other => return Err(inv(format!("unsupported propagate op {other:?}"))),
    };
    if min_v > max_v {
        return Err(inv("contradictory empty cardinality interval"));
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"min": min_v, "max": max_v, "op": op}),
    ))
}

type GraphAdj = (Vec<String>, BTreeMap<String, Vec<String>>);

fn parse_graph_adj(args: &serde_json::Value) -> Result<GraphAdj, (CognitiveStatus, String)> {
    let mut node_set = BTreeSet::new();
    if let Some(arr) = args.get("nodes").and_then(|v| v.as_array()) {
        for n in arr {
            let s = n.as_str().ok_or_else(|| inv("node ids must be strings"))?;
            node_set.insert(s.to_string());
        }
    }
    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if let Some(edges) = args.get("edges").and_then(|v| v.as_array()) {
        for e in edges {
            let pair = e
                .as_array()
                .ok_or_else(|| inv("edges entries must be [u, v] pairs"))?;
            if pair.len() != 2 {
                return Err(inv("edges entries must have length 2"));
            }
            let u = pair[0]
                .as_str()
                .ok_or_else(|| inv("edge endpoint must be string"))?;
            let v = pair[1]
                .as_str()
                .ok_or_else(|| inv("edge endpoint must be string"))?;
            node_set.insert(u.to_string());
            node_set.insert(v.to_string());
            adj.entry(u.to_string()).or_default().push(v.to_string());
            adj.entry(v.to_string()).or_default().push(u.to_string());
        }
    }
    for n in &node_set {
        let list = adj.entry(n.clone()).or_default();
        list.sort();
        list.dedup();
    }
    Ok((node_set.into_iter().collect(), adj))
}

fn math_connected_components(args: &serde_json::Value) -> AluRes {
    let (nodes, adj) = parse_graph_adj(args)?;
    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    for start in &nodes {
        if !visited.insert(start.clone()) {
            continue;
        }
        let mut comp = vec![start.clone()];
        let mut q = VecDeque::new();
        q.push_back(start.clone());
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    if v != &u && visited.insert(v.clone()) {
                        comp.push(v.clone());
                        q.push_back(v.clone());
                    }
                }
            }
        }
        comp.sort();
        components.push(comp);
    }
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"components": components, "component_count": components.len()}),
    ))
}

fn math_geodesic_field(args: &serde_json::Value) -> AluRes {
    let h = args
        .get("height")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| inv("height required"))? as usize;
    let w = args
        .get("width")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| inv("width required"))? as usize;
    if h == 0 || w == 0 || h > 256 || w > 256 {
        return Err(inv("height and width must be in [1..=256]"));
    }
    let mut blocked = vec![false; h * w];
    if let Some(arr) = args.get("barriers").and_then(|v| v.as_array()) {
        for b in arr {
            let p = b.as_array().ok_or_else(|| inv("barrier must be [r, c]"))?;
            let r = p
                .first()
                .and_then(|v| v.as_u64())
                .ok_or_else(|| inv("barrier r"))? as usize;
            let c = p
                .get(1)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| inv("barrier c"))? as usize;
            if r < h && c < w {
                blocked[r * w + c] = true;
            }
        }
    }
    let mut dist = vec![-1i32; h * w];
    let mut q = VecDeque::new();
    let goals = args
        .get("goals")
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv("goals required"))?;
    for g in goals {
        let p = g.as_array().ok_or_else(|| inv("goal must be [r, c]"))?;
        let r = p
            .first()
            .and_then(|v| v.as_u64())
            .ok_or_else(|| inv("goal r"))? as usize;
        let c = p
            .get(1)
            .and_then(|v| v.as_u64())
            .ok_or_else(|| inv("goal c"))? as usize;
        if r < h && c < w && !blocked[r * w + c] && dist[r * w + c] == -1 {
            dist[r * w + c] = 0;
            q.push_back((r, c));
        }
    }
    while let Some((r, c)) = q.pop_front() {
        let nd = dist[r * w + c] + 1;
        for (dr, dc) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                let idx = nr as usize * w + nc as usize;
                if !blocked[idx] && dist[idx] == -1 {
                    dist[idx] = nd;
                    q.push_back((nr as usize, nc as usize));
                }
            }
        }
    }
    let field: Vec<Vec<i32>> = (0..h).map(|r| dist[r * w..(r + 1) * w].to_vec()).collect();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"height": h, "width": w, "distances": field}),
    ))
}

fn math_collision_cone(args: &serde_json::Value) -> AluRes {
    let vec2 = |key: &str| -> Result<(f64, f64), (CognitiveStatus, String)> {
        let arr = args
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| inv(format!("{key} [x,y] required")))?;
        if arr.len() != 2 {
            return Err(inv(format!("{key} must have length 2")));
        }
        let x = arr[0]
            .as_f64()
            .ok_or_else(|| inv(format!("{key}[0] numeric")))?;
        let y = arr[1]
            .as_f64()
            .ok_or_else(|| inv(format!("{key}[1] numeric")))?;
        if !x.is_finite() || !y.is_finite() {
            return Err(inv(format!("{key} must be finite")));
        }
        Ok((x, y))
    };
    let (px, py) = vec2("pos")?;
    let (vx, vy) = vec2("vel")?;
    let (ox, oy) = vec2("obs_pos")?;
    let (ovx, ovy) = vec2("obs_vel")?;
    let rad = require_finite(args, "combined_radius", Some(1.0))?;
    if rad < 0.0 {
        return Err(inv("combined_radius must be >= 0"));
    }
    let rx = px - ox;
    let ry = py - oy;
    let rvx = vx - ovx;
    let rvy = vy - ovy;
    let a = rvx * rvx + rvy * rvy;
    let b = 2.0 * (rx * rvx + ry * rvy);
    let c = rx * rx + ry * ry - rad * rad;
    let min_t = if a > 1e-12 {
        (-b / (2.0 * a)).max(0.0)
    } else {
        0.0
    };
    let dx = rx + rvx * min_t;
    let dy = ry + rvy * min_t;
    let min_distance = (dx * dx + dy * dy).sqrt();
    let (collision, ttc) = if c <= 0.0 {
        (true, Some(0.0))
    } else if a <= 1e-12 {
        (false, None)
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            (false, None)
        } else {
            let t = (-b - disc.sqrt()) / (2.0 * a);
            if t >= 0.0 {
                (true, Some(t))
            } else {
                (false, None)
            }
        }
    };
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"collision": collision, "ttc": ttc, "min_distance": min_distance}),
    ))
}

fn math_symmetry_score(args: &serde_json::Value) -> AluRes {
    let rows = args
        .get("grid")
        .and_then(|v| v.as_array())
        .ok_or_else(|| inv("grid required"))?;
    if rows.is_empty() {
        return Err(inv("grid must be non-empty"));
    }
    let mut g: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    let mut cols = None;
    for r in rows {
        let arr = r
            .as_array()
            .ok_or_else(|| inv("grid rows must be arrays"))?;
        if arr.is_empty() || cols.is_some_and(|c| c != arr.len()) {
            return Err(inv("grid must be non-empty rectangular"));
        }
        cols = Some(arr.len());
        let mut rv = Vec::with_capacity(arr.len());
        for x in arr {
            let f = x.as_f64().ok_or_else(|| inv("grid cell must be numeric"))?;
            if !f.is_finite() {
                return Err(inv("grid cell must be finite"));
            }
            rv.push(f);
        }
        g.push(rv);
    }
    let h = g.len();
    let w = g[0].len();
    let total = (h * w) as f64;
    let mut hm = 0usize;
    let mut vm = 0usize;
    let mut rm = 0usize;
    for r in 0..h {
        for c in 0..w {
            if (g[r][c] - g[r][w - 1 - c]).abs() <= 1e-9 {
                hm += 1;
            }
            if (g[r][c] - g[h - 1 - r][c]).abs() <= 1e-9 {
                vm += 1;
            }
            if (g[r][c] - g[h - 1 - r][w - 1 - c]).abs() <= 1e-9 {
                rm += 1;
            }
        }
    }
    let h_score = hm as f64 / total;
    let v_score = vm as f64 / total;
    let r_score = rm as f64 / total;
    let best_axis = if h_score >= v_score && h_score >= r_score {
        "horizontal"
    } else if v_score >= r_score {
        "vertical"
    } else {
        "rot180"
    };
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"horizontal": h_score, "vertical": v_score, "rot180": r_score, "best_axis": best_axis}),
    ))
}

fn math_topology_cuts(args: &serde_json::Value) -> AluRes {
    let (nodes, adj) = parse_graph_adj(args)?;
    let n = nodes.len();
    let idx: BTreeMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut disc = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut parent = vec![usize::MAX; n];
    let mut is_ap = vec![false; n];
    let mut bridges: Vec<(String, String)> = Vec::new();
    let mut timer = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        u: usize,
        nodes: &[String],
        adj: &BTreeMap<String, Vec<String>>,
        idx: &BTreeMap<&str, usize>,
        disc: &mut [usize],
        low: &mut [usize],
        parent: &mut [usize],
        is_ap: &mut [bool],
        bridges: &mut Vec<(String, String)>,
        timer: &mut usize,
    ) {
        *timer += 1;
        disc[u] = *timer;
        low[u] = *timer;
        let mut children = 0usize;
        if let Some(nbrs) = adj.get(&nodes[u]) {
            for vn in nbrs {
                let v = idx[vn.as_str()];
                if v == u {
                    continue;
                }
                if disc[v] == 0 {
                    children += 1;
                    parent[v] = u;
                    dfs(v, nodes, adj, idx, disc, low, parent, is_ap, bridges, timer);
                    low[u] = low[u].min(low[v]);
                    if parent[u] == usize::MAX && children > 1 {
                        is_ap[u] = true;
                    }
                    if parent[u] != usize::MAX && low[v] >= disc[u] {
                        is_ap[u] = true;
                    }
                    if low[v] > disc[u] {
                        let (a, b) = if nodes[u] <= nodes[v] {
                            (nodes[u].clone(), nodes[v].clone())
                        } else {
                            (nodes[v].clone(), nodes[u].clone())
                        };
                        bridges.push((a, b));
                    }
                } else if v != parent[u] {
                    low[u] = low[u].min(disc[v]);
                }
            }
        }
    }

    for i in 0..n {
        if disc[i] == 0 {
            dfs(
                i,
                &nodes,
                &adj,
                &idx,
                &mut disc,
                &mut low,
                &mut parent,
                &mut is_ap,
                &mut bridges,
                &mut timer,
            );
        }
    }
    let articulation_points: Vec<String> = (0..n)
        .filter(|&i| is_ap[i])
        .map(|i| nodes[i].clone())
        .collect();
    bridges.sort();
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"articulation_points": articulation_points, "bridges": bridges}),
    ))
}

fn eval_term_node(
    node: &serde_json::Value,
    env: &BTreeMap<String, f64>,
    depth: usize,
) -> Result<f64, (CognitiveStatus, String)> {
    if depth > 32 {
        return Err(inv("term_eval max depth exceeded"));
    }
    if let Some(f) = node.as_f64() {
        return if f.is_finite() {
            Ok(f)
        } else {
            Err(inv("non-finite literal"))
        };
    }
    let obj = node
        .as_object()
        .ok_or_else(|| inv("term must be number or object"))?;
    if let Some(lit) = obj.get("lit") {
        let f = lit.as_f64().ok_or_else(|| inv("lit must be numeric"))?;
        return if f.is_finite() {
            Ok(f)
        } else {
            Err(inv("non-finite lit"))
        };
    }
    if let Some(v) = obj.get("var").and_then(|x| x.as_str()) {
        return env
            .get(v)
            .copied()
            .ok_or_else(|| inv(format!("unbound variable {v:?}")));
    }
    let op = obj
        .get("op")
        .and_then(|x| x.as_str())
        .ok_or_else(|| inv("term object requires lit, var, or op"))?;
    let args = obj
        .get("args")
        .and_then(|x| x.as_array())
        .ok_or_else(|| inv("op term requires args array"))?;
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        vals.push(eval_term_node(a, env, depth + 1)?);
    }
    let res = match op {
        "add" => vals.into_iter().sum(),
        "mul" => vals.into_iter().product(),
        "sub" if vals.len() == 2 => vals[0] - vals[1],
        "div" if vals.len() == 2 => {
            if vals[1].abs() <= 1e-15 {
                return Err(inv("division by zero"));
            }
            vals[0] / vals[1]
        }
        "pow" if vals.len() == 2 => vals[0].powf(vals[1]),
        "neg" if vals.len() == 1 => -vals[0],
        "abs" if vals.len() == 1 => vals[0].abs(),
        other => return Err(inv(format!("unsupported op or arity for {other:?}"))),
    };
    if !res.is_finite() {
        return Err(inv("term evaluation overflowed to non-finite"));
    }
    Ok(res)
}

fn math_term_eval(args: &serde_json::Value) -> AluRes {
    let term = args.get("term").ok_or_else(|| inv("term required"))?;
    let mut env = BTreeMap::new();
    if let Some(obj) = args.get("env").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            let f = v
                .as_f64()
                .ok_or_else(|| inv("env values must be numeric"))?;
            if !f.is_finite() {
                return Err(inv("env values must be finite"));
            }
            env.insert(k.clone(), f);
        }
    }
    let value = eval_term_node(term, &env, 0)?;
    Ok((CognitiveStatus::Ok, 0, serde_json::json!({"value": value})))
}

fn term_apply_sub(
    t: &serde_json::Value,
    sub: &BTreeMap<String, serde_json::Value>,
) -> serde_json::Value {
    if let Some(v) = t.get("var").and_then(|x| x.as_str()) {
        if let Some(bound) = sub.get(v) {
            return term_apply_sub(bound, sub);
        }
    }
    if let (Some(f), Some(args)) = (
        t.get("fun").and_then(|x| x.as_str()),
        t.get("args").and_then(|x| x.as_array()),
    ) {
        let mapped: Vec<serde_json::Value> = args.iter().map(|a| term_apply_sub(a, sub)).collect();
        return serde_json::json!({"fun": f, "args": mapped});
    }
    t.clone()
}

fn occurs_in(var: &str, t: &serde_json::Value, sub: &BTreeMap<String, serde_json::Value>) -> bool {
    let t = term_apply_sub(t, sub);
    if t.get("var").and_then(|x| x.as_str()) == Some(var) {
        return true;
    }
    if let Some(args) = t.get("args").and_then(|x| x.as_array()) {
        return args.iter().any(|a| occurs_in(var, a, sub));
    }
    false
}

fn unify_terms(
    a: &serde_json::Value,
    b: &serde_json::Value,
    sub: &mut BTreeMap<String, serde_json::Value>,
) -> bool {
    let a = term_apply_sub(a, sub);
    let b = term_apply_sub(b, sub);
    if a == b {
        return true;
    }
    if let Some(va) = a.get("var").and_then(|x| x.as_str()) {
        if occurs_in(va, &b, sub) {
            return false;
        }
        sub.insert(va.to_string(), b);
        return true;
    }
    if let Some(vb) = b.get("var").and_then(|x| x.as_str()) {
        if occurs_in(vb, &a, sub) {
            return false;
        }
        sub.insert(vb.to_string(), a);
        return true;
    }
    if let (Some(fa), Some(aa), Some(fb), Some(ab)) = (
        a.get("fun").and_then(|x| x.as_str()),
        a.get("args").and_then(|x| x.as_array()),
        b.get("fun").and_then(|x| x.as_str()),
        b.get("args").and_then(|x| x.as_array()),
    ) {
        if fa != fb || aa.len() != ab.len() {
            return false;
        }
        return aa
            .iter()
            .zip(ab.iter())
            .all(|(x, y)| unify_terms(x, y, sub));
    }
    false
}

/// Checkable proposal-only relation discovery (`W10`). Never commits state (`effects_committed: 0`).
fn math_discover(args: &serde_json::Value) -> AluRes {
    use serde_json::Value;
    const MAX_PORTABLE: f64 = 9_007_199_254_740_991.0;

    fn portable_num(v: &Value, field: &str) -> Result<f64, (CognitiveStatus, String)> {
        v.as_f64()
            .filter(|x| x.is_finite() && x.abs() <= MAX_PORTABLE)
            .ok_or_else(|| inv(format!("{field} must be a finite portable number")))
    }

    let tol = match args.get("tolerance") {
        None | Some(Value::Null) => 1e-9,
        Some(v) => {
            let t = portable_num(v, "tolerance")?;
            if !(0.0..=1.0).contains(&t) {
                return Err(inv("tolerance must be in [0.0, 1.0]"));
            }
            t
        }
    };

    let raw_items = if let Some(s) = args.get("samples") {
        s.as_array()
            .ok_or_else(|| inv("samples must be an array"))?
    } else if let Some(p) = args.get("pairs") {
        p.as_array().ok_or_else(|| inv("pairs must be an array"))?
    } else {
        return Ok((
            CognitiveStatus::ProposalOnly,
            0,
            serde_json::json!({
                "status": "insufficient_evidence",
                "reason": "at least 2 finite (x, y) samples or pairs required",
                "sample_count": 0,
                "proposal": true,
                "committed": false,
                "verified_on_samples": false,
                "out_of_sample_verified": false,
            }),
        ));
    };

    if raw_items.len() > 4096 {
        return Err((
            CognitiveStatus::BudgetExhausted,
            "math.discover sample limit exceeded (max 4096)".to_string(),
        ));
    }

    let mut pts = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let (x, y) = if let Some(obj) = item.as_object() {
            let xv = obj
                .get("x")
                .ok_or_else(|| inv("sample object requires x"))?;
            let yv = obj
                .get("y")
                .ok_or_else(|| inv("sample object requires y"))?;
            (portable_num(xv, "x")?, portable_num(yv, "y")?)
        } else if let Some(arr) = item.as_array() {
            if arr.len() != 2 {
                return Err(inv("pair entry must have length 2"));
            }
            (portable_num(&arr[0], "x")?, portable_num(&arr[1], "y")?)
        } else {
            return Err(inv("sample entries must be {x,y} objects or [x,y] pairs"));
        };
        pts.push((x, y));
    }

    let n = pts.len();
    if n < 2 {
        return Ok((
            CognitiveStatus::ProposalOnly,
            0,
            serde_json::json!({
                "status": "insufficient_evidence",
                "reason": "at least 2 finite (x, y) samples required",
                "sample_count": n,
                "proposal": true,
                "committed": false,
                "verified_on_samples": false,
                "out_of_sample_verified": false,
            }),
        ));
    }

    let n_f = n as f64;
    let x_mean = pts.iter().map(|(x, _)| *x).sum::<f64>() / n_f;
    let y_mean = pts.iter().map(|(_, y)| *y).sum::<f64>() / n_f;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_max_abs = 1.0_f64;
    let mut s_xx = 0.0_f64;
    let mut s_xy = 0.0_f64;
    let mut s_yy = 0.0_f64;
    for &(x, y) in &pts {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_max_abs = y_max_abs.max(y.abs());
        let dx = x - x_mean;
        let dy = y - y_mean;
        s_xx += dx * dx;
        s_xy += dx * dy;
        s_yy += dy * dy;
    }
    let x_span = x_max - x_min;
    if !s_xx.is_finite() || s_xx <= 0.0 || x_span <= 1e-12 {
        return Ok((
            CognitiveStatus::ProposalOnly,
            0,
            serde_json::json!({
                "status": "insufficient_evidence",
                "reason": "degenerate_x_variance",
                "sample_count": n,
                "proposal": true,
                "committed": false,
                "verified_on_samples": false,
                "out_of_sample_verified": false,
            }),
        ));
    }

    let slope = s_xy / s_xx;
    let intercept = y_mean - slope * x_mean;
    let max_residual = pts
        .iter()
        .map(|&(x, y)| (y - (slope * x + intercept)).abs())
        .fold(0.0_f64, f64::max);
    let ss_res: f64 = pts
        .iter()
        .map(|&(x, y)| {
            let r = y - (slope * x + intercept);
            r * r
        })
        .sum();
    let r_squared = if s_yy > 0.0 {
        (1.0 - ss_res / s_yy).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let fits = max_residual.is_finite() && max_residual <= tol * y_max_abs;
    let is_constant = slope.abs() * x_span <= tol * y_max_abs;

    let payload = if fits && is_constant {
        serde_json::json!({
            "status": "proposed_relation",
            "relation": "constant",
            "formula": format!("y = {y_mean}"),
            "slope": 0.0,
            "intercept": y_mean,
            "max_residual": max_residual,
            "r_squared": r_squared,
            "tolerance": tol,
            "sample_count": n,
            "verified_on_samples": true,
            "out_of_sample_verified": false,
            "proposal": true,
            "committed": false,
        })
    } else if fits {
        serde_json::json!({
            "status": "proposed_relation",
            "relation": "linear",
            "formula": format!("y = {slope}*x + {intercept}"),
            "slope": slope,
            "intercept": intercept,
            "max_residual": max_residual,
            "r_squared": r_squared,
            "tolerance": tol,
            "sample_count": n,
            "verified_on_samples": true,
            "out_of_sample_verified": false,
            "proposal": true,
            "committed": false,
        })
    } else {
        serde_json::json!({
            "status": "insufficient_evidence",
            "reason": "no_linear_relation_within_tolerance",
            "best_linear_slope": slope,
            "best_linear_intercept": intercept,
            "max_residual": max_residual,
            "r_squared": r_squared,
            "tolerance": tol,
            "sample_count": n,
            "verified_on_samples": false,
            "out_of_sample_verified": false,
            "proposal": true,
            "committed": false,
        })
    };
    Ok((CognitiveStatus::ProposalOnly, 0, payload))
}

fn math_term_unify(args: &serde_json::Value) -> AluRes {
    let lhs = args.get("lhs").ok_or_else(|| inv("lhs term required"))?;
    let rhs = args.get("rhs").ok_or_else(|| inv("rhs term required"))?;
    let mut sub = BTreeMap::new();
    let unified = unify_terms(lhs, rhs, &mut sub);
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({"unified": unified, "substitutions": if unified { serde_json::to_value(sub).unwrap_or_default() } else { serde_json::json!({}) }}),
    ))
}

// Pure read-only scoring. Persistent salience updates belong to the learning owner.
fn score_world_states(args: &serde_json::Value) -> AluRes {
    use serde_json::Value;
    fn numeric(v: &Value) -> Result<Option<f64>, (CognitiveStatus, String)> {
        match v {
            Value::Bool(b) => Ok(Some(f64::from(u8::from(*b)))),
            Value::Number(n) => n
                .as_f64()
                .filter(|x| x.is_finite() && x.abs() <= 9_007_199_254_740_991.0)
                .map(Some)
                .ok_or_else(|| inv("world state numeric value outside portable range")),
            Value::String(_) | Value::Null => Ok(None),
            _ => Err(inv("flat state fields required")),
        }
    }
    if args.get("predicted").is_some() || args.get("observed").is_some() {
        return Err(inv("ambiguous scalar and structured inputs"));
    }
    let expected = args
        .get("expected")
        .and_then(Value::as_object)
        .ok_or_else(|| inv("expected object required"))?;
    let actual = args
        .get("actual")
        .and_then(Value::as_object)
        .ok_or_else(|| inv("actual object required"))?;
    if expected.len() > 4096 || actual.len() > 4096 {
        return Err((
            CognitiveStatus::BudgetExhausted,
            "state field limit".to_string(),
        ));
    }
    let keys: BTreeSet<_> = expected.keys().chain(actual.keys()).collect();
    let mut total = 0.0;
    let mut count = 0_u32;
    for k in keys {
        let a = expected.get(k).unwrap_or(&Value::Null);
        let b = actual.get(k).unwrap_or(&Value::Null);
        match (numeric(a)?, numeric(b)?) {
            (Some(x), Some(y)) => total += (x - y).abs() / x.abs().max(1.0),
            _ if a != b => total += 1.0,
            _ => continue,
        }
        count += 1;
    }
    // Baseline SurpriseEngine.evaluate defaults: confidence 0.90, salience 1.
    let score = total / f64::from(count.max(1)) * 1.4;
    Ok((
        CognitiveStatus::Ok,
        0,
        serde_json::json!({
            "surprise_score": score,
            "is_surprising": score >= 0.15,
            "epistemic_kind": "prediction_error"
        }),
    ))
}

#[cfg(test)]
mod state_error_contract {
    use super::*;
    use serde_json::json;

    #[test]
    fn public_registry_preserves_both_error_formats() {
        let registry = NativeCapabilityRegistry::with_all_84();
        let scopes = BTreeSet::from(["kb.read".to_string()]);
        for name in ["world.evaluate_error", "world.evaluate_prediction_error"] {
            let run = |v: serde_json::Value| {
                registry.dispatch(
                    name,
                    BranchMode::Live,
                    CognitiveMode::ReadOnly,
                    Some("observer"),
                    &scopes,
                    &v,
                )
            };
            let scalar = run(json!({"predicted":20.0,"observed":23.0}));
            assert_eq!(scalar.payload["abs_error"], 3.0);
            for (request, score) in [
                (json!({"expected":{},"actual":{}}), 0.0),
                (json!({"expected":{"x":10},"actual":{"x":11}}), 0.14),
                (json!({"expected":{"x":10},"actual":{"x":12}}), 0.28),
                (
                    json!({"expected":{"x":10,"label":"a"},"actual":{"x":11,"label":"b"}}),
                    0.77,
                ),
                (
                    json!({"expected":{"x":0,"ok":true},"actual":{"x":0,"ok":false}}),
                    0.7,
                ),
                (json!({"expected":{"label":"a"},"actual":{}}), 1.4),
            ] {
                let out = run(request);
                assert_eq!(out.status, CognitiveStatus::Ok);
                assert_eq!(out.effects_committed, 0);
                assert_eq!(out.payload["epistemic_kind"], "prediction_error");
                assert!((out.payload["surprise_score"].as_f64().unwrap() - score).abs() < 1e-12);
                assert_eq!(out.payload["is_surprising"], score >= 0.15);
            }
            for request in [
                json!({"expected":{}}),
                json!({"expected":[],"actual":{}}),
                json!({"expected":{"x":[]},"actual":{}}),
                json!({"expected":{},"actual":{},"observed":2}),
            ] {
                assert_eq!(run(request).status, CognitiveStatus::InvalidInput);
            }

            // Boundary around 0.15: (15.5 - 14.0) / 14.0 * 1.4 == 0.15 exactly.
            let at_boundary = run(json!({"expected":{"x":14.0},"actual":{"x":15.5}}));
            assert_eq!(at_boundary.status, CognitiveStatus::Ok);
            let s_eq = at_boundary.payload["surprise_score"].as_f64().unwrap();
            assert!((s_eq - 0.15).abs() < 1e-12);
            assert_eq!(at_boundary.payload["is_surprising"], s_eq >= 0.15);

            let below = run(json!({"expected":{"x":14.0},"actual":{"x":15.499}}));
            assert_eq!(below.payload["is_surprising"], false);
            let above = run(json!({"expected":{"x":14.0},"actual":{"x":15.501}}));
            assert_eq!(above.payload["is_surprising"], true);

            // Mixed types & explicit null vs missing key parity.
            let mixed = run(json!({
                "expected":{"n":10,"b":true,"s":"ok","z":null},
                "actual":{"n":"ten","b":1,"s":"ok"}
            }));
            assert_eq!(mixed.status, CognitiveStatus::Ok);
            // n: qualitative mismatch (1.0), b: bool(1.0) vs num(1.0) (0.0), s: equal skipped, z: null == missing skipped => 1.0 / 2 * 1.4 = 0.7
            assert!((mixed.payload["surprise_score"].as_f64().unwrap() - 0.7).abs() < 1e-12);
            assert_eq!(mixed.payload["is_surprising"], true);

            // Non-finite / out-of-portable-range rejected.
            let huge = run(json!({"expected":{"x":9_007_199_254_740_992.0},"actual":{"x":0.0}}));
            assert_eq!(huge.status, CognitiveStatus::InvalidInput);

            // Oversized object rejected with BudgetExhausted.
            let big: serde_json::Map<String, serde_json::Value> =
                (0..4097).map(|i| (format!("k{i}"), json!(1))).collect();
            let over = run(json!({"expected": big, "actual": {}}));
            assert_eq!(over.status, CognitiveStatus::BudgetExhausted);
            assert_eq!(over.effects_committed, 0);

            // Missing required scope denied at ScopeVerifier with zero effects.
            let denied = registry.dispatch(
                name,
                BranchMode::Live,
                CognitiveMode::ReadOnly,
                Some("observer"),
                &BTreeSet::new(),
                &json!({"expected":{"x":1},"actual":{"x":2}}),
            );
            assert_eq!(denied.status, CognitiveStatus::Denied);
            assert_eq!(
                denied.failed_stage,
                Some(VerificationStageKind::ScopeVerifier)
            );
            assert_eq!(denied.effects_committed, 0);
        }
    }

    #[test]
    fn math_discover_proposes_checkable_relations_or_insufficient_evidence() {
        let registry = NativeCapabilityRegistry::with_all_84();
        let scopes = BTreeSet::from(["math.propose".to_string()]);
        let run = |args: serde_json::Value| {
            registry.dispatch(
                "math.discover",
                BranchMode::Live,
                CognitiveMode::Propose,
                Some("tester"),
                &scopes,
                &args,
            )
        };

        // Missing or <2 samples -> explicit insufficient_evidence.
        let empty = run(json!({}));
        assert_eq!(empty.status, CognitiveStatus::ProposalOnly);
        assert_eq!(empty.effects_committed, 0);
        assert_eq!(empty.payload["status"], "insufficient_evidence");
        assert_eq!(empty.payload["committed"], false);

        let one = run(json!({"samples": [{"x": 1.0, "y": 3.0}]}));
        assert_eq!(one.status, CognitiveStatus::ProposalOnly);
        assert_eq!(one.payload["status"], "insufficient_evidence");

        // Degenerate x variance -> insufficient_evidence.
        let deg = run(json!({"pairs": [[2.0, 1.0], [2.0, 5.0]]}));
        assert_eq!(deg.payload["status"], "insufficient_evidence");
        assert_eq!(deg.payload["reason"], "degenerate_x_variance");

        // Exact linear y = 2x + 5.
        let lin = run(json!({"samples": [
            {"x": -1.0, "y": 3.0},
            {"x": 0.0, "y": 5.0},
            {"x": 2.0, "y": 9.0},
            {"x": 4.0, "y": 13.0}
        ]}));
        assert_eq!(lin.status, CognitiveStatus::ProposalOnly);
        assert_eq!(lin.effects_committed, 0);
        assert_eq!(lin.payload["status"], "proposed_relation");
        assert_eq!(lin.payload["relation"], "linear");
        assert!((lin.payload["slope"].as_f64().unwrap() - 2.0).abs() < 1e-12);
        assert!((lin.payload["intercept"].as_f64().unwrap() - 5.0).abs() < 1e-12);
        assert_eq!(lin.payload["verified_on_samples"], true);
        assert_eq!(lin.payload["out_of_sample_verified"], false);
        assert_eq!(lin.payload["committed"], false);

        // Constant y = 7.
        let cst = run(json!({"pairs": [[-2.0, 7.0], [0.0, 7.0], [5.0, 7.0]]}));
        assert_eq!(cst.payload["status"], "proposed_relation");
        assert_eq!(cst.payload["relation"], "constant");
        assert!((cst.payload["intercept"].as_f64().unwrap() - 7.0).abs() < 1e-12);

        // Non-linear y = x^2 -> honest insufficient_evidence with nonzero residual.
        let quad = run(json!({"pairs": [[0.0, 0.0], [1.0, 1.0], [2.0, 4.0], [3.0, 9.0]]}));
        assert_eq!(quad.payload["status"], "insufficient_evidence");
        assert_eq!(
            quad.payload["reason"],
            "no_linear_relation_within_tolerance"
        );
        assert!(quad.payload["max_residual"].as_f64().unwrap() > 0.1);
        assert_eq!(quad.payload["verified_on_samples"], false);

        // Out-of-portable-range numeric rejected.
        let bad = run(json!({"pairs": [[9_007_199_254_740_992.0, 1.0], [0.0, 0.0]]}));
        assert_eq!(bad.status, CognitiveStatus::InvalidInput);

        // Oversized sample list rejected with BudgetExhausted.
        let too_many: Vec<serde_json::Value> =
            (0..4097).map(|i| json!([i as f64, i as f64])).collect();
        let over = run(json!({"pairs": too_many}));
        assert_eq!(over.status, CognitiveStatus::BudgetExhausted);
    }
}
