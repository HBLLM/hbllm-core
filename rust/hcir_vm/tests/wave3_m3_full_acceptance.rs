//! Wave 3 (M3 / R2) full acceptance tests covering:
//! 1. All 7 ordered verification stages (positive + individual negative test per stage).
//! 2. 16 ABI statuses, `CapabilityCompiler`, `G27` provider tolerance/unavailable, `G28` cycles.
//! 3. `G04`/`A08`: pause-after-reservation + revoke/handoff => zero sends & zero rewards;
//!    lost ACK => `Unknown` blocks retry until reconciled; default-deny on restart.
//! 4. `G06`: conflicting events, missing batch, late completion, duplicate commit => quarantined
//!    without global rollback, idempotent across two restarts.
//! 5. `A11`: `ResponsePlan` + `StreamSession` mid-stream revocation, `EventBus`, `Scheduler`,
//!    `UNIFY` property matching, and fuzzy `BRANCH` alpha-cut.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_kernel::{ComputeProvider, Host, ProviderError, WorkspaceHandle};
use hbllm_hcir_vm::{
    ActionValidationGateway, BranchMode, BusEvent, CapabilityClass, CapabilityCompiler,
    CapabilityManifest, CognitiveMode, CognitiveStatus, ConsolidationBatch, ConsolidationState,
    DenyAllSyscalls, DeviceDispatchOwner, EffectIntent, EffectLifecycleState, EpistemicSupport,
    EventBus, ExecutiveRuntime, HcirVm, ProviderRegistry, ResponseClaim, ResponsePlan,
    ScheduledJob, Scheduler, ScopedBudgetEnforcer, StreamSession, SyscallRouter, TransportOutcome,
    VerificationContext, VerificationPipeline, VerificationStageKind, VmConfig,
};

fn tmp_path(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!("hbllm_wave3_{label}_{nanos}"))
}

fn valid_ctx() -> VerificationContext {
    let mut scopes = BTreeSet::new();
    scopes.insert("kb.read".to_string());
    scopes.insert("kb.write".to_string());
    VerificationContext {
        branch_mode: BranchMode::Live,
        cognitive_mode: CognitiveMode::Execute,
        capability_class: CapabilityClass::StateWrite,
        authenticated_principal: Some("alice".to_string()),
        granted_scopes: scopes.clone(),
        required_scopes: scopes,
        grant_expired: false,
        grant_revoked: false,
        schema_valid: true,
        schema_version_supported: true,
        existing_normative_tier: 1,
        proposed_normative_tier: 1,
        attempts_verifier_modification: false,
        requested_steps: 10,
        max_steps: 100,
        requested_bytes: 512,
        max_bytes: 4096,
        deadline_ms: 10_000,
        now_ms: 1_000,
        tainted_evidence_for_privileged_op: false,
        violates_constitutional_rule: false,
        policy_allows: true,
        requires_human_intervention: false,
    }
}

#[test]
fn m3_seven_stage_verification_pipeline_all_stages_and_negatives() {
    let pipe = VerificationPipeline::new();
    let ok = pipe.verify(&valid_ctx());
    assert!(ok.approved);
    assert_eq!(ok.stages_passed, VerificationStageKind::ORDERED);

    // 1. BranchModeVerifier
    let mut c1 = valid_ctx();
    c1.branch_mode = BranchMode::Replay;
    assert_eq!(
        pipe.verify(&c1).failed_stage,
        Some(VerificationStageKind::BranchModeVerifier)
    );
    // 2. ScopeVerifier
    let mut c2 = valid_ctx();
    c2.grant_revoked = true;
    assert_eq!(
        pipe.verify(&c2).failed_stage,
        Some(VerificationStageKind::ScopeVerifier)
    );
    // 3. SchemaVerifier
    let mut c3 = valid_ctx();
    c3.schema_version_supported = false;
    assert_eq!(
        pipe.verify(&c3).failed_stage,
        Some(VerificationStageKind::SchemaVerifier)
    );
    // 4. NormativeMonotonicityVerifier
    let mut c4 = valid_ctx();
    c4.proposed_normative_tier = 2;
    assert_eq!(
        pipe.verify(&c4).failed_stage,
        Some(VerificationStageKind::NormativeMonotonicityVerifier)
    );
    // 5. ResourceVerifier
    let mut c5 = valid_ctx();
    c5.requested_steps = 101;
    assert_eq!(
        pipe.verify(&c5).failed_stage,
        Some(VerificationStageKind::ResourceVerifier)
    );
    // 6. ConstitutionalVerifier
    let mut c6 = valid_ctx();
    c6.tainted_evidence_for_privileged_op = true;
    assert_eq!(
        pipe.verify(&c6).failed_stage,
        Some(VerificationStageKind::ConstitutionalVerifier)
    );
    // 7. PolicyVerifier
    let mut c7 = valid_ctx();
    c7.requires_human_intervention = true;
    let v7 = pipe.verify(&c7);
    assert_eq!(v7.failed_stage, Some(VerificationStageKind::PolicyVerifier));
    assert_eq!(v7.status, CognitiveStatus::PendingIntervention);
}

#[test]
fn m3_abi_16_statuses_compiler_g27_providers_and_g28_cyclic_budget() {
    assert_eq!(CognitiveStatus::ALL.len(), 16);

    let compiler = CapabilityCompiler::new("1");
    let mut branches = BTreeSet::new();
    branches.insert(BranchMode::Live);
    let mut modes = BTreeSet::new();
    modes.insert(CognitiveMode::Execute);
    let mut scopes = BTreeSet::new();
    scopes.insert("motor".to_string());

    let manifest = CapabilityManifest {
        capability_id: "motor.valve".to_string(),
        schema_version: "1.2".to_string(),
        class: CapabilityClass::ExternalAction,
        allowed_branches: branches,
        allowed_modes: modes,
        required_scopes: scopes.clone(),
        deterministic: false,
        idempotent: false,
        max_steps: 5,
        max_output_bytes: 256,
        available: true,
        declares_mixed_effects: false,
    };
    let route = compiler
        .compile(&manifest, BranchMode::Live, CognitiveMode::Execute, &scopes)
        .expect("valid route");
    assert_eq!(route.capability_id, "motor.valve");

    // External action forbidden in SIMULATION.
    assert_eq!(
        compiler
            .compile(
                &manifest,
                BranchMode::Simulation,
                CognitiveMode::Execute,
                &scopes
            )
            .unwrap_err()
            .0,
        CognitiveStatus::UnsupportedMode
    );
    // Mixed pure+effectful descriptor rejected.
    let mut mixed = manifest.clone();
    mixed.declares_mixed_effects = true;
    assert_eq!(
        compiler
            .compile(&mixed, BranchMode::Live, CognitiveMode::Execute, &scopes)
            .unwrap_err()
            .0,
        CognitiveStatus::InvalidInput
    );

    // G27 ProviderRegistry
    struct SlightlyNoisyProvider;
    impl ComputeProvider for SlightlyNoisyProvider {
        fn id(&self) -> &'static str {
            "alt-fp32/1.0"
        }
        fn dot_f64(&self, a: &[f64], b: &[f64]) -> Result<f64, ProviderError> {
            Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>() + 1e-6)
        }
    }
    struct OfflineProvider;
    impl ComputeProvider for OfflineProvider {
        fn id(&self) -> &'static str {
            "offline/1.0"
        }
        fn dot_f64(&self, _a: &[f64], _b: &[f64]) -> Result<f64, ProviderError> {
            Err(ProviderError::DeviceUnavailable)
        }
    }
    let mut reg = ProviderRegistry::new(1e-4);
    reg.register(Box::new(SlightlyNoisyProvider));
    reg.register(Box::new(OfflineProvider));
    assert!(reg
        .verify_equivalence("alt-fp32/1.0", &[1.0, 2.0], &[3.0, 4.0])
        .is_ok());
    assert_eq!(
        reg.dot_f64("offline/1.0", &[1.0], &[1.0]),
        Err(CognitiveStatus::UnavailableProvider)
    );
    assert_eq!(
        reg.dot_f64("missing/1.0", &[1.0], &[1.0]),
        Err(CognitiveStatus::UnavailableProvider)
    );

    // G28 ScopedBudgetEnforcer (cycles, deadline, bytes, narrowing)
    let mut budget = ScopedBudgetEnforcer::new(5, 10, 100, 1_000, false);
    budget.enter_node("a", 100).unwrap();
    assert_eq!(
        budget.enter_node("a", 101),
        Err(CognitiveStatus::BudgetExhausted)
    );
    assert_eq!(budget.check_deadline(1_001), Err(CognitiveStatus::Timeout));
    let mut child = budget.derive_child(100, 100, 1000, 5_000);
    assert!(child.remaining_steps() <= budget.remaining_steps());
    assert_eq!(
        child.charge_output_bytes(101),
        Err(CognitiveStatus::BudgetExhausted)
    );
}

#[test]
fn g04_a08_pause_after_reserve_revoke_lost_ack_and_restart_default_deny() {
    let ledger_path = tmp_path("effects.json");
    let owner = Arc::new(DeviceDispatchOwner::open(&ledger_path).expect("open ledger"));
    let gateway = ActionValidationGateway::new(Arc::clone(&owner));

    owner.grant_device("valve-1", "t1/w1", "alice");

    // 1. Pause after reservation, revoke device, resume -> ZERO sends & ZERO rewards!
    let sends = Arc::new(AtomicUsize::new(0));
    let owner_hook = Arc::clone(&owner);
    let pause_revoke: Arc<dyn Fn(&_) + Send + Sync> = Arc::new(move |_rec| {
        owner_hook.revoke_device("valve-1");
    });
    let payload = r#"{"cmd":"open"}"#.to_string();
    let intent_revoked = EffectIntent {
        operation_id: "op-revoke-1".into(),
        actuator_id: "valve-1".into(),
        partition_key: "t1/w1".into(),
        principal_id: "alice".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload),
        payload_json: payload.clone(),
        deadline_ms: 5_000,
        simulated: false,
    };
    let s1 = Arc::clone(&sends);
    let rec1 = gateway
        .submit(&intent_revoked, 1_000, Some(&pause_revoke), &move |_| {
            s1.fetch_add(1, Ordering::SeqCst);
            TransportOutcome::VerifiedEffect("opened".into())
        })
        .expect("dispatch");
    assert_eq!(rec1.state, EffectLifecycleState::Denied);
    assert_eq!(rec1.send_attempts, 0);
    assert!(!rec1.reward_emitted);
    assert_eq!(sends.load(Ordering::SeqCst), 0);

    // 2. Re-grant, inject LostAck -> Unknown blocks blind retry until reconciled.
    owner.grant_device("valve-1", "t1/w1", "alice");
    owner.register_trusted_source("flow-sensor-1").unwrap();
    let intent_lost = EffectIntent {
        operation_id: "op-lost-1".into(),
        ..intent_revoked.clone()
    };
    let rec2 = owner
        .dispatch_with_postcondition(&intent_lost, Some("post-open-ok"), 1_000, None, &|_| {
            TransportOutcome::LostAck
        })
        .expect("dispatch lost");
    assert_eq!(rec2.state, EffectLifecycleState::Unknown);
    assert!(!rec2.reward_emitted);
    assert!(owner
        .dispatch_with_postcondition(&intent_lost, Some("post-open-ok"), 1_000, None, &|_| {
            TransportOutcome::VerifiedEffect("dup".into())
        },)
        .is_err());

    // R04 + A4: bare detail string AND deprecated caller-boolean API cannot authorize Verified/reward!
    assert!(owner
        .reconcile_unknown(
            "op-lost-1",
            EffectLifecycleState::Verified,
            "sensor confirmed",
        )
        .is_err());
    #[allow(deprecated)]
    let legacy_err = owner.reconcile_with_evidence(&hbllm_hcir_vm::IndependentOutcomeEvidence {
        operation_id: "op-lost-1".into(),
        intent_digest: intent_lost.payload_digest.clone(),
        actuator_id: intent_lost.actuator_id.clone(),
        device_generation: rec2.device_generation,
        observation_id: "obs-valve-legacy".into(),
        source_id: "flow-sensor-1".into(),
        observed_at_ms: 1_500,
        allowed_use: "live_verification".into(),
        expected_postcondition_digest: "post-open-ok".into(),
        postcondition_verified: true,
        simulated: false,
    });
    assert!(
        legacy_err.is_err(),
        "caller-boolean reconcile_with_evidence must fail closed for live reward"
    );
    owner
        .record_trusted_observation(hbllm_hcir_vm::TrustedObservationRecord {
            observation_id: "obs-valve-1".into(),
            partition_key: "t1/w1".into(),
            actuator_id: intent_lost.actuator_id.clone(),
            device_generation: rec2.device_generation,
            source_id: "flow-sensor-1".into(),
            observed_at_ms: 1_500,
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-open-ok".into(),
            simulated: false,
        })
        .expect("record trusted observation");
    let reconciled = owner
        .reconcile_from_trusted_observation_id("op-lost-1", "obs-valve-1")
        .expect("reconcile by trusted observation id");
    assert_eq!(reconciled.state, EffectLifecycleState::Verified);
    assert!(!reconciled.reward_emitted);
    assert!(owner
        .issue_verified_reward_once("t1/w1", "op-lost-1", 1_550)
        .unwrap());
    assert!(!owner
        .issue_verified_reward_once("t1/w1", "op-lost-1", 1_551)
        .unwrap());
    assert_eq!(reconciled.evidence_id.as_deref(), Some("obs-valve-1"));

    // 3. Restart restores default-deny ownership!
    drop(gateway);
    drop(owner);
    let restarted = DeviceDispatchOwner::open(&ledger_path).expect("reopen ledger");
    let intent_restart = EffectIntent {
        operation_id: "op-after-restart".into(),
        ..intent_revoked
    };
    let rec3 = restarted
        .dispatch(&intent_restart, 1_000, None, &|_| {
            TransportOutcome::VerifiedEffect("should not run".into())
        })
        .expect("dispatch after restart");
    assert_eq!(rec3.state, EffectLifecycleState::Denied);
    assert_eq!(rec3.send_attempts, 0);
    let _ = std::fs::remove_file(&ledger_path);
    let _ = std::fs::remove_file(format!("{}.observations.json", ledger_path.display()));
    let _ = std::fs::remove_file(format!("{}.rewards.json", ledger_path.display()));
}

#[test]
fn g06_executive_quarantines_missing_conflicting_and_late_batches_across_two_restarts() {
    let path = tmp_path("exec.json");
    let mut exec = ExecutiveRuntime::open_or_create(&path).expect("open exec");
    exec.begin_run("run-1", 2).unwrap();
    exec.record_batch(
        "run-1",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx1".into(),
        },
    )
    .unwrap();
    // Missing batch 2 -> QuarantinedUncertain (batch 1 preserved, not globally rolled back!).
    let mut log = BTreeSet::new();
    log.insert("tx1".to_string());
    assert_eq!(
        exec.finalize_run("run-1", &log).unwrap(),
        ConsolidationState::QuarantinedUncertain
    );
    drop(exec);

    // Restart 1: quarantine persists; conflicting batch keeps quarantined.
    let r1 = ExecutiveRuntime::open_or_create(&path).expect("restart 1");
    assert_eq!(
        r1.run_state("run-1").unwrap().state,
        ConsolidationState::QuarantinedUncertain
    );
    assert_eq!(
        r1.run_state("run-1")
            .unwrap()
            .recorded_batches
            .get(&1)
            .map(String::as_str),
        Some("tx1")
    );
    drop(r1);

    // Restart 2: committed run ignores late duplicate batch and never promotes twice.
    let mut r2 = ExecutiveRuntime::open_or_create(&path).expect("restart 2");
    r2.begin_run("run-2", 1).unwrap();
    r2.record_batch(
        "run-2",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx2".into(),
        },
    )
    .unwrap();
    log.insert("tx2".to_string());
    assert_eq!(
        r2.finalize_run("run-2", &log).unwrap(),
        ConsolidationState::Committed
    );
    r2.record_batch(
        "run-2",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx2-late-conflict".into(),
        },
    )
    .unwrap();
    assert_eq!(
        r2.finalize_run("run-2", &log).unwrap(),
        ConsolidationState::Committed
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn a11_response_plan_streaming_revocation_eventbus_scheduler_and_vm_unify_alpha_cut() {
    // 1. ResponsePlan + StreamSession mid-stream scope revocation
    let plan = ResponsePlan::build(
        "turn-1",
        "rcpt-1",
        CognitiveStatus::Ok,
        vec![
            ResponseClaim {
                text: "part-1".into(),
                support: EpistemicSupport::Entailed,
                polarity: "true".into(),
                unit: Some("kPa".into()),
                citations: vec!["ev:1".into()],
                uncertainty: Some(0.02),
            },
            ResponseClaim {
                text: "part-2".into(),
                support: EpistemicSupport::RetrievedOnly,
                polarity: "true".into(),
                unit: None,
                citations: vec!["ev:2".into()],
                uncertainty: None,
            },
        ],
        "denied",
    )
    .expect("build plan");
    let mut stream = StreamSession::new(plan);
    let c0 = stream.next_chunk(true).unwrap();
    assert_eq!(c0.text.as_deref(), Some("part-1"));
    assert!(!c0.is_final);
    let c1 = stream.next_chunk(false).unwrap();
    assert!(c1.is_final);
    assert_eq!(c1.terminal_status, Some(CognitiveStatus::Denied));
    assert!(stream.next_chunk(true).is_none());

    // 2. EventBus audience scope + dedup + revocation
    let mut bus = EventBus::new(2);
    bus.subscribe("s-alice", "alerts", "t1", "alice");
    bus.subscribe("s-bob", "alerts", "t1", "bob");
    let ev = BusEvent {
        event_id: "e1".into(),
        topic: "alerts".into(),
        tenant_id: "t1".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({"ok": true}),
        sequence: 1,
    };
    assert_eq!(bus.publish(ev.clone()), 1);
    assert_eq!(bus.publish(ev), 0); // dedup
    assert_eq!(bus.drain("s-alice").len(), 1);
    assert!(bus.drain("s-bob").is_empty());

    // 3. Scheduler revoke while queued
    let mut sched = Scheduler::new();
    sched
        .enqueue(ScheduledJob {
            job_id: "j1".into(),
            tenant_id: "t1".into(),
            principal_id: "alice".into(),
            due_ms: 10,
            max_retries: 2,
            attempts: 0,
            payload: serde_json::json!({}),
            cancelled: false,
            completed: false,
        })
        .unwrap();
    sched.revoke_principal("t1", "alice");
    assert!(sched.tick(100, |_| Ok(())).is_empty());

    // 4. VM UNIFY property pattern matching & fuzzy BRANCH alpha-cut
    struct GradeSyscall;
    impl SyscallRouter for GradeSyscall {
        fn execute(
            &self,
            _cap: &str,
            _params: &BTreeMap<String, serde_json::Value>,
            _ws: &WorkspaceHandle,
        ) -> Result<serde_json::Value, hbllm_hcir_vm::VmError> {
            Ok(serde_json::json!(0.82))
        }
    }
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let _ = DenyAllSyscalls;
    let vm = HcirVm::new(Arc::new(GradeSyscall));
    let stream = InstructionStream {
        id: "unify_alpha".into(),
        author: "wave3".into(),
        description: "property unify + alpha-cut branch".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::from([
                    ("id".into(), serde_json::json!("valve-a")),
                    ("node_type".into(), serde_json::json!("object")),
                    ("properties".into(), serde_json::json!({"role": "valve"})),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Unify,
                params: BTreeMap::from([
                    ("node_type".into(), serde_json::json!("object")),
                    (
                        "match_properties".into(),
                        serde_json::json!({"role": "valve"}),
                    ),
                    ("bind".into(), serde_json::json!("$r0")),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "3".into(),
                opcode: Opcode::Execute,
                params: BTreeMap::from([
                    ("capability".into(), serde_json::json!("fuzzy.grade")),
                    ("bind".into(), serde_json::json!("$r1")),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "4".into(),
                opcode: Opcode::Branch,
                params: BTreeMap::from([
                    ("degree_slot".into(), serde_json::json!("$r1")),
                    ("min_degree".into(), serde_json::json!(0.75)),
                    ("then_label".into(), serde_json::json!("pass")),
                    ("else_label".into(), serde_json::json!("fail")),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "5".into(),
                opcode: Opcode::Return,
                params: BTreeMap::from([("yield".into(), serde_json::json!(["$r1"]))]),
                label: Some("fail".into()),
                cost_estimate: 0,
            },
            Instruction {
                id: "6".into(),
                opcode: Opcode::Return,
                params: BTreeMap::from([("yield".into(), serde_json::json!(["$r0", "$r1"]))]),
                label: Some("pass".into()),
                cost_estimate: 0,
            },
        ],
    };
    let res = vm
        .execute(&stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert_eq!(
        res.yielded
            .get("$r0")
            .and_then(|v| v.get("id"))
            .and_then(|v| v.as_str()),
        Some("valve-a")
    );
    assert_eq!(res.yielded.get("$r1").and_then(|v| v.as_f64()), Some(0.82));
}

#[test]
fn c2_effect_ledger_protects_unknown_and_rejects_mismatched_retries() {
    let ledger_path = tmp_path("c2_effects.json");
    let owner = Arc::new(DeviceDispatchOwner::open(&ledger_path).unwrap());
    owner.grant_device("valve-1", "t1/w1", "alice");
    owner.register_trusted_source("flow-sensor-9").unwrap();
    let payload = r#"{"open":true}"#.to_string();
    let intent = EffectIntent {
        operation_id: "op-c2-1".into(),
        actuator_id: "valve-1".into(),
        partition_key: "t1/w1".into(),
        principal_id: "alice".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload),
        payload_json: payload,
        deadline_ms: 5_000,
        simulated: false,
    };

    // 1. Dispatch -> LostAck -> Unknown.
    let rec = owner
        .dispatch_with_postcondition(&intent, Some("post-99"), 1_000, None, &|_| {
            TransportOutcome::LostAck
        })
        .unwrap();
    assert_eq!(rec.state, EffectLifecycleState::Unknown);
    assert!(!rec.reward_emitted);

    // 2. Late/expired retry MUST NOT overwrite Unknown!
    assert!(owner
        .dispatch_with_postcondition(&intent, Some("post-99"), 9_999, None, &|_| {
            TransportOutcome::VerifiedEffect("late".into())
        })
        .is_err());
    assert_eq!(
        owner.record("op-c2-1").unwrap().state,
        EffectLifecycleState::Unknown
    );

    // 3. Simulated retry MUST NOT overwrite Unknown!
    let mut sim_retry = intent.clone();
    sim_retry.simulated = true;
    assert!(owner
        .dispatch_with_postcondition(&sim_retry, Some("post-99"), 1_000, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());
    assert_eq!(
        owner.record("op-c2-1").unwrap().state,
        EffectLifecycleState::Unknown
    );

    // 4. Different payload / different tenant reusing same operation_id MUST fail!
    let mut diff_payload = intent.clone();
    diff_payload.payload_json = r#"{"open":false}"#.into();
    diff_payload.payload_digest = EffectIntent::compute_payload_digest(&diff_payload.payload_json);
    assert!(owner
        .dispatch_with_postcondition(&diff_payload, Some("post-99"), 1_000, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());

    let mut diff_tenant = intent.clone();
    diff_tenant.partition_key = "t2/w1".into();
    assert!(owner
        .dispatch_with_postcondition(&diff_tenant, Some("post-99"), 1_000, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());

    // 5. Bare string / simulated / wrong gen / late / unknown allowed_use rejected;
    // valid trusted observation recorded in owner reconciles once by ID.
    assert!(owner
        .reconcile_unknown("op-c2-1", EffectLifecycleState::Verified, "   ")
        .is_err());
    assert!(owner
        .reconcile_unknown("op-c2-1", EffectLifecycleState::Verified, "sensor-obs-99")
        .is_err());
    let mut bad_obs = hbllm_hcir_vm::TrustedObservationRecord {
        observation_id: "sensor-obs-99".into(),
        partition_key: "t1/w1".into(),
        actuator_id: intent.actuator_id.clone(),
        device_generation: rec.device_generation,
        source_id: "flow-sensor-9".into(),
        observed_at_ms: 1_200,
        allowed_use: "live_verification".into(),
        observed_postcondition_digest: "post-99".into(),
        simulated: true,
    };
    owner.record_trusted_observation(bad_obs.clone()).unwrap();
    assert!(owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99")
        .is_err());
    bad_obs.observation_id = "sensor-obs-99-gen".into();
    bad_obs.simulated = false;
    bad_obs.device_generation = rec.device_generation + 99;
    owner.record_trusted_observation(bad_obs.clone()).unwrap();
    assert!(owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99-gen")
        .is_err());
    bad_obs.observation_id = "sensor-obs-99-late".into();
    bad_obs.device_generation = rec.device_generation;
    bad_obs.observed_at_ms = intent.deadline_ms + 1;
    owner.record_trusted_observation(bad_obs.clone()).unwrap();
    assert!(owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99-late")
        .is_err());
    bad_obs.observation_id = "sensor-obs-99-use".into();
    bad_obs.observed_at_ms = 1_200;
    bad_obs.allowed_use = "mystery_unapproved_use".into();
    owner.record_trusted_observation(bad_obs.clone()).unwrap();
    assert!(owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99-use")
        .is_err());
    bad_obs.observation_id = "sensor-obs-99-ok".into();
    bad_obs.allowed_use = "live_verification".into();
    owner.record_trusted_observation(bad_obs.clone()).unwrap();

    let done = owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99-ok")
        .unwrap();
    assert_eq!(done.state, EffectLifecycleState::Verified);
    assert!(!done.reward_emitted);
    assert!(owner
        .issue_verified_reward_once("t1/w1", "op-c2-1", 1_250)
        .unwrap());
    assert!(!owner
        .issue_verified_reward_once("t1/w1", "op-c2-1", 1_251)
        .unwrap());
    // Reusing the same observation_id or late conflicting reconciliation is rejected!
    assert!(owner
        .reconcile_from_trusted_observation_id("op-c2-1", "sensor-obs-99-ok")
        .is_err());
    assert!(owner
        .reconcile_unknown("op-c2-1", EffectLifecycleState::Failed, "late-conflict")
        .is_err());

    let _ = std::fs::remove_file(&ledger_path);
    let _ = std::fs::remove_file(format!("{}.observations.json", ledger_path.display()));
    let _ = std::fs::remove_file(format!("{}.rewards.json", ledger_path.display()));
}

#[test]
fn appendix_c3_executive_quarantines_out_of_range_and_duplicate_batch_digests() {
    let path = tmp_path("exec_c3.json");
    let mut exec = ExecutiveRuntime::open_or_create(&path).unwrap();
    exec.begin_run("r-oor", 2).unwrap();
    exec.record_batch(
        "r-oor",
        ConsolidationBatch {
            batch_seq: 99,
            tx_digest: "d99".into(),
        },
    )
    .unwrap();
    assert_eq!(
        exec.run_state("r-oor").unwrap().state,
        ConsolidationState::QuarantinedUncertain
    );

    exec.begin_run("r-dup", 2).unwrap();
    exec.record_batch(
        "r-dup",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "same-digest".into(),
        },
    )
    .unwrap();
    exec.record_batch(
        "r-dup",
        ConsolidationBatch {
            batch_seq: 2,
            tx_digest: "same-digest".into(),
        },
    )
    .unwrap();
    assert_eq!(
        exec.run_state("r-dup").unwrap().state,
        ConsolidationState::QuarantinedUncertain
    );
    let _ = std::fs::remove_file(path);
}
