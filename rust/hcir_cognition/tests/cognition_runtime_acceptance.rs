//! Wave 4 (M4 / R3) full acceptance tests covering all 9 cognitive workstreams,
//! `G05`, `G07`, `G08`, `G29`, `G30`, `A07`, `A09`, `A10`, one full integrated
//! multimodal turn, and all 6 Section 7 experiments.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{
    Instruction, InstructionStream, LexicalIndex, LexicalSenseEntry, Opcode, ScriptTag,
};
use hbllm_hcir_cognition::{
    anti_unify_tokens, induce_repeated_skills, run_all_section7_experiments, AlternativePlan,
    AnswerPlanner, AudioError, AudioPipeline, ClaimEntry, CounterfactualPlanEvaluator,
    DialogueState, DurableReceiptInbox, EvidenceRetriever, FeedbackDisposition, FeedbackOutcome,
    Hedge, IntegratedRequest, IntegratedRuntime, InterruptionPolicy, Interval,
    LearningFeedbackGate, ObservationEnvelope, OutputCompiler, OutputEventKind,
    OutputLifecycleEvent, PendingIntent, PlanStep, PromotionGovernor, QuantitativeReasoner,
    Quantity, Rational, ReasoningEngine, RoleBoundClaim, SensorFusionEngine, SensorSample,
    SnnCognitiveBridge, SubgoalDecomposer, SubgoalSpec, TNorm, VisionPipeline, WorldModel,
};
use hbllm_hcir_kernel::{CandidatePromotion, EpistemicCondition, Host, MetacognitiveAction};
use hbllm_hcir_vm::{ActionStatus, MemoryUpdate, SensorObservation};
use hbllm_structure_matcher::{Pattern, PatternEdge, TargetEdge, TargetGraph};

#[test]
fn m4_planning_world_reasoning_math_and_snn() {
    // Planning: subgoals + counterfactual selection + output compiler
    let decomp = SubgoalDecomposer::new();
    let ordered = decomp
        .decompose(&[
            SubgoalSpec {
                subgoal_id: "g2".into(),
                required_effects: vec!["open".into()],
                depends_on: vec!["g1".into()],
            },
            SubgoalSpec {
                subgoal_id: "g1".into(),
                required_effects: vec!["unlocked".into()],
                depends_on: vec![],
            },
        ])
        .unwrap();
    assert_eq!(ordered[0].subgoal_id, "g1");

    let eval = CounterfactualPlanEvaluator::new();
    let facts = BTreeSet::from(["ready".to_string()]);
    let best = eval
        .select_best(
            &[
                AlternativePlan {
                    plan_id: "expensive".into(),
                    steps: vec![PlanStep {
                        id: "s1".into(),
                        capability: "a".into(),
                        depends_on: vec![],
                        preconditions: vec!["ready".into()],
                        cost: 20,
                    }],
                    expected_reward: 1.0,
                    risk: 0.5,
                    interruption_policy: InterruptionPolicy::RollbackBranch,
                },
                AlternativePlan {
                    plan_id: "safe_cheap".into(),
                    steps: vec![PlanStep {
                        id: "s1".into(),
                        capability: "b".into(),
                        depends_on: vec![],
                        preconditions: vec!["ready".into()],
                        cost: 2,
                    }],
                    expected_reward: 2.0,
                    risk: 0.1,
                    interruption_policy: InterruptionPolicy::FinishCurrentStepThenPause,
                },
            ],
            &facts,
            50,
        )
        .unwrap();
    assert_eq!(best.plan_id, "safe_cheap");
    assert!(best.branch_isolated);

    let compiled = OutputCompiler::new()
        .compile(
            &[PlanStep {
                id: "s1".into(),
                capability: "b".into(),
                depends_on: vec![],
                preconditions: vec!["ready".into()],
                cost: 2,
            }],
            &facts,
            10,
            InterruptionPolicy::AbortImmediately,
        )
        .unwrap();
    assert_eq!(compiled.execution_order, vec!["s1"]);

    // World model: prediction error & isolated counterfactual do(a)
    let mut wm = WorldModel::new();
    wm.register_affordance("valve", "open");
    assert!(wm.has_affordance("valve", "open"));
    let err1 = wm.observe_transition("law1", "open", "unlocked", "flowing", true, true);
    assert!((err1 - 1.0).abs() < 1e-9);
    let (sim, applied) = wm.counterfactual_do(&BTreeSet::from(["unlocked".into()]), "open");
    assert!(sim.contains("flowing"));
    assert_eq!(applied, vec!["law1"]);

    // Reasoning: contradiction preservation, proof, abduction, analogy, G30
    let mut re = ReasoningEngine::new();
    re.add_claim(ClaimEntry {
        claim_id: "c1".into(),
        subject: "v1".into(),
        predicate: "state".into(),
        object: "open".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "s1".into(),
    });
    re.add_claim(ClaimEntry {
        claim_id: "c2".into(),
        subject: "v1".into(),
        predicate: "state".into(),
        object: "open".into(),
        negated: true,
        epistemic_confidence: 0.8,
        source_id: "s2".into(),
    });
    assert_eq!(re.detect_contradictions().len(), 1);
    assert_eq!(re.claims().len(), 2); // BOTH preserved!
    assert_eq!(
        re.assess_condition(false, false, false, false, Some(0.9)).0,
        EpistemicCondition::Conflict
    );
    assert_eq!(
        re.assess_condition(false, true, false, false, Some(0.9)).1,
        MetacognitiveAction::Abstain
    );
    assert_eq!(
        re.bounded_proof(
            &BTreeSet::from(["a".into()]),
            &[("a".into(), "b".into()), ("b".into(), "c".into())],
            "c",
            5
        ),
        Some(vec!["a->b".into(), "b->c".into()])
    );
    let hyps = re.abduce("wet", &[("rain".into(), vec!["wet".into()])]);
    assert_eq!(hyps[0].premise, "rain");

    let pat = Pattern {
        variables: vec!["?x".into(), "?y".into()],
        edges: vec![PatternEdge {
            rel_type: "opens".into(),
            source_var: "?x".into(),
            target_var: "?y".into(),
            min_degree: None,
        }],
        surface_distractors: Vec::new(),
    };
    let tgt = TargetGraph {
        nodes: vec!["key1".into(), "door1".into()],
        edges: vec![TargetEdge {
            rel_type: "opens".into(),
            source: "key1".into(),
            target: "door1".into(),
            degree: 1.0,
        }],
    };
    assert!(!re.match_analogy(&pat, &tgt, 0.5).is_empty());

    // Exact Rational, Interval & Quantitative conflict
    let sum = Rational::new(1, 2)
        .unwrap()
        .add_exact(Rational::new(1, 3).unwrap())
        .unwrap();
    assert_eq!(sum, Rational::new(5, 6).unwrap());
    assert!(Rational::new(1, 0).is_err());
    assert!(Interval::new(0.0, 2.0)
        .unwrap()
        .overlaps(Interval::new(1.5, 3.0).unwrap()));
    let qr = QuantitativeReasoner::new();
    let q_a = Quantity {
        value: 150.0,
        unit: "kPa".into(),
        entity_id: "v1".into(),
        attribute: "p".into(),
        epistemic_confidence: 0.9,
        fuzzy_grade: Some(0.7),
    };
    let q_b = Quantity {
        value: 150_000.0,
        unit: "Pa".into(),
        ..q_a.clone()
    };
    assert!(!qr.detect_conflict(&q_a, &q_b, 1e-6).unwrap());

    // Deterministic SNN bridge
    let snn = SnnCognitiveBridge::new();
    let rep = snn.step_and_select(&[0.2, 1.8, 0.5, 2.1], 1.0, 2).unwrap();
    assert_eq!(rep.spike_indices, vec![1, 3]);
    assert_eq!(rep.topk_indices.len(), 2);
}

#[test]
fn g07_a07_modalities_vision_audio_and_sensor_deltas() {
    let payload = b"raw-frame-bytes";
    let env = ObservationEnvelope {
        observation_id: "obs-1".into(),
        source_id: "cam-0".into(),
        modality: "vision".into(),
        sequence: 1,
        timestamp_ms: 1_000,
        clock_domain: "mono".into(),
        payload_digest: blake3::hash(payload).to_hex().to_string(),
        payload_bytes_len: payload.len(),
        allowed_use: "inference".into(),
        metadata: BTreeMap::new(),
    };
    env.verify(payload, 1024, 1_100, 500).unwrap();
    assert!(env.verify(b"tampered", 1024, 1_100, 500).is_err());
    assert!(env.verify(payload, 1024, 5_000, 500).is_err());

    // Vision occlusion permanence
    let mut vp = VisionPipeline::new(1920, 1080);
    vp.validate_frame(640, 480, 3).unwrap();
    assert!(vp.validate_frame(4096, 4096, 3).is_err());
    let t0 = vp.update_track("valve-1", [1.0, 2.0, 3.0, 4.0], false, 1, "h1");
    let t1 = vp.update_track("valve-1", [9.0, 9.0, 9.0, 9.0], true, 2, "h2");
    assert!(t1.occluded);
    assert_eq!(t1.bbox, t0.bbox); // retained across occlusion

    // Audio echo suppression & unavailable model
    let mut ap = AudioPipeline::new(true);
    ap.validate_pcm(16_000, 1).unwrap();
    ap.register_self_output("valve is open");
    let echo = ap
        .emit_transcript("u1", "self", "valve is open", true)
        .unwrap();
    assert!(echo.is_self_echo);
    assert!(!echo.corroborates_evidence);
    let ap_off = AudioPipeline::new(false);
    assert_eq!(
        ap_off.emit_transcript("u2", "user", "hi", true),
        Err(AudioError::ModelUnavailable)
    );

    // G07 sensor deltas: 20 -> 23 over 2s => +3.0 and +1.5/s
    let mut fusion = SensorFusionEngine::new();
    let s0 = SensorSample {
        sample_id: "s0".into(),
        sensor_id: "p1".into(),
        value: Some(20.0),
        timestamp_ms: 1_000,
        unit: "kPa".into(),
        reference_frame: "tank".into(),
        calibration_rev: 1,
        uncertainty: 0.1,
    };
    let s1 = SensorSample {
        sample_id: "s1".into(),
        value: Some(23.0),
        timestamp_ms: 3_000,
        ..s0.clone()
    };
    fusion.record_sample(s0.clone());
    fusion.record_sample(s1.clone());
    let d = fusion.compute_delta(&s0, &s1).unwrap();
    assert!((d.delta - 3.0).abs() < 1e-12);
    assert!((d.rate_per_sec - 1.5).abs() < 1e-12);
    assert_eq!(d.from_sample_id, "s0");
    assert_eq!(d.to_sample_id, "s1");

    // Missing sample / clock reversal / calibration mismatch rejected explicitly
    let missing = SensorSample {
        value: None,
        ..s1.clone()
    };
    assert!(fusion.compute_delta(&s0, &missing).is_err());
    let rev = SensorSample {
        timestamp_ms: 500,
        ..s1.clone()
    };
    assert!(fusion.compute_delta(&s0, &rev).is_err());
    let cal = SensorSample {
        calibration_rev: 2,
        ..s1
    };
    assert!(fusion.compute_delta(&s0, &cal).is_err());

    let ev = OutputLifecycleEvent {
        operation_id: "op1".into(),
        kind: OutputEventKind::Intent,
        corroborated: false,
        detail: "queued".into(),
    };
    assert!(!ev.corroborated);
}

#[test]
fn g05_g29_a09_a10_feedback_gate_inbox_and_promotion_revocation() {
    let mut gate = LearningFeedbackGate::new();
    gate.register_intent(PendingIntent {
        intent_id: "i1".into(),
        operation_id: "op1".into(),
        device_generation: 2,
        expected_source_id: "dev1".into(),
    });
    // Missing bridge -> DiagnosticOnly, zero reward/updates
    assert_eq!(
        gate.admit(&FeedbackOutcome {
            receipt_id: "r1".into(),
            intent_id: Some("i1".into()),
            operation_id: Some("op1".into()),
            device_generation: Some(2),
            source_id: "dev1".into(),
            bridge_present: false,
            verified: true,
            reward: 50,
        }),
        FeedbackDisposition::DiagnosticOnly
    );
    assert_eq!(gate.total_reward, 0);
    assert_eq!(gate.rule_updates, 0);

    // Valid -> AcceptedForLearning; duplicate -> RejectedDuplicate
    let valid = FeedbackOutcome {
        receipt_id: "r2".into(),
        intent_id: Some("i1".into()),
        operation_id: Some("op1".into()),
        device_generation: Some(2),
        source_id: "dev1".into(),
        bridge_present: true,
        verified: true,
        reward: 1,
    };
    assert_eq!(gate.admit(&valid), FeedbackDisposition::AcceptedForLearning);
    assert_eq!(gate.admit(&valid), FeedbackDisposition::RejectedDuplicate);
    assert_eq!(gate.total_reward, 1);

    // Anti-unification + selective dependency revocation
    assert_eq!(
        anti_unify_tokens(&["open", "door1"], &["open", "door2"]),
        vec!["open", "?v0"]
    );
    let mk = |id: &str| InstructionStream {
        id: id.into(),
        author: "ep".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk("a"), mk("b")], 2, 2);
    let mut gov = PromotionGovernor::new();
    gov.promote(
        &cands[0],
        &CandidatePromotion {
            candidate_id: cands[0].skill_id.clone(),
            base_generation: 5,
            synthetic_only: false,
            approved: true,
        },
        5,
        BTreeSet::from(["src:doc1".to_string()]),
    )
    .unwrap();
    assert!(gov.active_skill(&cands[0].skill_id).is_some());
    assert_eq!(gov.revoke_dependency("src:unrelated"), 0);
    assert_eq!(gov.revoke_dependency("src:doc1"), 1);
    assert!(gov.active_skill(&cands[0].skill_id).is_none());

    // DurableReceiptInbox beyond 1,024
    let mut inbox = DurableReceiptInbox::new();
    for s in 0..1_050u64 {
        assert_eq!(inbox.submit(&format!("d-{s}"), s, "src"), Ok(true));
    }
    assert_eq!(inbox.submit("d-0", 0, "src"), Ok(false));
    assert!(inbox.submit("anon", 2000, "").is_err());
}

#[test]
fn m4_integrated_multimodal_turn_language_and_all_6_section7_experiments() {
    let mut lex = LexicalIndex::new();
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "si".into(),
        surface_normalized: "දොර".into(),
        sense_id: "sense:door".into(),
        symbol_id: "sym:door".into(),
        prior_weight: 1.0,
        ..Default::default()
    })
    .unwrap();
    let mut dlg = DialogueState::new();
    let mws = dlg.ingest_utterance("දොර", None, &lex);
    assert_eq!(mws.ir.language_tag, "si");
    assert_eq!(mws.profile.script, ScriptTag::Sinhala);

    let mut ret = EvidenceRetriever::new();
    ret.index(RoleBoundClaim {
        claim_id: "cl-1".into(),
        subject: "valve-1".into(),
        relation: "pressure".into(),
        object: "150 kPa".into(),
        polarity: "true".into(),
        timestamp_ms: Some(1000),
        unit: Some("kPa".into()),
        provenance: "sensor-p1".into(),
        scope: "t1".into(),
        entailed: true,
        uncertainty: Some(0.05),
    });
    dlg.record_correction("cl-1", "valve-1 pressure 150 kPa (corrected)");
    let ev = ret.retrieve(&BTreeSet::from(["t1".to_string()]), Some("valve-1"));
    let plan = AnswerPlanner::new()
        .plan("turn-int", "rcpt-int", &ev, &dlg, "denied")
        .unwrap();
    assert!(plan.claims[0].text.contains("corrected"));

    // End-to-end integrated turn with denied actuator
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let rt = IntegratedRuntime::new();
    let req = IntegratedRequest {
        idempotency_key: "w4-int-1".into(),
        text_query: "දොර අරින්න".into(),
        language_tag: None,
        sensor: Some(SensorObservation {
            sensor_id: "p1".into(),
            value: 150.0,
            unit: "kPa".into(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "valve-1".into(),
            label: "pressure_check".into(),
        }),
        requested_actuator: Some("valve.open".into()),
        snn_stimulus: vec![0.2, 1.5, 2.0],
        fuzzy_grades: Some((0.9, 0.8)),
        tnorm: TNorm::Product,
        hedge: Hedge::Somewhat,
        plan_steps: vec![PlanStep {
            id: "s1".into(),
            capability: "sensor.read".into(),
            depends_on: vec![],
            preconditions: vec!["online".into()],
            cost: 1,
        }],
        plan_budget_limit: 5,
        policy_version: "p1".into(),
        knowledge_version: "k1".into(),
        ..IntegratedRequest::default()
    };
    let rcpt = rt
        .execute_turn(&host, &ws, &req, &BTreeSet::from(["online".into()]), None)
        .unwrap();
    assert_eq!(rcpt.turn.action_status, ActionStatus::Denied);
    assert_eq!(rcpt.snn_spike_count, Some(2));

    // All 6 Section 7 experiments
    let report = run_all_section7_experiments(42);
    assert_eq!(report.experiments.len(), 6);
    assert!(report.all_passed, "report: {:?}", report.experiments);
}

#[test]
fn cortical_5_stage_epistemic_loop_32x32_latency_and_hazard_avoidance() {
    use hbllm_hcir_cognition::{CorticalInput, CorticalPipeline};
    use hbllm_hcir_vm::{CognitiveStatus, ScopedBudgetEnforcer};
    use std::time::Instant;

    let raw = b"grid-32x32-obs";
    let env = ObservationEnvelope {
        observation_id: "cort-obs-1".into(),
        source_id: "cam-grid".into(),
        modality: "vision".into(),
        sequence: 1,
        timestamp_ms: 1_000,
        clock_domain: "mono".into(),
        payload_digest: blake3::hash(raw).to_hex().to_string(),
        payload_bytes_len: raw.len(),
        allowed_use: "inference".into(),
        metadata: BTreeMap::new(),
    };
    let input = CorticalInput {
        frame_index: 1,
        height: 32,
        width: 32,
        start: (0, 0),
        goal: (0, 6),
        static_barriers: vec![(1, 3)],
        // Moving hazard forecasted onto (0, 3) on the straight row-0 path between start and goal.
        hazard_tracks: vec![(0, 2, 0, 1)],
        hazard_horizon: 2,
        hazard_threshold: 0.25,
        observed_objects: vec![("actor".into(), [0.0, 0.0, 1.0, 1.0], false)],
        raw_observation: raw.to_vec(),
        envelope: env,
        principal: Some("agent".into()),
        granted_scopes: BTreeSet::from(["motor.actuate".to_string()]),
        now_ms: 1_000,
        deadline_ms: 5_000,
    };

    let pipeline = CorticalPipeline::default();
    let mut vision = VisionPipeline::new(64, 64);
    let mut world = WorldModel::new();
    let reasoning = ReasoningEngine::new();
    let mut budget = ScopedBudgetEnforcer::new(32, 64, 65_536, 10_000, false);

    let t0 = Instant::now();
    let cycle = pipeline
        .run_cycle(&input, &mut vision, &mut world, &reasoning, &mut budget)
        .expect("5-stage cycle");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert!(
        elapsed_ms <= 45.0,
        "32x32 cycle exceeded 45ms budget: {elapsed_ms:.2}ms"
    );
    assert!(cycle.perception.verified_envelope);
    assert!(cycle.assimilation.hazard_barriers.contains(&(0, 3)));
    assert!(cycle.simulation.rollout_reached_goal);
    // Must avoid BOTH static barrier (1,3) AND predicted hazard (0,3)!
    assert!(!cycle.simulation.planned_path.contains(&(0, 3)));
    assert!(!cycle.simulation.planned_path.contains(&(1, 3)));
    assert!(cycle.deliberation.approved);
    assert_eq!(cycle.motor.status, CognitiveStatus::Ok);
    assert!(!cycle.proposed_ops.is_empty());
}

#[test]
fn transition_kb_pattern_d_habenular_ior_subgoal_stack_construction_grammar_and_folding() {
    use hbllm_hcir_cognition::{
        fold_trace_with_library, ConstructionGrammar, ConstructionTemplate, HabenularIOR,
        HypothesisType, SubgoalStack, TemplatePart, TransitionHypothesis, TransitionKnowledgeBase,
        UnknownResolution,
    };

    // 1. Pattern D: TransitionKnowledgeBase admits ONLY verified RemoteMechanism non-avatar/non-walkable.
    let mut kb = TransitionKnowledgeBase::new();
    kb.avatar_features.insert("feat:self_move".into());
    kb.walkable_features.insert("feat:floor".into());
    assert!(!kb.admit_hypothesis(&TransitionHypothesis {
        hypothesis_type: HypothesisType::LocalTransition,
        premise_feature: "feat:switch".into(),
        action: "press".into(),
        predicted_outcome: "door_open".into(),
        verified: true,
    }));
    assert!(!kb.admit_hypothesis(&TransitionHypothesis {
        hypothesis_type: HypothesisType::RemoteMechanism,
        premise_feature: "feat:self_move".into(),
        action: "step".into(),
        predicted_outcome: "moved".into(),
        verified: true,
    }));
    assert!(!kb.admit_hypothesis(&TransitionHypothesis {
        hypothesis_type: HypothesisType::RemoteMechanism,
        premise_feature: "feat:floor".into(),
        action: "step".into(),
        predicted_outcome: "moved".into(),
        verified: true,
    }));
    assert!(kb.admit_hypothesis(&TransitionHypothesis {
        hypothesis_type: HypothesisType::RemoteMechanism,
        premise_feature: "feat:switch".into(),
        action: "press".into(),
        predicted_outcome: "door_open".into(),
        verified: true,
    }));
    assert_eq!(
        kb.actuator_features,
        BTreeSet::from(["feat:switch".to_string()])
    );
    kb.observe("s0", "press", "open");
    assert!(kb.posterior_prob("s0", "press", "open") > 0.5);

    // 2. HabenularIOR suppression + decay & SubgoalStack surprise invalidation.
    let mut ior = HabenularIOR::new(1.0, 0.5);
    ior.record_failure("s0", "bump", 1.2);
    assert!(ior.is_inhibited("s0", "bump"));
    ior.decay_step();
    assert!(!ior.is_inhibited("s0", "bump"));

    let mut stack = SubgoalStack::new(8);
    stack.push("g1").unwrap();
    stack.push("g2").unwrap();
    assert_eq!(stack.invalidate_on_surprise(0.1, 0.5), 0);
    assert_eq!(stack.invalidate_on_surprise(0.8, 0.5), 2);
    assert!(stack.is_empty());

    // 3. Pattern F: 4-step unknown construction resolution + commit + reuse.
    let mut grammar = ConstructionGrammar::new();
    grammar.learn(ConstructionTemplate {
        id: "cxn:en:open".into(),
        language_tag: "en".into(),
        parts: vec![
            TemplatePart::Literal {
                token: "open".into(),
            },
            TemplatePart::Slot {
                name: "target".into(),
            },
        ],
        target_capability: "motor.activate".into(),
    });
    let mut lex = LexicalIndex::new();
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "en".into(),
        surface_normalized: "unlatch".into(),
        sense_id: "sense:unlatch".into(),
        symbol_id: "motor.interact".into(),
        prior_weight: 1.0,
        ..Default::default()
    })
    .unwrap();
    let ret = EvidenceRetriever::new();
    let wm = WorldModel::new();
    let scopes = BTreeSet::new();
    let facts = BTreeSet::new();

    let r1 = grammar.resolve_4_step(
        "en",
        &["unlatch", "gate"],
        &lex,
        &ret,
        &scopes,
        None,
        &wm,
        &facts,
    );
    let commit = match r1 {
        UnknownResolution::ResolvedAndLearn { commit, .. } => commit,
        other => panic!("expected ResolvedAndLearn, got {other:?}"),
    };
    grammar.learn(commit.template);
    let r2 = grammar.resolve_4_step(
        "en",
        &["unlatch", "hatch"],
        &lex,
        &ret,
        &scopes,
        None,
        &wm,
        &facts,
    );
    assert!(matches!(
        r2,
        UnknownResolution::Unified {
            target_capability,
            ..
        } if target_capability == "motor.interact"
    ));

    // Unresolvable unknown span returns RequestEvidence.
    let r3 = grammar.resolve_4_step(
        "en",
        &["blorgify", "hatch"],
        &lex,
        &ret,
        &scopes,
        None,
        &wm,
        &facts,
    );
    assert!(matches!(r3, UnknownResolution::RequestEvidence { .. }));

    // 4. Bottom-up hierarchical folding (`Opcode::Call`).
    let mk_trace = |id: &str| InstructionStream {
        id: id.into(),
        author: "ep".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::from([("id".into(), serde_json::json!("x"))]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::from([("id".into(), serde_json::json!("y"))]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "3".into(),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 0,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk_trace("t1"), mk_trace("t2")], 2, 2);
    let qa_cand = cands
        .iter()
        .find(|c| {
            c.stream.instructions.first().map(|i| i.opcode) == Some(Opcode::Query)
                && c.stream.instructions.get(1).map(|i| i.opcode) == Some(Opcode::Assert)
        })
        .expect("Query+Assert candidate induced");
    let mut gov = PromotionGovernor::new();
    gov.promote(
        qa_cand,
        &CandidatePromotion {
            candidate_id: qa_cand.skill_id.clone(),
            base_generation: 1,
            synthetic_only: false,
            approved: true,
        },
        1,
        BTreeSet::new(),
    )
    .unwrap();
    let folded = fold_trace_with_library(&mk_trace("big"), &gov).unwrap();
    assert_eq!(folded.instructions.len(), 2);
    assert_eq!(folded.instructions[0].opcode, Opcode::Call);
    assert_eq!(folded.instructions[1].opcode, Opcode::Return);
}

#[test]
fn integrated_runtime_fuses_all_m4_subsystems_atomically_and_replays_cleanly() {
    use hbllm_hcir_cognition::{
        CorticalInput, IntegratedAudioInput, IntegratedEvidenceInput, IntegratedQuantityCheck,
        IntegratedVisionInput,
    };
    use hbllm_hcir_kernel::{
        validate_typed_receipt_payload, WorkspaceRuntime, INTEGRATED_TURN_RECEIPT_KIND,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = std::env::temp_dir().join(format!(
        "hbllm_fused_turn_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("fused.snap");

    let raw_obs = b"fused-camera-frame-bytes".to_vec();
    let env = ObservationEnvelope {
        observation_id: "obs-fused-1".into(),
        source_id: "cam-1".into(),
        modality: "vision".into(),
        sequence: 1,
        timestamp_ms: 1_000,
        clock_domain: "mono".into(),
        payload_digest: blake3::hash(&raw_obs).to_hex().to_string(),
        payload_bytes_len: raw_obs.len(),
        allowed_use: "epistemic".into(),
        metadata: BTreeMap::new(),
    };
    let req = IntegratedRequest {
        idempotency_key: "fused-k1".into(),
        text_query: "දොර අරින්න".into(),
        language_tag: Some("si".into()),
        sensor: Some(SensorObservation {
            sensor_id: "p1".into(),
            value: 23.0,
            unit: "kPa".into(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "mem:fused".into(),
            label: "valve_state".into(),
        }),
        requested_actuator: Some("valve.open".into()),
        snn_stimulus: vec![0.4, 1.5, 2.0],
        fuzzy_grades: Some((0.8, 0.5)),
        plan_steps: vec![PlanStep {
            id: "check".into(),
            capability: "sensor.read".into(),
            depends_on: vec![],
            preconditions: vec!["online".into()],
            cost: 1,
        }],
        plan_budget_limit: 5,
        policy_version: "p1".into(),
        knowledge_version: "k1".into(),
        vision_input: Some(IntegratedVisionInput {
            max_width: 64,
            max_height: 64,
            frame_width: 32,
            frame_height: 32,
            channels: 3,
            frame_index: 1,
            frame_digest: "f-1".into(),
            tracks: vec![("obj_1".into(), [1.0, 2.0, 3.0, 4.0], false)],
        }),
        audio_input: Some(IntegratedAudioInput {
            model_available: true,
            sample_rate_hz: 16_000,
            channels: 1,
            utterance_id: "utt-1".into(),
            speaker_id: "speaker-self".into(),
            text: "echoed phrase".into(),
            is_final: true,
            self_output_history: vec!["echoed phrase".into()],
        }),
        sensor_pair: Some((
            SensorSample {
                sample_id: "s0".into(),
                sensor_id: "temp-1".into(),
                value: Some(20.0),
                timestamp_ms: 1_000,
                unit: "C".into(),
                reference_frame: "room".into(),
                calibration_rev: 1,
                uncertainty: 0.1,
            },
            SensorSample {
                sample_id: "s1".into(),
                sensor_id: "temp-1".into(),
                value: Some(23.0),
                timestamp_ms: 3_000,
                unit: "C".into(),
                reference_frame: "room".into(),
                calibration_rev: 1,
                uncertainty: 0.1,
            },
        )),
        quantity_check: Some(IntegratedQuantityCheck {
            lhs: Quantity {
                value: 150.0,
                unit: "kPa".into(),
                entity_id: "valve-1".into(),
                attribute: "pressure".into(),
                epistemic_confidence: 0.9,
                fuzzy_grade: None,
            },
            rhs: Quantity {
                value: 150_000.0,
                unit: "Pa".into(),
                entity_id: "valve-1".into(),
                attribute: "pressure".into(),
                epistemic_confidence: 0.9,
                fuzzy_grade: None,
            },
            tolerance: 1e-6,
        }),
        evidence_input: Some(IntegratedEvidenceInput {
            claims: vec![RoleBoundClaim {
                claim_id: "c1".into(),
                subject: "valve-1".into(),
                relation: "pressure".into(),
                object: "150 kPa".into(),
                polarity: "positive".into(),
                timestamp_ms: Some(1_000),
                unit: Some("kPa".into()),
                provenance: "doc:manual".into(),
                scope: "ws.read".into(),
                entailed: false,
                uncertainty: Some(0.05),
            }],
            allowed_scopes: BTreeSet::from(["ws.read".into()]),
            subject: Some("valve-1".into()),
            corrections: BTreeMap::from([("c1".into(), "corrected 150 kPa".into())]),
        }),
        cortical_input: Some(CorticalInput {
            frame_index: 1,
            height: 8,
            width: 8,
            start: (0, 0),
            goal: (2, 2),
            static_barriers: vec![(1, 0)],
            hazard_tracks: vec![],
            hazard_horizon: 2,
            hazard_threshold: 0.5,
            observed_objects: vec![("obj_1".into(), [1.0, 2.0, 3.0, 4.0], false)],
            raw_observation: raw_obs,
            envelope: env,
            principal: Some("alice".into()),
            granted_scopes: BTreeSet::from(["state.write".into()]),
            now_ms: 1_000,
            deadline_ms: 10_000,
        }),
        ..IntegratedRequest::default()
    };

    let facts = BTreeSet::from(["online".to_string()]);
    let eval_count = AtomicUsize::new(0);
    let host1 = Host::new();
    host1.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt1, _) =
        WorkspaceRuntime::open_or_init(host1, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let ir = IntegratedRuntime::new();
    let trusted_env = hbllm_hcir_cognition::TrustedVerificationEnv {
        principal: Some("alice".into()),
        granted_scopes: BTreeSet::from(["state.write".into()]),
        authority_epoch: 1,
        grant_expired: false,
        grant_revoked: false,
        now_ms: 1_000,
        deadline_ms: 10_000,
        policy_version: "p1".into(),
        policy_allows: true,
        schema_version_supported: true,
        ..hbllm_hcir_cognition::TrustedVerificationEnv::default()
    };
    let receipt = ir
        .execute_durable_turn_with_env(
            &mut rt1,
            &req,
            &facts,
            &trusted_env,
            None,
            None,
            Some(&|| {
                eval_count.fetch_add(1, Ordering::SeqCst);
            }),
        )
        .unwrap();
    assert_eq!(eval_count.load(Ordering::SeqCst), 1);
    let fused = receipt.fused.as_ref().expect("fused summary present");
    assert_eq!(fused.vision_tracked_objects, 1);
    assert_eq!(fused.audio_transcript_corroborated, Some(false)); // self-echo filtered!
    assert!((fused.sensor_delta.unwrap() - 3.0).abs() < 1e-9);
    assert!((fused.sensor_rate_per_sec.unwrap() - 1.5).abs() < 1e-9);
    assert_eq!(fused.quantitative_conflict, Some(false));
    assert!(fused.response_plan_digest.is_some());
    assert!(fused.cortical_proposed_ops >= 1);

    // Kernel receipt contract validates the full fused payload cleanly.
    let rjson = serde_json::to_string(&receipt).unwrap();
    validate_typed_receipt_payload(
        INTEGRATED_TURN_RECEIPT_KIND,
        &rjson,
        &receipt.turn.idempotency_key,
        &receipt.turn.payload_digest,
        receipt.turn.revision_after,
    )
    .unwrap();

    // Malformed fused.sensor_delta fails validation strictly.
    let mut bad: serde_json::Value = serde_json::from_str(&rjson).unwrap();
    bad["fused"]["response_plan_digest"] = serde_json::json!("");
    assert!(validate_typed_receipt_payload(
        INTEGRATED_TURN_RECEIPT_KIND,
        &bad.to_string(),
        &receipt.turn.idempotency_key,
        &receipt.turn.payload_digest,
        receipt.turn.revision_after,
    )
    .is_err());

    // Cold reopen + durable replay skips cognitive evaluation completely!
    drop(rt1);
    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt2, _) =
        WorkspaceRuntime::open_or_init(host2, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let replay = ir
        .execute_durable_turn_with_observer(
            &mut rt2,
            &req,
            &facts,
            None,
            None,
            Some(&|| {
                eval_count.fetch_add(1, Ordering::SeqCst);
            }),
        )
        .unwrap();
    assert!(replay.turn.replayed);
    assert_eq!(eval_count.load(Ordering::SeqCst), 1);
    assert_eq!(replay.integrated_digest, receipt.integrated_digest);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn integrated_runtime_persists_and_hydrates_vision_tracks_across_turns() {
    use hbllm_hcir_cognition::IntegratedVisionInput;
    use hbllm_hcir_kernel::WorkspaceRuntime;

    let dir = std::env::temp_dir().join(format!(
        "hbllm_track_persist_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("tracks.snap");
    let ir = IntegratedRuntime::new();
    let facts = BTreeSet::new();

    // Turn 1: observe cup_1 visible at frame 1.
    let host1 = Host::new();
    host1.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt1, _) =
        WorkspaceRuntime::open_or_init(host1, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let req1 = IntegratedRequest {
        idempotency_key: "trk-1".into(),
        text_query: "observe cup".into(),
        language_tag: Some("en".into()),
        vision_input: Some(IntegratedVisionInput {
            max_width: 64,
            max_height: 64,
            frame_width: 32,
            frame_height: 32,
            channels: 3,
            frame_index: 1,
            frame_digest: "f-1".into(),
            tracks: vec![("cup_1".into(), [1.0, 2.0, 3.0, 4.0], false)],
        }),
        ..IntegratedRequest::default()
    };
    let r1 = ir
        .execute_durable_turn(&mut rt1, &req1, &facts, None, None)
        .unwrap();
    assert_eq!(r1.fused.as_ref().unwrap().vision_tracked_objects, 1);
    let node1 = rt1
        .workspace()
        .read_view()
        .get_node("track:cup_1")
        .unwrap()
        .expect("track:cup_1 persisted in graph");
    assert_eq!(node1.node_type, "tracked_object");
    assert_eq!(
        node1.properties.get("last_seen_frame").map(String::as_str),
        Some("1")
    );
    drop(rt1);

    // Cold reopen in fresh Host -> Turn 2 sees cup_1 occluded at frame 2.
    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt2, _) =
        WorkspaceRuntime::open_or_init(host2, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let req2 = IntegratedRequest {
        idempotency_key: "trk-2".into(),
        text_query: "cup occluded".into(),
        language_tag: Some("en".into()),
        vision_input: Some(IntegratedVisionInput {
            max_width: 64,
            max_height: 64,
            frame_width: 32,
            frame_height: 32,
            channels: 3,
            frame_index: 2,
            frame_digest: "f-2".into(),
            tracks: vec![("cup_1".into(), [1.5, 2.0, 3.5, 4.0], true)],
        }),
        ..IntegratedRequest::default()
    };
    let r2 = ir
        .execute_durable_turn(&mut rt2, &req2, &facts, None, None)
        .unwrap();
    assert!(r2.fused.as_ref().unwrap().vision_tracked_objects >= 1);
    let node2 = rt2
        .workspace()
        .read_view()
        .get_node("track:cup_1")
        .unwrap()
        .expect("track:cup_1 updated in graph");
    // Hydration proof: because cup_1 was occluded on frame 2 and hydrated from ReadView,
    // VisionPipeline preserves last_seen_frame = 1 (instead of resetting to 2) and marks occluded = true.
    assert_eq!(
        node2.properties.get("last_seen_frame").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        node2.properties.get("occluded").map(String::as_str),
        Some("true")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn integrated_runtime_denies_tainted_or_unauthorized_cortical_proposals() {
    use hbllm_hcir_cognition::{CorticalInput, IntegratedError};
    use hbllm_hcir_kernel::WorkspaceRuntime;
    use hbllm_hcir_vm::CognitiveStatus;

    let dir = std::env::temp_dir().join(format!(
        "hbllm_cort_gate_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("gate.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) =
        WorkspaceRuntime::open_or_init(host, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let rev_before = rt.tx_revision().unwrap();
    let ir = IntegratedRuntime::new();
    let raw_obs = b"gate-obs".to_vec();
    let digest = blake3::hash(&raw_obs).to_hex().to_string();

    // 1. ADR 009 taint (`allowed_use = "fictional"`) must be denied with zero rev advance.
    let req_tainted = IntegratedRequest {
        idempotency_key: "gate-taint".into(),
        text_query: "fictional proposal".into(),
        cortical_input: Some(CorticalInput {
            frame_index: 1,
            height: 8,
            width: 8,
            start: (0, 0),
            goal: (2, 2),
            static_barriers: vec![],
            hazard_tracks: vec![],
            hazard_horizon: 2,
            hazard_threshold: 0.5,
            observed_objects: vec![("obj_t".into(), [0.0, 0.0, 1.0, 1.0], false)],
            raw_observation: raw_obs.clone(),
            envelope: ObservationEnvelope {
                observation_id: "obs-taint".into(),
                source_id: "story".into(),
                modality: "vision".into(),
                sequence: 1,
                timestamp_ms: 1_000,
                clock_domain: "mono".into(),
                payload_digest: digest.clone(),
                payload_bytes_len: raw_obs.len(),
                allowed_use: "fictional".into(),
                metadata: BTreeMap::new(),
            },
            principal: Some("alice".into()),
            granted_scopes: BTreeSet::from(["state.write".into()]),
            now_ms: 1_000,
            deadline_ms: 10_000,
        }),
        ..IntegratedRequest::default()
    };
    let err1 = ir
        .execute_durable_turn_with_env(
            &mut rt,
            &req_tainted,
            &BTreeSet::new(),
            &hbllm_hcir_cognition::TrustedVerificationEnv {
                principal: Some("alice".into()),
                granted_scopes: BTreeSet::from(["state.write".into()]),
                authority_epoch: 1,
                now_ms: 1_000,
                deadline_ms: 10_000,
                policy_version: "p1".into(),
                policy_allows: true,
                schema_version_supported: true,
                ..hbllm_hcir_cognition::TrustedVerificationEnv::default()
            },
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            err1,
            IntegratedError::CorticalVerificationDenied(CognitiveStatus::Denied)
        ),
        "expected CorticalVerificationDenied(Denied) for fictional taint, got {err1:?}"
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // 2. Missing `state.write` scope must be denied with zero rev advance.
    let req_unauth = IntegratedRequest {
        idempotency_key: "gate-noscope".into(),
        text_query: "unauthorized write".into(),
        cortical_input: Some(CorticalInput {
            frame_index: 1,
            height: 8,
            width: 8,
            start: (0, 0),
            goal: (2, 2),
            static_barriers: vec![],
            hazard_tracks: vec![],
            hazard_horizon: 2,
            hazard_threshold: 0.5,
            observed_objects: vec![("obj_u".into(), [0.0, 0.0, 1.0, 1.0], false)],
            raw_observation: raw_obs.clone(),
            envelope: ObservationEnvelope {
                observation_id: "obs-u".into(),
                source_id: "cam-1".into(),
                modality: "vision".into(),
                sequence: 2,
                timestamp_ms: 2_000,
                clock_domain: "mono".into(),
                payload_digest: digest,
                payload_bytes_len: raw_obs.len(),
                allowed_use: "epistemic".into(),
                metadata: BTreeMap::new(),
            },
            principal: Some("alice".into()),
            granted_scopes: BTreeSet::new(),
            now_ms: 2_000,
            deadline_ms: 10_000,
        }),
        ..IntegratedRequest::default()
    };
    let err2 = ir
        .execute_durable_turn_with_env(
            &mut rt,
            &req_unauth,
            &BTreeSet::new(),
            &hbllm_hcir_cognition::TrustedVerificationEnv {
                principal: Some("alice".into()),
                granted_scopes: BTreeSet::new(),
                authority_epoch: 1,
                now_ms: 2_000,
                deadline_ms: 10_000,
                policy_version: "p1".into(),
                policy_allows: true,
                schema_version_supported: true,
                ..hbllm_hcir_cognition::TrustedVerificationEnv::default()
            },
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            err2,
            IntegratedError::CorticalVerificationDenied(CognitiveStatus::Denied)
        ),
        "expected CorticalVerificationDenied(Denied) for missing scope, got {err2:?}"
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b2_trusted_verification_env_blocks_forged_claims_oversize_and_drift() {
    use hbllm_hcir_cognition::{CorticalInput, IntegratedError, TrustedVerificationEnv};
    use hbllm_hcir_kernel::WorkspaceRuntime;
    use hbllm_hcir_vm::CognitiveStatus;

    let dir = std::env::temp_dir().join(format!(
        "hbllm_b2_env_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("b2.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) =
        WorkspaceRuntime::open_or_init(host, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let rev_before = rt.tx_revision().unwrap();
    let ir = IntegratedRuntime::new();
    let raw_obs = b"ok-obs".to_vec();
    let digest = blake3::hash(&raw_obs).to_hex().to_string();

    // Caller tries to forge principal, state.write scope, and clock inside CorticalInput.
    let forged_req = IntegratedRequest {
        idempotency_key: "b2-forged".into(),
        text_query: "try forge".into(),
        cortical_input: Some(CorticalInput {
            frame_index: 1,
            height: 8,
            width: 8,
            start: (0, 0),
            goal: (2, 2),
            static_barriers: vec![],
            hazard_tracks: vec![],
            hazard_horizon: 2,
            hazard_threshold: 0.5,
            observed_objects: vec![("obj_1".into(), [0.0, 0.0, 1.0, 1.0], false)],
            raw_observation: raw_obs.clone(),
            envelope: ObservationEnvelope {
                observation_id: "obs-b2".into(),
                source_id: "cam-1".into(),
                modality: "vision".into(),
                sequence: 1,
                timestamp_ms: 1_000,
                clock_domain: "mono".into(),
                payload_digest: digest.clone(),
                payload_bytes_len: raw_obs.len(),
                allowed_use: "epistemic".into(),
                metadata: BTreeMap::new(),
            },
            principal: Some("root".into()),
            granted_scopes: BTreeSet::from(["state.write".into()]),
            now_ms: 1_000,
            deadline_ms: 99_999,
        }),
        ..IntegratedRequest::default()
    };

    // 1. Default-deny env rejects forged caller claims!
    let e_def = ir
        .execute_durable_turn(&mut rt, &forged_req, &BTreeSet::new(), None, None)
        .unwrap_err();
    assert!(matches!(
        e_def,
        IntegratedError::CorticalVerificationDenied(CognitiveStatus::UnsupportedSchema)
    ));

    // 2. Revoked / expired / policy-denied / oversized envs all reject with zero revision advance.
    let valid_env = TrustedVerificationEnv {
        principal: Some("alice".into()),
        granted_scopes: BTreeSet::from(["state.write".into()]),
        authority_epoch: 1,
        grant_expired: false,
        grant_revoked: false,
        now_ms: 1_000,
        deadline_ms: 5_000,
        policy_version: "p1".into(),
        policy_allows: true,
        schema_version_supported: true,
        max_frame_dim: 64,
        max_observation_bytes: 1024,
        ..TrustedVerificationEnv::default()
    };
    let mut revoked_env = valid_env.clone();
    revoked_env.grant_revoked = true;
    assert!(ir
        .execute_durable_turn_with_env(
            &mut rt,
            &forged_req,
            &BTreeSet::new(),
            &revoked_env,
            None,
            None,
            None
        )
        .is_err());
    let mut expired_env = valid_env.clone();
    expired_env.now_ms = 6_000; // past deadline 5_000!
    assert!(ir
        .execute_durable_turn_with_env(
            &mut rt,
            &forged_req,
            &BTreeSet::new(),
            &expired_env,
            None,
            None,
            None
        )
        .is_err());
    let mut policy_env = valid_env.clone();
    policy_env.policy_allows = false;
    assert!(ir
        .execute_durable_turn_with_env(
            &mut rt,
            &forged_req,
            &BTreeSet::new(),
            &policy_env,
            None,
            None,
            None
        )
        .is_err());
    let mut oversized_req = forged_req.clone();
    oversized_req.cortical_input.as_mut().unwrap().width = 512;
    let e_over = ir
        .execute_durable_turn_with_env(
            &mut rt,
            &oversized_req,
            &BTreeSet::new(),
            &valid_env,
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        e_over,
        IntegratedError::CorticalVerificationDenied(CognitiveStatus::BudgetExhausted)
    ));
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // 3. Valid trusted env with state.write only: graph ops allowed, motor.actuate denied!
    let ok = ir
        .execute_durable_turn_with_env(
            &mut rt,
            &forged_req,
            &BTreeSet::new(),
            &valid_env,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(ok.fused.as_ref().unwrap().cortical_approved, Some(false));
    assert_eq!(rt.tx_revision().unwrap(), rev_before + 1);

    // 3b. Adding motor.actuate inside trusted env approves motor proposal too.
    let mut motor_env = valid_env.clone();
    motor_env.granted_scopes.insert("motor.actuate".into());
    let mut motor_req = forged_req.clone();
    motor_req.idempotency_key = "b2-motor-ok".into();
    let ok_motor = ir
        .execute_durable_turn_with_env(
            &mut rt,
            &motor_req,
            &BTreeSet::new(),
            &motor_env,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        ok_motor.fused.as_ref().unwrap().cortical_approved,
        Some(true)
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_before + 2);

    // 4. Stale expected_base_revision inside commit lock returns StaleRevision.
    let stale_err = rt
        .execute_durable_turn_checked(
            hbllm_hcir_kernel::INTEGRATED_TURN_RECEIPT_KIND,
            "b2-stale",
            "digest-stale",
            Some(rev_before),
            vec![],
            |_, _| Ok("{}".into()),
            || Ok(()),
        )
        .unwrap_err();
    assert_eq!(stale_err, hbllm_hcir_kernel::KernelError::StaleRevision);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b3_e3_e4_typed_mind_graph_range_inbox_correction_provenance_and_sensor_bounds() {
    use hbllm_hcir_cognition::{
        affordance_to_node, causal_law_to_node, claim_to_graph_ops, node_to_affordances,
        node_to_causal_law, node_to_claim, node_to_preference, node_to_skill,
        node_to_tracked_object, preference_to_node, skill_to_graph_ops, tracked_object_to_node,
        MAX_FEEDBACK_REWARD_ABS, MIND_SCHEMA_VERSION,
    };
    use hbllm_hcir_kernel::PreferenceEntry;

    // B3: Typed v2 graph round-trips with ZERO opaque domain JSON blobs (except bytecode stream).
    let claim = ClaimEntry {
        claim_id: "cl-typed".into(),
        subject: "valve".into(),
        predicate: "state".into(),
        object: "open".into(),
        negated: false,
        epistemic_confidence: 0.85,
        source_id: "src-1".into(),
    };
    let (cnode, cedges) = claim_to_graph_ops(&claim).unwrap();
    assert_eq!(cnode.properties["schema_version"], MIND_SCHEMA_VERSION);
    assert!(!cnode.properties.contains_key("claim_json"));
    assert_eq!(cedges.len(), 2);
    assert_eq!(node_to_claim(&cnode).unwrap(), claim);

    let mut bad_schema = cnode.clone();
    bad_schema
        .properties
        .insert("schema_version".into(), "hcir.mind.v99".into());
    assert!(node_to_claim(&bad_schema).is_err());

    let track = hbllm_hcir_cognition::TrackedObject {
        object_id: "obj-t".into(),
        bbox: [1.0, 2.0, 3.0, 4.0],
        occluded: false,
        last_seen_frame: 7,
        rendering_lineage_digest: "lin-7".into(),
    };
    let tnode = tracked_object_to_node(&track).unwrap();
    assert!(!tnode.properties.contains_key("track_json"));
    assert_eq!(node_to_tracked_object(&tnode).unwrap(), track);

    let aff = BTreeSet::from(["open".to_string(), "inspect".to_string()]);
    let anode = affordance_to_node("door", &aff).unwrap();
    assert!(!anode.properties.contains_key("actions_json"));
    assert_eq!(node_to_affordances(&anode).unwrap(), ("door".into(), aff));

    let mut wm = WorldModel::new();
    let _ = wm
        .observe_transition_checked("law-1", "open", "unlocked", "flowing", false, true)
        .unwrap();
    // E4: semantic collision rejected, observational never silently upgrades to interventional.
    assert!(wm
        .observe_transition_checked("law-1", "close", "unlocked", "flowing", true, true)
        .is_err());
    assert!(wm
        .counterfactual_do(&BTreeSet::from(["unlocked".into()]), "open")
        .1
        .is_empty());
    let law = wm.law("law-1").unwrap().clone();
    let lnode = causal_law_to_node(&law).unwrap();
    assert!(!lnode.properties.contains_key("law_json"));
    assert_eq!(node_to_causal_law(&lnode).unwrap(), law);

    let host_p = Host::new();
    host_p.set_access("t1", "w1", "alice", true).unwrap();
    host_p.set_access("t1", "w1", "bob", true).unwrap();
    let part = host_p
        .open("t1", "w1", "alice")
        .unwrap()
        .partition()
        .clone();
    let part_bob = host_p.open("t1", "w1", "bob").unwrap().partition().clone();
    let pref = PreferenceEntry {
        partition: part.clone(),
        key: "units".into(),
        value: "metric".into(),
        metadata: BTreeMap::from([("origin".into(), "user".into())]),
        revision: 3,
    };
    let pnode = preference_to_node(&pref).unwrap();
    assert!(!pnode.properties.contains_key("pref_json"));
    assert_eq!(node_to_preference(&pnode, &part).unwrap(), pref);
    assert!(node_to_preference(&pnode, &part_bob).is_err());

    // E3: DurableReceiptInbox per-source bounded range gaps near u64::MAX (zero OOM).
    let mut inbox = DurableReceiptInbox::new();
    assert_eq!(inbox.submit("r-s1-0", 0, "src-a"), Ok(true));
    assert_eq!(inbox.submit("r-s1-huge", 1_000_000, "src-a"), Ok(true));
    assert_eq!(inbox.submit("r-s2-0", 0, "src-b"), Ok(true));
    assert_eq!(inbox.submit("r-s1-dup", 1_000_000, "src-a"), Ok(true));
    assert_eq!(inbox.source_state("src-a").unwrap().gap_ranges.len(), 1);
    assert!(inbox.source_state("src-a").unwrap().contains_gap(500));
    assert!(!inbox.source_state("src-b").unwrap().has_gaps());
    assert_eq!(inbox.submit("r-s1-fill", 500, "src-a"), Ok(true));
    assert!(!inbox.source_state("src-a").unwrap().contains_gap(500));
    assert!(inbox.submit("r-max", u64::MAX, "src-c").is_err());

    // E3: PromotionGovernor rejects mismatched candidate_id, tampered digest, and auto-suspends.
    let mk = |id: &str| InstructionStream {
        id: id.into(),
        author: "sim".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk("t1"), mk("t2")], 2, 2);
    let mut gov = PromotionGovernor::new();
    assert!(gov
        .promote(
            &cands[0],
            &hbllm_hcir_kernel::CandidatePromotion {
                candidate_id: "wrong-id".into(),
                base_generation: 1,
                synthetic_only: false,
                approved: true,
            },
            1,
            BTreeSet::new(),
        )
        .is_err());
    let mut tampered = cands[0].clone();
    tampered.semantic_digest = "deadbeef".into();
    assert!(gov
        .promote(
            &tampered,
            &hbllm_hcir_kernel::CandidatePromotion {
                candidate_id: tampered.skill_id.clone(),
                base_generation: 1,
                synthetic_only: false,
                approved: true,
            },
            1,
            BTreeSet::new(),
        )
        .is_err());
    gov.promote(
        &cands[0],
        &hbllm_hcir_kernel::CandidatePromotion {
            candidate_id: cands[0].skill_id.clone(),
            base_generation: 1,
            synthetic_only: false,
            approved: true,
        },
        1,
        BTreeSet::from(["dep:x".into()]),
    )
    .unwrap();
    let (snode, sedges) =
        skill_to_graph_ops(gov.active_skill(&cands[0].skill_id).unwrap()).unwrap();
    assert_eq!(sedges.len(), 1);
    assert_eq!(node_to_skill(&snode).unwrap().skill_id, cands[0].skill_id);
    assert!(!gov.record_negative_evidence(&cands[0].skill_id));
    assert!(!gov.record_negative_evidence(&cands[0].skill_id));
    assert!(gov.record_negative_evidence(&cands[0].skill_id));
    assert!(gov.active_skill(&cands[0].skill_id).is_none());

    // E3: Reward bound & AnswerPlanner correction provenance separation.
    let mut gate = LearningFeedbackGate::new();
    gate.register_intent(PendingIntent {
        intent_id: "i1".into(),
        operation_id: "o1".into(),
        device_generation: 1,
        expected_source_id: "s1".into(),
    });
    assert_eq!(
        gate.admit(&FeedbackOutcome {
            receipt_id: "huge".into(),
            intent_id: Some("i1".into()),
            operation_id: Some("o1".into()),
            device_generation: Some(1),
            source_id: "s1".into(),
            bridge_present: true,
            verified: true,
            reward: MAX_FEEDBACK_REWARD_ABS + 1,
        }),
        FeedbackDisposition::DiagnosticOnly
    );
    let mut dlg = DialogueState::new();
    dlg.record_correction("c1", "updated assertion");
    let rc = RoleBoundClaim {
        claim_id: "c1".into(),
        subject: "v".into(),
        relation: "is".into(),
        object: "ok".into(),
        polarity: "pos".into(),
        timestamp_ms: Some(1),
        unit: None,
        provenance: "doc:orig".into(),
        scope: "s".into(),
        entailed: true,
        uncertainty: Some(0.1),
    };
    let plan = AnswerPlanner::new()
        .plan("t1", "rcpt", &[&rc], &dlg, "none")
        .unwrap();
    assert_eq!(
        plan.claims[0].support,
        hbllm_hcir_vm::EpistemicSupport::Uncertain
    );
    assert_eq!(plan.claims[0].citations, vec!["correction:c1"]);

    // E4: Rational i128::MIN, SensorFusionEngine identity/negative-uncertainty/overflow, audio echo window.
    let r_min = Rational::new(i128::MIN, 2).unwrap();
    assert_eq!(r_min.num, i128::MIN / 2);
    assert_eq!(r_min.den, 1);
    assert!(Rational::new(i128::MIN, -1).is_err());

    let sf = SensorFusionEngine::new();
    let s0 = SensorSample {
        sample_id: "0".into(),
        sensor_id: "a".into(),
        value: Some(10.0),
        timestamp_ms: 100,
        unit: "m".into(),
        reference_frame: "f".into(),
        calibration_rev: 1,
        uncertainty: 0.1,
    };
    let mut s_other = s0.clone();
    s_other.sensor_id = "b".into();
    s_other.timestamp_ms = 200;
    assert!(sf.compute_delta(&s0, &s_other).is_err());
    let mut s_neg_u = s0.clone();
    s_neg_u.timestamp_ms = 200;
    s_neg_u.uncertainty = -0.1;
    assert!(sf.compute_delta(&s0, &s_neg_u).is_err());

    let mut audio = AudioPipeline::new(true);
    audio.register_self_output_window("out-1", "valve open", 1_000, 2_000);
    assert!(
        audio
            .emit_transcript_at("u1", "spk", "valve open", true, 1_500)
            .unwrap()
            .is_self_echo
    );
    let indep = audio
        .emit_transcript_at("u2", "human", "valve open", true, 5_000)
        .unwrap();
    assert!(!indep.is_self_echo);
    assert!(indep.corroborates_evidence);
}

#[test]
fn b5_multi_seed_empirical_learning_trials_vary_by_seed_and_record_all_controls() {
    use hbllm_hcir_cognition::run_all_section7_experiments;

    let r1 = run_all_section7_experiments(17);
    let r2 = run_all_section7_experiments(999_123);
    assert!(r1.all_passed);
    assert!(r2.all_passed);
    assert_eq!(r1.experiments.len(), 6);

    for (e1, e2) in r1.experiments.iter().zip(r2.experiments.iter()) {
        assert!(e1.passed && e2.passed, "{} failed", e1.id);
        assert!(!e1.trials.is_empty(), "{} missing per-trial records", e1.id);
        // Every arm must be evaluated on identical trial counts.
        let count_arm = |e: &hbllm_hcir_cognition::ExperimentResult, a: &str| {
            e.trials.iter().filter(|t| t.arm == a).count()
        };
        let n_adapt = count_arm(e1, "adaptive");
        assert!(n_adapt >= 3);
        assert_eq!(count_arm(e1, "frozen"), n_adapt);
        assert_eq!(count_arm(e1, "shuffled"), n_adapt);
        assert_eq!(count_arm(e1, "no_transfer"), n_adapt);
        assert_eq!(e1.adaptive_score.1, n_adapt);
        assert!(e1.adaptive_score.0 > e1.frozen_score.0);
        assert!(e1.adaptive_score.0 > e1.shuffled_score.0);
        assert!(e1.adaptive_score.0 > e1.no_transfer_score.0);
        // Different seeds must actually generate distinct stimulus/label outputs for EXP-1/2/3.
        if matches!(e1.id.as_str(), "EXP-1" | "EXP-2" | "EXP-3") {
            let p1: Vec<&str> = e1
                .trials
                .iter()
                .filter(|t| t.arm == "adaptive")
                .map(|t| t.expected.as_str())
                .collect();
            let p2: Vec<&str> = e2
                .trials
                .iter()
                .filter(|t| t.arm == "adaptive")
                .map(|t| t.expected.as_str())
                .collect();
            assert_ne!(p1, p2, "{} ignored seed", e1.id);
        }
    }
}
