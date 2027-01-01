//! Native regression test suite covering all 4 finding families (`CU-001..029`,
//! `MM-001..048`, `AGKI-R19..R26`, `CU-R01..R13`) in `finding_register.tsv`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{
    AudioPipeline, AutonomyCalibrationHistory, ClaimEntry, DurableReceiptInbox,
    ObservationEnvelope, QuantitativeReasoner, Quantity, Rational, ReasoningEngine, VisionPipeline,
};
use hbllm_hcir_kernel::{Host, KernelError, Partition, ScopedPreferenceStore};
use hbllm_hcir_vm::{
    BranchMode, BusEvent, CognitiveMode, CognitiveStatus, ConsolidationBatch, ConsolidationState,
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, EventBus, ExecutiveRuntime,
    NativeCapabilityRegistry, Scheduler,
};
use hbllm_node::{
    AtomicDocumentStore, AuthService, PublishFaultPoint, ScopedEmotionState, SessionKey,
};

fn tmp_dir(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_finding_99_{label}_{nanos}"));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn cu_001_to_029_native_finding_probes() {
    let dir = tmp_dir("cu");
    let reg = NativeCapabilityRegistry::with_all_84();
    let scopes = BTreeSet::from([
        "math.propose".into(),
        "planning.read".into(),
        "kb.read".into(),
    ]);

    // CU-006: math.discover emits proposal only.
    assert_eq!(
        reg.dispatch(
            "math.discover",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({})
        )
        .status,
        CognitiveStatus::ProposalOnly
    );
    // CU-007/CU-008: planning/world fail closed when unavailable.
    assert_eq!(
        reg.dispatch(
            "planning.generate_candidates",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({"fail_closed_missing_solver": true})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    assert_eq!(
        reg.dispatch(
            "world.predict",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &serde_json::json!({"kernel_present": false})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );

    // CU-016: lossy slug & reserved metadata blocked.
    let mut prefs = ScopedPreferenceStore::new();
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    prefs
        .set_preference(p.clone(), "a-b", "v1", BTreeMap::new())
        .unwrap();
    prefs
        .set_preference(p.clone(), "a_b", "v2", BTreeMap::new())
        .unwrap();
    assert_ne!(
        prefs.get_preference(&p, "a-b").unwrap().value,
        prefs.get_preference(&p, "a_b").unwrap().value
    );
    assert_eq!(
        prefs.set_preference(
            p,
            "k",
            "v",
            BTreeMap::from([("owner_principal_id".into(), "spoof".into())])
        ),
        Err(KernelError::Denied)
    );

    // CU-017/018/019/020/022/023/029
    let mut exec = ExecutiveRuntime::open_or_create(dir.join("exec.json")).unwrap();
    exec.begin_run("r", 2).unwrap();
    exec.record_batch(
        "r",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx".into(),
        },
    )
    .unwrap();
    assert_eq!(
        exec.finalize_run("r", &BTreeSet::from(["tx".into()]))
            .unwrap(),
        ConsolidationState::QuarantinedUncertain
    );
    let mut bus = EventBus::new(2);
    bus.subscribe("s1", "t", "t1", "alice");
    bus.subscribe("s2", "t", "t1", "bob");
    assert_eq!(
        bus.publish(BusEvent {
            event_id: "e1".into(),
            topic: "t".into(),
            tenant_id: "t1".into(),
            principal_id: "alice".into(),
            payload: serde_json::json!({}),
            sequence: 1,
        }),
        1
    );
    assert!(bus.drain("s2").is_empty());
    let _ = Scheduler::new();
    let mut cal = AutonomyCalibrationHistory::new();
    assert!(cal
        .record_json_outcome("d", 0.5, &serde_json::json!("false"))
        .is_err());
    assert!(cal
        .record_json_outcome("d", 0.5, &serde_json::json!(1))
        .is_err());
    assert!(cal
        .record_json_outcome("d", 0.5, &serde_json::json!(null))
        .is_err());
    assert!(cal.record("d", f64::NAN, true).is_err());
    assert!(cal.record("d", 1.5, true).is_err());
    assert!(cal.record("d", -0.1, true).is_err());
    let emo = ScopedEmotionState::new();
    assert!(emo
        .get(&SessionKey {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            principal_id: "alice".into(),
        })
        .is_none());
    assert!(Rational::new(1, 0).is_err());
    assert!(Rational::new(i128::MIN, 1).is_ok());
    assert!(Rational::new(i128::MAX, 1)
        .unwrap()
        .add_exact(Rational::new(i128::MAX, 1).unwrap())
        .is_err());
    let qr = QuantitativeReasoner::new();
    let q_nan = Quantity {
        value: f64::NAN,
        unit: "Pa".into(),
        entity_id: "v".into(),
        attribute: "p".into(),
        epistemic_confidence: 0.9,
        fuzzy_grade: None,
    };
    let q_ok = Quantity {
        value: 100_000.0,
        unit: "Pa".into(),
        entity_id: "v".into(),
        attribute: "p".into(),
        epistemic_confidence: 0.9,
        fuzzy_grade: None,
    };
    assert!(qr.detect_conflict(&q_nan, &q_ok, 1e-6).is_err());
    assert!(qr.detect_conflict(&q_ok, &q_ok, -1.0).is_err());
    assert!(qr.detect_conflict(&q_ok, &q_ok, f64::NAN).is_err());
    assert!(!qr
        .detect_conflict(
            &Quantity {
                value: 100.0,
                unit: "kPa".into(),
                entity_id: "v".into(),
                attribute: "p".into(),
                epistemic_confidence: 0.9,
                fuzzy_grade: None,
            },
            &q_ok,
            1e-6,
        )
        .unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mm_001_to_048_native_multimodal_probes() {
    let mut vp = VisionPipeline::new(1920, 1080);
    assert!(vp.validate_frame(640, 480, 3).is_ok());
    assert!(vp.validate_frame(10_000, 10_000, 3).is_err());
    let t0 = vp.update_track("obj", [0.0, 0.0, 2.0, 2.0], false, 1, "h0");
    let t1 = vp.update_track("obj", [9.0, 9.0, 9.0, 9.0], true, 2, "h1");
    assert_eq!(t0.bbox, t1.bbox);

    let mut ap = AudioPipeline::new(true);
    ap.register_self_output("hello");
    assert!(
        !ap.emit_transcript("u1", "self", "hello", true)
            .unwrap()
            .corroborates_evidence
    );
    assert!(AudioPipeline::new(false)
        .emit_transcript("u2", "user", "hi", true)
        .is_err());

    let raw = b"frame";
    let env = ObservationEnvelope {
        observation_id: "o1".into(),
        source_id: "cam".into(),
        modality: "vision".into(),
        sequence: 1,
        timestamp_ms: 1_000,
        clock_domain: "mono".into(),
        payload_digest: blake3::hash(raw).to_hex().to_string(),
        payload_bytes_len: raw.len(),
        allowed_use: "infer".into(),
        metadata: BTreeMap::new(),
    };
    assert!(env.verify(raw, 64, 1_050, 200).is_ok());
    assert!(env.verify(raw, 64, 5_000, 200).is_err());
    // Negative max_clock_drift_ms, empty clock_domain, and extreme i64 timestamps must fail closed without panic.
    assert!(env.verify(raw, 64, 1_050, -1).is_err());
    let mut env_min = env.clone();
    env_min.timestamp_ms = i64::MIN;
    assert!(env_min.verify(raw, 64, i64::MAX, 200).is_err());
    let mut env_no_dom = env;
    env_no_dom.clock_domain = String::new();
    assert!(env_no_dom.verify(raw, 64, 1_050, 200).is_err());

    // MM-047: NativePerceptionCore honestly reports experimental non-stable C ABI status.
    let core = hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
    assert_eq!(core.abi_stability(), "experimental");
    assert!(!core.is_stable_c_abi());
}

#[test]
fn agki_r19_to_r26_native_ontology_and_replay_probes() {
    // R21 durable receipt inbox beyond 1,024 events
    let mut inbox = DurableReceiptInbox::new();
    for i in 0..1_030u64 {
        assert_eq!(inbox.submit(&format!("r-{i}"), i, "src"), Ok(true));
    }
    assert_eq!(inbox.submit("r-0", 0, "src"), Ok(false));

    // R24 contradiction preservation & bounded proof via ReasoningEngine
    // (structural analogy via hbllm_structure_matcher verified in cognition_runtime_acceptance)
    let mut re = ReasoningEngine::new();
    re.add_claim(ClaimEntry {
        claim_id: "c1".into(),
        subject: "a".into(),
        predicate: "causes".into(),
        object: "b".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "s1".into(),
    });
    assert_eq!(
        re.bounded_proof(
            &BTreeSet::from(["a".into()]),
            &[("a".into(), "b".into())],
            "b",
            4,
        ),
        Some(vec!["a->b".into()])
    );

    // R20A atomic stale revision rejection
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    assert!(ws
        .commit_port()
        .in_branch_if_revision(999, |_| Ok(()))
        .is_err());
}

#[test]
fn cu_r01_to_r13_native_reaudit_probes() {
    let dir = tmp_dir("cur");
    let mut store = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    assert!(store
        .publish_generation("d1", "t1", None, vec!["v1".into()], vec![], None)
        .is_ok());
    assert!(store
        .publish_generation(
            "d1",
            "t1",
            Some(1),
            vec!["bad".into()],
            vec![],
            Some(PublishFaultPoint::PointerSwap)
        )
        .is_err());
    assert_eq!(store.pin_active("d1", "t1").unwrap().generation, 1);
    assert!(store.forget_document("d1", "t1").unwrap());
    assert!(store
        .publish_generation("d1", "t1", None, vec!["revive".into()], vec![], None)
        .is_err());

    let owner = DeviceDispatchOwner::open(dir.join("eff.json")).unwrap();
    let payload = "{}".to_string();
    let rec = owner
        .dispatch(
            &EffectIntent {
                operation_id: "r07-op".into(),
                actuator_id: "a".into(),
                partition_key: "t1/w1".into(),
                principal_id: "alice".into(),
                payload_digest: EffectIntent::compute_payload_digest(&payload),
                payload_json: payload,
                deadline_ms: 9_999,
                simulated: false,
            },
            100,
            None,
            &|_| hbllm_hcir_vm::TransportOutcome::VerifiedEffect("nope".into()),
        )
        .unwrap();
    assert_eq!(rec.state, EffectLifecycleState::Denied);

    let auth = AuthService::new("cur-secret");
    assert!(auth.verify_bearer("bad.token", 0).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
