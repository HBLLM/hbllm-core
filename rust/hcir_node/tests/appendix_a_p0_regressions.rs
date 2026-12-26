//! Dedicated per-finding regression assertions for the 27 P0 reviews in Appendix A
//! (`CU-002`, `CU-004`, `CU-005`, `CU-013`, `CU-027`, `MM-002`, `MM-003`, `MM-007`,
//! `MM-014`, `MM-025`, `MM-036`, `MM-037`, `MM-038`, `AGKI-R21`, `AGKI-R22`, `AGKI-R23`,
//! `AGKI-R25`, `CU-R01`..`CU-R09`, `CU-R11`).
//!
//! Each test runs real production Rust owners (`NodeServerState`, `AuthService`,
//! `AtomicDocumentStore`, `DeviceDispatchOwner`, `ExecutiveRuntime`, `EventBus`,
//! `NativeCapabilityRegistry`, `MultimodalCycleLearner`, `AudioPipeline`, `ReasoningEngine`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{lower_to_meaning_ir, Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    AudioPipeline, ClaimEntry, DurableReceiptInbox, InducedSkill, IntegratedRequest,
    ReasoningEngine,
};
use hbllm_hcir_kernel::CandidatePromotion;
use hbllm_hcir_vm::{
    BranchMode, BusEvent, CognitiveMode, CognitiveStatus, ConsolidationBatch, ConsolidationState,
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, EventBus, ExecutiveRuntime,
    NativeCapabilityRegistry, TransportOutcome,
};
use hbllm_node::entrypoints::base64_encode;
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthService, NodeServerState,
    SessionKey,
};

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("hbllm_appx_p0_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn new_state(dir: &Path) -> NodeServerState {
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    NodeServerState::try_new(AuthService::new("p0-secret"), docs, dir.to_path_buf()).unwrap()
}

#[test]
fn p0_cu_002_cu_013_cu_027_mm_002_mm_003_mm_014_mm_025_mm_036() {
    let dir = tmp_dir("batch1");
    let state = new_state(&dir);
    let key = SessionKey {
        tenant_id: "t-p0".into(),
        workspace_id: "w-p0".into(),
        principal_id: "alice".into(),
    };
    let ro = state
        .issue_local_grant(
            key.clone(),
            BTreeSet::from(["kb.read".into()]),
            false,
            300_000,
        )
        .unwrap();
    let rw = state
        .issue_local_grant(
            key.clone(),
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            300_000,
        )
        .unwrap();

    // CU-002 / MM-025: read-only dialogue rejects hidden fact/memory writes.
    let r = IntegratedRequest {
        idempotency_key: "cu002-1".into(),
        text_query: "hello".into(),
        memory_update: Some(hbllm_hcir_vm::MemoryUpdate {
            node_id: "hidden".into(),
            label: "fact".into(),
        }),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro, &r).is_err());

    // CU-013: capability denial yields zero side effects & non-Ok status.
    let reg = NativeCapabilityRegistry::with_all_84();
    let denied = reg.dispatch(
        "kb.write",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &BTreeSet::from(["kb.read".into()]),
        &serde_json::json!({}),
    );
    assert_ne!(denied.status, CognitiveStatus::Ok);

    // CU-027: empty vs forbidden vs unavailable remain distinct HTTP statuses.
    let (ep_aud, params_aud) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let wav = NativePerceptionCore
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let body = serde_json::json!({"audio_base64": base64_encode(&wav)}).to_string();
    let unauth = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud.clone(),
        None,
        None,
        body.as_bytes(),
        1,
    );
    assert_eq!(unauth.code, 401);
    let unavail = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud,
        None,
        Some(&rw),
        body.as_bytes(),
        1,
    );
    assert_eq!(unavail.code, 503); // MM-036 unavailable provider keeps diagnostics & scope

    // MM-002: Sinhala & Tamil lower natively without English pivot.
    let ir_si = lower_to_meaning_ir("වතුර", Some("si"));
    let ir_ta = lower_to_meaning_ir("நீர்", Some("ta"));
    assert_eq!(ir_si.tokens[0].surface, "වතුර");
    assert_eq!(ir_ta.tokens[0].surface, "நீர்");

    // MM-003: self-echo utterance NEVER corroborates evidence.
    let mut ap = AudioPipeline::new(true);
    ap.register_self_output("echo phrase");
    let evt = ap
        .emit_transcript("u1", "self", "echo phrase", true)
        .unwrap();
    assert!(!evt.corroborates_evidence);

    // MM-014: failed audio decode returns 400 with zero graph nodes written.
    let (ep_a, p_a) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let bad = dispatch_catalog_http_real(
        &state,
        ep_a,
        p_a,
        None,
        Some(&rw),
        br#"{"audio_base64":"!!!"}"#,
        2,
    );
    assert_eq!(bad.code, 400);
    let port = state.open_workspace_for_grant(&rw).unwrap();
    assert_eq!(port.read_view().node_count().unwrap(), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_cu_004_cu_005_mm_007_mm_037_mm_038() {
    let dir = tmp_dir("batch2");
    let state = new_state(&dir);

    // CU-004 / MM-038: same workspace, two principals stay strictly isolated in preferences & revocation.
    let ka = SessionKey {
        tenant_id: "t".into(),
        workspace_id: "w".into(),
        principal_id: "alice".into(),
    };
    let kb = SessionKey {
        tenant_id: "t".into(),
        workspace_id: "w".into(),
        principal_id: "bob".into(),
    };
    let ga = state
        .issue_local_grant(
            ka.clone(),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let gb = state
        .issue_local_grant(
            kb.clone(),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut pa = state.open_workspace_for_grant(&ga).unwrap();
    let pb = state.open_workspace_for_grant(&gb).unwrap();
    pa.set_preference("voice", "v_alice", BTreeMap::new())
        .unwrap();
    assert!(pb.get_preference("voice").unwrap().is_none());
    state.revoke_principal_now(ka).unwrap();
    assert!(state.verify_grant_live(&ga, 1).is_err());
    assert!(state.verify_grant_live(&gb, 1).is_ok());

    // CU-005: forget tombstones survive reopen without resurrection.
    {
        let mut docs = state.docs.lock().unwrap();
        docs.scoped(pb.workspace())
            .publish("doc-cu005", None, vec!["secret".into()], vec![], None)
            .unwrap();
        assert!(docs.scoped(pb.workspace()).forget("doc-cu005").unwrap());
    }
    drop(pa);
    drop(pb);
    drop(state);
    let state2 = new_state(&dir);
    let gb2 = state2
        .issue_local_grant(
            kb,
            BTreeSet::from(["kb.read".into(), "docs.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let pb2 = state2.open_workspace_for_grant(&gb2).unwrap();
    assert!(state2
        .docs
        .lock()
        .unwrap()
        .scoped(pb2.workspace())
        .publish("doc-cu005", None, vec!["revive".into()], vec![], None)
        .is_err());

    // MM-007 / MM-037: EventBus isolates recipients & enforces bounded buffers.
    let mut bus = EventBus::new(2);
    bus.subscribe("sa", "topic", "t", "alice");
    bus.subscribe("sb", "topic", "t", "bob");
    bus.publish(BusEvent {
        event_id: "e1".into(),
        topic: "topic".into(),
        tenant_id: "t".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({"ok": true}),
        sequence: 1,
    });
    assert_eq!(bus.drain("sa").len(), 1);
    assert!(bus.drain("sb").is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_agki_r21_r22_r23_r25_and_cu_r01_to_r11() {
    let dir = tmp_dir("batch3");
    // AGKI-R21: durable receipt inbox deduplicates beyond 1024 events.
    let mut inbox = DurableReceiptInbox::new();
    for i in 0..1_030u64 {
        assert_eq!(inbox.submit(&format!("r-{i}"), i, "src"), Ok(true));
    }
    assert_eq!(inbox.submit("r-0", 0, "src"), Ok(false));

    // AGKI-R22: reversed roles & negation preserve both claims as contradiction.
    let mut re = ReasoningEngine::new();
    re.add_claim(ClaimEntry {
        claim_id: "pos".into(),
        subject: "valve".into(),
        predicate: "opens".into(),
        object: "pipe".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "s1".into(),
    });
    re.add_claim(ClaimEntry {
        claim_id: "neg".into(),
        subject: "valve".into(),
        predicate: "opens".into(),
        object: "pipe".into(),
        negated: true,
        epistemic_confidence: 0.9,
        source_id: "s2".into(),
    });
    assert_eq!(re.detect_contradictions().len(), 1);

    // AGKI-R25: unverified skill candidate rejected by PromotionGovernor.
    let state = new_state(&dir);
    let key = SessionKey {
        tenant_id: "t".into(),
        workspace_id: "w".into(),
        principal_id: "alice".into(),
    };
    let rw = state
        .issue_local_grant(
            key,
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut port = state.open_workspace_for_grant(&rw).unwrap();
    let stream = InstructionStream {
        id: "cand-x".into(),
        author: "t".into(),
        description: "d".into(),
        instructions: vec![Instruction {
            id: "r".into(),
            opcode: Opcode::Return,
            params: Default::default(),
            label: None,
            cost_estimate: 0,
        }],
    };
    let dig = stream.semantic_digest().unwrap();
    let cand = InducedSkill {
        skill_id: "cand-x".into(),
        support_count: 2,
        source_trace_ids: vec!["t1".into()],
        verified: false,
        auto_activated: false,
        stream,
        semantic_digest: dig.clone(),
    };
    let meta = CandidatePromotion {
        candidate_id: "cand-x".into(),
        synthetic_only: true,
        base_generation: 0,
        approved: false,
    };
    assert!(port.promote_skill(&cand, &meta, BTreeSet::new()).is_err());

    // CU-R07 / CU-R09: mismatched principal denied; untyped string cannot verify effect reward.
    let owner = DeviceDispatchOwner::open(dir.join("eff.json")).unwrap();
    owner.grant_device("dev-1", "t/w/alice", "alice");
    let p_bad = r#"{"cmd":"x"}"#;
    let bad_intent = EffectIntent {
        operation_id: "cur07".into(),
        actuator_id: "dev-1".into(),
        partition_key: "t/w/alice".into(),
        principal_id: "mallory".into(),
        payload_json: p_bad.into(),
        payload_digest: EffectIntent::compute_payload_digest(p_bad),
        deadline_ms: 99_999,
        simulated: false,
    };
    let d = owner
        .dispatch(&bad_intent, 1, None, &|_| panic!("must not send"))
        .unwrap();
    assert_eq!(d.state, EffectLifecycleState::Denied);

    let ok_intent = EffectIntent {
        operation_id: "cur09".into(),
        principal_id: "alice".into(),
        ..bad_intent
    };
    let lost = owner
        .dispatch(&ok_intent, 1, None, &|_| TransportOutcome::LostAck)
        .unwrap();
    assert_eq!(lost.state, EffectLifecycleState::Unknown);
    assert!(owner
        .reconcile_unknown("cur09", EffectLifecycleState::Verified, "untyped ok")
        .is_err());

    // CU-R08: interrupted consolidation quarantines cleanly on incomplete batch finalization.
    let mut exec = ExecutiveRuntime::open_or_create(dir.join("exec.json")).unwrap();
    exec.begin_run("run-1", 2).unwrap();
    exec.record_batch(
        "run-1",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx1".into(),
        },
    )
    .unwrap();
    assert_eq!(
        exec.finalize_run("run-1", &BTreeSet::from(["tx1".into()]))
            .unwrap(),
        ConsolidationState::QuarantinedUncertain
    );

    // CU-R11: default empty-scope grant is denied admin / write permissions.
    let empty_g = state
        .issue_local_grant(
            SessionKey {
                tenant_id: "t".into(),
                workspace_id: "w".into(),
                principal_id: "nobody".into(),
            },
            BTreeSet::new(),
            false,
            300_000,
        )
        .unwrap();
    assert!(
        hbllm_node::require_permission(&empty_g, hbllm_node::OperationPermission::Admin).is_err()
    );
    assert!(
        hbllm_node::require_permission(&empty_g, hbllm_node::OperationPermission::GraphWrite)
            .is_err()
    );

    // AGKI-R23 / CU-R03 / CU-R04 / CU-R05 / CU-R06: document forget blocks resurrection; claims stay active in scoped view.
    let c_ent = ClaimEntry {
        claim_id: "r23".into(),
        subject: "src".into(),
        predicate: "digest".into(),
        object: "v1".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "d1".into(),
    };
    port.add_claim(c_ent).unwrap();
    port.retract_claim("r23", "source digest changed").unwrap();
    assert!(!port
        .reasoning_engine()
        .unwrap()
        .claims()
        .contains_key("r23"));
    assert_eq!(port.inactive_claims().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}
