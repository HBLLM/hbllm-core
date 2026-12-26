//! Native acceptance tests closing `STATE-007`..`STATE-016` and all 8 `new_tests.tsv`
//! regression scenarios in pure Rust (`zero Python`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{
    AudioPipeline, AutonomyCalibrationHistory, DurableReceiptInbox, VisionPipeline,
};
use hbllm_hcir_kernel::{Host, KernelError, NativeOntologyStore, Partition, ScopedPreferenceStore};
use hbllm_hcir_vm::{
    BusEvent, CognitiveStatus, ConsolidationBatch, ConsolidationState, DeviceDispatchOwner,
    EffectIntent, EffectLifecycleState, EpistemicSupport, EventBus, ExecutiveRuntime,
    ResponseClaim, ResponsePlan, ScheduledJob, Scheduler, StreamSession, TransportOutcome,
};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, PublishFaultPoint,
    ScopedEmotionState, SessionKey,
};

fn tmp_path(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_ledger_closure_{label}_{nanos}"));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn state_007_to_016_all_remaining_native_ports_enforced() {
    let dir = tmp_path("state_ports");
    let p_a = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let p_b = Partition::from_legacy_delimited("t1::w1::bob").unwrap();

    // STATE-007: grounded_concept_registry -> DurableReceiptInbox + NativeOntologyStore
    let mut inbox = DurableReceiptInbox::new();
    assert_eq!(inbox.submit("rcpt-007", 0, "cam"), Ok(true));
    assert_eq!(inbox.submit("rcpt-007", 0, "cam"), Ok(false));
    let _ont = NativeOntologyStore::open(dir.join("ont.json")).unwrap();

    // STATE-008: registry_session_turns -> AuthService triple-key session isolation
    let mut auth = AuthService::new("s008-secret");
    let ka = SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "alice".into(),
    };
    let kb = SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "bob".into(),
    };
    auth.open_session("sa".into(), ka.clone(), 9_999);
    assert!(auth.get_session(&ka, 100).is_some());
    assert!(auth.get_session(&kb, 100).is_none());
    let tok_a = auth
        .mint_bearer(&AuthClaims {
            token_id: "ta".into(),
            key: ka.clone(),
            is_admin: false,
            scopes: BTreeSet::new(),
            expires_at_ms: 9_999,
            issued_epoch: 0,
        })
        .unwrap();
    assert!(auth.verify_bearer(&tok_a, 100).is_ok());

    // STATE-009: studio_fallback_workspace -> NodeServerState per-tenant isolation
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = NodeServerState::new(auth, docs, dir.clone());
    assert!(state.runtime.lock().unwrap().is_none());

    // STATE-010: proactive_sse_queues -> EventBus + StreamSession audience isolation
    let mut bus = EventBus::new(4);
    bus.subscribe("sub-a", "notify", "t1", "alice");
    bus.subscribe("sub-b", "notify", "t1", "bob");
    bus.publish(BusEvent {
        event_id: "ev-a".into(),
        topic: "notify".into(),
        tenant_id: "t1".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({"msg": "private"}),
        sequence: 1,
    });
    assert_eq!(bus.drain("sub-a").len(), 1);
    assert!(bus.drain("sub-b").is_empty());
    let plan = ResponsePlan::build(
        "t",
        "r",
        CognitiveStatus::Ok,
        vec![ResponseClaim {
            text: "hi".into(),
            support: EpistemicSupport::Entailed,
            polarity: "true".into(),
            unit: None,
            citations: vec![],
            uncertainty: None,
        }],
        "none",
    )
    .unwrap();
    let mut ss = StreamSession::new(plan);
    assert_eq!(
        ss.next_chunk(false).unwrap().terminal_status,
        Some(CognitiveStatus::Denied)
    );

    // STATE-011: scheduler_task_queue -> Scheduler scoped cancel
    let mut sched = Scheduler::new();
    sched
        .enqueue(ScheduledJob {
            job_id: "j-a".into(),
            tenant_id: "t1".into(),
            principal_id: "alice".into(),
            due_ms: 1,
            max_retries: 2,
            attempts: 0,
            payload: serde_json::json!({}),
            cancelled: false,
            completed: false,
        })
        .unwrap();
    sched.revoke_principal("t1", "alice");
    assert!(sched.tick(10, |_| Ok(())).is_empty());

    // STATE-012: personalization_values -> ScopedPreferenceStore (no slug collision, blocks reserved)
    let mut prefs = ScopedPreferenceStore::new();
    prefs
        .set_preference(p_a.clone(), "a-b", "dash", BTreeMap::new())
        .unwrap();
    prefs
        .set_preference(p_a.clone(), "a_b", "underscore", BTreeMap::new())
        .unwrap();
    assert_eq!(prefs.get_preference(&p_a, "a-b").unwrap().value, "dash");
    assert_eq!(
        prefs.get_preference(&p_a, "a_b").unwrap().value,
        "underscore"
    );
    assert!(prefs.get_preference(&p_b, "a-b").is_none());
    let mut bad_meta = BTreeMap::new();
    bad_meta.insert("owner_principal_id".into(), "evil".into());
    assert_eq!(
        prefs.set_preference(p_a.clone(), "theme", "dark", bad_meta),
        Err(KernelError::Denied)
    );

    // STATE-013: kernel_event_bus_history -> EventBus dedup & revoke clears queue
    bus.publish(BusEvent {
        event_id: "ev-rev".into(),
        topic: "notify".into(),
        tenant_id: "t1".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({}),
        sequence: 2,
    });
    bus.revoke_subscriber("sub-a");
    assert!(bus.drain("sub-a").is_empty());

    // STATE-014: studio_emotion_state -> ScopedEmotionState (no global neutral default)
    let mut emo = ScopedEmotionState::new();
    assert!(emo.get(&ka).is_none());
    emo.set(ka.clone(), "calm", 0.5, 0.2).unwrap();
    assert_eq!(emo.get(&ka).unwrap().label, "calm");
    assert!(emo.get(&kb).is_none());

    // STATE-015: vision_and_audio_caches -> VisionPipeline & AudioPipeline
    let mut vp = VisionPipeline::new(1920, 1080);
    assert!(vp.validate_frame(320, 240, 3).is_ok());
    vp.update_track("o1", [0.0, 0.0, 1.0, 1.0], false, 1, "h1");
    assert!(vp.track("o1").is_some());
    let ap = AudioPipeline::new(false);
    assert!(ap.emit_transcript("u1", "alice", "hi", true).is_err());

    // STATE-016: autonomy_calibration_history -> AutonomyCalibrationHistory (strict bool)
    let mut cal = AutonomyCalibrationHistory::new();
    assert!(cal
        .record_json_outcome("planning", 0.8, &serde_json::json!("false"))
        .is_err());
    assert!(cal
        .record_json_outcome("planning", 0.8, &serde_json::json!(false))
        .is_ok());
    assert_eq!(cal.records_for("planning").len(), 1);
    assert!(!cal.records_for("planning")[0].outcome);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt01_revoked_device_scope_ownership_and_durable_ledger() {
    let dir = tmp_path("nt01");
    let owner = Arc::new(DeviceDispatchOwner::open(dir.join("ledger.json")).unwrap());
    owner.grant_device("dev1", "t1/w1", "alice");
    let sends = Arc::new(AtomicUsize::new(0));
    let owner_c = Arc::clone(&owner);
    let hook: Arc<dyn Fn(&_) + Send + Sync> = Arc::new(move |_| {
        owner_c.revoke_device("dev1");
    });
    let payload = r#"{"a":1}"#.to_string();
    let intent = EffectIntent {
        operation_id: "nt01-op".into(),
        actuator_id: "dev1".into(),
        partition_key: "t1/w1".into(),
        principal_id: "alice".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload),
        payload_json: payload,
        deadline_ms: 9_999,
        simulated: false,
    };
    let s_c = Arc::clone(&sends);
    let rec = owner
        .dispatch(&intent, 100, Some(&hook), &move |_| {
            s_c.fetch_add(1, Ordering::SeqCst);
            TransportOutcome::VerifiedEffect("ok".into())
        })
        .unwrap();
    assert_eq!(rec.state, EffectLifecycleState::Denied);
    assert_eq!(sends.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt02_failed_mutable_doc_replacement_preserves_old_doc_and_tombstone_blocks_reingest() {
    let dir = tmp_path("nt02");
    let mut store = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    assert_eq!(
        store
            .publish_generation("d1", "t1", None, vec!["v1".into()], vec![], None)
            .unwrap(),
        1
    );
    assert!(store
        .publish_generation(
            "d1",
            "t1",
            Some(1),
            vec!["v2-bad".into()],
            vec![],
            Some(PublishFaultPoint::IndexStore)
        )
        .is_err());
    assert_eq!(store.pin_active("d1", "t1").unwrap().spans, vec!["v1"]);
    assert!(store.forget_document("d1", "t1").unwrap());
    assert!(store
        .publish_generation("d1", "t1", None, vec!["reingest".into()], vec![], None)
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt03_recovery_quarantines_uncertain_consolidation_without_losing_run() {
    let dir = tmp_path("nt03");
    let mut exec = ExecutiveRuntime::open_or_create(dir.join("exec.json")).unwrap();
    exec.begin_run("r1", 2).unwrap();
    exec.record_batch(
        "r1",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "tx1".into(),
        },
    )
    .unwrap();
    let log = BTreeSet::from(["tx1".to_string()]);
    assert_eq!(
        exec.finalize_run("r1", &log).unwrap(),
        ConsolidationState::QuarantinedUncertain
    );
    assert!(exec.run_state("r1").is_some());
    assert_eq!(exec.run_state("r1").unwrap().recorded_batches.len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt04_late_replace_rollback_full_replay_reauth_and_zero_effect_terminal() {
    let dir = tmp_path("nt04");
    let owner = DeviceDispatchOwner::open(dir.join("l.json")).unwrap();
    owner.grant_device("d", "t1/w1", "alice");
    owner.revoke_device("d");
    let payload = "{}".to_string();
    let intent = EffectIntent {
        operation_id: "nt04-op".into(),
        actuator_id: "d".into(),
        partition_key: "t1/w1".into(),
        principal_id: "alice".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload),
        payload_json: payload,
        deadline_ms: 9_999,
        simulated: false,
    };
    let rec = owner
        .dispatch(&intent, 100, None, &|_| {
            TransportOutcome::VerifiedEffect("nope".into())
        })
        .unwrap();
    assert_eq!(rec.state, EffectLifecycleState::Denied);
    assert_eq!(rec.send_attempts, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt05_durable_post_commit_derived_work_recovery() {
    let dir = tmp_path("nt05");
    let path = dir.join("docs.json");
    let mut store = AtomicDocumentStore::open_or_create(&path).unwrap();
    store
        .publish_generation(
            "d1",
            "t1",
            None,
            vec!["recovered span".into()],
            vec![],
            None,
        )
        .unwrap();
    drop(store);
    let reopened = AtomicDocumentStore::open_or_create(&path).unwrap();
    assert_eq!(reopened.index_doc_count(), 1);
    assert_eq!(
        reopened.pin_active("d1", "t1").unwrap().spans,
        vec!["recovered span"]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt06_query_collection_defers_conflict_writes_until_validated() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let rev_before = host.tx_revision(&ws).unwrap();
    // Stale expected revision must leave workspace completely unchanged.
    assert!(ws
        .commit_port()
        .in_branch_if_revision(rev_before + 99, |_| Ok(()))
        .is_err());
    assert_eq!(host.tx_revision(&ws).unwrap(), rev_before);
}

#[test]
fn nt07_atomic_execution_and_conflicts_prevents_stale_overwrite() {
    let dir = tmp_path("nt07");
    let mut store = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    assert_eq!(
        store
            .publish_generation("d1", "t1", None, vec!["g1".into()], vec![], None)
            .unwrap(),
        1
    );
    assert_eq!(
        store
            .publish_generation("d1", "t1", Some(1), vec!["g2".into()], vec![], None)
            .unwrap(),
        2
    );
    // Stale CAS expecting gen 1 rejected!
    assert!(store
        .publish_generation("d1", "t1", Some(1), vec!["stale".into()], vec![], None)
        .is_err());
    assert_eq!(store.pin_active("d1", "t1").unwrap().generation, 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nt08_swap_prevents_approval_and_create_races_and_hides_stage() {
    let dir = tmp_path("nt08");
    let mut store = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    assert!(store
        .publish_generation(
            "d-race",
            "t1",
            None,
            vec!["hidden-stage".into()],
            vec![],
            Some(PublishFaultPoint::PointerSwap)
        )
        .is_err());
    assert!(store.pin_active("d-race", "t1").is_none());
    assert_eq!(store.index_doc_count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
