//! Phase 5 security and durability tests for EventBus, Scheduler, and ExecutiveRuntime.

use std::collections::BTreeSet;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_vm::{
    BusEvent, CognitiveStatus, ConsolidationBatch, ConsolidationState, EventBus, ExecutiveRuntime,
    MessageClass, PublishOutcome, ScheduledJob, Scheduler,
};

fn ev(id: &str, topic: &str, tenant: &str, principal: &str, seq: u64) -> BusEvent {
    BusEvent {
        event_id: id.into(),
        topic: topic.into(),
        tenant_id: tenant.into(),
        principal_id: principal.into(),
        payload: serde_json::json!({"seq": seq}),
        sequence: seq,
    }
}

#[test]
fn event_bus_scopes_dedup_by_tenant_and_principal_and_bounds_seen_cache() {
    let mut bus = EventBus::with_dedup_limit(4, 2);
    bus.subscribe("sa", "alerts", "t1", "alice");
    bus.subscribe("sb", "alerts", "t2", "alice");
    bus.subscribe("sc", "alerts", "t1", "bob");

    // Same event_id "shared" across different tenants/principals MUST NOT pre-empt each other.
    assert_eq!(bus.publish(ev("shared", "alerts", "t1", "alice", 1)), 1);
    assert_eq!(bus.publish(ev("shared", "alerts", "t2", "alice", 2)), 1);
    // Bounded seen cache evicts oldest when inserting 3rd distinct key.
    assert_eq!(bus.seen_count(), 2);
    assert_eq!(bus.publish(ev("shared", "alerts", "t1", "bob", 3)), 1);
    assert_eq!(bus.seen_count(), 2);

    assert_eq!(bus.drain("sa").len(), 1);
    assert_eq!(bus.drain("sb").len(), 1);
    assert_eq!(bus.drain("sc").len(), 1);
}

#[test]
fn event_bus_message_class_overflow_policies() {
    let mut bus = EventBus::new(2);
    bus.subscribe("s1", "ctrl", "t1", "p1");

    // Fill queue with 2 telemetry events.
    assert_eq!(
        bus.publish_classified(ev("t1", "ctrl", "t1", "p1", 1), MessageClass::Telemetry),
        PublishOutcome::Delivered { subscribers: 1 }
    );
    assert_eq!(
        bus.publish_classified(ev("t2", "ctrl", "t1", "p1", 2), MessageClass::Telemetry),
        PublishOutcome::Delivered { subscribers: 1 }
    );
    // StateTransition rejects newest on full queue (preserves ordering, no hole punched).
    assert_eq!(
        bus.publish_classified(
            ev("st1", "ctrl", "t1", "p1", 3),
            MessageClass::StateTransition
        ),
        PublishOutcome::QueueFull {
            rejected_subscribers: 1
        }
    );
    // Command & LearningFeedback explicitly reject when full.
    assert_eq!(
        bus.publish_classified(ev("cmd1", "ctrl", "t1", "p1", 4), MessageClass::Command),
        PublishOutcome::QueueFull {
            rejected_subscribers: 1
        }
    );
    assert_eq!(
        bus.publish_classified(
            ev("lf1", "ctrl", "t1", "p1", 5),
            MessageClass::LearningFeedback
        ),
        PublishOutcome::QueueFull {
            rejected_subscribers: 1
        }
    );
    // Safety evicts telemetry rather than being discarded!
    assert_eq!(
        bus.publish_classified(ev("saf1", "ctrl", "t1", "p1", 6), MessageClass::Safety),
        PublishOutcome::Delivered { subscribers: 1 }
    );
    assert_eq!(
        bus.publish_classified(ev("saf2", "ctrl", "t1", "p1", 7), MessageClass::Safety),
        PublishOutcome::Delivered { subscribers: 1 }
    );
    // Once queue holds ONLY Safety events, a 3rd Safety event returns explicit SafetyOverflow!
    assert_eq!(
        bus.publish_classified(ev("saf3", "ctrl", "t1", "p1", 8), MessageClass::Safety),
        PublishOutcome::SafetyOverflow {
            rejected_subscribers: 1
        }
    );
    assert_eq!(bus.dropped_telemetry_count, 2);
}

#[test]
fn scheduler_max_retries_and_non_idempotent_unknown_outcome_hold() {
    let mk = |id: &str, max_retries: u32| ScheduledJob {
        job_id: id.into(),
        tenant_id: "t1".into(),
        principal_id: "p1".into(),
        due_ms: 0,
        max_retries,
        attempts: 0,
        payload: serde_json::json!({}),
        cancelled: false,
        completed: false,
    };
    let mut sched = Scheduler::new();
    sched.enqueue(mk("zero", 0)).unwrap();
    assert_eq!(
        sched.tick(10, |_| Ok(())),
        vec![("zero".into(), CognitiveStatus::BudgetExhausted)]
    );

    sched.enqueue_non_idempotent(mk("once_only", 3)).unwrap();
    let mut calls = 0usize;
    let res1 = sched.tick(10, |_| {
        calls += 1;
        Err("transport_timeout".into())
    });
    assert_eq!(
        res1,
        vec![("once_only".into(), CognitiveStatus::UnknownOutcome)]
    );
    assert!(sched.is_held_unknown("once_only"));
    // Subsequent tick MUST NOT execute non-idempotent job a second time.
    assert!(sched
        .tick(20, |_| {
            calls += 1;
            Ok(())
        })
        .is_empty());
    assert_eq!(calls, 1);
}

#[test]
fn executive_runtime_rejects_corrupt_json_and_handles_restart_and_conflicts() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w8_exec_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("exec.json");

    fs::write(&path, b"{truncated json").unwrap();
    assert!(ExecutiveRuntime::open_or_create(&path).is_err());
    let _ = fs::remove_file(&path);

    let mut ex = ExecutiveRuntime::open_or_create(&path).unwrap();
    ex.begin_run("r1", 2).unwrap();
    ex.record_batch(
        "r1",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "d1".into(),
        },
    )
    .unwrap();
    // Conflicting digest quarantines run.
    ex.record_batch(
        "r1",
        ConsolidationBatch {
            batch_seq: 1,
            tx_digest: "d1_conflict".into(),
        },
    )
    .unwrap();
    let st = ex
        .finalize_run("r1", &BTreeSet::from(["d1".into()]))
        .unwrap();
    assert_eq!(st, ConsolidationState::QuarantinedUncertain);

    // Reopen preserves quarantine state cleanly.
    let ex2 = ExecutiveRuntime::open_or_create(&path).unwrap();
    assert_eq!(
        ex2.run_state("r1").unwrap().state,
        ConsolidationState::QuarantinedUncertain
    );
    let _ = fs::remove_dir_all(&dir);
}
