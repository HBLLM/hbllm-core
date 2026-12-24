//! M3/R2 acceptance tests for `hbllm_hcir_vm` (including Session 27 `R27-06`..`R27-13`).

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_kernel::Host;
use hbllm_hcir_vm::{
    ActionStatus, DenyAllSyscalls, HcirVm, MemoryUpdate, SensorObservation, SyscallRouter,
    TurnEngine, TurnError, TurnRequest, VmConfig, VmError,
};

struct EchoSyscall;

impl SyscallRouter for EchoSyscall {
    fn execute(
        &self,
        capability: &str,
        params: &BTreeMap<String, serde_json::Value>,
        _ws: &hbllm_hcir_kernel::WorkspaceHandle,
    ) -> Result<serde_json::Value, VmError> {
        if capability == "sensor.read" {
            Ok(serde_json::json!({
                "cap": capability,
                "arg": params.get("arg").cloned().unwrap_or(serde_json::Value::Null)
            }))
        } else {
            Err(VmError::SyscallDenied(capability.to_string()))
        }
    }
}

fn ins(opcode: Opcode, label: Option<&str>, pairs: &[(&str, serde_json::Value)]) -> Instruction {
    let mut params = BTreeMap::new();
    for (k, v) in pairs {
        params.insert((*k).to_string(), v.clone());
    }
    Instruction {
        id: format!("i_{}", opcode.as_str()),
        opcode,
        params,
        label: label.map(str::to_string),
        cost_estimate: 1,
    }
}

#[test]
fn vm_executes_fork_rollback_merge_call_unify_and_produces_deterministic_trace() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    let mut vm = HcirVm::new(Arc::new(EchoSyscall));
    vm.register_skill(
        "read_and_tag",
        InstructionStream {
            id: "sk1".to_string(),
            author: "seed".to_string(),
            description: "skill".to_string(),
            instructions: vec![
                ins(
                    Opcode::Execute,
                    None,
                    &[
                        ("capability", serde_json::json!("sensor.read")),
                        ("arg", serde_json::json!("temp")),
                        ("bind", serde_json::json!("$r1")),
                    ],
                ),
                ins(
                    Opcode::Return,
                    None,
                    &[("yield", serde_json::json!(["$r1"]))],
                ),
            ],
        },
    )
    .unwrap();

    let stream = InstructionStream {
        id: "main".to_string(),
        author: "alice".to_string(),
        description: "m3".to_string(),
        instructions: vec![
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("ghost"))]),
            ins(Opcode::Rollback, None, &[]),
            ins(Opcode::Fork, None, &[]),
            ins(
                Opcode::Assert,
                None,
                &[
                    ("id", serde_json::json!("real")),
                    ("bind", serde_json::json!("$r0")),
                ],
            ),
            ins(Opcode::Merge, None, &[]),
            ins(
                Opcode::Unify,
                None,
                &[
                    ("id", serde_json::json!("real")),
                    ("bind", serde_json::json!("$r2")),
                ],
            ),
            ins(
                Opcode::Branch,
                None,
                &[
                    ("if_bound", serde_json::json!("$r2")),
                    ("then_label", serde_json::json!("do_call")),
                ],
            ),
            ins(
                Opcode::Call,
                Some("do_call"),
                &[("skill", serde_json::json!("read_and_tag"))],
            ),
            ins(Opcode::Wait, None, &[]),
            ins(
                Opcode::Return,
                None,
                &[("yield", serde_json::json!(["$r0", "$r1"]))],
            ),
        ],
    };

    let res = vm
        .execute(&stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert!(ws.read_view().get_node("ghost").unwrap().is_none());
    assert!(ws.read_view().get_node("real").unwrap().is_some());
    assert_eq!(res.yielded["$r0"], serde_json::json!("real"));
    assert_eq!(res.yielded["$r1"]["arg"], serde_json::json!("temp"));

    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let ws2 = h2.open("t1", "w1", "alice").unwrap();
    let res2 = vm
        .execute(&stream, &h2, &ws2, &VmConfig::default())
        .unwrap();
    assert_eq!(res.trace_digest, res2.trace_digest);
}

#[test]
fn vm_enforces_fuel_cycle_cancel_and_deny_all_syscalls() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    let vm_deny = HcirVm::new(Arc::new(DenyAllSyscalls));
    let exec_stream = InstructionStream {
        id: "exec".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![ins(
            Opcode::Execute,
            None,
            &[("capability", serde_json::json!("motor.fire"))],
        )],
    };
    assert_eq!(
        vm_deny
            .execute(&exec_stream, &host, &ws, &VmConfig::default())
            .unwrap_err(),
        VmError::SyscallDenied("motor.fire".to_string())
    );

    let loop_stream = InstructionStream {
        id: "loop".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![ins(
            Opcode::Branch,
            Some("top"),
            &[("target", serde_json::json!("top"))],
        )],
    };
    assert_eq!(
        vm_deny
            .execute(
                &loop_stream,
                &host,
                &ws,
                &VmConfig {
                    max_fuel: 5,
                    ..VmConfig::default()
                },
            )
            .unwrap_err(),
        VmError::FuelExhausted(5)
    );

    let mut vm_rec = HcirVm::new(Arc::new(DenyAllSyscalls));
    let rec_stream = InstructionStream {
        id: "rec".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![ins(
            Opcode::Call,
            None,
            &[("skill", serde_json::json!("self_rec"))],
        )],
    };
    vm_rec
        .register_skill("self_rec", rec_stream.clone())
        .unwrap();
    assert_eq!(
        vm_rec
            .execute(&rec_stream, &host, &ws, &VmConfig::default())
            .unwrap_err(),
        VmError::CallCycle("self_rec".to_string())
    );

    let cancel = Arc::new(AtomicBool::new(true));
    assert_eq!(
        vm_deny
            .execute(
                &loop_stream,
                &host,
                &ws,
                &VmConfig {
                    cancel_token: Some(cancel),
                    ..VmConfig::default()
                },
            )
            .unwrap_err(),
        VmError::Cancelled
    );
}

#[test]
fn r27_06_to_10_workspace_scoped_durable_atomic_turns() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "alice", true).unwrap();
    host.set_access("t1", "w2", "alice", true).unwrap();
    let ws_t1_w1 = host.open("t1", "w1", "alice").unwrap();
    let ws_t2_w1 = host.open("t2", "w1", "alice").unwrap();
    let ws_t1_w2 = host.open("t1", "w2", "alice").unwrap();
    let engine = TurnEngine::new();

    let req = TurnRequest {
        idempotency_key: "same-key".to_string(),
        text_query: "දොර අරින්න".to_string(),
        language_tag: None,
        sensor: Some(SensorObservation {
            sensor_id: "therm1".to_string(),
            value: 23.5,
            unit: "C".to_string(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "mem:door".to_string(),
            label: "door_state".to_string(),
        }),
        requested_actuator: Some("relay.open".to_string()),
    };

    // R27-06 & R27-07: Identical key & payload execute independently across tenants & workspaces!
    let r1 = engine.handle_turn(&host, &ws_t1_w1, &req, None).unwrap();
    let r_t2 = engine.handle_turn(&host, &ws_t2_w1, &req, None).unwrap();
    let r_w2 = engine.handle_turn(&host, &ws_t1_w2, &req, None).unwrap();
    assert!(!r1.replayed && !r_t2.replayed && !r_w2.replayed);
    assert_eq!(r1.meaning.language_tag, "si");
    assert_eq!(r1.action_status, ActionStatus::Denied);

    // R27-08: Fresh TurnEngine instance replays durably from workspace state!
    let fresh_engine = TurnEngine::new();
    let r_replay = fresh_engine
        .handle_turn(&host, &ws_t1_w1, &req, None)
        .unwrap();
    assert!(r_replay.replayed);
    assert_eq!(r_replay.revision_after, r1.revision_after);
    assert_eq!(r_replay.receipt_digest, r1.receipt_digest);

    // Payload mismatch fails closed.
    let mut bad = req.clone();
    bad.text_query = "different".to_string();
    assert_eq!(
        fresh_engine
            .handle_turn(&host, &ws_t1_w1, &bad, None)
            .unwrap_err(),
        TurnError::IdempotencyPayloadMismatch
    );

    // R27-09: Cancellation leaves ZERO partial sensor/memory mutations!
    let cancel = Arc::new(AtomicBool::new(true));
    let req_c = TurnRequest {
        idempotency_key: "cancel-1".to_string(),
        text_query: "hi".to_string(),
        language_tag: None,
        sensor: Some(SensorObservation {
            sensor_id: "c_sensor".to_string(),
            value: 1.0,
            unit: "u".to_string(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "c_mem".to_string(),
            label: "never".to_string(),
        }),
        requested_actuator: None,
    };
    assert_eq!(
        fresh_engine
            .handle_turn(&host, &ws_t1_w1, &req_c, Some(&cancel))
            .unwrap_err(),
        TurnError::CancellationBeforeCommit
    );
    assert!(ws_t1_w1
        .read_view()
        .get_node("sensor:c_sensor")
        .unwrap()
        .is_none());
    assert!(ws_t1_w1.read_view().get_node("c_mem").unwrap().is_none());

    // R27-10: Invalid sensor fails before commit with zero partial state!
    let mut req_bad_sensor = req_c;
    req_bad_sensor.idempotency_key = "bad-sensor".to_string();
    req_bad_sensor.sensor.as_mut().unwrap().value = f64::NAN;
    assert_eq!(
        fresh_engine
            .handle_turn(&host, &ws_t1_w1, &req_bad_sensor, None)
            .unwrap_err(),
        TurnError::InvalidSensorValue
    );
    assert!(ws_t1_w1.read_view().get_node("c_mem").unwrap().is_none());

    // Revoked handle denied with precise typed `OwnershipMismatch` (`R29-07`).
    host.set_access("t1", "w1", "alice", false).unwrap();
    assert_eq!(
        fresh_engine
            .handle_turn(&host, &ws_t1_w1, &req, None)
            .unwrap_err(),
        TurnError::OwnershipMismatch
    );
}

#[test]
fn r27_11_12_13_atomic_merge_nested_fork_rollback_and_invalid_callee() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let mut vm = HcirVm::new(Arc::new(EchoSyscall));

    // R27-13: Invalid registered callable MUST be rejected at registration time!
    let bad_skill = InstructionStream {
        id: "bad_sk".to_string(),
        author: "untrusted".to_string(),
        description: "".to_string(),
        instructions: vec![ins(
            Opcode::Execute,
            None,
            &[], // missing capability!
        )],
    };
    assert!(matches!(
        vm.register_skill("bad", bad_skill),
        Err(VmError::VerificationFailed(_))
    ));

    // R27-12: Nested fork -> inner merge promotes to parent fork -> outer rollback discards ALL!
    let nested_rollback = InstructionStream {
        id: "nested_rb".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("outer"))]),
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("inner"))]),
            // Read-your-writes sees "inner" while still inside fork, then outer rollback clears both nodes AND registers!
            ins(
                Opcode::Query,
                None,
                &[
                    ("id", serde_json::json!("inner")),
                    ("bind", serde_json::json!("$r0")),
                ],
            ),
            ins(
                Opcode::Branch,
                None,
                &[
                    ("if_bound", serde_json::json!("$r0")),
                    ("then_label", serde_json::json!("merge_inner")),
                    ("else_label", serde_json::json!("fail_ryw")),
                ],
            ),
            ins(
                Opcode::Execute,
                Some("fail_ryw"),
                &[(
                    "capability",
                    serde_json::json!("unreachable.should_not_run"),
                )],
            ),
            ins(Opcode::Merge, Some("merge_inner"), &[]),
            ins(Opcode::Rollback, None, &[]),
            ins(
                Opcode::Return,
                None,
                &[("yield", serde_json::json!(["$r0"]))],
            ),
        ],
    };
    let rev_before = host.tx_revision(&ws).unwrap();
    let rb = vm
        .execute(&nested_rollback, &host, &ws, &VmConfig::default())
        .unwrap();
    // Register state MUST roll back cleanly (outer fork had no `$r0` bound)!
    assert!(!rb.yielded.contains_key("$r0"));
    assert!(!rb.registers.contains_key("$r0"));
    assert!(rb.steps.iter().any(|s| s.status == "jump:merge_inner"));
    assert!(ws.read_view().get_node("outer").unwrap().is_none());
    assert!(ws.read_view().get_node("inner").unwrap().is_none());
    assert_eq!(host.tx_revision(&ws).unwrap(), rev_before);

    // R27-11: Root merge commits multiple nodes atomically in ONE revision!
    let atomic_merge = InstructionStream {
        id: "atomic_m".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("n1"))]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("n2"))]),
            ins(Opcode::Merge, None, &[]),
        ],
    };
    vm.execute(&atomic_merge, &host, &ws, &VmConfig::default())
        .unwrap();
    assert_eq!(host.tx_revision(&ws).unwrap(), rev_before + 1);
    assert!(ws.read_view().get_node("n1").unwrap().is_some());
    assert!(ws.read_view().get_node("n2").unwrap().is_some());

    // Side effects forbidden inside uncommitted fork.
    let escape = InstructionStream {
        id: "esc".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![
            ins(Opcode::Fork, None, &[]),
            ins(
                Opcode::Execute,
                None,
                &[("capability", serde_json::json!("sensor.read"))],
            ),
        ],
    };
    assert_eq!(
        vm.execute(&escape, &host, &ws, &VmConfig::default())
            .unwrap_err(),
        VmError::SideEffectInFork("sensor.read".to_string())
    );
}

#[test]
fn r28_06_07_09_10_11_durable_concurrency_and_phase_cancellation() {
    use hbllm_hcir_kernel::WorkspaceRuntime;
    use hbllm_hcir_vm::TurnStageHook;
    use std::sync::{atomic::Ordering, Barrier};
    use std::thread;

    let dir = std::env::temp_dir().join(format!("hbllm_m3_s28_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("turn.snap");

    // R28-06 & R28-07: Concurrent identical & conflicting threads against shared Host/snapshot.
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let req = TurnRequest {
        idempotency_key: "conc-k1".to_string(),
        text_query: "hello".to_string(),
        language_tag: None,
        sensor: Some(SensorObservation {
            sensor_id: "s1".to_string(),
            value: 10.0,
            unit: "C".to_string(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "mem:1".to_string(),
            label: "hello".to_string(),
        }),
        requested_actuator: None,
    };
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let h = host.clone();
        let b = Arc::clone(&barrier);
        let r = req.clone();
        handles.push(thread::spawn(move || {
            let ws = h.open("t1", "w1", "alice").unwrap();
            let eng = TurnEngine::new();
            b.wait();
            eng.handle_turn(&h, &ws, &r, None)
        }));
    }
    let r1 = handles.remove(0).join().unwrap();
    let r2 = handles.remove(0).join().unwrap();
    // One commits; the other either replays cleanly OR gets conflict -> re-read returns exact replay.
    let ok_count = usize::from(r1.is_ok()) + usize::from(r2.is_ok());
    assert!(ok_count >= 1);
    let ws = host.open("t1", "w1", "alice").unwrap();
    let replayed = TurnEngine::new()
        .handle_turn(&host, &ws, &req, None)
        .unwrap();
    assert!(replayed.replayed);
    let mut bad = req.clone();
    bad.text_query = "conflict".to_string();
    assert_eq!(
        TurnEngine::new()
            .handle_turn(&host, &ws, &bad, None)
            .unwrap_err(),
        TurnError::IdempotencyPayloadMismatch
    );

    // R28-18: Sensor observation namespace collision rejected explicitly!
    let mut coll = req.clone();
    coll.idempotency_key = "coll-1".to_string();
    coll.memory_update = Some(MemoryUpdate {
        node_id: "sensor:collide".to_string(),
        label: "bad".to_string(),
    });
    assert!(matches!(
        TurnEngine::new().handle_turn(&host, &ws, &coll, None),
        Err(TurnError::IdentityCollision(_))
    ));

    // R28-09, R28-10, R28-11: Deterministic mid-execution cancellation hooks on durable turn!
    let h_dur = Host::new();
    h_dur.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) = WorkspaceRuntime::open_or_init(
        h_dur.clone(),
        "t1",
        "w1",
        "alice",
        &snap,
        vec![],
        &std::collections::BTreeSet::new(),
    )
    .unwrap();
    let eng = TurnEngine::new();
    for (key, target_hook) in [
        ("c-sensor", TurnStageHook::AfterSensorStaging),
        ("c-mem", TurnStageHook::AfterMemoryStaging),
    ] {
        let cancel = Arc::new(AtomicBool::new(false));
        let c_hook = Arc::clone(&cancel);
        let hook = move |pt: TurnStageHook| {
            if pt == target_hook {
                c_hook.store(true, Ordering::SeqCst);
            }
        };
        let mut rq = req.clone();
        rq.idempotency_key = key.to_string();
        assert_eq!(
            eng.execute_durable_turn(&mut rt, &rq, None, Some(&cancel), Some(&hook))
                .unwrap_err(),
            TurnError::CancellationBeforeCommit
        );
        assert!(rt.get_replay_record(key).unwrap().is_none());
    }

    // R28-11: Cancel AFTER durable commit -> returns CancellationAfterCommit & replays cleanly!
    let cancel_after = Arc::new(AtomicBool::new(false));
    let c_after = Arc::clone(&cancel_after);
    let hook_after = move |pt: TurnStageHook| {
        if pt == TurnStageHook::AfterDurableCommitBeforeReturn {
            c_after.store(true, Ordering::SeqCst);
        }
    };
    let mut rq_after = req;
    rq_after.idempotency_key = "c-after-commit".to_string();
    assert!(matches!(
        eng.execute_durable_turn(
            &mut rt,
            &rq_after,
            None,
            Some(&cancel_after),
            Some(&hook_after)
        ),
        Err(TurnError::CancellationAfterCommit(_))
    ));
    let re = eng
        .execute_durable_turn(&mut rt, &rq_after, None, None, None)
        .unwrap();
    assert!(re.replayed);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r28_12_13_14_15_stale_fork_race_var_rollback_and_staged_retract() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let vm = HcirVm::new(Arc::new(EchoSyscall));

    // R28-12: Atomic expected-revision commit rejects competing writer drift!
    let rev0 = host.tx_revision(&ws).unwrap();
    let mut tx_err = ws.commit_port().in_branch_if_revision(rev0, |branch| {
        // Competing writer commits while branch closure is running!
        let ws2 = host.open("t1", "w1", "alice").unwrap();
        ws2.commit_port()
            .upsert_node(hbllm_hcir_graph::FastNode {
                id: "competitor".to_string(),
                node_type: "concept".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: std::collections::HashMap::new(),
                created_at: 1.0,
            })
            .unwrap();
        *branch = branch.with_node_added(hbllm_hcir_graph::FastNode {
            id: "stale_write".to_string(),
            node_type: "concept".to_string(),
            lifecycle: "ACTIVE".to_string(),
            properties: std::collections::HashMap::new(),
            created_at: 1.0,
        });
        Ok(())
    });
    assert!(tx_err.is_err());
    assert!(ws.read_view().get_node("stale_write").unwrap().is_none());
    assert!(ws.read_view().get_node("competitor").unwrap().is_some());
    let _ = &mut tx_err;

    // R28-13 & R28-14 & R28-15: Speculative vars restored on ROLLBACK + coherent ASSERT->RETRACT->QUERY!
    let stream = InstructionStream {
        id: "coherent".to_string(),
        author: "u".to_string(),
        description: "".to_string(),
        instructions: vec![
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("tmp"))]),
            ins(
                Opcode::Query,
                None,
                &[
                    ("id", serde_json::json!("tmp")),
                    ("bind_var", serde_json::json!("?v_tmp")),
                ],
            ),
            ins(Opcode::Retract, None, &[("id", serde_json::json!("tmp"))]),
            ins(
                Opcode::Query,
                None,
                &[
                    ("id", serde_json::json!("tmp")),
                    ("bind", serde_json::json!("$r0")),
                ],
            ),
            ins(Opcode::Rollback, None, &[]),
        ],
    };
    let out = vm
        .execute(&stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert!(!out.vars.contains_key("?v_tmp"), "vars must roll back!");
    assert!(!out.registers.contains_key("$r0"), "regs must roll back!");
    assert!(ws.read_view().get_node("tmp").unwrap().is_none());
}
