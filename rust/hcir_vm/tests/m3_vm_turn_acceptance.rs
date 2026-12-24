//! M3/R2 acceptance tests for `hbllm_hcir_vm`:
//! 12-opcode ISA v2 VM, FORK/MERGE/ROLLBACK isolation, fuel/depth/cycle/cancel guards,
//! syscall deny-by-default, deterministic trace digests, and end-to-end `TurnEngine`.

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
    );

    let stream = InstructionStream {
        id: "main".to_string(),
        author: "alice".to_string(),
        description: "m3".to_string(),
        instructions: vec![
            // Speculative branch rolled back — must NOT persist "ghost".
            ins(Opcode::Fork, None, &[]),
            ins(Opcode::Assert, None, &[("id", serde_json::json!("ghost"))]),
            ins(Opcode::Rollback, None, &[]),
            // Speculative branch merged — MUST persist "real".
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
            // Unify & Branch on bound register.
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

    // Replay on fresh identical workspace yields identical trace digest!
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

    // 1. Default syscall router denies everything (no ambient authority / no Python fallback).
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

    // 2. Fuel exhaustion stops runaway loops deterministically.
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

    // 3. Cycle detection catches self-recursion.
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
    vm_rec.register_skill("self_rec", rec_stream.clone());
    assert_eq!(
        vm_rec
            .execute(&rec_stream, &host, &ws, &VmConfig::default())
            .unwrap_err(),
        VmError::CallCycle("self_rec".to_string())
    );

    // 4. Cancellation stops execution before mutating state.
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
fn turn_engine_handles_multilingual_slice_idempotency_mismatch_and_revocation() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let engine = TurnEngine::new();

    let req = TurnRequest {
        idempotency_key: "turn-001".to_string(),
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

    let r1 = engine.handle_turn(&host, &ws, &req, None).unwrap();
    assert!(!r1.replayed);
    assert_eq!(r1.meaning.language_tag, "si");
    assert!(r1.sensor_recorded);
    assert!(r1.memory_committed);
    assert_eq!(r1.action_status, ActionStatus::Denied);
    assert_eq!(r1.retrieved_node_count, 2);

    // Exact retry returns cached response with zero extra mutation!
    let r2 = engine.handle_turn(&host, &ws, &req, None).unwrap();
    assert!(r2.replayed);
    assert_eq!(r2.revision_after, r1.revision_after);
    assert_eq!(r2.receipt_digest, r1.receipt_digest);

    // Reused idempotency key with DIFFERENT payload MUST fail closed!
    let mut bad = req.clone();
    bad.text_query = "different".to_string();
    assert_eq!(
        engine.handle_turn(&host, &ws, &bad, None).unwrap_err(),
        TurnError::IdempotencyPayloadMismatch
    );

    // Revoked handle MUST be denied even for cached idempotency keys!
    host.set_access("t1", "w1", "alice", false).unwrap();
    assert!(matches!(
        engine.handle_turn(&host, &ws, &req, None),
        Err(TurnError::Kernel(_))
    ));
}
