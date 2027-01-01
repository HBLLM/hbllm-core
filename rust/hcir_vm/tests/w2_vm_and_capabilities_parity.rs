//! Wave 2 parity tests for `hbllm/hcir/{interpreter,registers,unification}.py`
//! and all 19 capability modules (`hbllm/hcir/capabilities/*.py`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_kernel::Host;
use hbllm_hcir_vm::{
    BranchMode, CallFrame, CallStack, CapabilitySyscallRouter, CognitiveMode, CognitiveStatus,
    DenyAllSyscalls, HcirVm, NativeCapabilityRegistry, RegisterFile, VmConfig, VmError,
};

fn ins(id: &str, opcode: Opcode, params: BTreeMap<String, serde_json::Value>) -> Instruction {
    Instruction {
        id: id.to_string(),
        opcode,
        params,
        label: None,
        cost_estimate: 1,
    }
}

#[test]
fn w2_opcodes_registers_falsy_values_and_callstack_cycle() {
    // Exactly 12 canonical ISA v2 opcodes.
    assert_eq!(Opcode::ALL.len(), 12);

    // RegisterFile preserves falsy values and rejects invalid slots.
    let mut rf = RegisterFile::new();
    assert!(!rf.is_bound("$r0").unwrap());
    rf.set("$r0", serde_json::json!(null)).unwrap();
    rf.set("$r1", serde_json::json!(false)).unwrap();
    rf.set("$r2", serde_json::json!(0)).unwrap();
    rf.set("$r3", serde_json::json!("")).unwrap();
    assert!(rf.is_bound("$r0").unwrap());
    assert!(rf.is_bound("$r1").unwrap());
    assert!(rf.is_bound("$r2").unwrap());
    assert!(rf.is_bound("$r3").unwrap());
    assert!(!rf.is_bound("$r4").unwrap());
    assert!(matches!(
        rf.set("$r9", serde_json::json!(1)),
        Err(VmError::InvalidRegister(_))
    ));

    // Bounded CallStack enforces max_depth and detects cycles.
    let mut cs = CallStack::new(2);
    let mk_frame = |callee: &str, digest: &str, rev: u64| CallFrame {
        callee_id: callee.to_string(),
        args_digest: digest.to_string(),
        graph_revision: rev,
        return_pc: 1,
        registers: RegisterFile::new(),
    };
    cs.push(mk_frame("skill_a", "d1", 1)).unwrap();
    assert!(matches!(
        cs.push(mk_frame("skill_a", "d1", 1)),
        Err(VmError::CallCycle(_))
    ));
    cs.push(mk_frame("skill_b", "d2", 1)).unwrap();
    assert_eq!(cs.depth(), 2);
    assert!(matches!(
        cs.push(mk_frame("skill_c", "d3", 1)),
        Err(VmError::CallDepthExceeded(2))
    ));
    assert!(cs.pop().is_some());
    assert_eq!(cs.depth(), 1);
}

#[test]
fn w2_interpreter_assert_query_retract_fork_merge_and_rollback() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let vm = HcirVm::new(Arc::new(DenyAllSyscalls));

    // ASSERT -> QUERY -> RETRACT cycle (matches test_hcir_interpreter.py).
    let stream = InstructionStream {
        id: "w2-cycle".into(),
        author: "test".into(),
        description: "ASSERT -> QUERY -> RETRACT".into(),
        instructions: vec![
            ins(
                "1",
                Opcode::Assert,
                BTreeMap::from([
                    ("id".into(), serde_json::json!("g1")),
                    ("node_type".into(), serde_json::json!("goal")),
                    (
                        "data".into(),
                        serde_json::json!({"description": "multi-step"}),
                    ),
                ]),
            ),
            ins(
                "2",
                Opcode::Query,
                BTreeMap::from([
                    ("node_type".into(), serde_json::json!("goal")),
                    ("bind".into(), serde_json::json!("$r0")),
                ]),
            ),
            ins(
                "3",
                Opcode::Retract,
                BTreeMap::from([("id".into(), serde_json::json!("g1"))]),
            ),
            ins(
                "4",
                Opcode::Return,
                BTreeMap::from([("yield".into(), serde_json::json!(["$r0"]))]),
            ),
        ],
    };
    let res = vm
        .execute(&stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert_eq!(res.steps.len(), 4);
    assert_eq!(res.fuel_used, 4);
    assert!(!res.trace_digest.is_empty());
    assert!(res.yielded.contains_key("$r0"));
    // Rust VM implements tombstoned retraction preserving audit history.
    assert_eq!(
        ws.read_view().get_node("g1").unwrap().unwrap().lifecycle,
        "RETRACTED"
    );

    // Speculative FORK -> ASSERT -> ROLLBACK must leave workspace clean.
    let rb_stream = InstructionStream {
        id: "w2-fork-rollback".into(),
        author: "test".into(),
        description: "FORK -> ASSERT -> ROLLBACK".into(),
        instructions: vec![
            ins("1", Opcode::Fork, BTreeMap::new()),
            ins(
                "2",
                Opcode::Assert,
                BTreeMap::from([
                    ("id".into(), serde_json::json!("spec_node")),
                    ("node_type".into(), serde_json::json!("goal")),
                ]),
            ),
            ins("3", Opcode::Rollback, BTreeMap::new()),
        ],
    };
    let rb_res = vm
        .execute(&rb_stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert_eq!(rb_res.final_revision, res.final_revision);
    assert!(ws.read_view().get_node("spec_node").unwrap().is_none());

    // FORK -> ASSERT -> MERGE commits atomically.
    let merge_stream = InstructionStream {
        id: "w2-fork-merge".into(),
        author: "test".into(),
        description: "FORK -> ASSERT -> MERGE".into(),
        instructions: vec![
            ins("1", Opcode::Fork, BTreeMap::new()),
            ins(
                "2",
                Opcode::Assert,
                BTreeMap::from([
                    ("id".into(), serde_json::json!("merged_goal")),
                    ("node_type".into(), serde_json::json!("goal")),
                ]),
            ),
            ins("3", Opcode::Merge, BTreeMap::new()),
        ],
    };
    let _ = vm
        .execute(&merge_stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert!(ws.read_view().get_node("merged_goal").unwrap().is_some());
}

#[test]
fn w2_fuzzy_hedge_slightly_parity_and_capability_namespaces() {
    let reg = Arc::new(NativeCapabilityRegistry::with_all_84());
    let scopes: BTreeSet<String> = [
        "code.read",
        "math.propose",
        "math.read",
        "motor.actuate",
        "learning.write",
        "state.write",
        "io.read",
        "planning.read",
        "kb.read",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();

    // Parity check: hbllm/hcir/fuzzy.py defines SLIGHTLY = sqrt(mu), so 0.64 -> 0.8.
    let h = reg.dispatch(
        "math.fuzzy.hedge",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"grade": 0.64, "hedge": "slightly"}),
    );
    assert_eq!(h.status, CognitiveStatus::Ok);
    assert!((h.payload["grade"].as_f64().unwrap() - 0.8).abs() < 1e-12);

    // Every capability namespace maps cleanly onto the 84-contract registry.
    let prefixes = [
        "math.",
        "world.",
        "planning.",
        "knowledge.",
        "memory.",
        "code.",
    ];
    for p in prefixes {
        assert!(
            reg.names().iter().any(|n| n.starts_with(p)),
            "expected capability namespace prefix {p}"
        );
    }

    // Verify VM rejects EXECUTE inside an uncommitted speculative fork.
    let router = Arc::new(CapabilitySyscallRouter::new(
        Arc::clone(&reg),
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice".into()),
        scopes,
    ));
    let vm = HcirVm::new(router);
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let bad_fork = InstructionStream {
        id: "w2-side-effect-in-fork".into(),
        author: "test".into(),
        description: "forbid side effects in fork".into(),
        instructions: vec![
            ins("1", Opcode::Fork, BTreeMap::new()),
            ins(
                "2",
                Opcode::Execute,
                BTreeMap::from([("capability".into(), serde_json::json!("memory.store"))]),
            ),
            ins("3", Opcode::Merge, BTreeMap::new()),
        ],
    };
    let err = vm
        .execute(&bad_fork, &host, &ws, &VmConfig::default())
        .expect_err("side effect in fork must fail");
    assert!(matches!(err, VmError::SideEffectInFork(_)));
}
