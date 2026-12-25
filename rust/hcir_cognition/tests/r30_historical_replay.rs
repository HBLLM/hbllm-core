//! Session 30 (`R30-02`): Production-path replay of genuine historical snapshots
//! (S27 `690980ad`, S28 `1e1e133a`, S29 `64c12777`) through `TurnEngine::execute_durable_turn`
//! and `IntegratedRuntime::execute_durable_turn` (never just kernel-level lookup).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hbllm_hcir_cognition::{Hedge, IntegratedError, IntegratedRequest, IntegratedRuntime, TNorm};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime, RESERVED_REPLAY_EXT_PREFIX};
use hbllm_hcir_vm::{MemoryUpdate, TurnEngine, TurnError, TurnRequest};

fn kernel_fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("hcir_kernel/tests/fixtures")
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s30_cog_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_fixture(name: &str, dest: &Path) -> PathBuf {
    let out = dest.join(name);
    std::fs::copy(kernel_fixtures_dir().join(name), &out)
        .unwrap_or_else(|e| panic!("failed copying fixture {name}: {e}"));
    out
}

fn open_rt(host: &Host, snap: &Path) -> WorkspaceRuntime {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        "t1",
        "w1",
        "alice",
        snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
}

fn vm_req(key: &str, text: &str, node_id: &str, label: &str) -> TurnRequest {
    TurnRequest {
        idempotency_key: key.to_string(),
        text_query: text.to_string(),
        language_tag: Some("en".to_string()),
        sensor: None,
        memory_update: Some(MemoryUpdate {
            node_id: node_id.to_string(),
            label: label.to_string(),
        }),
        requested_actuator: None,
    }
}

fn int_req(key: &str, node_id: &str, label: &str, kv: &str) -> IntegratedRequest {
    IntegratedRequest {
        idempotency_key: key.to_string(),
        text_query: "sense heat".to_string(),
        language_tag: Some("en".to_string()),
        sensor: None,
        memory_update: Some(MemoryUpdate {
            node_id: node_id.to_string(),
            label: label.to_string(),
        }),
        requested_actuator: None,
        snn_stimulus: vec![1.5, 0.2],
        fuzzy_grades: Some((0.8, 0.5)),
        tnorm: TNorm::Product,
        hedge: Hedge::Somewhat,
        plan_steps: vec![],
        plan_budget_limit: 0,
        policy_version: "p1".to_string(),
        knowledge_version: kv.to_string(),
        ..IntegratedRequest::default()
    }
}

#[test]
fn r30_02_s27_legacy_vm_turn_and_incomplete_integrated_turn() {
    let dir = fresh_dir("s27");
    let vm = TurnEngine::new();
    let ir = IntegratedRuntime::new();

    // 1. Genuine S27 VM turn replays directly via TurnEngine::execute_durable_turn,
    // persists modern format, and replays cleanly across fresh restart!
    let p_vm = copy_fixture("s27_legacy_vm_turn.snap", &dir);
    let h1 = Host::new();
    h1.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt1 = open_rt(&h1, &p_vm);
    let rev_before = rt1.tx_revision().unwrap();
    let req = vm_req("s27-vm-1", "open door", "mem:s27_1", "door-open");
    let resp1 = vm
        .execute_durable_turn(&mut rt1, &req, None, None, None)
        .unwrap();
    assert!(resp1.replayed);
    assert_eq!(rt1.tx_revision().unwrap(), rev_before);
    rt1.persist().unwrap();

    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&p_vm).unwrap()).unwrap();
    assert!(raw["body"]["optional_extensions"]
        .as_object()
        .is_none_or(|m| m.keys().all(|k| !k.starts_with(RESERVED_REPLAY_EXT_PREFIX))));
    assert!(raw["body"]["replay_records"]["s27-vm-1"].is_object());

    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt2 = open_rt(&h2, &p_vm);
    let resp2 = vm
        .execute_durable_turn(&mut rt2, &req, None, None, None)
        .unwrap();
    assert!(resp2.replayed);
    assert_eq!(resp2.receipt_digest, resp1.receipt_digest);
    assert_eq!(rt2.tx_revision().unwrap(), rev_before);

    // 2. Genuine S27 multi snapshot: `s27-m-vm` replays cleanly; `s27-m-int` (S27 only
    // stored inner TurnResponse, never IntegratedReceipt) MUST NOT fabricate missing
    // fields or re-execute via IntegratedRuntime!
    let p_m = copy_fixture("s27_legacy_multi.snap", &dir);
    let hm = Host::new();
    hm.set_access("t1", "w1", "alice", true).unwrap();
    let mut rtm = open_rt(&hm, &p_m);
    let rm_rev = rtm.tx_revision().unwrap();
    let r_vm = vm
        .execute_durable_turn(
            &mut rtm,
            &vm_req("s27-m-vm", "check status", "mem:s27_m1", "status-ok"),
            None,
            None,
            None,
        )
        .unwrap();
    assert!(r_vm.replayed);
    // S27 integrated turn lacks stored IntegratedReceipt -> typed ReceiptKindMismatch, zero re-exec!
    let r_int = ir.execute_durable_turn_with_observer(
        &mut rtm,
        &int_req("s27-m-int", "mem:s27_m2", "heat-high", ""),
        &BTreeSet::new(),
        None,
        None,
        Some(&|| panic!("must NOT re-execute historical S27 integrated turn")),
    );
    assert_eq!(
        r_int.err(),
        Some(IntegratedError::Turn(TurnError::ReceiptKindMismatch))
    );
    assert_eq!(rtm.tx_revision().unwrap(), rm_rev);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r30_02_s28_and_s29_vm_and_integrated_replay_without_recomputation() {
    let dir = fresh_dir("s28_s29");
    let vm = TurnEngine::new();
    let ir = IntegratedRuntime::new();

    for (vm_file, int_file, multi_file, prefix) in [
        (
            "s28_vm_turn.snap",
            "s28_integrated_turn.snap",
            "s28_multi.snap",
            "s28",
        ),
        (
            "s29_vm_turn.snap",
            "s29_integrated_turn.snap",
            "s29_multi.snap",
            "s29",
        ),
    ] {
        // VM turn replay + persist + restart
        let p_vm = copy_fixture(vm_file, &dir);
        let hv = Host::new();
        hv.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtv = open_rt(&hv, &p_vm);
        let v_rev = rtv.tx_revision().unwrap();
        let v_req = vm_req(
            &format!("{prefix}-vm-1"),
            "open door",
            &format!("mem:{prefix}_1"),
            "door-open",
        );
        let vr1 = vm
            .execute_durable_turn(&mut rtv, &v_req, None, None, None)
            .unwrap();
        assert!(vr1.replayed, "{vm_file}");
        rtv.persist().unwrap();

        let hv2 = Host::new();
        hv2.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtv2 = open_rt(&hv2, &p_vm);
        let vr2 = vm
            .execute_durable_turn(&mut rtv2, &v_req, None, None, None)
            .unwrap();
        assert!(vr2.replayed, "{vm_file} restart");
        assert_eq!(vr2.receipt_digest, vr1.receipt_digest);
        assert_eq!(rtv2.tx_revision().unwrap(), v_rev);

        // Integrated turn replay (observer MUST NOT fire!) + persist + restart
        let p_i = copy_fixture(int_file, &dir);
        let hi = Host::new();
        hi.set_access("t1", "w1", "alice", true).unwrap();
        let mut rti = open_rt(&hi, &p_i);
        let i_rev = rti.tx_revision().unwrap();
        let i_req = int_req(
            &format!("{prefix}-int-1"),
            &format!("mem:{prefix}_i1"),
            "heat-high",
            "k1",
        );
        let ir1 = ir
            .execute_durable_turn_with_observer(
                &mut rti,
                &i_req,
                &BTreeSet::new(),
                None,
                None,
                Some(&|| panic!("must NOT recompute on replay for {int_file}")),
            )
            .unwrap();
        assert!(ir1.turn.replayed, "{int_file}");
        rti.persist().unwrap();

        let hi2 = Host::new();
        hi2.set_access("t1", "w1", "alice", true).unwrap();
        let mut rti2 = open_rt(&hi2, &p_i);
        let ir2 = ir
            .execute_durable_turn_with_observer(
                &mut rti2,
                &i_req,
                &BTreeSet::new(),
                None,
                None,
                Some(&|| panic!("must NOT recompute after restart for {int_file}")),
            )
            .unwrap();
        assert!(ir2.turn.replayed, "{int_file} restart");
        assert_eq!(ir2.integrated_digest, ir1.integrated_digest);
        assert_eq!(rti2.tx_revision().unwrap(), i_rev);

        // Multi-receipt replay
        let p_m = copy_fixture(multi_file, &dir);
        let hm = Host::new();
        hm.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtm = open_rt(&hm, &p_m);
        let mr_vm = vm
            .execute_durable_turn(
                &mut rtm,
                &vm_req(
                    &format!("{prefix}-m-vm"),
                    "check status",
                    &format!("mem:{prefix}_m1"),
                    "status-ok",
                ),
                None,
                None,
                None,
            )
            .unwrap();
        assert!(mr_vm.replayed, "{multi_file} vm");
        let mr_int = ir
            .execute_durable_turn_with_observer(
                &mut rtm,
                &int_req(
                    &format!("{prefix}-m-int"),
                    &format!("mem:{prefix}_m2"),
                    "heat-high",
                    "k1",
                ),
                &BTreeSet::new(),
                None,
                None,
                Some(&|| panic!("must NOT recompute on multi replay for {multi_file}")),
            )
            .unwrap();
        assert!(mr_int.turn.replayed, "{multi_file} int");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
