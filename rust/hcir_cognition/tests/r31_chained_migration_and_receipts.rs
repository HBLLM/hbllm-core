//! Session 31 (`R31-01`, `R31-03`): Chained historical migration tests across genuine
//! worktree-generated snapshots (`S27->S29->current`, `S27->S30->current`, `S28->S30->current`,
//! `S29->current`, mixed `legacy_turn_v0` + modern `vm_turn`) and cross-layer typed receipt
//! contract verification through `TurnEngine` and `IntegratedRuntime`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hbllm_hcir_cognition::{
    Hedge, IntegratedError, IntegratedReceipt, IntegratedRequest, IntegratedRuntime, TNorm,
};
use hbllm_hcir_kernel::{
    validate_typed_receipt_payload, Host, IntegratedTurnReceiptPayload, VmTurnReceiptPayload,
    WorkspaceRuntime, INTEGRATED_TURN_RECEIPT_KIND, LEGACY_TURN_V0_RECEIPT_KIND,
    VM_TURN_RECEIPT_KIND,
};
use hbllm_hcir_vm::{MemoryUpdate, TurnEngine, TurnError, TurnRequest, TurnResponse};

fn kernel_fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("hcir_kernel/tests/fixtures")
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s31_cog_{name}_{}", std::process::id()));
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

/// R31-01: Genuine chained upgrades (`S27->S29->current`, `S27->S30->current`,
/// `S28->S30->current`, `S29->S30->current`, mixed `legacy_turn_v0` + modern `vm_turn`).
#[test]
fn r31_01_chained_historical_migrations_via_production_apis() {
    let dir = fresh_dir("chained");
    let vm = TurnEngine::new();
    let ir = IntegratedRuntime::new();

    // 1. S27 -> S29 persisted `legacy_turn_v0` -> current -> replay -> persist -> restart!
    for name in ["s27_to_s29.snap", "s27_to_s30.snap"] {
        let p = copy_fixture(name, &dir);
        if name == "s27_to_s29.snap" {
            let raw = std::fs::read_to_string(&p).unwrap();
            assert!(
                raw.contains(LEGACY_TURN_V0_RECEIPT_KIND),
                "s27_to_s29.snap must contain real S29 legacy_turn_v0"
            );
        }
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt1 = open_rt(&h1, &p);
        let rev = rt1.tx_revision().unwrap();
        let req = vm_req("s27-vm-1", "open door", "mem:s27_1", "door-open");
        let r1 = vm
            .execute_durable_turn(&mut rt1, &req, None, None, None)
            .unwrap();
        assert!(r1.replayed, "{name}");
        assert_eq!(rt1.tx_revision().unwrap(), rev);
        rt1.persist().unwrap();

        // After persist, `legacy_turn_v0` is completely replaced with modern `vm_turn`!
        let persisted = std::fs::read_to_string(&p).unwrap();
        assert!(!persisted.contains(LEGACY_TURN_V0_RECEIPT_KIND));
        assert!(persisted.contains(VM_TURN_RECEIPT_KIND));

        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt2 = open_rt(&h2, &p);
        let r2 = vm
            .execute_durable_turn(&mut rt2, &req, None, None, None)
            .unwrap();
        assert!(r2.replayed);
        assert_eq!(r2.receipt_digest, r1.receipt_digest);
        assert_eq!(rt2.tx_revision().unwrap(), rev);
    }

    // 2. S27 multi -> S29 persisted `legacy_turn_v0` (1 VM + 1 incomplete integrated).
    {
        let p = copy_fixture("s27_multi_to_s29.snap", &dir);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &p);
        let rev = rt.tx_revision().unwrap();
        let rvm = vm
            .execute_durable_turn(
                &mut rt,
                &vm_req("s27-m-vm", "check status", "mem:s27_m1", "status-ok"),
                None,
                None,
                None,
            )
            .unwrap();
        assert!(rvm.replayed);
        let rint = ir.execute_durable_turn_with_observer(
            &mut rt,
            &int_req("s27-m-int", "mem:s27_m2", "heat-high", ""),
            &BTreeSet::new(),
            None,
            None,
            Some(&|| panic!("must NOT fabricate or rerun S27 integrated turn")),
        );
        assert_eq!(
            rint.err(),
            Some(IntegratedError::Turn(TurnError::ReceiptKindMismatch))
        );
        assert_eq!(rt.tx_revision().unwrap(), rev);
    }

    // 3. S28 -> S30 -> current (IntegratedRuntime replay with panicking observer).
    {
        let p = copy_fixture("s28_to_s30.snap", &dir);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &p);
        let rev = rt.tx_revision().unwrap();
        let req = int_req("s28-int-1", "mem:s28_i1", "heat-high", "k1");
        let r1 = ir
            .execute_durable_turn_with_observer(
                &mut rt,
                &req,
                &BTreeSet::new(),
                None,
                None,
                Some(&|| panic!("must NOT recompute on S28->S30->current replay")),
            )
            .unwrap();
        assert!(r1.turn.replayed);
        rt.persist().unwrap();
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt2 = open_rt(&h2, &p);
        let r2 = ir
            .execute_durable_turn_with_observer(
                &mut rt2,
                &req,
                &BTreeSet::new(),
                None,
                None,
                Some(&|| panic!("must NOT recompute on second replay")),
            )
            .unwrap();
        assert!(r2.turn.replayed);
        assert_eq!(r2.integrated_digest, r1.integrated_digest);
        assert_eq!(rt2.tx_revision().unwrap(), rev);
    }

    // 4. S29 -> S30 -> current & mixed S29 (`legacy_turn_v0` + modern `vm_turn`)!
    {
        let p = copy_fixture("s29_to_s30.snap", &dir);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &p);
        let r = vm
            .execute_durable_turn(
                &mut rt,
                &vm_req("s29-vm-1", "open door", "mem:s29_1", "door-open"),
                None,
                None,
                None,
            )
            .unwrap();
        assert!(r.replayed);
    }
    {
        let p = copy_fixture("s29_mixed_legacy_modern.snap", &dir);
        let raw = std::fs::read_to_string(&p).unwrap();
        assert!(raw.contains(LEGACY_TURN_V0_RECEIPT_KIND));
        assert!(raw.contains(VM_TURN_RECEIPT_KIND));
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &p);
        let r_leg = vm
            .execute_durable_turn(
                &mut rt,
                &vm_req("s27-vm-1", "open door", "mem:s27_1", "door-open"),
                None,
                None,
                None,
            )
            .unwrap();
        let r_mod = vm
            .execute_durable_turn(
                &mut rt,
                &vm_req("s29-modern-k", "check valve", "mem:s29_mix", "valve-ok"),
                None,
                None,
                None,
            )
            .unwrap();
        assert!(r_leg.replayed && r_mod.replayed);
        rt.persist().unwrap();
        assert!(!std::fs::read_to_string(&p)
            .unwrap()
            .contains(LEGACY_TURN_V0_RECEIPT_KIND));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// R31-03: Cross-layer contract proof — genuine production `TurnResponse` and
/// `IntegratedReceipt` (with Sinhala Unicode tokens) pass BOTH kernel typed contract
/// validation AND production decoding across persist/restore/replay with zero recompute.
#[test]
fn r31_03_cross_layer_typed_receipt_roundtrip() {
    let dir = fresh_dir("xlayer");
    let snap = dir.join("xlayer.snap");

    // 1. VM turn with Sinhala text.
    let h = Host::new();
    h.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt = open_rt(&h, &snap);
    let vm = TurnEngine::new();
    let req_vm = TurnRequest {
        idempotency_key: "xl-vm-1".to_string(),
        text_query: "දොර අරින්න".to_string(),
        language_tag: Some("si".to_string()),
        sensor: None,
        memory_update: Some(MemoryUpdate {
            node_id: "mem:xl_vm".to_string(),
            label: "door".to_string(),
        }),
        requested_actuator: None,
    };
    let resp = vm
        .execute_durable_turn(&mut rt, &req_vm, None, None, None)
        .unwrap();
    let resp_json = serde_json::to_string(&resp).unwrap();
    validate_typed_receipt_payload(
        VM_TURN_RECEIPT_KIND,
        &resp_json,
        &resp.idempotency_key,
        &resp.payload_digest,
        resp.revision_after,
    )
    .unwrap();
    let k_vm: VmTurnReceiptPayload = serde_json::from_str(&resp_json).unwrap();
    let p_vm: TurnResponse = serde_json::from_str(&serde_json::to_string(&k_vm).unwrap()).unwrap();
    assert_eq!(p_vm, resp);

    // 2. Integrated turn with Tamil text, SNN, and fuzzy grades.
    let ir = IntegratedRuntime::new();
    let req_int = IntegratedRequest {
        idempotency_key: "xl-int-1".to_string(),
        text_query: "கதவை திறக்கவும்".to_string(),
        language_tag: Some("ta".to_string()),
        sensor: None,
        memory_update: Some(MemoryUpdate {
            node_id: "mem:xl_int".to_string(),
            label: "open".to_string(),
        }),
        requested_actuator: None,
        snn_stimulus: vec![2.0, 0.1],
        fuzzy_grades: Some((0.9, 0.8)),
        tnorm: TNorm::Product,
        hedge: Hedge::Somewhat,
        plan_steps: vec![],
        plan_budget_limit: 0,
        policy_version: "p1".to_string(),
        knowledge_version: "k1".to_string(),
        ..IntegratedRequest::default()
    };
    let irec = ir
        .execute_durable_turn(&mut rt, &req_int, &BTreeSet::new(), None, None)
        .unwrap();
    let irec_json = serde_json::to_string(&irec).unwrap();
    validate_typed_receipt_payload(
        INTEGRATED_TURN_RECEIPT_KIND,
        &irec_json,
        &irec.turn.idempotency_key,
        &irec.turn.payload_digest,
        irec.turn.revision_after,
    )
    .unwrap();
    let k_int: IntegratedTurnReceiptPayload = serde_json::from_str(&irec_json).unwrap();
    let p_int: IntegratedReceipt =
        serde_json::from_str(&serde_json::to_string(&k_int).unwrap()).unwrap();
    assert_eq!(p_int, irec);

    // 3. Reopen & replay both with zero recomputation!
    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt2 = open_rt(&h2, &snap);
    let r_vm = vm
        .execute_durable_turn(&mut rt2, &req_vm, None, None, None)
        .unwrap();
    assert!(r_vm.replayed);
    let r_int = ir
        .execute_durable_turn_with_observer(
            &mut rt2,
            &req_int,
            &BTreeSet::new(),
            None,
            None,
            Some(&|| panic!("must NOT recompute on cross-layer replay")),
        )
        .unwrap();
    assert!(r_int.turn.replayed);
    assert_eq!(r_int.integrated_digest, irec.integrated_digest);

    let _ = std::fs::remove_dir_all(&dir);
}
