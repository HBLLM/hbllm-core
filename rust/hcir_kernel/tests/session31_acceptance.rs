//! Session 31 bounded M1 final acceptance suite (`R31-02`, `R31-03`, `R31-04`).
//!
//! - `R31-02`: Hash-linked snapshot lineage continuity independent of `replay_records`.
//! - `R31-03`: Unified strongly typed receipt validation (negative matrix + legacy rejection).
//! - `R31-04`: Deterministic competing-write OS-process crash matrix (zero sleeps; gated `failpoints`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    compute_response_digest, DurableReplayRecord, Host, KernelError, Partition, ProjectionKind,
    WorkspaceRuntime, LEGACY_TURN_V0_RECEIPT_KIND, RECEIPT_SCHEMA_VERSION,
};

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s31_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn node(id: &str, label: &str) -> FastNode {
    let mut properties = HashMap::new();
    properties.insert("label".to_string(), label.to_string());
    FastNode {
        id: id.to_string(),
        node_type: "concept".to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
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

fn valid_vm_resp(key: &str, digest: &str, rev: u64) -> String {
    serde_json::json!({
        "idempotency_key": key,
        "payload_digest": digest,
        "meaning": {
            "language_tag": "und-Latn",
            "original_text_digest": compute_response_digest(key),
            "tokens": [
                {
                    "surface": "ok",
                    "normalized": "ok",
                    "byte_start": 0,
                    "byte_end": 2,
                    "is_word": true,
                    "script": "latin"
                }
            ],
            "slots": {},
            "dominant_script": "latin"
        },
        "retrieved_node_count": 1,
        "memory_committed": true,
        "sensor_recorded": false,
        "action_status": "none",
        "revision_after": rev,
        "receipt_digest": compute_response_digest(&format!("{key}:{digest}:{rev}")),
        "replayed": false
    })
    .to_string()
}

fn valid_integrated_resp(key: &str, digest: &str, rev: u64) -> String {
    let turn: serde_json::Value = serde_json::from_str(&valid_vm_resp(key, digest, rev)).unwrap();
    serde_json::json!({
        "turn": turn,
        "snn_spike_count": 2,
        "fuzzy_combined_grade": 0.72,
        "plan_order": ["step_a", "step_b"],
        "plan_total_cost": 5,
        "integrated_digest": compute_response_digest(&format!("int:{key}:{digest}:{rev}"))
    })
    .to_string()
}

/// R31-02A..G: Snapshot lineage continuity strictly independent of `replay_records`.
#[test]
fn r31_02_snapshot_lineage_independent_of_replay() {
    let dir = fresh_dir("r31_02");

    // R31-02A: Zero turn receipts locally; disk replaced by unrelated higher-rev same-partition snap.
    {
        let snap = dir.join("ws_a.snap");
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt1 = open_rt(&h1, &snap);
        let ws1 = h1.open("t1", "w1", "alice").unwrap();
        ws1.commit_port()
            .upsert_node(node("local_n", "keep"))
            .unwrap();
        rt1.persist().unwrap();
        assert_eq!(rt1.tx_revision().unwrap(), 1);

        let foreign_dir = dir.join("foreign_a");
        std::fs::create_dir_all(&foreign_dir).unwrap();
        let foreign_snap = foreign_dir.join("alt.snap");
        let hf = Host::new();
        hf.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtf = open_rt(&hf, &foreign_snap);
        let wsf = hf.open("t1", "w1", "alice").unwrap();
        for i in 1..=5 {
            wsf.commit_port()
                .upsert_node(node(&format!("fn_{i}"), "unrelated"))
                .unwrap();
            rtf.persist().unwrap();
        }
        assert_eq!(rtf.tx_revision().unwrap(), 5);
        std::fs::copy(&foreign_snap, &snap).unwrap();

        assert_eq!(
            rt1.lookup_durable_replay_if_clean("vm_turn", "k-none", "d-none")
                .err(),
            Some(KernelError::Conflict)
        );
        assert_eq!(rt1.tx_revision().unwrap(), 1);
        assert!(ws1.read_view().get_node("local_n").unwrap().is_some());
        assert!(ws1.read_view().get_node("fn_1").unwrap().is_none());
    }

    // R31-02B: Two histories share IDENTICAL replay_records, diverge on graph/doc state.
    {
        let snap = dir.join("ws_b.snap");
        let fork_dir = dir.join("fork_b");
        std::fs::create_dir_all(&fork_dir).unwrap();
        let fork_snap = fork_dir.join("fork.snap");

        let ha = Host::new();
        ha.set_access("t1", "w1", "alice", true).unwrap();
        let mut rta = open_rt(&ha, &snap);
        rta.execute_durable_turn(
            "vm_turn",
            "shared-turn",
            "d-shared",
            vec![node("base", "common")],
            |r, _| Ok(valid_vm_resp("shared-turn", "d-shared", r)),
            || Ok(()),
        )
        .unwrap();
        std::fs::copy(&snap, &fork_snap).unwrap();

        // History A advances on graph node `branch_a` (rev 2).
        let wsa = ha.open("t1", "w1", "alice").unwrap();
        wsa.commit_port()
            .upsert_node(node("branch_a", "a"))
            .unwrap();
        rta.persist().unwrap();
        assert_eq!(rta.tx_revision().unwrap(), 2);

        // History B branches independently from rev 1 to rev 4 (same replay_records!).
        let hb = Host::new();
        hb.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtb = open_rt(&hb, &fork_snap);
        let wsb = hb.open("t1", "w1", "alice").unwrap();
        for i in 1..=3 {
            wsb.commit_port()
                .upsert_node(node(&format!("branch_b_{i}"), "b"))
                .unwrap();
            rtb.persist().unwrap();
        }
        assert_eq!(rtb.tx_revision().unwrap(), 4);
        std::fs::copy(&fork_snap, &snap).unwrap();

        // Automatic refresh MUST reject divergent history B even though `shared-turn` matches!
        assert_eq!(
            rta.lookup_durable_replay_if_clean("vm_turn", "shared-turn", "d-shared")
                .err(),
            Some(KernelError::Conflict)
        );
        assert_eq!(rta.tx_revision().unwrap(), 2);
        assert!(wsa.read_view().get_node("branch_a").unwrap().is_some());
        assert!(wsa.read_view().get_node("branch_b_1").unwrap().is_none());
    }

    // R31-02C, R31-02D, R31-02E: Document-only workspace, multiple intervening commits,
    // and legitimate deletion/retraction through an authorized successor ALL succeed!
    {
        let snap = dir.join("ws_cde.snap");
        let ha = Host::new();
        ha.set_access("t1", "w1", "alice", true).unwrap();
        let mut rta = open_rt(&ha, &snap);
        rta.commit_and_publish(
            node("doc1_n", "initial"),
            "doc1",
            "hello",
            "v1",
            &[] as &[ProjectionKind],
        )
        .unwrap();
        let rev_a = rta.tx_revision().unwrap();
        assert!(rev_a >= 1);

        // Peer B advances through 4 intervening doc commits + 1 tombstone retraction.
        let hb = Host::new();
        hb.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtb = open_rt(&hb, &snap);
        for i in 2..=5 {
            rtb.commit_and_publish(
                node(&format!("doc{i}_n"), "step"),
                &format!("doc{i}"),
                "body",
                "v1",
                &[] as &[ProjectionKind],
            )
            .unwrap();
        }
        rtb.tombstone_and_publish("doc1").unwrap();
        let rev_b = rtb.tx_revision().unwrap();
        assert!(rev_b > rev_a + 3);

        // Clean runtime A refreshes smoothly across all intervening commits & retraction!
        assert!(rta
            .lookup_durable_replay_if_clean("vm_turn", "never-seen", "d-x")
            .unwrap()
            .is_none());
        assert_eq!(rta.tx_revision().unwrap(), rev_b);
        let wsa = ha.open("t1", "w1", "alice").unwrap();
        assert!(wsa.read_view().get_node("doc1_n").unwrap().is_none());
        assert!(wsa.read_view().get_node("doc5_n").unwrap().is_some());
    }

    // R31-02F: Older revision -> StaleRevision; equal revision divergent -> Conflict.
    {
        let snap = dir.join("ws_f.snap");
        let rev1_bak = dir.join("ws_f_r1.snap");
        let ha = Host::new();
        ha.set_access("t1", "w1", "alice", true).unwrap();
        let mut rta = open_rt(&ha, &snap);
        let wsa = ha.open("t1", "w1", "alice").unwrap();
        wsa.commit_port().upsert_node(node("n1", "1")).unwrap();
        rta.persist().unwrap();
        std::fs::copy(&snap, &rev1_bak).unwrap();
        wsa.commit_port().upsert_node(node("n2", "2")).unwrap();
        rta.persist().unwrap();
        assert_eq!(rta.tx_revision().unwrap(), 2);

        // Replace with older rev 1 -> StaleRevision.
        std::fs::copy(&rev1_bak, &snap).unwrap();
        assert_eq!(
            rta.lookup_durable_replay_if_clean("vm_turn", "k", "d")
                .err(),
            Some(KernelError::StaleRevision)
        );
        // Replace with equal-rev divergent snapshot -> Conflict.
        let eq_dir = dir.join("eq_f");
        std::fs::create_dir_all(&eq_dir).unwrap();
        let eq_snap = eq_dir.join("eq.snap");
        let he = Host::new();
        he.set_access("t1", "w1", "alice", true).unwrap();
        let mut rte = open_rt(&he, &eq_snap);
        let wse = he.open("t1", "w1", "alice").unwrap();
        wse.commit_port().upsert_node(node("e1", "x")).unwrap();
        rte.persist().unwrap();
        wse.commit_port().upsert_node(node("e2", "y")).unwrap();
        rte.persist().unwrap();
        std::fs::copy(&eq_snap, &snap).unwrap();
        assert_eq!(
            rta.lookup_durable_replay_if_clean("vm_turn", "k", "d")
                .err(),
            Some(KernelError::Conflict)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// R31-03: Unified typed receipt contract negative matrix (enums, `MeaningIr`, token
/// spans, unknown fields, non-string `plan_order`, fuzzy interval `[0, 1]`, `legacy_turn_v0`).
#[test]
fn r31_03_unified_typed_receipt_negative_matrix() {
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let wrap = |kind: &str, val: serde_json::Value| {
        let json = val.to_string();
        DurableReplayRecord {
            schema_version: RECEIPT_SCHEMA_VERSION,
            receipt_kind: kind.to_string(),
            idempotency_key: "k1".to_string(),
            owner_partition: p.clone(),
            payload_digest: "d1".to_string(),
            response_digest: compute_response_digest(&json),
            response_json: json,
            revision_after: 1,
        }
    };

    let base_vm: serde_json::Value = serde_json::from_str(&valid_vm_resp("k1", "d1", 1)).unwrap();
    let base_int: serde_json::Value =
        serde_json::from_str(&valid_integrated_resp("k1", "d1", 1)).unwrap();

    // Positive baselines pass.
    wrap("vm_turn", base_vm.clone())
        .validate("k1", &p, 1)
        .unwrap();
    wrap("integrated_turn", base_int.clone())
        .validate("k1", &p, 1)
        .unwrap();

    // legacy_turn_v0 rejected on modern validate & new_validated!
    assert!(matches!(
        wrap(LEGACY_TURN_V0_RECEIPT_KIND, base_vm.clone()).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        DurableReplayRecord::new_validated(
            LEGACY_TURN_V0_RECEIPT_KIND,
            "k1",
            p.clone(),
            "d1",
            base_vm.to_string(),
            1
        ),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Unknown action_status enum rejected.
    let mut bad = base_vm.clone();
    bad["action_status"] = serde_json::json!("launch_missiles");
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Empty meaning object rejected.
    let mut bad = base_vm.clone();
    bad["meaning"] = serde_json::json!({});
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Missing required MeaningIr fields rejected.
    for mf in [
        "language_tag",
        "original_text_digest",
        "tokens",
        "slots",
        "dominant_script",
    ] {
        let mut bad = base_vm.clone();
        bad["meaning"].as_object_mut().unwrap().remove(mf);
        assert!(
            matches!(
                wrap("vm_turn", bad).validate("k1", &p, 1),
                Err(KernelError::InvalidReceipt(_))
            ),
            "missing meaning.{mf} must be rejected"
        );
    }

    // Invalid nested token: byte_start > byte_end and unknown script.
    let mut bad = base_vm.clone();
    bad["meaning"]["tokens"][0]["byte_start"] = serde_json::json!(9);
    bad["meaning"]["tokens"][0]["byte_end"] = serde_json::json!(2);
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    let mut bad = base_vm.clone();
    bad["meaning"]["tokens"][0]["script"] = serde_json::json!("klingon");
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Unknown extra field rejected (`deny_unknown_fields`).
    let mut bad = base_vm.clone();
    bad["injected"] = serde_json::json!(true);
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Non-string plan_order entry rejected.
    let mut bad = base_int.clone();
    bad["plan_order"] = serde_json::json!(["ok", 42]);
    assert!(matches!(
        wrap("integrated_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Fuzzy grade < 0.0 and > 1.0 rejected.
    for bad_g in [-0.01_f64, 1.01_f64] {
        let mut bad = base_int.clone();
        bad["fuzzy_combined_grade"] = serde_json::json!(bad_g);
        assert!(matches!(
            wrap("integrated_turn", bad).validate("k1", &p, 1),
            Err(KernelError::InvalidReceipt(_))
        ));
    }

    // Invalid optional values rejected.
    let mut bad = base_int.clone();
    bad["snn_spike_count"] = serde_json::json!("two");
    assert!(matches!(
        wrap("integrated_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    let mut bad = base_int.clone();
    bad["fuzzy_combined_grade"] = serde_json::json!("0.5");
    assert!(matches!(
        wrap("integrated_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Embedded revision mismatch & VM/integrated mismatch rejected.
    let mut bad = base_vm.clone();
    bad["revision_after"] = serde_json::json!(99);
    assert!(matches!(
        wrap("vm_turn", bad).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        wrap("vm_turn", base_int).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        wrap("integrated_turn", base_vm).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
}

/// R31-02G & R31-04: Real OS-process crash during competing writes (Scenarios A–D)
/// coordinated strictly via readiness markers, `OS_LOCK_CONTENTION_HOOK`, and explicit
/// release signal files — ZERO sleeps!
#[cfg(feature = "failpoints")]
#[test]
fn r31_04_deterministic_crash_during_competing_writes() {
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use hbllm_hcir_kernel::store::{
        set_os_lock_contention_hook, set_persist_pause_hook, PersistPausePoint,
    };
    use hbllm_hcir_kernel::{DurableWorkspaceStore, PreparedRecoveryChoice, RecoveryOp};

    fn wait_for_file(p: &Path, label: &str) {
        let start = Instant::now();
        while !p.exists() {
            if start.elapsed() > Duration::from_secs(60) {
                panic!("timed out waiting for marker {label}: {p:?}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn write_synced(p: &Path, text: &str) {
        use std::io::Write;
        let tmp = p.with_extension("tmp");
        let mut f = std::fs::File::create(&tmp).unwrap();
        f.write_all(text.as_bytes()).unwrap();
        f.sync_all().unwrap();
        std::fs::rename(&tmp, p).unwrap();
    }

    const ROLE_ENV: &str = "HBLLM_R31_04_ROLE";
    if let Ok(role) = std::env::var(ROLE_ENV) {
        let snap = PathBuf::from(std::env::var("HBLLM_R31_04_SNAP").unwrap());
        let marker = PathBuf::from(std::env::var("HBLLM_R31_04_MARKER").unwrap());
        let signal = std::env::var("HBLLM_R31_04_SIGNAL").ok().map(PathBuf::from);
        let key = std::env::var("HBLLM_R31_04_KEY").unwrap();
        let dig = std::env::var("HBLLM_R31_04_DIG").unwrap();

        match role.as_str() {
            "writer_a_pre_rename" | "writer_a_post_commit" => {
                let target_pt = if role == "writer_a_pre_rename" {
                    PersistPausePoint::AfterPrepareBeforeRename
                } else {
                    PersistPausePoint::AfterRecoveryCompletedBeforeRemove
                };
                let m = marker.clone();
                let sig = signal.expect("signal path");
                set_persist_pause_hook(Some(Arc::new(move |pt| {
                    if pt == target_pt {
                        write_synced(&m, "PAUSED");
                        wait_for_file(&sig, "abort signal");
                        std::process::abort();
                    }
                })));
                let h = Host::new();
                h.set_access("t1", "w1", "alice", true).unwrap();
                let mut rt = open_rt(&h, &snap);
                let _ = rt.execute_durable_turn(
                    "vm_turn",
                    &key,
                    &dig,
                    vec![node(&format!("n_{key}"), &dig)],
                    |r, _| Ok(valid_vm_resp(&key, &dig, r)),
                    || Ok(()),
                );
                unreachable!("writer A must SIGABRT");
            }
            "writer_b" => {
                let m = marker.clone();
                set_os_lock_contention_hook(Some(Arc::new(move |_| {
                    write_synced(&m, "CONTENDED");
                })));
                let expect = std::env::var("HBLLM_R31_04_EXPECT").unwrap();
                let h = Host::new();
                h.set_access("t1", "w1", "alice", true).unwrap();
                let open_res = WorkspaceRuntime::open_or_init(
                    h,
                    "t1",
                    "w1",
                    "alice",
                    &snap,
                    vec![],
                    &BTreeSet::new(),
                );
                match expect.as_str() {
                    "fail_closed_prepared" => {
                        assert!(
                            open_res.is_err(),
                            "B must fail closed on abandoned Prepared"
                        );
                    }
                    "replay_ok" => {
                        let (mut rt, _) = open_res.unwrap();
                        let (_rec, replayed) = rt
                            .execute_durable_turn(
                                "vm_turn",
                                &key,
                                &dig,
                                vec![node(&format!("n_{key}"), &dig)],
                                |r, _| Ok(valid_vm_resp(&key, &dig, r)),
                                || Ok(()),
                            )
                            .unwrap();
                        assert!(replayed);
                        assert_eq!(rt.tx_revision().unwrap(), 1);
                    }
                    "mismatch" => {
                        let (mut rt, _) = open_res.unwrap();
                        let err = rt
                            .execute_durable_turn(
                                "vm_turn",
                                &key,
                                &dig,
                                vec![node(&format!("n_{key}"), &dig)],
                                |r, _| Ok(valid_vm_resp(&key, &dig, r)),
                                || Ok(()),
                            )
                            .err();
                        assert_eq!(err, Some(KernelError::IdempotencyMismatch));
                        assert_eq!(rt.tx_revision().unwrap(), 1);
                    }
                    "commit_rev2" => {
                        let (mut rt, _) = open_res.unwrap();
                        let (_rec, replayed) = rt
                            .execute_durable_turn(
                                "vm_turn",
                                &key,
                                &dig,
                                vec![node(&format!("n_{key}"), &dig)],
                                |r, _| Ok(valid_vm_resp(&key, &dig, r)),
                                || Ok(()),
                            )
                            .unwrap();
                        assert!(!replayed);
                        assert_eq!(rt.tx_revision().unwrap(), 2);
                    }
                    other => panic!("unexpected expect={other}"),
                }
                return;
            }
            other => panic!("unexpected role={other}"),
        }
    }

    let exe = std::env::current_exe().unwrap();
    let dir = fresh_dir("r31_04");

    let run_scenario = |name: &str,
                        a_role: &str,
                        a_key: &str,
                        a_dig: &str,
                        b_key: &str,
                        b_dig: &str,
                        b_expect: &str|
     -> PathBuf {
        let sdir = dir.join(name);
        std::fs::create_dir_all(&sdir).unwrap();
        let snap = sdir.join("ws.snap");
        let a_paused = sdir.join("a_paused.marker");
        let a_sig = sdir.join("a_abort.signal");
        let b_contended = sdir.join("b_contended.marker");

        let pa = Command::new(&exe)
            .args([
                "--exact",
                "r31_04_deterministic_crash_during_competing_writes",
            ])
            .env(ROLE_ENV, a_role)
            .env("HBLLM_R31_04_SNAP", &snap)
            .env("HBLLM_R31_04_MARKER", &a_paused)
            .env("HBLLM_R31_04_SIGNAL", &a_sig)
            .env("HBLLM_R31_04_KEY", a_key)
            .env("HBLLM_R31_04_DIG", a_dig)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        wait_for_file(&a_paused, &format!("{name} a_paused"));

        let pb = Command::new(&exe)
            .args([
                "--exact",
                "r31_04_deterministic_crash_during_competing_writes",
            ])
            .env(ROLE_ENV, "writer_b")
            .env("HBLLM_R31_04_SNAP", &snap)
            .env("HBLLM_R31_04_MARKER", &b_contended)
            .env("HBLLM_R31_04_KEY", b_key)
            .env("HBLLM_R31_04_DIG", b_dig)
            .env("HBLLM_R31_04_EXPECT", b_expect)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        wait_for_file(&b_contended, &format!("{name} b_contended"));

        // Release A to SIGABRT while B is confirmed blocked on real OS flock!
        write_synced(&a_sig, "ABORT");
        let a_out = pa.wait_with_output().unwrap();
        assert!(!a_out.status.success(), "{name}: A must abort");
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(a_out.status.signal(), Some(6), "{name}: A must SIGABRT");
        }
        let b_out = pb.wait_with_output().unwrap();
        assert!(
            b_out.status.success(),
            "{name}: B failed: {}",
            String::from_utf8_lossy(&b_out.stderr)
        );
        snap
    };

    // Scenario A: Crash before snapshot replacement -> B fails closed -> explicit recovery commits candidate!
    let snap_a = run_scenario(
        "scen_a",
        "writer_a_pre_rename",
        "ka",
        "da",
        "ka",
        "da",
        "fail_closed_prepared",
    );
    {
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        h.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws = h.open("t1", "w1", "alice").unwrap();
        let op_id = DurableWorkspaceStore::peek_recovery_operation_id(&snap_a, &h, &ws)
            .unwrap()
            .expect("abandoned Prepared op_id");
        let cap = h
            .issue_recovery_capability(&ws, RecoveryOp::CommitStaged, &snap_a, Some(&op_id))
            .unwrap();
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap,
            &snap_a,
            &h,
            &ws,
            PreparedRecoveryChoice::CommitStagedCandidate,
            None,
            &BTreeSet::new(),
        )
        .unwrap();
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let rt2 = open_rt(&h2, &snap_a);
        assert_eq!(rt2.tx_revision().unwrap(), 1);
        assert!(rt2.get_replay_record("ka").unwrap().is_some());
    }

    // Scenario B: Crash after commit, before response -> B replays automatically!
    let snap_b = run_scenario(
        "scen_b",
        "writer_a_post_commit",
        "kb",
        "db",
        "kb",
        "db",
        "replay_ok",
    );
    {
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let rt = open_rt(&h, &snap_b);
        assert_eq!(rt.tx_revision().unwrap(), 1);
        assert!(rt.get_replay_record("kb").unwrap().is_some());
    }

    // Scenario C: Crash post-commit + same key, different payload -> typed IdempotencyMismatch!
    let snap_c = run_scenario(
        "scen_c",
        "writer_a_post_commit",
        "kc",
        "dc_orig",
        "kc",
        "dc_diff",
        "mismatch",
    );
    {
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let rt = open_rt(&h, &snap_c);
        assert_eq!(
            rt.get_replay_record("kc").unwrap().unwrap().payload_digest,
            "dc_orig"
        );
    }

    // Scenario D: Crash post-commit + different keys -> zero lost updates, rev == 2!
    let snap_d = run_scenario(
        "scen_d",
        "writer_a_post_commit",
        "kd1",
        "dd1",
        "kd2",
        "dd2",
        "commit_rev2",
    );
    {
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let rt = open_rt(&h, &snap_d);
        assert_eq!(rt.tx_revision().unwrap(), 2);
        assert!(rt.get_replay_record("kd1").unwrap().is_some());
        assert!(rt.get_replay_record("kd2").unwrap().is_some());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
