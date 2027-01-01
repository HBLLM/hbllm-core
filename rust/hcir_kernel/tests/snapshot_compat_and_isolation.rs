//! Session 30 final M1 durability, historical snapshot compatibility, volatile-turn
//! isolation, stale-rollback rejection, strict receipt validation, replay capacity
//! boundary, and deterministic concurrency matrix (`R30-01`, `R30-03`–`R30-07`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    compute_response_digest, DurableReplayRecord, DurableWorkspaceStore, Host, KernelError,
    Partition, ProjectionKind, WorkspaceRuntime, MAX_REPLAY_RECORDS, RECEIPT_SCHEMA_VERSION,
    RESERVED_REPLAY_EXT_PREFIX,
};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s30_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_fixture(name: &str, dest: &Path) -> PathBuf {
    let out = dest.join(name);
    std::fs::copy(fixtures_dir().join(name), &out)
        .unwrap_or_else(|e| panic!("failed copying fixture {name}: {e}"));
    out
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
            "language_tag": "en",
            "original_text_digest": compute_response_digest(key),
            "tokens": [],
            "slots": {},
            "dominant_script": "other"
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
        "snn_spike_count": 1,
        "fuzzy_combined_grade": 0.64,
        "plan_order": [],
        "plan_total_cost": 0,
        "integrated_digest": compute_response_digest(&format!("int:{key}:{digest}:{rev}"))
    })
    .to_string()
}

/// R30-01: Genuine historical snapshots from S27 (690980ad), S28 (1e1e133a),
/// and S29 (64c12777) validate with their original digests, migrate cleanly,
/// enforce ownership & integrity, and persist idempotently across restart.
#[test]
fn r30_01_genuine_historical_snapshots_restore_and_migrate() {
    let dir = fresh_dir("r30_01");

    for name in [
        "s27_empty.snap",
        "s27_legacy_vm_turn.snap",
        "s27_legacy_multi.snap",
        "s28_empty.snap",
        "s28_vm_turn.snap",
        "s28_integrated_turn.snap",
        "s28_multi.snap",
        "s29_empty.snap",
        "s29_vm_turn.snap",
        "s29_integrated_turn.snap",
        "s29_multi.snap",
    ] {
        let p = copy_fixture(name, &dir);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &p);

        // Foreign tenant denied BEFORE probing integrity or migrating.
        let hf = Host::new();
        hf.set_access("t_other", "w1", "mallory", true).unwrap();
        let wsf = hf.open("t_other", "w1", "mallory").unwrap();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(&p, &hf, &wsf, None, &BTreeSet::new()).err(),
            Some(KernelError::Denied),
            "foreign partition must be denied on {name}"
        );

        // Persist upgraded modern snapshot and reopen twice cleanly!
        rt.persist().unwrap();
        let raw_after: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        if let Some(exts) = raw_after["body"]["optional_extensions"].as_object() {
            assert!(
                exts.keys()
                    .all(|k| !k.starts_with(RESERVED_REPLAY_EXT_PREFIX)),
                "legacy turn_receipt:* must be gone after persist on {name}"
            );
        }
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let rt2 = open_rt(&h2, &p);
        assert_eq!(rt2.tx_revision().unwrap(), rt.tx_revision().unwrap());
    }

    // Tampered genuine Session 28 snapshot fails digest verification (`Conflict`).
    let tampered = copy_fixture("s28_vm_turn.snap", &dir);
    let mut val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tampered).unwrap()).unwrap();
    val["body"]["tx_revision"] = serde_json::json!(999);
    std::fs::write(&tampered, serde_json::to_vec(&val).unwrap()).unwrap();
    let ht = Host::new();
    ht.set_access("t1", "w1", "alice", true).unwrap();
    let wst = ht.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&tampered, &ht, &wst, None, &BTreeSet::new()).err(),
        Some(KernelError::Conflict)
    );

    // Mixed Session 28 (5-field) + modern (8-field) replay_records in one snapshot MUST fail!
    let mixed = copy_fixture("s28_multi.snap", &dir);
    let mut mv: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&mixed).unwrap()).unwrap();
    mv["body"]["replay_records"]["s28-m-vm"]["schema_version"] = serde_json::json!(1);
    std::fs::write(&mixed, serde_json::to_vec(&mv).unwrap()).unwrap();
    let hm = Host::new();
    hm.set_access("t1", "w1", "alice", true).unwrap();
    let wsm = hm.open("t1", "w1", "alice").unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&mixed, &hm, &wsm, None, &BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

/// R30-03A..F: Volatile turns can NEVER leak orphaned graph mutations through ANY
/// persistence entry point.
#[test]
fn r30_03_volatile_turn_isolated_from_every_persistence_path() {
    let dir = fresh_dir("r30_03");
    let setup = |label: &str| {
        let snap = dir.join(format!("{label}.snap"));
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let rt = open_rt(&host, &snap);
        let ws = host.open("t1", "w1", "alice").unwrap();
        ws.commit_port()
            .commit_turn_atomic(
                None,
                vec![node("orphan_vol", "must-never-persist")],
                "vm_turn",
                "vol-k",
                "d-vol",
                valid_vm_resp("vol-k", "d-vol", 1),
            )
            .unwrap();
        (snap, host, rt, ws)
    };

    // R30-03A: persist()
    let (s, _, mut rt, _) = setup("a_persist");
    assert_eq!(rt.persist().err(), Some(KernelError::DirtyLocalState));
    assert!(!s.exists());

    // R30-03B: set_optional_extension_and_persist()
    let (s, _, mut rt, _) = setup("b_ext");
    assert_eq!(
        rt.set_optional_extension_and_persist("k", "v").err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!s.exists());

    // R30-03C: commit_and_publish()
    let (s, _, mut rt, _) = setup("c_pub");
    assert_eq!(
        rt.commit_and_publish(
            node("doc_n", "doc"),
            "d1",
            "body",
            "v1",
            &[] as &[ProjectionKind]
        )
        .err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!s.exists());

    // R30-03D: DurableWorkspaceStore::save_owned()
    let (s, host, _, ws) = setup("d_direct");
    assert_eq!(
        DurableWorkspaceStore::save_owned(&s, &host, &ws, None).err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!s.exists());

    // R30-03E: execute_durable_turn (identical key)
    let (s, _, mut rt, _) = setup("e_same_key");
    assert_eq!(
        rt.execute_durable_turn(
            "vm_turn",
            "vol-k",
            "d-vol",
            vec![node("orphan_vol", "must-never-persist")],
            |r, _| Ok(valid_vm_resp("vol-k", "d-vol", r)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!s.exists());

    // R30-03F: execute_durable_turn (different key)
    let (s, _, mut rt, _) = setup("f_diff_key");
    assert_eq!(
        rt.execute_durable_turn(
            "vm_turn",
            "other-k",
            "d-other",
            vec![node("other_n", "x")],
            |r, _| Ok(valid_vm_resp("other-k", "d-other", r)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!s.exists());

    // Legitimate non-turn workspace mutation STILL persists cleanly!
    let s_ok = dir.join("nonturn.snap");
    let h_ok = Host::new();
    h_ok.set_access("t1", "w1", "alice", true).unwrap();
    let ws_ok = h_ok.open("t1", "w1", "alice").unwrap();
    ws_ok
        .commit_port()
        .upsert_node(node("ok1", "plain"))
        .unwrap();
    DurableWorkspaceStore::save_owned(&s_ok, &h_ok, &ws_ok, None).unwrap();
    assert!(s_ok.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

/// R30-04: Automatic disk refresh rejects rollback, same-revision divergence,
/// higher-revision replay-history divergence, and missing snapshot while allowing
/// valid consecutive peer updates.
#[test]
fn r30_04_rejects_stale_rollback_and_divergent_lineage() {
    let dir = fresh_dir("r30_04");
    let snap = dir.join("ws.snap");
    let rev1_copy = dir.join("rev1_backup.snap");

    let ha = Host::new();
    ha.set_access("t1", "w1", "alice", true).unwrap();
    let mut rta = open_rt(&ha, &snap);
    rta.execute_durable_turn(
        "vm_turn",
        "k1",
        "d1",
        vec![node("n1", "one")],
        |r, _| Ok(valid_vm_resp("k1", "d1", r)),
        || Ok(()),
    )
    .unwrap();
    std::fs::copy(&snap, &rev1_copy).unwrap();

    rta.execute_durable_turn(
        "vm_turn",
        "k2",
        "d2",
        vec![node("n2", "two")],
        |r, _| Ok(valid_vm_resp("k2", "d2", r)),
        || Ok(()),
    )
    .unwrap();
    rta.execute_durable_turn(
        "vm_turn",
        "k3",
        "d3",
        vec![node("n3", "three")],
        |r, _| Ok(valid_vm_resp("k3", "d3", r)),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(rta.tx_revision().unwrap(), 3);

    // 1. Rollback: overwrite active snapshot with rev 1 copy -> StaleRevision!
    let rev3_backup = dir.join("rev3_backup.snap");
    std::fs::copy(&snap, &rev3_backup).unwrap();
    std::fs::copy(&rev1_copy, &snap).unwrap();
    assert_eq!(
        rta.lookup_durable_replay_if_clean("vm_turn", "k1", "d1")
            .err(),
        Some(KernelError::StaleRevision)
    );
    assert_eq!(
        rta.execute_durable_turn(
            "vm_turn",
            "k4",
            "d4",
            vec![node("n4", "four")],
            |r, _| Ok(valid_vm_resp("k4", "d4", r)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::StaleRevision)
    );
    assert_eq!(rta.tx_revision().unwrap(), 3);

    // 2. Equal revision (rev 3) with different digest -> Conflict!
    let alt_dir = dir.join("alt_eq");
    std::fs::create_dir_all(&alt_dir).unwrap();
    let alt_snap = alt_dir.join("alt.snap");
    let h_alt = Host::new();
    h_alt.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt_alt = open_rt(&h_alt, &alt_snap);
    for i in 1..=3 {
        rt_alt
            .execute_durable_turn(
                "vm_turn",
                &format!("alt-{i}"),
                &format!("da-{i}"),
                vec![node(&format!("an{i}"), "alt")],
                |r, _| Ok(valid_vm_resp(&format!("alt-{i}"), &format!("da-{i}"), r)),
                || Ok(()),
            )
            .unwrap();
    }
    std::fs::copy(&alt_snap, &snap).unwrap();
    assert_eq!(
        rta.lookup_durable_replay_if_clean("vm_turn", "k1", "d1")
            .err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(rta.tx_revision().unwrap(), 3);

    // 3. Higher revision (rev 5) with divergent replay history -> Conflict!
    for i in 4..=5 {
        rt_alt
            .execute_durable_turn(
                "vm_turn",
                &format!("alt-{i}"),
                &format!("da-{i}"),
                vec![node(&format!("an{i}"), "alt")],
                |r, _| Ok(valid_vm_resp(&format!("alt-{i}"), &format!("da-{i}"), r)),
                || Ok(()),
            )
            .unwrap();
    }
    std::fs::copy(&alt_snap, &snap).unwrap();
    assert_eq!(
        rta.lookup_durable_replay_if_clean("vm_turn", "k1", "d1")
            .err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(rta.tx_revision().unwrap(), 3);

    // 4. Valid consecutive peer update (rev 4 preserving k1..k3) -> succeeds!
    std::fs::copy(&rev3_backup, &snap).unwrap();
    let hb = Host::new();
    hb.set_access("t1", "w1", "alice", true).unwrap();
    let mut rtb = open_rt(&hb, &snap);
    rtb.execute_durable_turn(
        "vm_turn",
        "k4",
        "d4",
        vec![node("n4", "four")],
        |r, _| Ok(valid_vm_resp("k4", "d4", r)),
        || Ok(()),
    )
    .unwrap();
    let (_, replayed) = rta
        .execute_durable_turn(
            "vm_turn",
            "k4",
            "d4",
            vec![node("n4", "four")],
            |_, _| panic!("must replay peer commit"),
            || Ok(()),
        )
        .unwrap();
    assert!(replayed);
    assert_eq!(rta.tx_revision().unwrap(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

/// R30-05: Strict modern receipt validation negative matrix.
#[test]
fn r30_05_strict_receipt_validation_matrix() {
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let make = |kind: &str, json: String, rev: u64| DurableReplayRecord {
        schema_version: RECEIPT_SCHEMA_VERSION,
        receipt_kind: kind.to_string(),
        idempotency_key: "k1".to_string(),
        owner_partition: p.clone(),
        payload_digest: "d1".to_string(),
        response_digest: compute_response_digest(&json),
        response_json: json,
        revision_after: rev,
    };

    // Valid vm_turn & integrated_turn pass.
    make("vm_turn", valid_vm_resp("k1", "d1", 1), 1)
        .validate("k1", &p, 1)
        .unwrap();
    make("integrated_turn", valid_integrated_resp("k1", "d1", 1), 1)
        .validate("k1", &p, 1)
        .unwrap();

    // Empty {}, null, array [], empty response_digest, unknown kind, legacy_turn_v0 rejected!
    for bad_json in ["{}", "null", "[]", "\"str\"", "42"] {
        assert!(matches!(
            make("vm_turn", bad_json.to_string(), 1).validate("k1", &p, 1),
            Err(KernelError::InvalidReceipt(_))
        ));
    }
    let mut no_digest = make("vm_turn", valid_vm_resp("k1", "d1", 1), 1);
    no_digest.response_digest.clear();
    assert!(matches!(
        no_digest.validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        make("legacy_turn_v0", valid_vm_resp("k1", "d1", 1), 1).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        make("bogus_kind", valid_vm_resp("k1", "d1", 1), 1).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Mismatched embedded revision_after rejected!
    assert!(matches!(
        make("vm_turn", valid_vm_resp("k1", "d1", 2), 1).validate("k1", &p, 2),
        Err(KernelError::InvalidReceipt(_))
    ));

    // VM-as-integrated and integrated-as-VM rejected!
    assert!(matches!(
        make("vm_turn", valid_integrated_resp("k1", "d1", 1), 1).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));
    assert!(matches!(
        make("integrated_turn", valid_vm_resp("k1", "d1", 1), 1).validate("k1", &p, 1),
        Err(KernelError::InvalidReceipt(_))
    ));

    // Missing each mandatory vm_turn field rejected!
    let base: serde_json::Value = serde_json::from_str(&valid_vm_resp("k1", "d1", 1)).unwrap();
    for field in [
        "idempotency_key",
        "payload_digest",
        "meaning",
        "retrieved_node_count",
        "memory_committed",
        "sensor_recorded",
        "action_status",
        "revision_after",
        "receipt_digest",
        "replayed",
    ] {
        let mut altered = base.clone();
        altered.as_object_mut().unwrap().remove(field);
        assert!(
            matches!(
                make("vm_turn", altered.to_string(), 1).validate("k1", &p, 1),
                Err(KernelError::InvalidReceipt(_))
            ),
            "missing field {field} must be rejected"
        );
    }
}

/// R30-06: Real replay capacity boundary enforcement without 10,000 full disk writes.
#[test]
fn r30_06_replay_capacity_boundary_and_isolation() {
    let dir = fresh_dir("r30_06");
    let snap_a = dir.join("ws_a.snap");
    let snap_b = dir.join("ws_b.snap");

    let ha = Host::new();
    ha.set_access("t1", "w1", "alice", true).unwrap();
    let mut rta = open_rt(&ha, &snap_a);
    rta.set_max_replay_records(3).unwrap();
    assert_eq!(rta.max_replay_records(), 3);
    assert!(rta.set_max_replay_records(0).is_err());
    assert!(rta.set_max_replay_records(MAX_REPLAY_RECORDS + 1).is_err());

    // Fill up to exact capacity (3/3).
    for i in 1..=3 {
        let k = format!("k{i}");
        let d = format!("d{i}");
        rta.execute_durable_turn(
            "vm_turn",
            &k,
            &d,
            vec![node(&format!("n{i}"), "ok")],
            |r, _| Ok(valid_vm_resp(&k, &d, r)),
            || Ok(()),
        )
        .unwrap();
    }
    assert_eq!(rta.tx_revision().unwrap(), 3);

    // At capacity: existing records remain readable & replayable!
    let (rec2, rep2) = rta
        .execute_durable_turn(
            "vm_turn",
            "k2",
            "d2",
            vec![node("n2", "ok")],
            |_, _| panic!("must replay at capacity"),
            || Ok(()),
        )
        .unwrap();
    assert!(rep2);
    assert_eq!(rec2.revision_after, 2);

    // Beyond capacity: ReplayCapacityExceeded, unchanged rev/graph, ZERO eviction!
    assert_eq!(
        rta.execute_durable_turn(
            "vm_turn",
            "k4",
            "d4",
            vec![node("n4", "overflow")],
            |r, _| Ok(valid_vm_resp("k4", "d4", r)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::ReplayCapacityExceeded)
    );
    assert_eq!(rta.tx_revision().unwrap(), 3);
    let wsa = ha.open("t1", "w1", "alice").unwrap();
    assert!(wsa.read_view().get_node("n4").unwrap().is_none());
    for i in 1..=3 {
        assert!(rta.get_replay_record(&format!("k{i}")).unwrap().is_some());
    }

    // Restart preserves records & enforces quota!
    let ha2 = Host::new();
    ha2.set_access("t1", "w1", "alice", true).unwrap();
    let mut rta2 = open_rt(&ha2, &snap_a);
    rta2.set_max_replay_records(3).unwrap();
    assert_eq!(
        rta2.execute_durable_turn(
            "vm_turn",
            "k4",
            "d4",
            vec![node("n4", "overflow")],
            |r, _| Ok(valid_vm_resp("k4", "d4", r)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::ReplayCapacityExceeded)
    );

    // Per-workspace independence: ws_b unaffected when ws_a is full!
    let hb = Host::new();
    hb.set_access("t1", "w2", "bob", true).unwrap();
    let (mut rtb, _) =
        WorkspaceRuntime::open_or_init(hb, "t1", "w2", "bob", &snap_b, vec![], &BTreeSet::new())
            .unwrap();
    rtb.set_max_replay_records(3).unwrap();
    rtb.execute_durable_turn(
        "vm_turn",
        "b1",
        "db1",
        vec![node("nb1", "ok")],
        |r, _| Ok(valid_vm_resp("b1", "db1", r)),
        || Ok(()),
    )
    .unwrap();

    // Oversized import (> MAX_REPLAY_RECORDS) rejected explicitly with ReplayCapacityExceeded!
    // Replace `"replay_records":{...}` in place to preserve `SnapshotBody` struct field order.
    let raw_str = std::fs::read_to_string(&snap_a).unwrap();
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let mut huge = std::collections::BTreeMap::new();
    for i in 0..=MAX_REPLAY_RECORDS {
        let k = format!("h{i}");
        let resp = valid_vm_resp(&k, "dh", 1);
        let rec =
            DurableReplayRecord::new_validated("vm_turn", &k, p.clone(), "dh", resp, 1).unwrap();
        huge.insert(k, rec);
    }
    let rr_key = raw_str.find("\"replay_records\"").unwrap();
    let rr_colon = raw_str[rr_key..].find(':').unwrap() + rr_key + 1;
    let rr_graph = raw_str[rr_colon..].find("\"graph\"").unwrap() + rr_colon;
    let rr_comma = raw_str[..rr_graph].rfind(',').unwrap();
    let huge_json = serde_json::to_string(&huge).unwrap();
    let mut replaced = String::with_capacity(raw_str.len() + huge_json.len());
    replaced.push_str(&raw_str[..rr_colon]);
    replaced.push_str(&huge_json);
    replaced.push_str(&raw_str[rr_comma..]);
    let body_key = replaced.find("\"body\"").unwrap();
    let body_start = replaced[body_key..].find(':').unwrap() + body_key + 1;
    let pd_key = replaced.rfind("\"payload_digest\"").unwrap();
    let pd_comma = replaced[..pd_key].rfind(',').unwrap();
    let body_slice = replaced[body_start..pd_comma].trim();
    let mut compact = Vec::with_capacity(body_slice.len());
    let mut in_str = false;
    let mut esc = false;
    for &b in body_slice.as_bytes() {
        if esc {
            compact.push(b);
            esc = false;
            continue;
        }
        if in_str {
            compact.push(b);
            if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
            compact.push(b);
        } else if !b.is_ascii_whitespace() {
            compact.push(b);
        }
    }
    let digest = blake3::hash(&compact).to_hex().to_string();
    let final_snap = format!(
        "{},\"payload_digest\":\"{digest}\"}}",
        &replaced[..pd_comma]
    );
    let oversized = dir.join("oversized.snap");
    std::fs::write(&oversized, final_snap).unwrap();
    let ho = Host::new();
    ho.set_access("t1", "w1", "alice", true).unwrap();
    let wso = ho.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&oversized, &ho, &wso, None, &BTreeSet::new()).err(),
        Some(KernelError::ReplayCapacityExceeded)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// R30-07: Deterministic durable concurrency matrix (barriers, zero sleeps).
#[test]
fn r30_07_deterministic_durable_concurrency_matrix() {
    const PROC_ENV: &str = "HBLLM_S30_CONC_MODE";
    if let Ok(mode) = std::env::var(PROC_ENV) {
        let snap = PathBuf::from(std::env::var("HBLLM_S30_CONC_SNAP").unwrap());
        let key = std::env::var("HBLLM_S30_CONC_KEY").unwrap();
        let dig = std::env::var("HBLLM_S30_CONC_DIG").unwrap();
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &snap);
        let res = rt.execute_durable_turn(
            "vm_turn",
            &key,
            &dig,
            vec![node(&format!("n_{dig}"), &dig)],
            |r, _| Ok(valid_vm_resp(&key, &dig, r)),
            || Ok(()),
        );
        match mode.as_str() {
            "must_ok" => {
                res.unwrap();
            }
            "allow_mismatch" => {
                if let Err(e) = res {
                    assert_eq!(e, KernelError::IdempotencyMismatch);
                }
            }
            other => panic!("unknown mode {other}"),
        }
        return;
    }

    let dir = fresh_dir("r30_07");

    // 1. Same ws, same key, different payload (2 threads, Barrier): 1 wins, 1 IdempotencyMismatch!
    {
        let snap = dir.join("diff_payload.snap");
        let bar = Arc::new(Barrier::new(2));
        let mut hs = Vec::new();
        for dig in ["dA", "dB"] {
            let p = snap.clone();
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                let h = Host::new();
                h.set_access("t1", "w1", "alice", true).unwrap();
                let mut rt = open_rt(&h, &p);
                b.wait();
                rt.execute_durable_turn(
                    "vm_turn",
                    "same-k",
                    dig,
                    vec![node(dig, dig)],
                    |r, _| Ok(valid_vm_resp("same-k", dig, r)),
                    || Ok(()),
                )
            }));
        }
        let r1 = hs.remove(0).join().unwrap();
        let r2 = hs.remove(0).join().unwrap();
        assert_eq!(usize::from(r1.is_ok()) + usize::from(r2.is_ok()), 1);
        let err = r1.err().or_else(|| r2.err()).unwrap();
        assert_eq!(err, KernelError::IdempotencyMismatch);
    }

    // 2. Same ws, different keys (2 threads, Barrier): zero lost updates, rev == 2!
    {
        let snap = dir.join("diff_keys.snap");
        let bar = Arc::new(Barrier::new(2));
        let mut hs = Vec::new();
        for (k, d) in [("dk1", "dd1"), ("dk2", "dd2")] {
            let p = snap.clone();
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                let h = Host::new();
                h.set_access("t1", "w1", "alice", true).unwrap();
                let mut rt = open_rt(&h, &p);
                b.wait();
                rt.execute_durable_turn(
                    "vm_turn",
                    k,
                    d,
                    vec![node(k, d)],
                    |r, _| Ok(valid_vm_resp(k, d, r)),
                    || Ok(()),
                )
                .unwrap();
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let hf = Host::new();
        hf.set_access("t1", "w1", "alice", true).unwrap();
        let rtf = open_rt(&hf, &snap);
        assert_eq!(rtf.tx_revision().unwrap(), 2);
        assert!(rtf.get_replay_record("dk1").unwrap().is_some());
        assert!(rtf.get_replay_record("dk2").unwrap().is_some());
    }

    // 3. Independent OS processes: same key/diff payload + diff keys!
    {
        let snap = dir.join("proc_matrix.snap");
        let exe = std::env::current_exe().unwrap();
        let spawn = |mode: &str, k: &str, d: &str| {
            Command::new(&exe)
                .args(["--exact", "r30_07_deterministic_durable_concurrency_matrix"])
                .env(PROC_ENV, mode)
                .env("HBLLM_S30_CONC_SNAP", &snap)
                .env("HBLLM_S30_CONC_KEY", k)
                .env("HBLLM_S30_CONC_DIG", d)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        };
        let p1 = spawn("allow_mismatch", "pk", "pd1");
        let p2 = spawn("allow_mismatch", "pk", "pd2");
        assert!(p1.wait_with_output().unwrap().status.success());
        assert!(p2.wait_with_output().unwrap().status.success());
        let p3 = spawn("must_ok", "pk_extra", "pd_extra");
        assert!(p3.wait_with_output().unwrap().status.success());
        let hf = Host::new();
        hf.set_access("t1", "w1", "alice", true).unwrap();
        let rtf = open_rt(&hf, &snap);
        assert_eq!(rtf.tx_revision().unwrap(), 2);
    }

    // 4. Two independent workspaces with identical keys remain completely isolated!
    {
        let sa = dir.join("iso_a.snap");
        let sb = dir.join("iso_b.snap");
        let ha = Host::new();
        ha.set_access("t1", "wa", "alice", true).unwrap();
        let (mut rta, _) =
            WorkspaceRuntime::open_or_init(ha, "t1", "wa", "alice", &sa, vec![], &BTreeSet::new())
                .unwrap();
        let hb = Host::new();
        hb.set_access("t2", "wb", "bob", true).unwrap();
        let (mut rtb, _) =
            WorkspaceRuntime::open_or_init(hb, "t2", "wb", "bob", &sb, vec![], &BTreeSet::new())
                .unwrap();
        rta.execute_durable_turn(
            "vm_turn",
            "shared-key",
            "dig-a",
            vec![node("na", "alpha")],
            |r, _| Ok(valid_vm_resp("shared-key", "dig-a", r)),
            || Ok(()),
        )
        .unwrap();
        rtb.execute_durable_turn(
            "vm_turn",
            "shared-key",
            "dig-b",
            vec![node("nb", "beta")],
            |r, _| Ok(valid_vm_resp("shared-key", "dig-b", r)),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            rta.get_replay_record("shared-key")
                .unwrap()
                .unwrap()
                .payload_digest,
            "dig-a"
        );
        assert_eq!(
            rtb.get_replay_record("shared-key")
                .unwrap()
                .unwrap()
                .payload_digest,
            "dig-b"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
