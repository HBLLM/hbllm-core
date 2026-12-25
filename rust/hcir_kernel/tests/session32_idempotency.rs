//! Session 32 (`R32-01`): Idempotent unchanged persistence regression suite (`R32-01A`–`R32-01I`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    compute_response_digest, DurableWorkspaceStore, Host, KernelError, ProjectionKind,
    WorkspaceRuntime,
};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s32_{name}_{}", std::process::id()));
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

fn snap_digest(path: &Path) -> String {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["payload_digest"].as_str().unwrap().to_string()
}

fn snap_lineage_len(path: &Path) -> usize {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["body"]
        .get("lineage_digests")
        .and_then(|a| a.as_array())
        .map_or(0, Vec::len)
}

#[test]
fn r32_01_idempotent_unchanged_persistence_matrix() {
    let dir = fresh_dir("r32_01");

    // R32-01A & R32-01B & R32-01C: Single, dual-host, and >256x repeated unchanged persist
    // preserve exact payload_digest, tx_revision, lineage length, and never cause peer conflict!
    {
        let snap = dir.join("idem.snap");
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

        let d0 = snap_digest(&snap);
        let l0 = snap_lineage_len(&snap);
        let rev0 = rta.tx_revision().unwrap();
        let mtime0 = std::fs::metadata(&snap).unwrap().modified().unwrap();

        // R32-01B: Open with independent Host B before A calls unchanged persist.
        let hb = Host::new();
        hb.set_access("t1", "w1", "alice", true).unwrap();
        let mut rtb = open_rt(&hb, &snap);

        // R32-01A: Unchanged persist preserves digest, revision, lineage, and disk file!
        let (_, d_after_a) = rta.persist().unwrap();
        assert_eq!(d_after_a, d0);
        assert_eq!(snap_digest(&snap), d0);
        assert_eq!(snap_lineage_len(&snap), l0);
        assert_eq!(rta.tx_revision().unwrap(), rev0);
        assert_eq!(
            std::fs::metadata(&snap).unwrap().modified().unwrap(),
            mtime0
        );

        // R32-01C: Repeated unchanged persist > 256 times does NOT consume lineage window!
        for _ in 0..270 {
            let (_, di) = rta.persist().unwrap();
            assert_eq!(di, d0);
        }
        assert_eq!(snap_digest(&snap), d0);
        assert_eq!(snap_lineage_len(&snap), l0);

        // R32-01B: Runtime B executes a normal durable operation with ZERO false Conflict!
        let (_, rep_b) = rtb
            .execute_durable_turn(
                "vm_turn",
                "k2",
                "d2",
                vec![node("n2", "two")],
                |r, _| Ok(valid_vm_resp("k2", "d2", r)),
                || Ok(()),
            )
            .unwrap();
        assert!(!rep_b);
        assert_eq!(rtb.tx_revision().unwrap(), 2);

        // R32-01D & R32-01H: Clean Runtime A refreshes consecutive peer update cleanly
        // and retains ancestry chain!
        let d_b = snap_digest(&snap);
        assert_ne!(d_b, d0);
        assert_eq!(snap_lineage_len(&snap), l0 + 1);
        let (_, rep_a2) = rta
            .execute_durable_turn(
                "vm_turn",
                "k2",
                "d2",
                vec![node("n2", "two")],
                |_, _| panic!("must replay B's commit"),
                || Ok(()),
            )
            .unwrap();
        assert!(rep_a2);
        assert_eq!(rta.tx_revision().unwrap(), 2);
    }

    // R32-01E: Historical snapshot migration STILL physically rewrites upgraded format!
    {
        let leg = dir.join("s27_to_s29_mig.snap");
        std::fs::copy(fixtures_dir().join("s27_to_s29.snap"), &leg).unwrap();
        let before_raw = std::fs::read_to_string(&leg).unwrap();
        assert!(before_raw.contains("legacy_turn_v0"));
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &leg);
        let d_before = snap_digest(&leg);
        let (_, d_after) = rt.persist().unwrap();
        let after_raw = std::fs::read_to_string(&leg).unwrap();
        assert_ne!(
            d_after, d_before,
            "historical upgrade must rewrite snapshot"
        );
        assert!(!after_raw.contains("legacy_turn_v0"));
        assert!(after_raw.contains("vm_turn"));

        // Second persist after upgrade IS idempotent!
        let (_, d_second) = rt.persist().unwrap();
        assert_eq!(d_second, d_after);

        // Restart reads modern snapshot cleanly.
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let rt2 = open_rt(&h2, &leg);
        assert_eq!(rt2.tx_revision().unwrap(), rt.tx_revision().unwrap());
    }

    // R32-01F: Equal-revision divergent replacement remains rejected (`Conflict`).
    {
        let snap = dir.join("eq_div.snap");
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt1 = open_rt(&h1, &snap);
        let ws1 = h1.open("t1", "w1", "alice").unwrap();
        ws1.commit_port().upsert_node(node("n1", "a")).unwrap();
        rt1.persist().unwrap();

        let alt_dir = dir.join("alt_eq_div");
        std::fs::create_dir_all(&alt_dir).unwrap();
        let alt_snap = alt_dir.join("alt.snap");
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt2 = open_rt(&h2, &alt_snap);
        let ws2 = h2.open("t1", "w1", "alice").unwrap();
        ws2.commit_port().upsert_node(node("n2", "b")).unwrap();
        rt2.persist().unwrap();
        std::fs::copy(&alt_snap, &snap).unwrap();

        assert_eq!(
            rt1.lookup_durable_replay_if_clean("vm_turn", "k", "d")
                .err(),
            Some(KernelError::Conflict)
        );
    }

    // R32-01G: Corrupted or missing authoritative snapshot is NEVER accepted as unchanged save!
    {
        let snap = dir.join("corrupt.snap");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &snap);
        let ws = h.open("t1", "w1", "alice").unwrap();
        ws.commit_port().upsert_node(node("c1", "ok")).unwrap();
        rt.persist().unwrap();

        std::fs::write(&snap, b"{corrupt").unwrap();
        assert!(rt.persist().is_err());

        std::fs::remove_file(&snap).unwrap();
        assert_eq!(rt.persist().err(), Some(KernelError::StaleRevision));
        assert!(!snap.exists());
    }

    // R32-01I: Document-only and replay-only changes are NEVER mistaken for unchanged state!
    {
        let snap = dir.join("doc_replay.snap");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &snap);
        rt.commit_and_publish(
            node("doc1", "v1"),
            "d1",
            "hello",
            "v1",
            &[] as &[ProjectionKind],
        )
        .unwrap();
        let d1 = snap_digest(&snap);
        let rev1 = rt.tx_revision().unwrap();
        rt.commit_and_publish(
            node("doc1", "v2"),
            "d1",
            "world",
            "v1",
            &[] as &[ProjectionKind],
        )
        .unwrap();
        assert_ne!(snap_digest(&snap), d1);
        assert!(rt.tx_revision().unwrap() > rev1);

        let d2 = snap_digest(&snap);
        rt.execute_durable_turn(
            "vm_turn",
            "r-only",
            "dr-only",
            vec![],
            |r, _| Ok(valid_vm_resp("r-only", "dr-only", r)),
            || Ok(()),
        )
        .unwrap();
        assert_ne!(snap_digest(&snap), d2);
        assert!(rt.get_replay_record("r-only").unwrap().is_some());

        // Direct save_owned with exact current digest is also idempotent!
        let ws = h.open("t1", "w1", "alice").unwrap();
        let d3 = snap_digest(&snap);
        let l3 = snap_lineage_len(&snap);
        let (_, d3_out) = DurableWorkspaceStore::save_owned(&snap, &h, &ws, Some(&d3)).unwrap();
        assert_eq!(d3_out, d3);
        assert_eq!(snap_lineage_len(&snap), l3);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
