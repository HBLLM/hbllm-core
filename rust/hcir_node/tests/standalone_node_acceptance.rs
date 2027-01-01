//! M5/R4 standalone zero-Python `hbllm-node` integration tests (`R27-16`..`R27-18`).

use std::path::PathBuf;
use std::process::Command;

#[test]
fn r27_16_17_18_standalone_node_replay_recovery_and_no_fabricated_inputs() {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let dir = std::env::temp_dir().join(format!("hbllm_m5_node_s27_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("node.snap");

    // 1. Health check reports pure-rust, python_required=false, llm_dependency=none.
    let health = Command::new(bin).arg("health").output().unwrap();
    assert!(health.status.success());
    let hj: serde_json::Value = serde_json::from_slice(&health.stdout).unwrap();
    assert_eq!(hj["runtime"], "pure-rust");
    assert_eq!(hj["python_required"], false);
    assert_eq!(hj["llm_dependency"], "none");

    // 2. Validate real core_priors.hcir seed bundle from self-contained rust/assets/.
    let seed = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../assets/seed/core_priors.hcir");
    let sv = Command::new(bin)
        .args(["validate-seed", seed.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        sv.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&sv.stderr)
    );

    // 3. R27-18: Plain turn has NO fabricated SNN/fuzzy/sensor/actuator observations!
    let t1 = Command::new(bin)
        .args(["turn", snap.to_str().unwrap(), "k1", "දොර අරින්න", "door:1"])
        .output()
        .unwrap();
    assert!(
        t1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&t1.stderr)
    );
    let j1: serde_json::Value = serde_json::from_slice(&t1.stdout).unwrap();
    assert_eq!(j1["receipt"]["turn"]["meaning"]["language_tag"], "si");
    assert_eq!(j1["receipt"]["turn"]["sensor_recorded"], false);
    assert_eq!(j1["receipt"]["turn"]["action_status"], "none");
    assert!(j1["receipt"]["snn_spike_count"].is_null());
    assert!(j1["receipt"]["fuzzy_combined_grade"].is_null());
    assert_eq!(j1["receipt"]["turn"]["retrieved_node_count"], 1);
    assert_eq!(j1["receipt"]["turn"]["replayed"], false);
    assert!(snap.exists());

    // 4. R27-16: Cold-restart with SAME idempotency key replays durably with zero mutation!
    let t1_replay = Command::new(bin)
        .args(["turn", snap.to_str().unwrap(), "k1", "දොර අරින්න", "door:1"])
        .output()
        .unwrap();
    assert!(
        t1_replay.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&t1_replay.stderr)
    );
    let jr: serde_json::Value = serde_json::from_slice(&t1_replay.stdout).unwrap();
    assert_eq!(jr["receipt"]["turn"]["replayed"], true);
    assert_eq!(
        jr["receipt"]["turn"]["receipt_digest"],
        j1["receipt"]["turn"]["receipt_digest"]
    );
    assert_eq!(jr["durable"], true);

    // Second distinct turn sees both nodes.
    let t2 = Command::new(bin)
        .args(["turn", snap.to_str().unwrap(), "k2", "Open door", "door:2"])
        .output()
        .unwrap();
    assert!(
        t2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&t2.stderr)
    );
    let j2: serde_json::Value = serde_json::from_slice(&t2.stdout).unwrap();
    assert_eq!(j2["receipt"]["turn"]["retrieved_node_count"], 2);

    // 5. Invalid structured turn JSON rejected cleanly.
    let bad_req = dir.join("bad.json");
    std::fs::write(&bad_req, "{not-json").unwrap();
    let bad = Command::new(bin)
        .args([
            "turn-json",
            snap.to_str().unwrap(),
            bad_req.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    // 6. R27-17: Missing snapshot with unresolved `.hcir_meta` recovery record fails closed!
    let miss_snap = dir.join("missing.snap");
    let meta = dir.join(".hcir_meta");
    std::fs::create_dir_all(&meta).unwrap();
    // Derive exact storage key by creating a temporary recovery file via hbllm_hcir_kernel.
    let h_rec = hbllm_hcir_kernel::Host::new();
    h_rec
        .set_access("default", "main", "operator", true)
        .unwrap();
    let (rt_rec, _) = hbllm_hcir_kernel::WorkspaceRuntime::open_or_init(
        h_rec.clone(),
        "default",
        "main",
        "operator",
        &miss_snap,
        vec![],
        &std::collections::BTreeSet::new(),
    )
    .unwrap();
    let rec_path = hbllm_hcir_kernel::store::recovery_record_path(&miss_snap).unwrap();
    // Write a valid-schema unresolved Prepared recovery record with no snapshot file!
    let rec_json = serde_json::json!({
        "version": 2,
        "operation_id": "op-missing-1",
        "partition": {
            "tenant_id": "default",
            "workspace_id": "main",
            "principal_id": "operator"
        },
        "storage_key": rec_path.file_name().unwrap().to_str().unwrap().trim_end_matches(".recovery.json"),
        "operation": "save_candidate",
        "phase": "prepared",
        "is_initial_create": true,
        "staged_file_name": null,
        "completed_outcome": null,
        "previous_revision": null,
        "previous_digest": null,
        "candidate_revision": 1,
        "candidate_digest": "deadbeef",
        "base_revision": 0
    });
    std::fs::write(&rec_path, serde_json::to_vec(&rec_json).unwrap()).unwrap();
    let _ = rt_rec.workspace();
    let blocked = Command::new(bin)
        .args(["turn", miss_snap.to_str().unwrap(), "k3", "hi"])
        .output()
        .unwrap();
    assert!(
        !blocked.status.success(),
        "hbllm-node must fail closed on missing snapshot with unresolved recovery record"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
