#![cfg(feature = "failpoints")]

//! R29-10: End-to-end standalone `hbllm-node` binary SIGABRT crash recovery test
//! across the integrated production turn path (failpoints disabled in default builds).

use std::process::Command;

#[test]
fn r29_10_standalone_node_sigabrt_after_commit_recovers_exact_receipt() {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let dir = std::env::temp_dir().join(format!("hbllm_r29_10_node_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("node.snap");
    let marker = dir.join("crash_marker.txt");

    // Child aborts inside real `hbllm-node` AFTER durable commit, BEFORE returning response!
    let out = Command::new(bin)
        .args([
            "turn",
            snap.to_str().unwrap(),
            "r29-k1",
            "දොර අරින්න",
            "door:r29",
        ])
        .env("HBLLM_NODE_TEST_ABORT_AFTER_COMMIT_MARKER", &marker)
        .output()
        .expect("spawn hbllm-node");
    assert!(!out.status.success());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(out.status.signal(), Some(6), "expected SIGABRT");
    }
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap(),
        "MARKER:NODE_TURN_COMMITTED"
    );

    // Restart clean `hbllm-node` with identical request -> replays exact committed turn!
    let r1 = Command::new(bin)
        .args([
            "turn",
            snap.to_str().unwrap(),
            "r29-k1",
            "දොර අරින්න",
            "door:r29",
        ])
        .output()
        .expect("restart hbllm-node");
    assert!(
        r1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let j1: serde_json::Value = serde_json::from_slice(&r1.stdout).unwrap();
    assert_eq!(j1["receipt"]["turn"]["replayed"], true);
    assert_eq!(j1["receipt"]["turn"]["retrieved_node_count"], 1);
    assert_eq!(j1["receipt"]["turn"]["sensor_recorded"], false);
    assert!(j1["receipt"]["snn_spike_count"].is_null());
    assert!(j1["receipt"]["fuzzy_combined_grade"].is_null());
    assert_eq!(j1["durable"], true);

    // Second clean replay keeps revision & node count identical.
    let r2 = Command::new(bin)
        .args([
            "turn",
            snap.to_str().unwrap(),
            "r29-k1",
            "දොර අරින්න",
            "door:r29",
        ])
        .output()
        .expect("second restart hbllm-node");
    assert!(r2.status.success());
    let j2: serde_json::Value = serde_json::from_slice(&r2.stdout).unwrap();
    assert_eq!(
        j2["receipt"]["integrated_digest"],
        j1["receipt"]["integrated_digest"]
    );
    assert_eq!(
        j2["receipt"]["turn"]["revision_after"],
        j1["receipt"]["turn"]["revision_after"]
    );

    let _ = std::fs::remove_dir_all(&dir);
}
