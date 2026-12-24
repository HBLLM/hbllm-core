//! M5/R4 standalone zero-Python `hbllm-node` integration test:
//! status, diagnostics, seed validation, durable multilingual turn, and cold-restart reload.

use std::path::PathBuf;
use std::process::Command;

#[test]
fn standalone_hbllm_node_boots_validates_commits_and_reloads_without_python() {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let dir = std::env::temp_dir().join(format!("hbllm_m5_node_{}", std::process::id()));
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

    // 2. Validate real core_priors.hcir seed bundle.
    let seed =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../hbllm/hcir/seed/core_priors.hcir");
    let sv = Command::new(bin)
        .args(["validate-seed", seed.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        sv.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&sv.stderr)
    );

    // 3. First durable Sinhala turn persists memory node "door:1".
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
    assert_eq!(j1["receipt"]["turn"]["action_status"], "denied");
    assert_eq!(j1["receipt"]["turn"]["retrieved_node_count"], 1);
    assert!(snap.exists());

    // 4. Cold-restart second turn reloads persisted snapshot and sees BOTH nodes!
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

    let _ = std::fs::remove_dir_all(&dir);
}
