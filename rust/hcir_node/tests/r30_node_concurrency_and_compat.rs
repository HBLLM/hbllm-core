//! Session 30 (`R30-02`, `R30-07`): Standalone `hbllm-node` multi-process concurrency
//! and historical Session 28 integrated replay tests.

use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_hbllm-node")
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s30_node_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn r30_node_concurrent_same_key_and_s28_historical_replay() {
    let dir = fresh_dir("conc_compat");

    // 1. Two independent hbllm-node OS processes with identical key & payload:
    // both succeed, exact 1 commit + 1 replay, identical receipt_digest, rev == 1!
    let snap = dir.join("node_conc.snap");
    let p1 = Command::new(bin())
        .args([
            "turn",
            snap.to_str().unwrap(),
            "nk1",
            "hello world",
            "mem:n1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let p2 = Command::new(bin())
        .args([
            "turn",
            snap.to_str().unwrap(),
            "nk1",
            "hello world",
            "mem:n1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let o1 = p1.wait_with_output().unwrap();
    let o2 = p2.wait_with_output().unwrap();
    assert!(
        o1.status.success(),
        "p1 failed: {}",
        String::from_utf8_lossy(&o1.stderr)
    );
    assert!(
        o2.status.success(),
        "p2 failed: {}",
        String::from_utf8_lossy(&o2.stderr)
    );
    let j1: serde_json::Value = serde_json::from_slice(&o1.stdout).unwrap();
    let j2: serde_json::Value = serde_json::from_slice(&o2.stdout).unwrap();
    let r1 = j1["receipt"]["turn"]["replayed"].as_bool().unwrap();
    let r2 = j2["receipt"]["turn"]["replayed"].as_bool().unwrap();
    assert_eq!(usize::from(r1) + usize::from(r2), 1);
    assert_eq!(
        j1["receipt"]["integrated_digest"],
        j2["receipt"]["integrated_digest"]
    );
    assert_eq!(j1["receipt"]["turn"]["revision_after"], 1);
    assert_eq!(j2["receipt"]["turn"]["revision_after"], 1);

    // 2. Standalone hbllm-node opens genuine Session 28 `s28_integrated_turn.snap`
    // and replays `s28-int-1` directly via `turn-json`!
    let s28_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("hcir_kernel/tests/fixtures/s28_integrated_turn.snap");
    let s28_dst = dir.join("s28_node.snap");
    std::fs::copy(&s28_src, &s28_dst).unwrap();
    let req_path = dir.join("req.json");
    let req_json = serde_json::json!({
        "idempotency_key": "s28-int-1",
        "text_query": "sense heat",
        "language_tag": "en",
        "sensor": null,
        "memory_update": {
            "node_id": "mem:s28_i1",
            "label": "heat-high"
        },
        "requested_actuator": null,
        "snn_stimulus": [1.5, 0.2],
        "fuzzy_grades": [0.8, 0.5],
        "tnorm": "product",
        "hedge": "somewhat",
        "plan_steps": [],
        "plan_budget_limit": 0,
        "policy_version": "p1",
        "knowledge_version": "k1"
    });
    std::fs::write(&req_path, serde_json::to_vec(&req_json).unwrap()).unwrap();
    // Default identity (`default/main/operator`) MUST be denied on foreign S28 snapshot!
    let denied = Command::new(bin())
        .args([
            "turn-json",
            s28_dst.to_str().unwrap(),
            req_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("Denied"));

    // Authorized identity (`t1/w1/alice`) replays genuine S28 integrated turn cleanly!
    let out = Command::new(bin())
        .args([
            "turn-json",
            s28_dst.to_str().unwrap(),
            req_path.to_str().unwrap(),
        ])
        .env("HBLLM_TENANT_ID", "t1")
        .env("HBLLM_WORKSPACE_ID", "w1")
        .env("HBLLM_PRINCIPAL_ID", "alice")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "s28 node replay failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["receipt"]["turn"]["replayed"], true);
    assert_eq!(j["receipt"]["turn"]["revision_after"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}
