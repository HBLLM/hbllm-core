//! Baseline & post-optimization benchmark for 2,000-episode `ExperienceMemory` snapshot,
//! batch ingest, template induction, and retrieval latency (`#[ignore]` so CI stays fast).

use std::collections::BTreeSet;
use std::fs;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{EpisodeRecordInput, ExperienceMemory};
use hbllm_node::learning_api::handle_train_batch;
use hbllm_node::server::NodeServerState;
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, SessionKey};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn make_state(
    label: &str,
) -> (
    std::path::PathBuf,
    Arc<NodeServerState>,
    hbllm_node::VerifiedGrant,
) {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_2k_bench_{label}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let mut auth = AuthService::new("0123456789abcdef0123456789abcdef");
    let claims = AuthClaims {
        token_id: "tok_bench".into(),
        key: SessionKey {
            tenant_id: "t_bench".into(),
            workspace_id: "ws_bench".into(),
            principal_id: "alice".into(),
        },
        is_admin: false,
        scopes: [
            "state.read",
            "state.write",
            "learning.write",
            "kb.read",
            "kb.write",
            "turn.execute",
        ]
        .into_iter()
        .map(String::from)
        .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 600_000,
        issued_epoch: 0,
    };
    let tok = auth.mint_bearer_hs256(&claims).unwrap();
    let grant = auth.verify_bearer_grant(&tok, now_ms()).unwrap();
    let _ = &mut auth;
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    (dir, state, grant)
}

#[test]
#[ignore]
fn bench_2000_episode_snapshot_and_retrieval() {
    let (dir, state, grant) = make_state("2k");
    let topics = [
        "wifi",
        "breakfast",
        "pool",
        "taxi",
        "checkout",
        "suite",
        "spa",
        "parking",
        "laundry",
        "keycard",
    ];
    let t_ingest = Instant::now();
    for batch_idx in 0..4 {
        let mut eps = Vec::with_capacity(500);
        for i in 0..500 {
            let idx = batch_idx * 500 + i;
            let topic = topics[idx % topics.len()];
            eps.push(serde_json::json!({
                "episode_id": format!("ep_{idx:04}"),
                "language_tag": "en",
                "utterance": format!("question about {topic} policy item {idx} for guest stay"),
                "verified_response": format!("Answer for {topic} variant {}", idx % 25),
                "source_kind": "human_agent",
                "reward": 1.0,
            }));
        }
        let r = handle_train_batch(
            &state,
            &grant,
            &serde_json::json!({
                "episodes": eps,
                "consolidate": batch_idx == 3,
                "mirror_graph_nodes": true,
            }),
        );
        assert_eq!(r.code, 200, "batch {batch_idx} failed: {}", r.body);
        eprintln!(
            "batch {batch_idx} done at {:.1}ms",
            t_ingest.elapsed().as_secs_f64() * 1000.0
        );
    }
    let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

    let port = state.open_workspace_for_grant(&grant).unwrap();
    let snap_files: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("snap"))
        .collect();
    let snap_bytes: u64 = snap_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();

    let t_read_ops = Instant::now();
    let ops = port.read_operational().unwrap();
    let read_ops_ms = t_read_ops.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(ops.experience_memory.episodes.len(), 2000);

    let t_ser = Instant::now();
    let ops_json = serde_json::to_vec(&ops).unwrap();
    let ser_ms = t_ser.elapsed().as_secs_f64() * 1000.0;
    let ops_bytes = ops_json.len();

    let t_de = Instant::now();
    let _: hbllm_node::WorkspaceOperationalState = serde_json::from_slice(&ops_json).unwrap();
    let de_ms = t_de.elapsed().as_secs_f64() * 1000.0;

    let mut query_lat_ms = Vec::with_capacity(50);
    for i in 0..50 {
        let topic = topics[i % topics.len()];
        let q = format!("what about the {topic} policy item {}?", i * 37);
        let tq = Instant::now();
        let _ = ops
            .experience_memory
            .retrieve_best_response_checked(&q, 0.35, Some("en"));
        query_lat_ms.push(tq.elapsed().as_secs_f64() * 1000.0);
    }
    query_lat_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = query_lat_ms[query_lat_ms.len() / 2];
    let p95 = query_lat_ms[(query_lat_ms.len() * 95) / 100];

    let mut mem = ExperienceMemory::new();
    for idx in 0..2000 {
        let topic = topics[idx % topics.len()];
        mem.record_episode_input(EpisodeRecordInput {
            episode_id: &format!("m_{idx:04}"),
            language_tag: "en",
            utterance: &format!("question about {topic} policy item {idx} for guest stay"),
            verified_response: &format!("Answer for {topic} variant {}", idx % 25),
            source_kind: "human_agent",
            reward: 1.0,
            revision: idx as u64,
        })
        .unwrap();
    }
    let t_ind = Instant::now();
    let induced = mem.induce_variable_templates(2);
    let induce_ms = t_ind.elapsed().as_secs_f64() * 1000.0;

    // Also measure single operational mutation (equivalent to 1 chat turn persist!).
    drop(port);
    let mut port2 = state.open_workspace_for_grant(&grant).unwrap();
    let t_mut = Instant::now();
    port2
        .mutate_operational(|o| {
            o.consolidation_runs = o.consolidation_runs.saturating_add(1);
            Ok(())
        })
        .unwrap();
    let single_mut_ms = t_mut.elapsed().as_secs_f64() * 1000.0;

    // Reopen fresh node state (cold restart load).
    drop(port2);
    drop(state);
    let t_reopen = Instant::now();
    let auth2 = AuthService::new("0123456789abcdef0123456789abcdef");
    let tok2 = auth2
        .mint_bearer_hs256(&AuthClaims {
            token_id: "tok_bench_2".into(),
            key: SessionKey {
                tenant_id: "t_bench".into(),
                workspace_id: "ws_bench".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: [
                "state.read",
                "state.write",
                "learning.write",
                "kb.read",
                "kb.write",
                "turn.execute",
            ]
            .into_iter()
            .map(String::from)
            .collect::<BTreeSet<_>>(),
            expires_at_ms: now_ms() + 600_000,
            issued_epoch: 0,
        })
        .unwrap();
    let grant2 = auth2.verify_bearer_grant(&tok2, now_ms()).unwrap();
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state2 = Arc::new(NodeServerState::new(auth2, docs2, dir.clone()));
    let _p3 = state2.open_workspace_for_grant(&grant2).unwrap();
    let reopen_ms = t_reopen.elapsed().as_secs_f64() * 1000.0;

    println!(
        "BENCH_2000={}",
        serde_json::json!({
            "ingest_4x500_ms": ingest_ms,
            "snap_file_bytes": snap_bytes,
            "ops_ext_json_bytes": ops_bytes,
            "read_ops_ms": read_ops_ms,
            "ops_ser_ms": ser_ms,
            "ops_de_ms": de_ms,
            "single_mut_commit_ms": single_mut_ms,
            "cold_reopen_ms": reopen_ms,
            "induce_ms": induce_ms,
            "induced_templates": induced.len(),
            "retrieval_p50_ms": p50,
            "retrieval_p95_ms": p95,
        })
    );
    let _ = fs::remove_dir_all(&dir);
}
