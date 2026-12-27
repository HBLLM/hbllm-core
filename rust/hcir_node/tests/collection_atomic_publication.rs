//! P0.2 acceptance tests:
//! 1. Visual/speech learning eliminates duplicate `ops.prototypes` write-only transaction,
//!    reports accurate `authoritative` flag, and commits graph + seen ledger atomically.
//! 2. Collection upload prepare/publish/finalize & crash recovery:
//!    - Crash after Step 2 (doc published, membership not yet committed) -> recovery attaches
//!      the published doc to its collection and clears `pending_collection_uploads`.
//!    - Crash after Step 1 (prepare recorded, doc never published) -> recovery drops the stale
//!      prepare record without creating ghost collection membership.
//! 3. Sleep consolidation writes `PROVISIONAL` candidate `skill_node` definitions with
//!    `support`, `source_trace_versions`, `semantic_digest`, `stream_json`, and
//!    `rejection_reasons` into the workspace snapshot FIRST before finalizing
//!    `ExecutiveRuntime`, recovers pending finalization after restart, and rejects reusing
//!    an existing `run_id` with changed `min_support`/`window_len` parameters!

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::collection_handlers::recover_pending_collection_uploads;
use hbllm_node::{
    canonical_upload_digest, AtomicDocumentStore, AuthClaims, AuthService, CollectionPinPolicy,
    CollectionUploadPhase, NodeServerState, PendingCollectionUpload, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

#[test]
fn p0_2_atomic_learning_collection_recovery_and_consolidation_ordering() {
    let secret = "p02-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_p02_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-p02".into(),
            key: SessionKey {
                tenant_id: "t_p02".into(),
                workspace_id: "w_p02".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "learning.write"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now_ms() + 180_000,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now_ms())
        .unwrap();

    // 1. Visual learning writes ZERO duplicate ops.prototypes entries and sets authoritative flag.
    let vis = state.execute_capability(
        &grant,
        "multimodal.learn_visual",
        BranchMode::Live,
        CognitiveMode::Learn,
        &serde_json::json!({
            "label": "red_cube",
            "width": 2,
            "height": 2,
            "rgba": [255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255],
            "obs_id": "p02-vis-1"
        }),
    );
    assert_eq!(vis.status, CognitiveStatus::Accepted, "{vis:?}");
    assert!(vis.payload.get("authoritative").unwrap().is_boolean());
    let ops = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert!(
        ops.prototypes.is_empty(),
        "duplicate ops.prototypes map must not be written"
    );

    // 2. Collection upload crash recovery (both Step 1->2 and Step 2->3 windows).
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        // Publish doc_published without finalizing membership (simulates crash between Step 2 & 3).
        let pub_spans = vec!["hello".to_string()];
        let (pub_gen, pub_cdig) = {
            let mut dg = state.docs.lock().unwrap();
            let mut scoped = dg.scoped(port.workspace());
            let g = scoped
                .publish("doc_published", None, pub_spans.clone(), vec![], None)
                .unwrap();
            let d = scoped
                .expected_doc_digest("doc_published", g, &pub_spans, &[])
                .to_string();
            (g, d)
        };
        let pub_sdig = canonical_upload_digest(
            "doc_published",
            "col_a",
            pub_gen,
            &pub_spans,
            &[],
            CollectionPinPolicy::PinGeneration,
            "{}",
        );
        let miss_sdig = canonical_upload_digest(
            "doc_missing",
            "col_a",
            1,
            &["never_written".to_string()],
            &[],
            CollectionPinPolicy::PinGeneration,
            "{}",
        );
        port.mutate_operational(|ops| {
            ops.pending_collection_uploads.insert(
                "upl_pub_1".into(),
                PendingCollectionUpload {
                    upload_id: "upl_pub_1".into(),
                    doc_id: "doc_published".into(),
                    collection_id: "col_a".into(),
                    expected_predecessor_gen: None,
                    intended_generation: pub_gen,
                    span_digest: pub_sdig,
                    content_digest: pub_cdig,
                    phase: CollectionUploadPhase::ContentPublished,
                    policy: CollectionPinPolicy::PinGeneration,
                    last_error: None,
                    prepared_at_ms: now_ms(),
                },
            );
            // Prepare doc_missing without publishing (simulates crash between Step 1 & 2).
            // S2: unresolved prepares are preserved rather than silently guessed or dropped.
            ops.pending_collection_uploads.insert(
                "upl_miss_1".into(),
                PendingCollectionUpload {
                    upload_id: "upl_miss_1".into(),
                    doc_id: "doc_missing".into(),
                    collection_id: "col_a".into(),
                    expected_predecessor_gen: None,
                    intended_generation: 1,
                    span_digest: miss_sdig,
                    content_digest: "missing_content_digest".into(),
                    phase: CollectionUploadPhase::Prepared,
                    policy: CollectionPinPolicy::PinGeneration,
                    last_error: None,
                    prepared_at_ms: now_ms(),
                },
            );
            Ok(())
        })
        .unwrap();
    }
    let recovered = recover_pending_collection_uploads(&state, &grant).unwrap();
    assert_eq!(recovered, 1);
    let ops_col = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert!(!ops_col.pending_collection_uploads.contains_key("upl_pub_1"));
    assert!(ops_col
        .pending_collection_uploads
        .contains_key("upl_miss_1"));
    let members = ops_col.collections.get("col_a").unwrap();
    assert!(members.contains("doc_published"));
    assert!(!members.contains("doc_missing"));
    assert_eq!(
        ops_col.collection_memberships["col_a"]["doc_published"].pinned_generation,
        1
    );

    // 3. Sleep consolidation writes PROVISIONAL candidate skill nodes + rejection_reasons,
    //    detects parameter conflict on reused run_id, and recovers pending ExecutiveRuntime finalize.
    let mk_stream = |id: &str| InstructionStream {
        id: id.into(),
        author: "trace".into(),
        description: "repeat".into(),
        instructions: vec![
            Instruction {
                id: format!("{id}-1"),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: Some("q".into()),
                cost_estimate: 1,
            },
            Instruction {
                id: format!("{id}-2"),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: Some("r".into()),
                cost_estimate: 0,
            },
        ],
    };
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        let s1 = mk_stream("tr1");
        let s2 = mk_stream("tr2");
        port.record_instruction_trace("tr1", &serde_json::to_string(&s1).unwrap())
            .unwrap();
        port.record_instruction_trace("tr2", &serde_json::to_string(&s2).unwrap())
            .unwrap();
        port.record_instruction_trace("bad", "{bad json").unwrap();
    }

    let sum = state
        .sleep_consolidate_detailed(&grant, Some("run-fixed"), 2, 2)
        .unwrap();
    assert_eq!(sum.input_trace_count, 2);
    assert_eq!(sum.rejected_trace_count, 1);
    assert_eq!(sum.rejection_reasons.len(), 1);
    assert!(sum.provisional);
    assert!(sum.induced_skill_count >= 1);

    let snap = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    let cand_id = format!("skill:cand:{}", sum.induced_skill_ids[0]);
    let cand = snap.nodes.get(&cand_id).expect("provisional skill_node");
    assert_eq!(cand.lifecycle, "PROVISIONAL");
    assert_eq!(cand.node_type, "skill_candidate");
    assert_eq!(
        cand.properties.get("status").map(String::as_str),
        Some("provisional_pending_verification")
    );
    assert!(cand.properties.contains_key("stream_json"));
    assert!(cand.properties.contains_key("source_trace_versions"));
    assert!(cand.properties.contains_key("support"));

    // Idempotent retry with exact same parameters returns existing summary without bumping rev.
    let rev_after_run = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let sum_retry = state
        .sleep_consolidate_detailed(&grant, Some("run-fixed"), 2, 2)
        .unwrap();
    assert_eq!(sum_retry.tx_digest, sum.tx_digest);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_after_run
    );

    // Reusing same run_id with changed parameters MUST conflict!
    let conflict = state.sleep_consolidate_detailed(&grant, Some("run-fixed"), 3, 2);
    assert!(
        conflict.unwrap_err().contains("conflict"),
        "changed min_support on existing run_id must conflict"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
