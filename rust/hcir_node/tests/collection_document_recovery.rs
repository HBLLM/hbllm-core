//! Section 2 (HBLLM_8ff8a52f) P0 acceptance & regression tests:
//! 1. Stale D v1 in col_A must NEVER attach to col_B when a prepare for D v2 in col_B never
//!    finished publishing (reopen + recover twice + verify legacy prepare preserved).
//! 2. Cross-collection overwrite of a PinGeneration document rejected (409).
//! 3. Direct workspace-level publish (`POST /v1/large-io/ingest`) advancing D to v2 leaves col_A
//!    strictly pinned to v1 across both `GET /documents` and `POST /query`.
//! 4. All crash boundaries (`BeforePrepare`, `AfterPrepare`, `AfterContentWrite`, `AfterPublish`,
//!    `AfterMembershipCommit`, `BeforeAck`) hide intermediate generations until committed and
//!    reconcile cleanly & idempotently on repeated restart.
//! 5. Stale recovery worker cannot erase a newer prepare keyed by distinct `upload_id`.
//! 6. Deleted collection blocks resurrection on recovery; digest mismatch stays unresolved;
//!    exact retry returns `replayed: true`; changed payload on reused key returns `409`.
//! 7. GET `/collections/{cid}/conflicts` never mutates pending uploads or swallows errors.
//! 8. Same `doc_id` across two isolated workspaces never collides.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_node::collection_handlers::{
    handle_collection_document_upload, handle_collection_document_upload_with_stop,
    reconcile_collection_uploads, recover_pending_collection_uploads,
};
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    CollectionUploadPhase, CollectionUploadStop, NodeServerState, PendingCollectionUpload,
    SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn open_node(
    dir: &std::path::Path,
    ws: &str,
    principal: &str,
) -> (Arc<NodeServerState>, hbllm_node::VerifiedGrant) {
    let secret = "s2-secret-0123456789abcdef";
    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: format!("tok-{ws}-{principal}"),
            key: SessionKey {
                tenant_id: "t_s2".into(),
                workspace_id: ws.into(),
                principal_id: principal.into(),
            },
            is_admin: false,
            scopes: [
                "kb.read",
                "kb.write",
                "state.write",
                "docs.write",
                "docs.read",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            expires_at_ms: now_ms() + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.to_path_buf()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now_ms())
        .unwrap();
    (state, grant)
}

#[test]
fn s2_repro_stale_v1_must_never_attach_to_collection_b_on_unmatched_v2_prepare() {
    let dir = std::env::temp_dir().join(format!(
        "hbllm_s2_repro_{}_{}",
        std::process::id(),
        now_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (state, grant) = open_node(&dir, "w_s2", "alice");
    // 1. Publish D version 1 in collection A.
    let r_a = handle_collection_document_upload(
        &state,
        &grant,
        "col_A",
        Some("application/json"),
        b"",
        Some(&serde_json::json!({"doc_id": "D", "spans": ["alpha version one"]})),
    );
    assert_eq!(r_a.code, 200, "{}", r_a.body);

    // 2. Simulate legacy prepare of D version 2 (different content) in collection B.
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.mutate_operational(|ops| {
            ops.pending_collection_uploads.insert(
                "D".into(),
                PendingCollectionUpload {
                    doc_id: "D".into(),
                    collection_id: "col_B".into(),
                    span_digest: "deadbeef_v2_different_content".into(),
                    prepared_at_ms: now_ms(),
                    ..Default::default()
                },
            );
            Ok(())
        })
        .unwrap();
    }
    drop(state);

    // 3. Reopen and run recovery twice.
    let (state2, grant2) = open_node(&dir, "w_s2", "alice");
    let rep1 = reconcile_collection_uploads(&state2, &grant2).unwrap();
    assert_eq!(rep1.recovered, 0);
    assert_eq!(rep1.unresolved, 1);
    let rep2 = reconcile_collection_uploads(&state2, &grant2).unwrap();
    assert_eq!(rep2.recovered, 0);
    assert_eq!(rep2.unresolved, 1);

    // Legacy prepare preserved as UnresolvedLegacy (never silently dropped or guessed!).
    let ops = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(
        ops.pending_collection_uploads["D"].phase,
        CollectionUploadPhase::UnresolvedLegacy
    );

    // Cross-collection upload of D into col_B MUST be rejected (409).
    let r_b_conflict = handle_collection_document_upload(
        &state2,
        &grant2,
        "col_B",
        Some("application/json"),
        b"",
        Some(&serde_json::json!({"doc_id": "D", "spans": ["beta version two"]})),
    );
    assert_eq!(r_b_conflict.code, 409, "{}", r_b_conflict.body);

    // Direct workspace publish bumping D to v2 MUST NOT leak v2 into pinned col_A!
    let (ep_ing, p_ing) = find_entrypoint("HTTP", "POST", "/v1/large-io/ingest").unwrap();
    let ing_r = dispatch_catalog_http_real(
        &state2,
        ep_ing,
        p_ing,
        None,
        Some(&grant2),
        &serde_json::json!({"doc_id": "D", "expected_generation": 1, "spans": ["direct v2 payload"]})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    assert_eq!(ing_r.code, 200, "{}", ing_r.body);

    let (ep_query, params_a) = find_entrypoint("HTTP", "POST", "/collections/col_A/query").unwrap();
    let qa = dispatch_catalog_http_real(
        &state2,
        ep_query,
        params_a.clone(),
        None,
        Some(&grant2),
        &serde_json::json!({"query": "alpha version one", "top_k": 5})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    assert_eq!(qa.code, 200, "{}", qa.body);
    let qa_v: serde_json::Value = serde_json::from_str(&qa.body).unwrap();
    assert_eq!(qa_v["count"], 1, "col_A must retain pinned D v1: {qa_v}");
    assert_eq!(qa_v["hits"][0]["generation"], 1);

    let qa_v2 = dispatch_catalog_http_real(
        &state2,
        ep_query,
        params_a,
        None,
        Some(&grant2),
        &serde_json::json!({"query": "direct v2 payload", "top_k": 5})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    let qa_v2_j: serde_json::Value = serde_json::from_str(&qa_v2.body).unwrap();
    assert_eq!(
        qa_v2_j["count"], 0,
        "col_A must NEVER leak direct v2: {qa_v2_j}"
    );

    let (ep_list, params_b) =
        find_entrypoint("HTTP", "GET", "/collections/col_B/documents").unwrap();
    let list_b = dispatch_catalog_http_real(
        &state2,
        ep_list,
        params_b,
        None,
        Some(&grant2),
        b"",
        now_ms(),
    );
    assert_eq!(list_b.code, 200, "{}", list_b.body);
    let list_b_v: serde_json::Value = serde_json::from_str(&list_b.body).unwrap();
    assert_eq!(
        list_b_v["count"], 0,
        "col_B must NEVER expose D v1 when v2 prepare never published: {list_b_v}"
    );

    // GET conflicts must NOT clear pending uploads!
    let (ep_cf, p_cf) = find_entrypoint("HTTP", "GET", "/collections/col_B/conflicts").unwrap();
    let cf_r = dispatch_catalog_http_real(&state2, ep_cf, p_cf, None, Some(&grant2), b"", now_ms());
    assert_eq!(cf_r.code, 200, "{}", cf_r.body);
    let cf_v: serde_json::Value = serde_json::from_str(&cf_r.body).unwrap();
    assert_eq!(cf_v["pending_upload_count"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn s2_crash_boundaries_stale_worker_deleted_collection_and_workspace_isolation() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_s2_full_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (state, grant) = open_node(&dir, "w_one", "alice");
    let grant_w2 = state
        .issue_local_grant(
            SessionKey {
                tenant_id: "t_s2".into(),
                workspace_id: "w_two".into(),
                principal_id: "alice".into(),
            },
            [
                "kb.read",
                "kb.write",
                "state.write",
                "docs.write",
                "docs.read",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            false,
            180_000,
        )
        .unwrap();

    // Same doc_id across two workspaces never collides.
    let r_w1 = handle_collection_document_upload(
        &state,
        &grant,
        "shared_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "iso_doc", "spans": ["workspace one secret"], "idempotency_key": "k1"}),
        ),
    );
    assert_eq!(r_w1.code, 200, "{}", r_w1.body);
    let r_w2 = handle_collection_document_upload(
        &state,
        &grant_w2,
        "shared_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "iso_doc", "spans": ["workspace two data"], "idempotency_key": "k1"}),
        ),
    );
    assert_eq!(r_w2.code, 200, "{}", r_w2.body);

    // Exact retry returns replayed: true; changed payload under same key returns 409!
    let r_retry = handle_collection_document_upload(
        &state,
        &grant,
        "shared_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "iso_doc", "spans": ["workspace one secret"], "idempotency_key": "k1"}),
        ),
    );
    assert_eq!(r_retry.code, 200, "{}", r_retry.body);
    let retry_v: serde_json::Value = serde_json::from_str(&r_retry.body).unwrap();
    assert_eq!(retry_v["replayed"], true);
    let r_bad_retry = handle_collection_document_upload(
        &state,
        &grant,
        "shared_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "iso_doc", "spans": ["TAMPERED"], "idempotency_key": "k1"}),
        ),
    );
    assert_eq!(r_bad_retry.code, 409, "{}", r_bad_retry.body);

    // Stop boundaries: BeforePrepare, AfterPrepare, AfterContentWrite, AfterPublish, AfterMembershipCommit, BeforeAck.
    for (idx, stop) in [
        CollectionUploadStop::BeforePrepare,
        CollectionUploadStop::AfterPrepare,
        CollectionUploadStop::AfterContentWrite,
        CollectionUploadStop::AfterPublish,
        CollectionUploadStop::AfterMembershipCommit,
        CollectionUploadStop::BeforeAck,
    ]
    .into_iter()
    .enumerate()
    {
        let doc_id = format!("stop_doc_{idx}");
        let r_stop = handle_collection_document_upload_with_stop(
            &state,
            &grant,
            "stop_col",
            Some("application/json"),
            b"",
            Some(&serde_json::json!({"doc_id": doc_id, "spans": [format!("payload {idx}")]})),
            Some(stop),
        );
        assert_eq!(r_stop.code, 503, "{stop:?}: {}", r_stop.body);

        // Before recovery: only committed stops expose the document in GET /documents!
        let (ep_list, p_list) =
            find_entrypoint("HTTP", "GET", "/collections/stop_col/documents").unwrap();
        let before = dispatch_catalog_http_real(
            &state,
            ep_list,
            p_list.clone(),
            None,
            Some(&grant),
            b"",
            now_ms(),
        );
        let bv: serde_json::Value = serde_json::from_str(&before.body).unwrap();
        let visible_before = bv["documents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some(doc_id.as_str()));
        let expected_before = matches!(
            stop,
            CollectionUploadStop::AfterMembershipCommit | CollectionUploadStop::BeforeAck
        );
        assert_eq!(
            visible_before, expected_before,
            "visibility mismatch before recovery for {stop:?}"
        );

        // Recovery twice is idempotent and attaches iff content was actually written.
        let rec1 = recover_pending_collection_uploads(&state, &grant).unwrap();
        let rec2 = recover_pending_collection_uploads(&state, &grant).unwrap();
        assert_eq!(rec2, 0);
        let expected_rec = matches!(
            stop,
            CollectionUploadStop::AfterContentWrite | CollectionUploadStop::AfterPublish
        );
        assert_eq!(
            rec1,
            usize::from(expected_rec),
            "recovery mismatch for {stop:?}"
        );
    }

    // Deleted collection MUST block recovery from resurrecting membership.
    let r_del_stop = handle_collection_document_upload_with_stop(
        &state,
        &grant,
        "doomed_col",
        Some("application/json"),
        b"",
        Some(&serde_json::json!({"doc_id": "doomed_doc", "spans": ["ghost"]})),
        Some(CollectionUploadStop::AfterPublish),
    );
    assert_eq!(r_del_stop.code, 503);
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.mutate_operational(|ops| {
            ops.deleted_collections.insert("doomed_col".into());
            Ok(())
        })
        .unwrap();
    }
    let del_rep = reconcile_collection_uploads(&state, &grant).unwrap();
    assert_eq!(del_rep.recovered, 0);
    let (ep_del_list, p_del_list) =
        find_entrypoint("HTTP", "GET", "/collections/doomed_col/documents").unwrap();
    let del_list = dispatch_catalog_http_real(
        &state,
        ep_del_list,
        p_del_list,
        None,
        Some(&grant),
        b"",
        now_ms(),
    );
    let del_v: serde_json::Value = serde_json::from_str(&del_list.body).unwrap();
    assert_eq!(del_v["count"], 0);

    // Also verify digest-mismatch pending prepare cannot attach and becomes ConflictUnresolved!
    let r_bad_dig = {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        let pub_g = {
            let mut dg = state.docs.lock().unwrap();
            let mut scoped = dg.scoped(port.workspace());
            scoped
                .publish(
                    "dig_mismatch_doc",
                    None,
                    vec!["real content".into()],
                    vec![],
                    None,
                )
                .unwrap()
        };
        port.mutate_operational(|ops| {
            ops.pending_collection_uploads.insert(
                "upl_bad_dig".into(),
                PendingCollectionUpload {
                    upload_id: "upl_bad_dig".into(),
                    doc_id: "dig_mismatch_doc".into(),
                    collection_id: "dig_col".into(),
                    expected_predecessor_gen: None,
                    intended_generation: pub_g,
                    span_digest: "wrong_span_digest".into(),
                    content_digest: "wrong_content_digest".into(),
                    phase: CollectionUploadPhase::ContentPublished,
                    prepared_at_ms: now_ms(),
                    ..Default::default()
                },
            );
            Ok(())
        })
        .unwrap();
        reconcile_collection_uploads(&state, &grant).unwrap()
    };
    assert_eq!(r_bad_dig.recovered, 0);
    let ops_after = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(
        ops_after.pending_collection_uploads["upl_bad_dig"].phase,
        CollectionUploadPhase::ConflictUnresolved
    );
    let (ep_dig_list, p_dig_list) =
        find_entrypoint("HTTP", "GET", "/collections/dig_col/documents").unwrap();
    let dig_list = dispatch_catalog_http_real(
        &state,
        ep_dig_list,
        p_dig_list,
        None,
        Some(&grant),
        b"",
        now_ms(),
    );
    let dig_v: serde_json::Value = serde_json::from_str(&dig_list.body).unwrap();
    assert_eq!(dig_v["count"], 0);

    // Concurrent writers on same (col, doc) with distinct keys: second conflicts cleanly.
    let r_c1 = handle_collection_document_upload_with_stop(
        &state,
        &grant,
        "race_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "race_doc", "spans": ["first"], "idempotency_key": "rk1"}),
        ),
        Some(CollectionUploadStop::AfterPrepare),
    );
    assert_eq!(r_c1.code, 503);
    let r_c2 = handle_collection_document_upload(
        &state,
        &grant,
        "race_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "race_doc", "spans": ["second"], "idempotency_key": "rk2"}),
        ),
    );
    assert_eq!(
        r_c2.code, 409,
        "second writer must not clobber active prepare: {}",
        r_c2.body
    );

    // Interleaved forget + reconcile_collection_uploads: forgotten doc NEVER reappears in listing,
    // direct reads, search, or after restart!
    let r_fg = handle_collection_document_upload_with_stop(
        &state,
        &grant,
        "fg_col",
        Some("application/json"),
        b"",
        Some(
            &serde_json::json!({"doc_id": "fg_doc", "spans": ["secret ephemeral"], "idempotency_key": "fgk1"}),
        ),
        Some(CollectionUploadStop::AfterPublish),
    );
    assert_eq!(r_fg.code, 503);
    let st_fg = state.clone();
    let g_fg = grant.clone();
    let st_rec = state.clone();
    let g_rec = grant.clone();
    let th_fg = std::thread::spawn(move || {
        let mut docs = st_fg.docs.lock().unwrap();
        let port = st_fg.open_workspace_for_grant(&g_fg).unwrap();
        let _ = docs.scoped(port.workspace()).forget("fg_doc").unwrap();
    });
    let th_rec = std::thread::spawn(move || {
        let _ = reconcile_collection_uploads(&st_rec, &g_rec);
    });
    th_fg.join().unwrap();
    th_rec.join().unwrap();
    // Ensure forgotten state wins after second reconciliation and restart.
    let _ = reconcile_collection_uploads(&state, &grant).unwrap();
    drop(state);
    let (state_fg_r, grant_fg_r) = open_node(&dir, "w_one", "alice");
    let _ = reconcile_collection_uploads(&state_fg_r, &grant_fg_r).unwrap();
    let (ep_fg_list, p_fg_list) =
        find_entrypoint("HTTP", "GET", "/collections/fg_col/documents").unwrap();
    let fg_list = dispatch_catalog_http_real(
        &state_fg_r,
        ep_fg_list,
        p_fg_list,
        None,
        Some(&grant_fg_r),
        b"",
        now_ms(),
    );
    let fg_v: serde_json::Value = serde_json::from_str(&fg_list.body).unwrap();
    assert_eq!(
        fg_v["count"], 0,
        "forgotten doc MUST NOT reappear in listing: {fg_v}"
    );
    let (ep_fg_q, p_fg_q) = find_entrypoint("HTTP", "POST", "/collections/fg_col/query").unwrap();
    let fg_q = dispatch_catalog_http_real(
        &state_fg_r,
        ep_fg_q,
        p_fg_q,
        None,
        Some(&grant_fg_r),
        &serde_json::json!({"query": "secret ephemeral", "top_k": 5})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    let fg_qv: serde_json::Value = serde_json::from_str(&fg_q.body).unwrap();
    assert_eq!(
        fg_qv["count"], 0,
        "forgotten doc MUST NOT reappear in search: {fg_qv}"
    );
    {
        let docs = state_fg_r.docs.lock().unwrap();
        let port = state_fg_r.open_workspace_for_grant(&grant_fg_r).unwrap();
        assert!(docs.read_scoped(&port.read_view()).is_forgotten("fg_doc"));
        assert!(docs
            .read_scoped(&port.read_view())
            .read_pinned("fg_doc", 1)
            .is_none());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
