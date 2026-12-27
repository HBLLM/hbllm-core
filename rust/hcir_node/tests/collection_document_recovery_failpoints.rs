#![cfg(feature = "failpoints")]
//! Failpoint-gated deterministic stop-boundary & both-orders forget/recovery race tests.

use std::sync::{Arc, Barrier};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_node::collection_handlers::{
    handle_collection_document_upload, handle_collection_document_upload_with_stop,
    reconcile_collection_uploads, recover_pending_collection_uploads,
};
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    CollectionUploadStop, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn open_node(dir: &std::path::Path, ws: &str) -> (Arc<NodeServerState>, hbllm_node::VerifiedGrant) {
    let auth = AuthService::new("s2fp-secret-0123456789abcdef");
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: format!("tok-{ws}"),
            key: SessionKey {
                tenant_id: "t_fp".into(),
                workspace_id: ws.into(),
                principal_id: "alice".into(),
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

fn assert_doc_absent_everywhere(
    state: &NodeServerState,
    grant: &hbllm_node::VerifiedGrant,
    cid: &str,
    doc_id: &str,
    needle: &str,
) {
    let (ep_list, p_list) =
        find_entrypoint("HTTP", "GET", &format!("/collections/{cid}/documents")).unwrap();
    let list_r =
        dispatch_catalog_http_real(state, ep_list, p_list, None, Some(grant), b"", now_ms());
    let lv: serde_json::Value = serde_json::from_str(&list_r.body).unwrap();
    assert!(
        !lv["documents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some(doc_id)),
        "forgotten doc {doc_id} leaked in listing: {lv}"
    );
    let (ep_q, p_q) =
        find_entrypoint("HTTP", "POST", &format!("/collections/{cid}/query")).unwrap();
    let q_r = dispatch_catalog_http_real(
        state,
        ep_q,
        p_q,
        None,
        Some(grant),
        &serde_json::json!({"query": needle, "top_k": 5})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    let qv: serde_json::Value = serde_json::from_str(&q_r.body).unwrap();
    assert_eq!(
        qv["count"], 0,
        "forgotten doc {doc_id} leaked in search: {qv}"
    );
    let docs = state.docs.lock().unwrap();
    let port = state.open_workspace_for_grant(grant).unwrap();
    let view = port.read_view();
    let reader = docs.read_scoped(&view);
    assert!(reader.is_forgotten(doc_id));
    assert!(reader.read_pinned(doc_id, 1).is_none());
}

#[test]
fn collection_stop_boundaries_deleted_collection_and_concurrent_prepare_conflict() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_col_fp_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (state, grant) = open_node(&dir, "w_fp");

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
        let (ep_list, p_list) =
            find_entrypoint("HTTP", "GET", "/collections/stop_col/documents").unwrap();
        let before =
            dispatch_catalog_http_real(&state, ep_list, p_list, None, Some(&grant), b"", now_ms());
        let bv: serde_json::Value = serde_json::from_str(&before.body).unwrap();
        let visible_before = bv["documents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some(doc_id.as_str()));
        assert_eq!(
            visible_before,
            matches!(
                stop,
                CollectionUploadStop::AfterMembershipCommit | CollectionUploadStop::BeforeAck
            ),
            "visibility mismatch before recovery for {stop:?}"
        );
        let rec1 = recover_pending_collection_uploads(&state, &grant).unwrap();
        let rec2 = recover_pending_collection_uploads(&state, &grant).unwrap();
        assert_eq!(rec2, 0);
        assert_eq!(
            rec1,
            usize::from(matches!(
                stop,
                CollectionUploadStop::AfterContentWrite | CollectionUploadStop::AfterPublish
            ))
        );
    }

    // Deleted collection blocks recovery from resurrecting membership.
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
    state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .mutate_operational(|ops| {
            ops.deleted_collections.insert("doomed_col".into());
            Ok(())
        })
        .unwrap();
    let del_rep = reconcile_collection_uploads(&state, &grant).unwrap();
    assert_eq!(del_rep.recovered, 0);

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
    assert_eq!(r_c2.code, 409, "{}", r_c2.body);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn forget_and_reconcile_both_orders_never_resurrect_across_restarts() {
    for order in ["forget_first", "reconcile_first"] {
        let dir = std::env::temp_dir().join(format!(
            "hbllm_fg_order_{order}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (state, grant) = open_node(&dir, "w_ord");
        let needle = format!("ephemeral_secret_{order}");
        let r_fg = handle_collection_document_upload_with_stop(
            &state,
            &grant,
            "fg_col",
            Some("application/json"),
            b"",
            Some(&serde_json::json!({
                "doc_id": "fg_doc",
                "spans": [needle],
                "idempotency_key": format!("k_{order}")
            })),
            Some(CollectionUploadStop::AfterPublish),
        );
        assert_eq!(r_fg.code, 503);

        // Deterministic barrier scheduling for BOTH orders!
        let b1 = Arc::new(Barrier::new(2));
        let b1_c = b1.clone();
        let st_fg = state.clone();
        let g_fg = grant.clone();
        let st_rec = state.clone();
        let g_rec = grant.clone();

        if order == "forget_first" {
            let tf = std::thread::spawn(move || {
                let mut docs = st_fg.docs.lock().unwrap();
                let port = st_fg.open_workspace_for_grant(&g_fg).unwrap();
                let removed = docs.scoped(port.workspace()).forget("fg_doc").unwrap();
                drop(docs);
                b1_c.wait();
                removed
            });
            let tr = std::thread::spawn(move || {
                b1.wait();
                reconcile_collection_uploads(&st_rec, &g_rec)
            });
            assert!(tf.join().unwrap());
            let rec_res = tr.join().unwrap().unwrap();
            assert_eq!(rec_res.recovered, 0, "forget_first must block recovery");
        } else {
            let tr = std::thread::spawn(move || {
                let res = reconcile_collection_uploads(&st_rec, &g_rec);
                b1_c.wait();
                res
            });
            let tf = std::thread::spawn(move || {
                b1.wait();
                let mut docs = st_fg.docs.lock().unwrap();
                let port = st_fg.open_workspace_for_grant(&g_fg).unwrap();
                docs.scoped(port.workspace()).forget("fg_doc").unwrap()
            });
            assert!(tr.join().unwrap().is_ok());
            assert!(tf.join().unwrap());
        }

        // Immediate visibility BEFORE any extra reconcile: forgotten doc is GONE everywhere!
        assert_doc_absent_everywhere(&state, &grant, "fg_col", "fg_doc", &needle);

        // Restart TWICE and verify doc stays permanently gone!
        drop(state);
        for _ in 0..2 {
            let (st_r, g_r) = open_node(&dir, "w_ord");
            assert_doc_absent_everywhere(&st_r, &g_r, "fg_col", "fg_doc", &needle);
            let _ = reconcile_collection_uploads(&st_r, &g_r).unwrap();
            assert_doc_absent_everywhere(&st_r, &g_r, "fg_col", "fg_doc", &needle);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
