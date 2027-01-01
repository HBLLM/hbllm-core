//! Wave 4 parity tests for `hbllm/hcir/stores/hybrid_span_index.py` on pure-Rust
//! `NativeHybridSpanIndex` (tenant isolation, lexical/symbol/dense query, `redb` durability).

use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_semantic_search::NativeHybridSpanIndex;

#[test]
fn w4_hybrid_span_index_tenant_isolation_query_and_redb_reopen() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let db_path = std::env::temp_dir().join(format!("hbllm_w4_hybrid_{nanos}.redb"));
    let db_str = db_path.to_string_lossy().into_owned();

    {
        let mut idx = NativeHybridSpanIndex::open_redb(&db_str).expect("open redb");
        assert!(idx.is_redb_backed());
        idx.upsert_span_durable(
            "t1".into(),
            "s1".into(),
            "doc_alpha".into(),
            0,
            "boiler pressure valve exceeded threshold".into(),
            vec!["boiler".into(), "valve".into()],
            vec![0.9, 0.1, 0.0],
            Some(vec!["sec1".into()]),
        )
        .unwrap();
        idx.upsert_span_durable(
            "t1".into(),
            "s2".into(),
            "doc_beta".into(),
            1,
            "solar panel inverter efficiency curve".into(),
            vec!["solar".into()],
            vec![0.0, 0.1, 0.9],
            Some(vec!["sec2".into()]),
        )
        .unwrap();
        idx.upsert_span_durable(
            "t2".into(),
            "s_priv".into(),
            "doc_secret".into(),
            0,
            "boiler pressure confidential".into(),
            vec!["boiler".into()],
            vec![1.0, 0.0, 0.0],
            None,
        )
        .unwrap();

        assert_eq!(idx.span_count("t1"), 2);
        assert_eq!(idx.span_count("t2"), 1);

        // Tenant t1 must never see t2's span.
        let hits = idx.query(
            "t1",
            "boiler pressure",
            5,
            Some(vec![0.9, 0.1, 0.0]),
            None,
            None,
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, "s1");
        assert!(hits.iter().all(|h| h.0 != "s_priv"));

        // Document filter narrows strictly to doc_beta.
        let filtered = idx.query("t1", "boiler solar", 5, None, Some("doc_beta"), None);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].0, "s2");
    }

    // Reopen from redb and verify durability + removal.
    {
        let mut idx = NativeHybridSpanIndex::open_redb(&db_str).expect("reopen redb");
        assert_eq!(idx.span_count("t1"), 2);
        assert_eq!(idx.get_section_path("t1", "s1"), vec!["sec1"]);
        assert_eq!(idx.remove_document_durable("t1", "doc_beta").unwrap(), 1);
        assert_eq!(idx.span_count("t1"), 1);
    }

    let _ = std::fs::remove_file(&db_path);
}
