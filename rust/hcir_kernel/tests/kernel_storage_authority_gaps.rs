//! Wave 1 (M0 + Remaining M1 V4 Gaps) comprehensive regression suite:
//! - `G12`: Native `hbllm-migration-check` ledger validator binary.
//! - `G13`: Deployment profiles & Cloud identity selection.
//! - `G18`: Reversible scoped legacy alias map, collision quarantine & tenant check.
//! - `G19`: Narrow, audience-bound, expiring, single-use delegation tokens.
//! - `G21`: Reversible symbol split/merge with scoped redirects.
//! - `G24`: ReplayPackage (shuffled arrivals, virtual clock, secret rejection, erasure).
//! - `STATE-001`..`STATE-006`: Tiered views, hash-chained event journal, span store,
//!   and ontology store persistence + isolation + restart.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::process::Command;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    verify_legacy_tenant_matches, DelegatedScope, DelegationAuthority, DeploymentProfile,
    DocumentManifest, DurableEventJournal, EvidenceId, Host, IdentityAuthority, IdentitySelector,
    KernelError, LegacyAliasMap, NativeOntologyStore, NativeSpanStore, Partition,
    PrincipalMembership, RedirectResolution, ReplayEvent, ReplayOutcome, ReplayPackage,
    SplitMergeKind, SupportSnapshot, SymbolId, SymbolLifecycle, SymbolRecord, TierKind,
    TieredWorkspaceStore, VerbatimSpan,
};

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_wave1_{name}_{}", std::process::id()));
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

fn sym(n: u8) -> SymbolId {
    SymbolId([n; 16])
}

fn ev(n: u8) -> EvidenceId {
    EvidenceId([n; 16])
}

#[test]
fn g13_deployment_profiles_and_cloud_identity_selection() {
    // Local offline provisions isolated private identity without configuration.
    let local_auth = IdentityAuthority::new();
    assert_eq!(
        local_auth
            .resolve_workspace(DeploymentProfile::Local, None, &IdentitySelector::default())
            .unwrap(),
        (
            "local".to_string(),
            "default".to_string(),
            "local_user".to_string()
        )
    );

    // Embedded binds strictly to provisioned device ID.
    let emb = IdentityAuthority::new().with_provisioned_device("dev-42");
    assert_eq!(
        emb.resolve_workspace(
            DeploymentProfile::Embedded,
            None,
            &IdentitySelector::default()
        )
        .unwrap(),
        (
            "embedded".to_string(),
            "dev-42".to_string(),
            "dev-42".to_string()
        )
    );
    assert_eq!(
        emb.resolve_workspace(
            DeploymentProfile::Embedded,
            None,
            &IdentitySelector {
                device_id: Some("dev-99".to_string()),
                ..Default::default()
            }
        )
        .err(),
        Some(KernelError::Denied)
    );
    // Unprovisioned embedded fails closed.
    assert_eq!(
        local_auth
            .resolve_workspace(
                DeploymentProfile::Embedded,
                None,
                &IdentitySelector::default()
            )
            .err(),
        Some(KernelError::Denied)
    );

    // SingleOrg enforces user membership & active flag.
    let mut org = IdentityAuthority::new().with_single_org_tenant("acme");
    org.add_membership(PrincipalMembership {
        principal_id: "alice".to_string(),
        tenant_id: "acme".to_string(),
        workspace_id: "ws-main".to_string(),
        active: true,
    });
    org.add_membership(PrincipalMembership {
        principal_id: "bob".to_string(),
        tenant_id: "acme".to_string(),
        workspace_id: "ws-main".to_string(),
        active: false,
    });
    assert_eq!(
        org.resolve_workspace(
            DeploymentProfile::SingleOrg,
            Some("alice"),
            &IdentitySelector::default()
        )
        .unwrap(),
        (
            "acme".to_string(),
            "ws-main".to_string(),
            "alice".to_string()
        )
    );
    assert_eq!(
        org.resolve_workspace(
            DeploymentProfile::SingleOrg,
            Some("bob"),
            &IdentitySelector::default()
        )
        .err(),
        Some(KernelError::Denied)
    );

    // Cloud: two active memberships -> ambiguity on omitted workspace, exact selection works,
    // unauthenticated/falsified/inactive denied, never downgrades to Local.
    let mut cloud = IdentityAuthority::new();
    cloud.add_membership(PrincipalMembership {
        principal_id: "alice".to_string(),
        tenant_id: "t1".to_string(),
        workspace_id: "w1".to_string(),
        active: true,
    });
    cloud.add_membership(PrincipalMembership {
        principal_id: "alice".to_string(),
        tenant_id: "t2".to_string(),
        workspace_id: "w2".to_string(),
        active: true,
    });
    cloud.add_membership(PrincipalMembership {
        principal_id: "alice".to_string(),
        tenant_id: "t3".to_string(),
        workspace_id: "w3".to_string(),
        active: false,
    });
    assert_eq!(
        cloud
            .resolve_workspace(DeploymentProfile::Cloud, None, &IdentitySelector::default())
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        cloud
            .resolve_workspace(
                DeploymentProfile::Cloud,
                Some("alice"),
                &IdentitySelector::default()
            )
            .err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(
        cloud
            .resolve_workspace(
                DeploymentProfile::Cloud,
                Some("alice"),
                &IdentitySelector {
                    tenant_id: Some("t2".to_string()),
                    workspace_id: Some("w2".to_string()),
                    device_id: None,
                }
            )
            .unwrap(),
        ("t2".to_string(), "w2".to_string(), "alice".to_string())
    );
    assert_eq!(
        cloud
            .resolve_workspace(
                DeploymentProfile::Cloud,
                Some("alice"),
                &IdentitySelector {
                    tenant_id: Some("t3".to_string()),
                    workspace_id: Some("w3".to_string()),
                    device_id: None,
                }
            )
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        cloud
            .resolve_workspace(
                DeploymentProfile::Cloud,
                Some("alice"),
                &IdentitySelector {
                    tenant_id: Some("t9".to_string()),
                    workspace_id: Some("w9".to_string()),
                    device_id: None,
                }
            )
            .err(),
        Some(KernelError::Denied)
    );
}

#[test]
fn g18_legacy_alias_map_reversibility_collision_quarantine_and_tenant_mismatch() {
    let p1 = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let p2 = Partition::from_legacy_delimited("t2::w2::bob").unwrap();
    let mut map = LegacyAliasMap::new();

    map.register_alias(p1.clone(), "t1:dev0:concept:door:v1", sym(1))
        .unwrap();
    // Idempotent duplicate succeeds.
    map.register_alias(p1.clone(), "t1:dev0:concept:door:v1", sym(1))
        .unwrap();
    // Identical legacy string in a different partition stays completely isolated.
    map.register_alias(p2.clone(), "t1:dev0:concept:door:v1", sym(2))
        .unwrap();
    assert_eq!(
        map.resolve_symbol(&p1, "t1:dev0:concept:door:v1").unwrap(),
        Some(sym(1))
    );
    assert_eq!(
        map.resolve_symbol(&p2, "t1:dev0:concept:door:v1").unwrap(),
        Some(sym(2))
    );
    assert_eq!(
        map.legacy_aliases_for(&p1, sym(1)),
        vec!["t1:dev0:concept:door:v1".to_string()]
    );

    // Collision quarantines ONLY the colliding partition's alias without corrupting p2.
    assert_eq!(
        map.register_alias(p1.clone(), "t1:dev0:concept:door:v1", sym(9))
            .err(),
        Some(KernelError::Conflict)
    );
    assert!(map.is_quarantined(&p1, "t1:dev0:concept:door:v1"));
    assert_eq!(
        map.resolve_symbol(&p1, "t1:dev0:concept:door:v1").err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(
        map.resolve_symbol(&p2, "t1:dev0:concept:door:v1").unwrap(),
        Some(sym(2))
    );

    // Historical tenant compatibility check rejects mismatch.
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    assert!(verify_legacy_tenant_matches(&ws, "t1").is_ok());
    assert_eq!(
        verify_legacy_tenant_matches(&ws, "t2").err(),
        Some(KernelError::Denied)
    );
}

#[test]
fn g19_delegation_token_narrowing_expiry_audience_and_replay_rejection() {
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let auth = DelegationAuthority::new([7u8; 32]);

    // Broader scope than parent denied.
    assert_eq!(
        auth.issue(
            DelegatedScope::ReadOnly,
            DelegatedScope::Commit,
            p.clone(),
            "worker-a",
            "index",
            1_000,
            100,
            "n1"
        )
        .err(),
        Some(KernelError::Denied)
    );
    // Already-expired token denied at issuance.
    assert_eq!(
        auth.issue(
            DelegatedScope::Commit,
            DelegatedScope::ReadOnly,
            p.clone(),
            "worker-a",
            "index",
            100,
            100,
            "n-exp"
        )
        .err(),
        Some(KernelError::Denied)
    );

    let tok = auth
        .issue(
            DelegatedScope::Commit,
            DelegatedScope::Propose,
            p.clone(),
            "worker-a",
            "index",
            1_000,
            100,
            "nonce-1",
        )
        .unwrap();

    // Wrong audience, wrong purpose, expired, or tampered MAC all denied without consuming nonce.
    assert_eq!(
        auth.verify_and_consume(&tok, "worker-b", "index", 200)
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        auth.verify_and_consume(&tok, "worker-a", "delete", 200)
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        auth.verify_and_consume(&tok, "worker-a", "index", 1_000)
            .err(),
        Some(KernelError::Denied)
    );
    let mut tampered = tok.clone();
    tampered.scope = DelegatedScope::Commit;
    assert_eq!(
        auth.verify_and_consume(&tampered, "worker-a", "index", 200)
            .err(),
        Some(KernelError::Denied)
    );

    // Valid consume succeeds once; replay permanently denied.
    assert_eq!(
        auth.verify_and_consume(&tok, "worker-a", "index", 200)
            .unwrap(),
        p
    );
    assert_eq!(
        auth.verify_and_consume(&tok, "worker-a", "index", 201)
            .err(),
        Some(KernelError::Denied)
    );
}

#[test]
fn g21_symbol_split_merge_scoped_redirects_and_reversible_history() {
    let dir = fresh_dir("g21");
    let path = dir.join("ontology.json");
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let other_p = Partition::from_legacy_delimited("t2::w2::bob").unwrap();

    let mut store = NativeOntologyStore::open(&path).unwrap();
    store
        .upsert_symbol(
            &p,
            SymbolRecord {
                id: sym(10),
                namespace: "core".to_string(),
                kind: "concept".to_string(),
                revision: 1,
                lifecycle: SymbolLifecycle::Active,
                redirects: Vec::new(),
                support: SupportSnapshot::default(),
            },
        )
        .unwrap();

    // Split sym(10) -> [sym(11), sym(12)]: ambiguous redirect resolves to None.
    let split_ev = store
        .split_symbol(
            &p,
            sym(10),
            vec![
                (sym(11), "concept".to_string()),
                (sym(12), "concept".to_string()),
            ],
            ev(1),
        )
        .unwrap();
    assert_eq!(
        store.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Split
    );
    assert_eq!(store.resolve_redirect(&p, sym(10)), None);
    // Foreign partition sees zero records.
    assert!(store.get_symbol(&other_p, sym(10)).is_none());

    // Merge sym(11) -> sym(12): single active redirect resolves cleanly.
    let merge_ev = store
        .merge_symbols(&p, vec![sym(11)], sym(12), ev(2))
        .unwrap();
    assert_eq!(store.resolve_redirect(&p, sym(11)), Some(sym(12)));

    // Reverse merge: compensating event appended without rewriting prior history!
    let rev_merge = store.reverse_event(&p, &merge_ev.event_id, ev(3)).unwrap();
    assert_eq!(rev_merge.kind, SplitMergeKind::Reverse);
    assert_eq!(store.resolve_redirect(&p, sym(11)), Some(sym(11)));
    assert_eq!(
        store.get_symbol(&p, sym(11)).unwrap().lifecycle,
        SymbolLifecycle::Active
    );

    // Reverse split restores sym(10) Active while keeping all 4 events in audit log.
    store.reverse_event(&p, &split_ev.event_id, ev(4)).unwrap();
    assert_eq!(store.resolve_redirect(&p, sym(10)), Some(sym(10)));
    assert_eq!(
        store.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Active
    );

    // Reopen from disk and confirm full reversible event log survived restart.
    let reopened = NativeOntologyStore::open(&path).unwrap();
    assert_eq!(reopened.events().len(), 4);
    assert_eq!(reopened.resolve_redirect(&p, sym(10)), Some(sym(10)));
    assert_eq!(reopened.resolve_redirect(&p, sym(11)), Some(sym(11)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g24_replay_package_shuffled_arrivals_virtual_clock_secret_rejection_and_erasure_unavailable() {
    // Secrets rejected at construction.
    let mut bad_receipts = BTreeMap::new();
    bad_receipts.insert("api_key_header".to_string(), "sk-123".to_string());
    assert_eq!(
        ReplayPackage::new(
            "hcir-schema/1.0",
            "policy/1.0",
            BTreeMap::new(),
            100,
            "chacha20",
            42,
            "ieee754-strict",
            vec!["e1".to_string()],
            BTreeMap::new(),
            bad_receipts,
            BTreeSet::new(),
        )
        .err(),
        Some(KernelError::Denied)
    );

    let e1 = ReplayEvent {
        event_id: "e1".to_string(),
        node: node("n1", "alpha"),
    };
    let e2 = ReplayEvent {
        event_id: "e2".to_string(),
        node: node("n2", "beta"),
    };
    let e3 = ReplayEvent {
        event_id: "e3".to_string(),
        node: node("n3", "gamma"),
    };

    let mut grants = BTreeMap::new();
    grants.insert("alice".to_string(), 3);
    let pkg = ReplayPackage::new(
        "hcir-schema/1.0",
        "policy/1.0",
        grants,
        777,
        "splitmix64",
        99,
        "ieee754-strict",
        vec!["e1".to_string(), "e2".to_string(), "e3".to_string()],
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeSet::new(),
    )
    .unwrap();

    // Forward vs reversed arrival order produces byte-identical snapshot hash & receipt!
    let out_fwd = pkg.replay_isolated(&[e1.clone(), e2.clone(), e3.clone()]);
    let out_rev = pkg.replay_isolated(&[e3.clone(), e1.clone(), e2.clone()]);
    match (&out_fwd, &out_rev) {
        (
            ReplayOutcome::Reproduced {
                snapshot_hash: h1,
                receipt: r1,
            },
            ReplayOutcome::Reproduced {
                snapshot_hash: h2,
                receipt: r2,
            },
        ) => {
            assert_eq!(h1, h2);
            assert_eq!(r1, r2);
            assert_eq!(r1.logical_clock, 777);
            assert_eq!(r1.seed, 99);
        }
        other => panic!("expected Reproduced pair, got {other:?}"),
    }

    // Erased event produces explicit Unavailable without fabricating state.
    let mut erased = BTreeSet::new();
    erased.insert("e2".to_string());
    let pkg_erased = ReplayPackage::new(
        "hcir-schema/1.0",
        "policy/1.0",
        BTreeMap::new(),
        777,
        "splitmix64",
        99,
        "ieee754-strict",
        vec!["e1".to_string(), "e2".to_string(), "e3".to_string()],
        BTreeMap::new(),
        BTreeMap::new(),
        erased,
    )
    .unwrap();
    match pkg_erased.replay_isolated(&[e1, e2, e3]) {
        ReplayOutcome::Unavailable { missing_ids, .. } => assert_eq!(missing_ids, vec!["e2"]),
        other => panic!("expected Unavailable, got {other:?}"),
    }
}

#[test]
fn state_001_to_006_tiered_views_event_journal_span_store_and_ontology_store_persistence() {
    let dir = fresh_dir("states");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w2", "bob", true).unwrap();
    let ws1 = host.open("t1", "w1", "alice").unwrap();
    let ws2 = host.open("t2", "w2", "bob").unwrap();

    // STATE-001..004: Tiered views isolate partitions & discard_working drops only Working!
    let tiers = TieredWorkspaceStore::new();
    tiers
        .upsert_in_tier(&host, &ws1, TierKind::Working, node("tmp1", "scratch"))
        .unwrap();
    tiers
        .upsert_in_tier(&host, &ws1, TierKind::Brain, node("br1", "active"))
        .unwrap();
    tiers
        .upsert_in_tier(&host, &ws1, TierKind::Persistent, node("ps1", "durable"))
        .unwrap();
    tiers
        .upsert_in_tier(&host, &ws1, TierKind::Meta, node("mt1", "meta"))
        .unwrap();
    assert!(tiers
        .working_view(&host, &ws1)
        .get_node("tmp1")
        .unwrap()
        .is_some());
    assert!(tiers
        .working_view(&host, &ws2)
        .get_node("tmp1")
        .unwrap()
        .is_none());
    assert_eq!(tiers.discard_working(&host, &ws1).unwrap(), 1);
    assert!(tiers
        .working_view(&host, &ws1)
        .get_node("tmp1")
        .unwrap()
        .is_none());
    assert!(tiers
        .brain_view(&host, &ws1)
        .get_node("br1")
        .unwrap()
        .is_some());
    assert!(tiers
        .persistent_graph(&host, &ws1)
        .get_node("ps1")
        .unwrap()
        .is_some());
    assert!(tiers
        .metadata_view(&host, &ws1)
        .get_node("mt1")
        .unwrap()
        .is_some());

    // Hash-chained durable event journal survives reopen & rejects tampering/foreign partition.
    let p1 = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let p2 = Partition::from_legacy_delimited("t2::w2::bob").unwrap();
    let jpath = dir.join("journal.jsonl");
    {
        let mut j = DurableEventJournal::open(&jpath, p1.clone()).unwrap();
        let e1 = j.append(0, "upsert", r#"{"id":"ps1"}"#).unwrap();
        let e2 = j.append(1, "upsert", r#"{"id":"br1"}"#).unwrap();
        assert_eq!(e1.seq, 1);
        assert_eq!(e2.seq, 2);
        assert_eq!(e2.prev_digest, e1.entry_digest);
    }
    let loaded = DurableEventJournal::load_verified(&jpath, &p1).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(
        DurableEventJournal::load_verified(&jpath, &p2).err(),
        Some(KernelError::Denied)
    );
    // Corrupt last line -> rejected with Codec/Conflict.
    let mut raw = std::fs::read_to_string(&jpath).unwrap();
    raw.push_str("{truncated");
    std::fs::write(&jpath, raw).unwrap();
    assert!(DurableEventJournal::load_verified(&jpath, &p1).is_err());

    // STATE-005: NativeSpanStore enforces ACL, immutability, tombstones & ErasureFence across restart.
    let spath = dir.join("spans.json");
    let backup_manifest;
    let backup_span;
    {
        let mut ss = NativeSpanStore::open(&spath).unwrap();
        let m = ss
            .put_document(
                &p1,
                "doc-1",
                1,
                &[("s1".to_string(), 0, 9, "sunflower".to_string())],
            )
            .unwrap();
        // Stale & conflicting revisions rejected.
        assert_eq!(
            ss.put_document(&p1, "doc-1", 0, &[]).err(),
            Some(KernelError::StaleRevision)
        );
        assert_eq!(
            ss.put_document(
                &p1,
                "doc-1",
                1,
                &[("s1".to_string(), 0, 5, "other".to_string())]
            )
            .err(),
            Some(KernelError::Conflict)
        );
        // Cross-partition search returns zero hits.
        assert_eq!(ss.search_spans(&p1, "sunflower").len(), 1);
        assert!(ss.search_spans(&p2, "sunflower").is_empty());

        backup_span = ss.search_spans(&p1, "sunflower")[0].clone();
        backup_manifest = m;

        ss.tombstone_document(&p1, "doc-1", 2).unwrap();
        assert!(ss.search_spans(&p1, "sunflower").is_empty());
    }
    // Reopen and prove ErasureFence blocks both backup restore & re-ingestion.
    let mut ss2 = NativeSpanStore::open(&spath).unwrap();
    assert_eq!(
        ss2.restore_manifest_checked(&p1, backup_manifest, vec![backup_span])
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        ss2.put_document(
            &p1,
            "doc-1",
            3,
            &[("s2".to_string(), 0, 9, "sunflower".to_string())]
        )
        .err(),
        Some(KernelError::Denied)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g12_native_migration_check_binary_validates_completed_and_rejects_open_and_tampered() {
    let bin = env!("CARGO_BIN_EXE_hbllm-migration-check");
    let dir = fresh_dir("g12");
    let audit = dir.join("audit");
    let prog = dir.join("progress");
    std::fs::create_dir_all(audit.join("proof")).unwrap();
    std::fs::create_dir_all(prog.join("proof")).unwrap();

    // Synthetic complete architecture table passes (exit 0).
    std::fs::write(
        audit.join("architecture.tsv"),
        "id\trequirement\tnative_owner\tproof\nG12\tChecker\tOPEN\tOPEN\n",
    )
    .unwrap();
    std::fs::write(
        prog.join("architecture.tsv"),
        "id\trequirement\tnative_owner\tproof\nG12\tChecker\thbllm_hcir_kernel::bin\tproof/G12.txt\n",
    )
    .unwrap();
    std::fs::write(prog.join("proof/G12.txt"), "verified evidence\n").unwrap();

    let ok = Command::new(bin)
        .args([
            audit.to_str().unwrap(),
            prog.to_str().unwrap(),
            "--table",
            "architecture",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "expected pass: {}{}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );

    // Placeholder value fails (exit 1).
    std::fs::write(
        prog.join("architecture.tsv"),
        "id\trequirement\tnative_owner\tproof\nG12\tChecker\tTODO\tproof/G12.txt\n",
    )
    .unwrap();
    let bad_ph = Command::new(bin)
        .args([
            audit.to_str().unwrap(),
            prog.to_str().unwrap(),
            "--table",
            "architecture",
        ])
        .output()
        .unwrap();
    assert!(!bad_ph.status.success());

    // Missing proof file fails (exit 1).
    std::fs::write(
        prog.join("architecture.tsv"),
        "id\trequirement\tnative_owner\tproof\nG12\tChecker\thbllm_hcir_kernel::bin\tproof/MISSING.txt\n",
    )
    .unwrap();
    let bad_mp = Command::new(bin)
        .args([
            audit.to_str().unwrap(),
            prog.to_str().unwrap(),
            "--table",
            "architecture",
        ])
        .output()
        .unwrap();
    assert!(!bad_mp.status.success());

    // Altered immutable key fails (exit 1).
    std::fs::write(
        prog.join("architecture.tsv"),
        "id\trequirement\tnative_owner\tproof\nG12\tTAMPERED\thbllm_hcir_kernel::bin\tproof/G12.txt\n",
    )
    .unwrap();
    let bad_key = Command::new(bin)
        .args([
            audit.to_str().unwrap(),
            prog.to_str().unwrap(),
            "--table",
            "architecture",
        ])
        .output()
        .unwrap();
    assert!(!bad_key.status.success());

    // Python file marked RETAINED in inventory fails (exit 1).
    std::fs::write(
        audit.join("inventory.tsv"),
        "c1\tc2\tc3\tc4\tc5\tc6\tc7\tc8\tc9\tc10\ttarget_symbol\tacceptance_test\tmigration\nfoo.py\ta\tb\tc\td\te\tf\tg\th\ti\tOPEN\tOPEN\tOPEN\n",
    )
    .unwrap();
    std::fs::write(
        prog.join("inventory.tsv"),
        "c1\tc2\tc3\tc4\tc5\tc6\tc7\tc8\tc9\tc10\ttarget_symbol\tacceptance_test\tmigration\nfoo.py\ta\tb\tc\td\te\tf\tg\th\ti\thcir_kernel::x\tproof/G12.txt\tRETAINED\n",
    )
    .unwrap();
    let bad_py = Command::new(bin)
        .args([
            audit.to_str().unwrap(),
            prog.to_str().unwrap(),
            "--table",
            "inventory",
        ])
        .output()
        .unwrap();
    assert!(!bad_py.status.success());

    // Real repository `acceptance_cases` table passes!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let real_ok = Command::new(bin)
        .args([
            repo_root
                .join("HBLLM_Rust_Migration/audit")
                .to_str()
                .unwrap(),
            repo_root
                .join("reports/migration-progress")
                .to_str()
                .unwrap(),
            "--table",
            "acceptance_cases",
        ])
        .output()
        .unwrap();
    assert!(
        real_ok.status.success(),
        "real acceptance_cases failed: {}{}",
        String::from_utf8_lossy(&real_ok.stdout),
        String::from_utf8_lossy(&real_ok.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn appendix_b1_b5_durable_tiers_span_retirement_journal_lock_nonces_and_replay_digests() {
    let dir = std::env::temp_dir().join(format!(
        "hbllm_appendix_b_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let part = ws.partition().clone();

    // B1: Tier membership survives fresh TieredWorkspaceStore instance (graph-backed).
    let tiers1 = TieredWorkspaceStore::new();
    let mk_node = |id: &str| FastNode {
        id: id.into(),
        node_type: "concept".into(),
        lifecycle: "ACTIVE".into(),
        properties: HashMap::new(),
        created_at: 1.0,
    };
    tiers1
        .upsert_in_tier(&host, &ws, TierKind::Working, mk_node("tmp-1"))
        .unwrap();
    tiers1
        .upsert_in_tier(&host, &ws, TierKind::Persistent, mk_node("perm-1"))
        .unwrap();
    let tiers2 = TieredWorkspaceStore::new();
    assert_eq!(
        tiers2.working_view(&host, &ws).node_ids().unwrap(),
        vec!["tmp-1"]
    );
    assert_eq!(
        tiers2.persistent_graph(&host, &ws).node_ids().unwrap(),
        vec!["perm-1"]
    );
    assert_eq!(tiers2.discard_working(&host, &ws).unwrap(), 1);
    assert!(tiers2
        .working_view(&host, &ws)
        .node_ids()
        .unwrap()
        .is_empty());
    assert!(tiers2
        .persistent_graph(&host, &ws)
        .get_node("perm-1")
        .unwrap()
        .is_some());

    // B3: Replacing rev 1 (A, B) with rev 2 (C) retires A & B; offset change at same rev conflicts.
    let sp = dir.join("spans.json");
    let mut ss = NativeSpanStore::open(&sp).unwrap();
    ss.put_document(
        &part,
        "d::1",
        1,
        &[
            ("sA".into(), 0, 5, "alpha".into()),
            ("sB".into(), 6, 10, "beta".into()),
        ],
    )
    .unwrap();
    assert!(ss
        .put_document(&part, "d::1", 1, &[("sA".into(), 1, 6, "alpha".into())])
        .is_err());
    ss.put_document(&part, "d::1", 2, &[("sC".into(), 0, 5, "gamma".into())])
        .unwrap();
    drop(ss);
    let ss2 = NativeSpanStore::open(&sp).unwrap();
    assert!(ss2.search_spans(&part, "alpha").is_empty());
    assert_eq!(ss2.search_spans(&part, "gamma").len(), 1);

    // B4: Two independent DurableEventJournal handles serialize cleanly without duplicate seq.
    let jp = dir.join("journal.jsonl");
    let mut j1 = DurableEventJournal::open(&jp, part.clone()).unwrap();
    let mut j2 = DurableEventJournal::open(&jp, part.clone()).unwrap();
    assert_eq!(j1.append(1, "op", "{}").unwrap().seq, 1);
    assert_eq!(j2.append(2, "op", "{}").unwrap().seq, 2);
    assert_eq!(
        DurableEventJournal::load_verified(&jp, &part)
            .unwrap()
            .len(),
        2
    );

    // B4: Durable DelegationAuthority persists consumed nonce across restart.
    let np = dir.join("nonces.json");
    let da1 = DelegationAuthority::open_persistent([7u8; 32], &np).unwrap();
    let tok = da1
        .issue(
            DelegatedScope::Commit,
            DelegatedScope::ReadOnly,
            part.clone(),
            "peer-b",
            "sync",
            10_000,
            100,
            "nonce-persist-1",
        )
        .unwrap();
    assert!(da1.verify_and_consume(&tok, "peer-b", "sync", 200).is_ok());
    let da2 = DelegationAuthority::open_persistent([7u8; 32], &np).unwrap();
    assert!(da2.verify_and_consume(&tok, "peer-b", "sync", 300).is_err());

    // B5: ReplayPackage validates input_commitments and rejects conflicting duplicate event_ids.
    let node1 = mk_node("rn-1");
    let digest = blake3::hash(&serde_json::to_vec(&node1).unwrap())
        .to_hex()
        .to_string();
    let pkg = ReplayPackage::new(
        "hcir-schema/1.0",
        "policy/1.0",
        BTreeMap::new(),
        1,
        "none",
        1,
        "f64",
        vec!["ev1".into()],
        BTreeMap::from([("ev1".into(), digest)]),
        BTreeMap::new(),
        BTreeSet::new(),
    )
    .unwrap();
    let mut tampered = node1.clone();
    tampered.lifecycle = "RETIRED".into();
    assert!(matches!(
        pkg.replay_isolated(&[ReplayEvent {
            event_id: "ev1".into(),
            node: tampered.clone(),
        }]),
        ReplayOutcome::Unavailable { .. }
    ));
    assert!(matches!(
        pkg.replay_isolated(&[
            ReplayEvent {
                event_id: "ev1".into(),
                node: node1,
            },
            ReplayEvent {
                event_id: "ev1".into(),
                node: tampered,
            },
        ]),
        ReplayOutcome::Unavailable { .. }
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a03_a04_a05_span_store_restore_validation_and_multi_handle_locking() {
    let dir = fresh_dir("a03_a05_spans");
    let path = dir.join("spans.json");
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();

    let mut a = NativeSpanStore::open(&path).unwrap();
    let mut b = NativeSpanStore::open(&path).unwrap();

    // A05: Independent handles writing distinct docs preserve both acknowledged writes.
    let m1 = a
        .put_document(&p, "doc-d", 1, &[("s1".into(), 0, 5, "alpha".into())])
        .unwrap();
    let _m_e = b
        .put_document(&p, "doc-e", 1, &[("e1".into(), 0, 4, "beta".into())])
        .unwrap();
    let r = NativeSpanStore::open(&path).unwrap();
    assert_eq!(r.search_spans(&p, "alpha").len(), 1);
    assert_eq!(r.search_spans(&p, "beta").len(), 1);

    // Advance doc-d to revision 2 with new span s2 (s1 retired).
    let m2 = a
        .put_document(&p, "doc-d", 2, &[("s2".into(), 0, 5, "gamma".into())])
        .unwrap();
    let valid_s2 = a.search_spans(&p, "gamma");
    assert_eq!(valid_s2.len(), 1);

    // A03: Restore rev 1 over rev 2 -> StaleRevision; identical rev 2 -> Ok no-op; divergent rev 2 -> Conflict.
    let old_span = VerbatimSpan {
        span_id: "s1".into(),
        doc_id: "doc-d".into(),
        owner_partition: p.clone(),
        byte_start: 0,
        byte_end: 5,
        text: "alpha".into(),
        span_digest: blake3::hash(b"alpha").to_hex().to_string(),
    };
    assert_eq!(
        a.restore_manifest_checked(&p, m1, vec![old_span.clone()])
            .err(),
        Some(KernelError::StaleRevision)
    );
    assert!(a
        .restore_manifest_checked(&p, m2.clone(), valid_s2.clone())
        .is_ok());
    let mut bad_text = valid_s2[0].clone();
    bad_text.text = "tampr".into();
    assert_eq!(
        a.restore_manifest_checked(&p, m2.clone(), vec![bad_text.clone()])
            .err(),
        Some(KernelError::Conflict)
    );
    // Recomputed text with same rev 2 but different digest -> Conflict.
    bad_text.span_digest = blake3::hash(b"tampr").to_hex().to_string();
    assert_eq!(
        a.restore_manifest_checked(&p, m2, vec![bad_text]).err(),
        Some(KernelError::Conflict)
    );

    // A04: Restore rev 3 with missing span, extra span, reversed range, duplicate ID, wrong order, wrong digest -> rejected cleanly.
    let s3a = VerbatimSpan {
        span_id: "x1".into(),
        doc_id: "doc-d".into(),
        owner_partition: p.clone(),
        byte_start: 0,
        byte_end: 3,
        text: "one".into(),
        span_digest: blake3::hash(b"one").to_hex().to_string(),
    };
    let s3b = VerbatimSpan {
        span_id: "x2".into(),
        doc_id: "doc-d".into(),
        owner_partition: p.clone(),
        byte_start: 3,
        byte_end: 6,
        text: "two".into(),
        span_digest: blake3::hash(b"two").to_hex().to_string(),
    };
    let mut h = blake3::Hasher::new();
    for sp in [&s3a, &s3b] {
        h.update(&(sp.span_id.len() as u64).to_le_bytes());
        h.update(sp.span_id.as_bytes());
        h.update(&(sp.byte_start as u64).to_le_bytes());
        h.update(&(sp.byte_end as u64).to_le_bytes());
        h.update(sp.span_digest.as_bytes());
    }
    let m3 = DocumentManifest {
        doc_id: "doc-d".into(),
        owner_partition: p.clone(),
        revision: 3,
        content_digest: h.finalize().to_hex().to_string(),
        span_ids: vec!["x1".into(), "x2".into()],
        tombstoned: false,
    };
    // Missing second span
    assert!(a
        .restore_manifest_checked(&p, m3.clone(), vec![s3a.clone()])
        .is_err());
    // Extra span
    assert!(a
        .restore_manifest_checked(
            &p,
            m3.clone(),
            vec![s3a.clone(), s3b.clone(), old_span.clone()]
        )
        .is_err());
    // Duplicate span ID
    assert!(a
        .restore_manifest_checked(&p, m3.clone(), vec![s3a.clone(), s3a.clone()])
        .is_err());
    // Reversed byte range
    let mut rev_range = s3a.clone();
    rev_range.byte_start = 9;
    rev_range.byte_end = 2;
    assert!(a
        .restore_manifest_checked(&p, m3.clone(), vec![rev_range, s3b.clone()])
        .is_err());
    // Reordered manifest.span_ids with old digest -> Conflict
    let mut m3_reord = m3.clone();
    m3_reord.span_ids = vec!["x2".into(), "x1".into()];
    assert!(a
        .restore_manifest_checked(&p, m3_reord, vec![s3a.clone(), s3b.clone()])
        .is_err());
    // Valid rev 3 restore replaces rev 2 atomically and retires gamma.
    assert!(a.restore_manifest_checked(&p, m3, vec![s3a, s3b]).is_ok());
    let r2 = NativeSpanStore::open(&path).unwrap();
    assert_eq!(r2.search_spans(&p, "gamma").len(), 0);
    assert_eq!(r2.search_spans(&p, "one").len(), 1);
    assert_eq!(r2.search_spans(&p, "two").len(), 1);

    // A05: Handle A erases doc-d; stale handle B updates only doc-e -> doc-d MUST stay erased!
    a.tombstone_document(&p, "doc-d", 4).unwrap();
    b.put_document(&p, "doc-e", 2, &[("e2".into(), 0, 5, "delta".into())])
        .unwrap();
    let r3 = NativeSpanStore::open(&path).unwrap();
    assert_eq!(r3.search_spans(&p, "one").len(), 0);
    assert!(r3.get_manifest(&p, "doc-d").unwrap().tombstoned);
    assert_eq!(r3.search_spans(&p, "delta").len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a05_a06_a07_ontology_cycles_duplicates_lifecycle_and_multi_handle() {
    let dir = fresh_dir("a06_a07_ont");
    let path = dir.join("ont.json");
    let p = Partition::from_legacy_delimited("t1::w1::alice").unwrap();
    let mk_sym = |id: SymbolId, kind: &str| SymbolRecord {
        id,
        namespace: "core".into(),
        kind: kind.into(),
        revision: 1,
        lifecycle: SymbolLifecycle::Active,
        redirects: Vec::new(),
        support: SupportSnapshot::default(),
    };

    let mut a = NativeOntologyStore::open(&path).unwrap();
    let mut b = NativeOntologyStore::open(&path).unwrap();
    a.upsert_symbol(&p, mk_sym(sym(1), "concept")).unwrap();
    b.upsert_symbol(&p, mk_sym(sym(2), "concept")).unwrap();
    a.upsert_symbol(&p, mk_sym(sym(3), "concept")).unwrap();

    // A05: both independent handle writes survived.
    let r = NativeOntologyStore::open(&path).unwrap();
    assert!(r.get_symbol(&p, sym(1)).is_some());
    assert!(r.get_symbol(&p, sym(2)).is_some());
    assert!(r.get_symbol(&p, sym(3)).is_some());

    // A06: 2-hop and 3-hop cycle prevention + duplicate merge rejection.
    let ev12 = a.merge_symbols(&p, vec![sym(1)], sym(2), ev(12)).unwrap();
    assert_eq!(
        a.merge_symbols(&p, vec![sym(1)], sym(2), ev(13)).err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(
        a.merge_symbols(&p, vec![sym(2)], sym(1), ev(21)).err(),
        Some(KernelError::Conflict)
    );
    a.merge_symbols(&p, vec![sym(2)], sym(3), ev(23)).unwrap();
    assert_eq!(
        a.merge_symbols(&p, vec![sym(3)], sym(1), ev(31)).err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(
        a.resolve_redirect_detailed(&p, sym(1)),
        RedirectResolution::Resolved(sym(3))
    );
    assert_eq!(
        a.resolve_redirect_detailed(&p, sym(99)),
        RedirectResolution::Missing
    );
    let _ = ev12;

    // A07: Incompatible reused successor rejected; split -> merge -> reverse restores Split lifecycle!
    a.upsert_symbol(&p, mk_sym(sym(10), "concept")).unwrap();
    a.upsert_symbol(&p, mk_sym(sym(11), "other_kind")).unwrap();
    assert_eq!(
        a.split_symbol(
            &p,
            sym(10),
            vec![(sym(11), "concept".into()), (sym(12), "concept".into())],
            ev(40),
        )
        .err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(
        a.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Active
    );

    let sp = a
        .split_symbol(
            &p,
            sym(10),
            vec![(sym(20), "concept".into()), (sym(21), "concept".into())],
            ev(41),
        )
        .unwrap();
    assert!(matches!(
        a.resolve_redirect_detailed(&p, sym(10)),
        RedirectResolution::Ambiguous(_)
    ));
    a.upsert_symbol(&p, mk_sym(sym(30), "concept")).unwrap();
    let mg = a.merge_symbols(&p, vec![sym(10)], sym(30), ev(42)).unwrap();
    assert_eq!(
        a.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Merged
    );
    a.reverse_event(&p, &mg.event_id, ev(43)).unwrap();
    // Reversing the merge MUST restore Split lifecycle (not leave Merged!).
    assert_eq!(
        a.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Split
    );
    // Repeated reversal rejected!
    assert_eq!(
        a.reverse_event(&p, &mg.event_id, ev(44)).err(),
        Some(KernelError::Conflict)
    );
    a.reverse_event(&p, &sp.event_id, ev(45)).unwrap();
    let r2 = NativeOntologyStore::open(&path).unwrap();
    assert_eq!(
        r2.get_symbol(&p, sym(10)).unwrap().lifecycle,
        SymbolLifecycle::Active
    );

    let _ = std::fs::remove_dir_all(&dir);
}
