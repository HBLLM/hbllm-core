//! M1 native contract suite covering G13–G16, G20–G24, R20A, and fresh-process reopen.

use std::collections::{BTreeSet, HashMap};
use std::process::Command;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    ClaimKind, DurableWorkspaceStore, Envelope, EvidenceId, Host, KernelError, ProjectionKind,
    PublicationLedger, PublishOutcome, ReadView, ReplayReceipt, SupportEntry, SupportSnapshot,
    SymbolId, TruthMaintenance,
};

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

fn read_only_check(view: &ReadView, id: &str) -> Result<Option<String>, KernelError> {
    Ok(view
        .get_node(id)?
        .and_then(|n| n.properties.get("label").cloned()))
}

#[test]
fn g13_g14_g15_g16_workspace_authority_and_revocation() {
    let host = Host::new();
    assert!(matches!(
        host.open("t1", "w1", "alice"),
        Err(KernelError::Denied)
    ));

    // Identical local node IDs stay isolated across tenant, workspace, and principal.
    for (t, w, p, label) in [
        ("t1", "w1", "alice", "secret-t1-w1-a"),
        ("t2", "w1", "alice", "secret-t2-w1-a"),
        ("t1", "w2", "alice", "secret-t1-w2-a"),
        ("t1", "w1", "bob", "secret-t1-w1-b"),
    ] {
        host.set_access(t, w, p, true).unwrap();
        let ws = host.open(t, w, p).unwrap();
        assert_eq!(read_only_check(&ws.read_view(), "shared_id"), Ok(None));
        ws.commit_port()
            .upsert_node(node("shared_id", label))
            .unwrap();
    }

    let old_alice = host.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        read_only_check(&old_alice.read_view(), "shared_id"),
        Ok(Some("secret-t1-w1-a".to_string()))
    );

    // Revocation + regrant must never revive the old handle.
    host.revoke("t1", "w1", "alice").unwrap();
    assert_eq!(old_alice.read_view().node_count(), Err(KernelError::Denied));
    host.set_access("t1", "w1", "alice", true).unwrap();
    assert_eq!(
        old_alice.commit_port().upsert_node(node("x", "blocked")),
        Err(KernelError::Denied)
    );

    let new_alice = host.open("t1", "w1", "alice").unwrap();
    assert_eq!(new_alice.read_view().node_count(), Ok(1));
}

#[test]
fn g20_stale_worker_delete_recreate_and_duplicate_receipt() {
    let mut ledger = PublicationLedger::new();
    let _t1 = ledger
        .commit_document("p1", "doc", "r1", "v1", ProjectionKind::SearchIndex)
        .unwrap();
    let t2 = ledger
        .commit_document(
            "p1",
            "doc",
            "replacement",
            "v1",
            ProjectionKind::SearchIndex,
        )
        .unwrap();
    let t3 = ledger
        .commit_document("p1", "doc", "sunflower", "v1", ProjectionKind::SearchIndex)
        .unwrap();

    assert_eq!(
        ledger.publish_projection(&t3, "sunflower"),
        PublishOutcome::Published
    );
    assert_eq!(
        ledger.publish_projection(&t3, "sunflower"),
        PublishOutcome::DuplicateReceipt
    );
    assert_eq!(
        ledger.publish_projection(&t2, "replacement"),
        PublishOutcome::Superseded
    );
    assert_eq!(ledger.pending_count("p1"), 0);

    // Tombstone derives deletion obligations; recreation is blocked until cleanup confirms.
    let _tomb_gen = ledger.commit_tombstone("p1", "doc").unwrap();
    assert_eq!(
        ledger.publish_projection(&t3, "sunflower"),
        PublishOutcome::Superseded
    );
    assert_eq!(
        ledger.commit_document("p1", "doc", "recreated", "v1", ProjectionKind::SearchIndex),
        Err(KernelError::Conflict)
    );
    for dt in ledger.pending_deletion_tickets_for("p1") {
        assert_eq!(ledger.begin_deletion(&dt), PublishOutcome::Published);
        assert_eq!(ledger.confirm_deletion(&dt), PublishOutcome::Published);
    }
    let t_new = ledger
        .commit_document("p1", "doc", "recreated", "v1", ProjectionKind::SearchIndex)
        .unwrap();
    assert!(t_new.incarnation > t3.incarnation);
    assert!(t_new.generation > t3.generation);
    assert_eq!(
        ledger.publish_projection(&t3, "sunflower"),
        PublishOutcome::Superseded
    );
    assert_eq!(
        ledger.publish_projection(&t_new, "recreated"),
        PublishOutcome::Published
    );
}

#[test]
fn g21_r20a_mandatory_rejection_fixture() {
    let _ = ClaimKind::Observation;
    let src_a = EvidenceId([1; 16]);
    let src_b = EvidenceId([2; 16]);

    let after_whole = SupportSnapshot::default()
        .add_source(
            src_a,
            SupportEntry {
                version: 7,
                weight_millionths: 900_000,
            },
        )
        .unwrap()
        .unwrap()
        .plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 200_000,
        })
        .unwrap()
        .unwrap();

    // Equal-version source behind whole override v8 is rejected (item 3).
    assert_eq!(
        after_whole.add_source(
            src_b,
            SupportEntry {
                version: 8,
                weight_millionths: 700_000,
            },
        ),
        Err(KernelError::StaleRevision)
    );

    // Strictly newer source B at v9 succeeds.
    let s = after_whole
        .add_source(
            src_b,
            SupportEntry {
                version: 9,
                weight_millionths: 700_000,
            },
        )
        .unwrap()
        .unwrap();

    let gen_before = s.generation;
    assert_eq!(s.effective_support_millionths(), 700_000);

    // Reject whole .1 v8 (stale), whole 0 v8 (stale), identical .2 v8 (stale), and stale v7 without mutating.
    assert_eq!(
        s.plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 100_000,
        }),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(
        s.plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 0,
        }),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(
        after_whole.plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 200_000,
        }),
        Ok(None)
    );
    assert_eq!(
        after_whole.plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 100_000,
        }),
        Err(KernelError::Conflict)
    );
    assert_eq!(
        s.plan_whole_override(SupportEntry {
            version: 7,
            weight_millionths: 0,
        }),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(s.generation, gen_before);
    assert_eq!(s.effective_support_millionths(), 700_000);

    // Accept whole .15 v10 and increment generation exactly once.
    let next = s
        .plan_whole_override(SupportEntry {
            version: 10,
            weight_millionths: 150_000,
        })
        .unwrap()
        .unwrap();
    assert_eq!(next.generation, gen_before + 1);
    assert_eq!(next.effective_support_millionths(), 150_000);
}

#[test]
fn g22_truth_maintenance_independent_proofs_and_cycle_rejection() {
    let flight = SymbolId([1; 16]);
    let bird = SymbolId([2; 16]);
    let drone = SymbolId([3; 16]);
    let cycle_a = SymbolId([10; 16]);
    let cycle_b = SymbolId([11; 16]);

    let mut tms = TruthMaintenance::new();
    tms.assert_root(bird);
    tms.assert_root(drone);
    tms.add_proof(flight, BTreeSet::from([bird]));
    tms.add_proof(flight, BTreeSet::from([drone]));
    // Unsupported cycle must never become grounded.
    tms.add_proof(cycle_a, BTreeSet::from([cycle_b]));
    tms.add_proof(cycle_b, BTreeSet::from([cycle_a]));

    let s1 = tms.supported_claims();
    assert!(s1.contains(&flight));
    assert!(!s1.contains(&cycle_a));
    assert!(!s1.contains(&cycle_b));

    // Retract bird: flight survives via independent drone proof.
    tms.retract_root(bird);
    assert!(tms.supported_claims().contains(&flight));

    // Retract drone: flight loses last support.
    tms.retract_root(drone);
    assert!(!tms.supported_claims().contains(&flight));
}

#[test]
fn g23_g24_envelope_versions_and_replay_receipt() {
    let mut env = Envelope::new("{\"ok\":true}");
    env.optional_extensions
        .insert("future.opt".to_string(), "keep-me".to_string());
    assert!(env.validate(&BTreeSet::new()).is_ok());

    env.required_features.insert("future.req".to_string());
    assert!(matches!(
        env.validate(&BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));
    assert!(env
        .validate(&BTreeSet::from(["future.req".to_string()]))
        .is_ok());

    let events = vec!["e1".to_string(), "e2".to_string()];
    let r1 = ReplayReceipt::compute(&events, 42, 7, "abc123");
    let r2 = ReplayReceipt::compute(&events, 42, 7, "abc123");
    assert_eq!(r1, r2);
}

#[test]
fn standalone_fixture_runner_roundtrips_across_processes() {
    let dir = std::env::temp_dir().join(format!("hbllm_m1_reopen_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("workspace.json");

    let bin = env!("CARGO_BIN_EXE_hcir-fixture-runner");
    let init_out = Command::new(bin)
        .args(["init", snap.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        init_out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    let saved_hash = String::from_utf8_lossy(&init_out.stdout).trim().to_string();
    assert_eq!(saved_hash.len(), 64);

    let verify_out = Command::new(bin)
        .args(["verify", snap.to_str().unwrap(), &saved_hash])
        .output()
        .unwrap();
    assert!(
        verify_out.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );

    // Also verify fresh in-process reopen into a new Host.
    let host2 = Host::new();
    host2.set_access("local", "default", "owner", true).unwrap();
    let ws2 = host2.open("local", "default", "owner").unwrap();
    let (loaded_hash, _disk_digest, tx_rev) = DurableWorkspaceStore::restore_owned(
        &snap,
        &host2,
        &ws2,
        None,
        &std::collections::BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(loaded_hash, saved_hash);
    assert!(tx_rev >= 3);
    assert!(host2.pending_tickets(&ws2).unwrap().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}
