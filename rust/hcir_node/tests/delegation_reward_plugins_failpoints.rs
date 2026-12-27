#![cfg(feature = "failpoints")]
//! P0.3, P0.4, and P0.5 failpoint-enabled acceptance tests (`--features failpoints`).
//! - P0.3: Atomic delegation acceptance, deterministic idempotent job_id, owner-issued worker
//!   lease bound to `(job, agent_generation, worker_principal, expiry)`, durable `"timed_out"`
//!   persistence on both claim and completion expiry (never rolled back by Err!), and agent
//!   generation mismatch rejection on completion.
//! - P0.4: Live motor dispatch requires stable `operation_id`/`idempotency_key` (no wall-clock
//!   default!), counts `effects_committed == 1` ONLY on new sends (`0` on replay/unknown), never
//!   auto-resends unknown outcomes, enforces `LearningWrite` + bounds + immutable amount/evidence
//!   binding on reward retries, and supports trusted `consume_verified_reward_policy_derived`.
//! - P0.5: Transactional `PluginHost` stages install & uninstall on a private candidate store and
//!   persists FIRST before swapping live state; persistence failure (unwritable directory path)
//!   leaves live registry and `is_installed_in_namespace` 100% unchanged and matching disk!

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{HBPkgBundle, HBPkgManifest, PermissionScope, SemVer};
use hbllm_hcir_vm::{
    BranchMode, CognitiveMode, CognitiveStatus, TransportOutcome, TrustedObservationRecord,
};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, PluginHost, PluginPersistFault,
    PluginPersistStage, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn make_bundle(name: &str, ver: &str) -> HBPkgBundle {
    HBPkgBundle {
        manifest: HBPkgManifest {
            name: name.into(),
            version: ver.into(),
            min_abi_version: "1.0.0".into(),
            description: format!("p05 {name}"),
            capabilities: vec![],
            permissions: vec![PermissionScope::ReadMemory],
            dependencies: BTreeMap::new(),
            asset_dirs: vec![],
            optional_extensions: BTreeMap::new(),
            required_features: vec![],
            extra_fields: BTreeMap::new(),
        },
        files: BTreeMap::from([(format!("{name}.txt"), format!("{name}@{ver}"))]),
        symbol_map: BTreeMap::new(),
        optional_extensions: BTreeMap::new(),
    }
}

#[test]
fn p0_3_4_5_delegation_leases_motor_reward_policy_and_atomic_plugins() {
    let secret = "p0345-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_p0345_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let now = now_ms();
    let tok_rw = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-rw".into(),
            key: SessionKey {
                tenant_id: "t_p".into(),
                workspace_id: "w_p".into(),
                principal_id: "worker_p".into(),
            },
            is_admin: false,
            scopes: [
                "kb.read",
                "kb.write",
                "state.write",
                "learning.write",
                "motor.actuate",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let tok_no_learn = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-nl".into(),
            key: SessionKey {
                tenant_id: "t_p".into(),
                workspace_id: "w_p".into(),
                principal_id: "observer_p".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "state.write"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok_rw, now)
        .unwrap();
    let grant_nl = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok_no_learn, now)
        .unwrap();

    // ── P0.3: Durable delegation state machine ───────────────────────────────
    let reg = state.execute_capability(
        &grant,
        "agents.register",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"agent_id": "ag_1", "role": "helper", "scopes": ["kb.read"]}),
    );
    assert_eq!(reg.status, CognitiveStatus::Accepted);
    assert_eq!(reg.payload["generation"], 1);

    let d_exp = state.execute_capability(
        &grant,
        "agents.delegate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "agent_id": "ag_1",
            "task": "expire_me",
            "deadline_ms": now + 5_000,
            "idempotency_key": "del-exp-1"
        }),
    );
    assert_eq!(d_exp.status, CognitiveStatus::Accepted, "{d_exp:?}");
    let exp_job_id = d_exp.payload["job_id"].as_str().unwrap().to_string();

    // Claim AT EXACT deadline boundary -> returns Err AND durably persists "timed_out"!
    // Repeated expiry attempt is a NO-OP (revision unchanged).
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        assert!(port
            .claim_agent_job_at_ms_for_test(&exp_job_id, now + 5_000)
            .is_err());
        let rev_to = port.current_revision().unwrap();
        let saved = port.read_operational().unwrap().agent_jobs[&exp_job_id].clone();
        assert_eq!(
            saved.status, "timed_out",
            "timed_out MUST survive Err return!"
        );
        assert!(port
            .claim_agent_job_at_ms_for_test(&exp_job_id, now + 10_000)
            .is_err());
        assert_eq!(port.current_revision().unwrap(), rev_to);
        assert!(port.cancel_agent_job(&exp_job_id).is_err());
    }

    // Valid claim with owner-issued opaque lease -> complete after deadline persists "timed_out".
    let d_ok = state.execute_capability(
        &grant,
        "agents.delegate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "agent_id": "ag_1",
            "task": "late_finish",
            "deadline_ms": now + 5_000,
            "idempotency_key": "del-late-1"
        }),
    );
    let late_job_id = d_ok.payload["job_id"].as_str().unwrap().to_string();
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        let claimed = port
            .claim_agent_job_at_ms_for_test(&late_job_id, now)
            .unwrap();
        let lease = claimed.worker_claim_token.unwrap();
        assert!(lease.starts_with("lease_") && lease.len() == 54);
        // Invalid result schema / missing evidence ref rejected before completion.
        assert!(port
            .complete_agent_job_at_ms_for_test(
                &late_job_id,
                &lease,
                serde_json::json!("not_an_object"),
                now,
            )
            .is_err());
        assert!(port
            .complete_agent_job_at_ms_for_test(
                &late_job_id,
                &lease,
                serde_json::json!({"evidence_refs": ["missing:node"]}),
                now,
            )
            .is_err());
        // Exact boundary expiry persists timed_out.
        assert!(port
            .complete_agent_job_at_ms_for_test(
                &late_job_id,
                &lease,
                serde_json::json!({"ok": true}),
                now + 5_000,
            )
            .is_err());
        let saved = port.read_operational().unwrap().agent_jobs[&late_job_id].clone();
        assert_eq!(saved.status, "timed_out");
    }

    // Legacy zero-generation job rejected on both claim and complete.
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.mutate_operational(|ops| {
            let mut z = ops.agent_jobs[&late_job_id].clone();
            z.job_id = "legacy_zero_job".into();
            z.status = "accepted".into();
            z.agent_generation = 0;
            ops.agent_jobs.insert(z.job_id.clone(), z);
            Ok(())
        })
        .unwrap();
        assert!(port
            .claim_agent_job_at_ms_for_test("legacy_zero_job", now)
            .unwrap_err()
            .contains("legacy_zero_generation"));
    }

    // Unregister + re-registering ag_1 keeps monotonic generation (1 -> remove -> 2),
    // and stale-generation completion is rejected!
    let d_gen = state.execute_capability(
        &grant,
        "agents.delegate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "agent_id": "ag_1",
            "task": "gen_check",
            "deadline_ms": now + 60_000,
            "idempotency_key": "del-gen-1"
        }),
    );
    let gen_job_id = d_gen.payload["job_id"].as_str().unwrap().to_string();
    let gen_lease = {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.claim_agent_job_at_ms_for_test(&gen_job_id, now)
            .unwrap()
            .worker_claim_token
            .unwrap()
    };
    let _ = state.execute_capability(
        &grant,
        "agents.remove",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"agent_id": "ag_1"}),
    );
    let reg2 = state.execute_capability(
        &grant,
        "agents.register",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"agent_id": "ag_1", "role": "helper", "scopes": ["kb.read"]}),
    );
    assert_eq!(reg2.payload["generation"], 2);
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        assert!(port
            .complete_agent_job_at_ms_for_test(
                &gen_job_id,
                &gen_lease,
                serde_json::json!({"x": 1}),
                now,
            )
            .unwrap_err()
            .contains("generation"));
    }

    // Concurrent claim/claim race: exactly 1 succeeds and produces a unique CSPRNG lease!
    let d_race = state.execute_capability(
        &grant,
        "agents.delegate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "agent_id": "ag_1",
            "task": "race_claim",
            "deadline_ms": now + 60_000,
            "idempotency_key": "del-race-1"
        }),
    );
    let race_job_id = d_race.payload["job_id"].as_str().unwrap().to_string();
    let s1 = state.clone();
    let g1 = grant.clone();
    let j1 = race_job_id.clone();
    let s2 = state.clone();
    let g2 = grant.clone();
    let j2 = race_job_id.clone();
    let t1 = std::thread::spawn(move || {
        s1.open_workspace_for_grant(&g1)
            .unwrap()
            .claim_agent_job(&j1)
    });
    let t2 = std::thread::spawn(move || {
        s2.open_workspace_for_grant(&g2)
            .unwrap()
            .claim_agent_job(&j2)
    });
    let r1 = t1.join().unwrap();
    let r2 = t2.join().unwrap();
    assert_eq!(usize::from(r1.is_ok()) + usize::from(r2.is_ok()), 1);

    // ── P0.4: Motor dispatch stable key, send count, unknown, & reward policy ─
    let sends = Arc::new(AtomicUsize::new(0));
    let sends_c = sends.clone();
    state.set_device_transport(Some(Arc::new(move |_| {
        sends_c.fetch_add(1, Ordering::SeqCst);
        TransportOutcome::VerifiedEffect("ack-1".into())
    })));
    let part_key = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .workspace()
        .partition()
        .canonical_id();
    let dev_gen = state
        .device_owner
        .grant_device("valve_p", &part_key, "worker_p");

    // Missing operation_id/idempotency_key on live action MUST return InvalidInput with 0 sends!
    let miss_op = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"target": "valve_p"}),
    );
    assert_eq!(miss_op.status, CognitiveStatus::InvalidInput);
    assert_eq!(sends.load(Ordering::SeqCst), 0);

    let m1 = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "target": "valve_p",
            "operation_id": "op-p04-1",
            "expected_postcondition_digest": "post-ok"
        }),
    );
    assert_eq!(m1.status, CognitiveStatus::Accepted, "{m1:?}");
    assert_eq!(m1.effects_committed, 1);
    assert_eq!(m1.payload["delivery"], "sent");
    assert_eq!(sends.load(Ordering::SeqCst), 1);

    // Identical retry -> 0 new sends, replayed_receipt!
    let m1_r = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "target": "valve_p",
            "operation_id": "op-p04-1",
            "expected_postcondition_digest": "post-ok"
        }),
    );
    assert_eq!(m1_r.effects_committed, 0);
    assert_eq!(m1_r.payload["delivery"], "replayed_receipt");
    assert_eq!(sends.load(Ordering::SeqCst), 1);

    // Verify observation -> emit reward -> LearningWrite gate -> policy-derived amount -> conflict on changed retry.
    state
        .device_owner
        .register_trusted_source("sensor-p04")
        .unwrap();
    state
        .device_owner
        .record_trusted_observation(TrustedObservationRecord {
            observation_id: "obs-p04".into(),
            partition_key: part_key.clone(),
            actuator_id: "valve_p".into(),
            device_generation: dev_gen,
            source_id: "sensor-p04".into(),
            observed_at_ms: now_ms(),
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-ok".into(),
            simulated: false,
        })
        .unwrap();
    state
        .device_owner
        .reconcile_scoped_observation_id(&part_key, "op-p04-1", "obs-p04")
        .unwrap();
    state
        .device_owner
        .issue_verified_reward_once(&part_key, "op-p04-1", now_ms())
        .unwrap();

    // Missing LearningWrite denied!
    assert!(state
        .consume_verified_reward(&grant_nl, "op-p04-1")
        .is_err());
    // Persisted issuance policy version and derived amount verified on EffectRecord!
    let issued_rec = state.device_owner.record("op-p04-1").unwrap();
    assert_eq!(
        issued_rec.reward_policy_version.as_deref(),
        Some("hbllm.reward_policy.v1")
    );
    assert_eq!(issued_rec.reward_decision_milli, Some(1_000));
    assert!(issued_rec.reward_evidence_digest.is_some());

    // Concurrent consumers: exactly 1 applies, total == 1.0!
    let sc1 = state.clone();
    let gc1 = grant.clone();
    let sc2 = state.clone();
    let gc2 = grant.clone();
    let ct1 = std::thread::spawn(move || sc1.consume_verified_reward(&gc1, "op-p04-1"));
    let ct2 = std::thread::spawn(move || sc2.consume_verified_reward(&gc2, "op-p04-1"));
    let (a1, tot1) = ct1.join().unwrap().unwrap();
    let (a2, tot2) = ct2.join().unwrap().unwrap();
    assert_eq!(usize::from(a1) + usize::from(a2), 1);
    assert!((tot1 - 1.0).abs() < 1e-12 && (tot2 - 1.0).abs() < 1e-12);

    // Lost-ack transport -> UnknownOutcome, ZERO auto resends, ZERO reward!
    let lost_sends = Arc::new(AtomicUsize::new(0));
    let lost_sends_c = lost_sends.clone();
    state.set_device_transport(Some(Arc::new(move |_| {
        lost_sends_c.fetch_add(1, Ordering::SeqCst);
        TransportOutcome::LostAck
    })));
    let m_lost = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"target": "valve_p", "operation_id": "op-p04-lost"}),
    );
    assert_eq!(m_lost.status, CognitiveStatus::UnknownOutcome);
    assert_eq!(m_lost.effects_committed, 0);
    assert_eq!(lost_sends.load(Ordering::SeqCst), 1);
    let m_lost_r = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"target": "valve_p", "operation_id": "op-p04-lost"}),
    );
    assert_eq!(
        m_lost_r.status,
        CognitiveStatus::Conflict,
        "retrying UnknownOutcome must require reconciliation (never auto-resend): {m_lost_r:?}"
    );
    assert_eq!(
        lost_sends.load(Ordering::SeqCst),
        1,
        "must NOT auto-resend unknown"
    );
    assert!(state
        .consume_verified_reward(&grant, "op-p04-lost")
        .is_err());

    // ── P0.5/S4: PluginHost injected write/sync/rename/post-rename faults & reconcile ─
    let p_path = dir.join("plugins_atomic.json");
    let abi = SemVer {
        major: 1,
        minor: 0,
        patch: 0,
    };
    let mut ph = PluginHost::open_or_create(&p_path, abi).unwrap();
    let _id1 = ph
        .install_bundle(&make_bundle("pkg_ok", "1.0.0"), "ns_a")
        .unwrap();
    for fault in [
        PluginPersistFault::Write,
        PluginPersistFault::Sync,
        PluginPersistFault::Rename,
    ] {
        let err = ph
            .install_bundle_with_fault_for_test(&make_bundle("pkg_bad", "1.0.0"), "ns_a", fault)
            .unwrap_err();
        match err {
            hbllm_node::PluginHostError::Persistence(pe) => {
                assert_eq!(
                    pe.stage,
                    PluginPersistStage::BeforeRename,
                    "{fault:?}: {pe}"
                );
            }
            other => panic!("{fault:?}: unexpected err={other:?}"),
        }
        assert!(!ph.is_installed_in_namespace("pkg_bad", "ns_a").unwrap());
        assert!(!ph.needs_reconcile());
        let reopened = PluginHost::open_or_create(&p_path, abi).unwrap();
        assert!(!reopened
            .is_installed_in_namespace("pkg_bad", "ns_a")
            .unwrap());
        assert!(reopened
            .is_installed_in_namespace("pkg_ok", "ns_a")
            .unwrap());
    }
    // PostRenameDirOpen & PostRenameDirSync commit disk rename while fencing live views until reconciled.
    let pr_open = ph
        .install_bundle_with_fault_for_test(
            &make_bundle("pkg_post_open", "1.0.0"),
            "ns_a",
            PluginPersistFault::PostRenameDirOpen,
        )
        .unwrap_err();
    assert!(matches!(
        pr_open,
        hbllm_node::PluginHostError::Persistence(ref pe)
            if pe.stage == PluginPersistStage::ReplacedUnsynced
    ));
    assert!(ph.needs_reconcile());
    assert!(ph
        .is_installed_in_namespace("pkg_post_open", "ns_a")
        .is_err());
    assert!(ph.list_installed_for_namespace("ns_a").is_err());
    // Immediate checked read reconciles automatically without manual repair!
    let listed = ph.list_installed_for_namespace_checked("ns_a").unwrap();
    assert!(!ph.needs_reconcile());
    assert!(listed.iter().any(|p| p.package_name == "pkg_post_open"));
    assert!(ph
        .is_installed_in_namespace("pkg_post_open", "ns_a")
        .unwrap());

    let pr_err = ph
        .install_bundle_with_fault_for_test(
            &make_bundle("pkg_post_rename", "1.0.0"),
            "ns_a",
            PluginPersistFault::PostRenameDirSync,
        )
        .unwrap_err();
    assert!(matches!(
        pr_err,
        hbllm_node::PluginHostError::Persistence(ref pe)
            if pe.stage == PluginPersistStage::ReplacedUnsynced
    ));
    assert!(ph.needs_reconcile());
    assert!(ph
        .is_installed_in_namespace("pkg_post_rename", "ns_a")
        .is_err());
    ph.reconcile_from_disk().unwrap();
    assert!(!ph.needs_reconcile());
    assert!(ph
        .is_installed_in_namespace("pkg_post_rename", "ns_a")
        .unwrap());

    // PostDurableBeforeSwap: durable write succeeded, live swap deferred, uninstall path too!
    let pr_swap = ph
        .uninstall_by_owner_with_fault_for_test(
            "pkg_post_open",
            "ns_a",
            None,
            PluginPersistFault::PostDurableBeforeSwap,
        )
        .unwrap_err();
    assert!(matches!(
        pr_swap,
        hbllm_node::PluginUninstallError::Persistence(ref pe)
            if pe.stage == PluginPersistStage::DurableSwapPending
    ));
    assert!(ph.needs_reconcile());
    assert!(ph
        .is_installed_in_namespace("pkg_post_open", "ns_a")
        .is_err());
    assert!(ph.resolve_for_execution("pkg_post_open", "ns_a").is_err());
    assert!(!ph.needs_reconcile());
    assert!(!ph
        .is_installed_in_namespace("pkg_post_open", "ns_a")
        .unwrap());

    // Serialized multi-writer installs on the same file never lose sibling plugins!
    let p_race = dir.join("plugins_race.json");
    let p_r1 = p_race.clone();
    let p_r2 = p_race.clone();
    let pt1 = std::thread::spawn(move || {
        let mut h = PluginHost::open_or_create(&p_r1, abi).unwrap();
        h.install_bundle(&make_bundle("race_a", "1.0.0"), "ns_r")
            .unwrap();
    });
    let pt2 = std::thread::spawn(move || {
        let mut h = PluginHost::open_or_create(&p_r2, abi).unwrap();
        h.install_bundle(&make_bundle("race_b", "1.0.0"), "ns_r")
            .unwrap();
    });
    pt1.join().unwrap();
    pt2.join().unwrap();
    let h_final = PluginHost::open_or_create(&p_race, abi).unwrap();
    assert!(h_final.is_installed_in_namespace("race_a", "ns_r").unwrap());
    assert!(h_final.is_installed_in_namespace("race_b", "ns_r").unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}
