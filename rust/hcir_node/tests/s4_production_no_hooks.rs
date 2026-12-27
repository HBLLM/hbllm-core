//! Default-feature (no test hooks) production API tests for delegation, motor reward, and plugins (`S4`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{HBPkgBundle, HBPkgManifest, PermissionScope, SemVer};
use hbllm_hcir_vm::{BranchMode, CognitiveMode, TransportOutcome, TrustedObservationRecord};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, PluginHost, SessionKey,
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
            description: format!("s4 {name}"),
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
fn s4_production_owner_clock_delegation_reward_and_plugins_without_hooks() {
    let secret = "s4-nohook-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!(
        "hbllm_s4_nohooks_{}_{}",
        std::process::id(),
        now_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let now = now_ms();
    let tok_rw = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s4".into(),
            key: SessionKey {
                tenant_id: "t_s4".into(),
                workspace_id: "w_s4".into(),
                principal_id: "worker_s4".into(),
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

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok_rw, now)
        .unwrap();

    // Register, delegate, concurrent claim/complete vs cancel -> exactly one terminal change!
    let _ = state.execute_capability(
        &grant,
        "agents.register",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"agent_id": "ag_s4", "role": "helper", "scopes": ["kb.read"]}),
    );
    let del = state.execute_capability(
        &grant,
        "agents.delegate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "agent_id": "ag_s4",
            "task": "one_terminal",
            "deadline_ms": now + 60_000,
            "idempotency_key": "s4-term-1"
        }),
    );
    let jid = del.payload["job_id"].as_str().unwrap().to_string();
    let lease = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .claim_agent_job(&jid)
        .unwrap()
        .worker_claim_token
        .unwrap();
    assert!(lease.starts_with("lease_") && lease.len() == 54);

    let s1 = state.clone();
    let g1 = grant.clone();
    let j1 = jid.clone();
    let s2 = state.clone();
    let g2 = grant.clone();
    let j2 = jid.clone();
    let t_done = std::thread::spawn(move || {
        s1.open_workspace_for_grant(&g1)
            .unwrap()
            .complete_agent_job(&j1, &lease, serde_json::json!({"done": true}))
    });
    let t_cancel = std::thread::spawn(move || {
        s2.open_workspace_for_grant(&g2)
            .unwrap()
            .cancel_agent_job(&j2)
    });
    let r_done = t_done.join().unwrap();
    let r_cancel = t_cancel.join().unwrap();
    assert_eq!(
        usize::from(r_done.is_ok()) + usize::from(r_cancel.is_ok()),
        1
    );

    // Concurrent reward consumption applies exactly one learning update.
    let sends = Arc::new(AtomicUsize::new(0));
    let sc = sends.clone();
    state.set_device_transport(Some(Arc::new(move |_| {
        sc.fetch_add(1, Ordering::SeqCst);
        TransportOutcome::VerifiedEffect("ack-s4".into())
    })));
    let part = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .workspace()
        .partition()
        .canonical_id();
    let dgen = state
        .device_owner
        .grant_device("dev_s4", &part, "worker_s4");
    let _ = state.execute_capability(
        &grant,
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "target": "dev_s4",
            "operation_id": "op-s4-1",
            "expected_postcondition_digest": "post-s4"
        }),
    );
    state
        .device_owner
        .register_trusted_source("src-s4")
        .unwrap();
    state
        .device_owner
        .record_trusted_observation(TrustedObservationRecord {
            observation_id: "obs-s4".into(),
            partition_key: part.clone(),
            actuator_id: "dev_s4".into(),
            device_generation: dgen,
            source_id: "src-s4".into(),
            observed_at_ms: now_ms(),
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-s4".into(),
            simulated: false,
        })
        .unwrap();
    state
        .device_owner
        .reconcile_scoped_observation_id(&part, "op-s4-1", "obs-s4")
        .unwrap();
    state
        .device_owner
        .issue_verified_reward_once(&part, "op-s4-1", now_ms())
        .unwrap();
    let rts: Vec<_> = (0..4)
        .map(|_| {
            let s = state.clone();
            let g = grant.clone();
            std::thread::spawn(move || s.consume_verified_reward(&g, "op-s4-1").unwrap())
        })
        .collect();
    let results: Vec<_> = rts.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|(applied, _)| *applied).count(), 1);
    assert!(results
        .iter()
        .all(|(_, total)| (*total - 1.0).abs() < 1e-12));

    // PluginHost normal install/resolve/uninstall/restart cycle.
    let abi = SemVer {
        major: 1,
        minor: 0,
        patch: 0,
    };
    let p_path = dir.join("plugins_nohook.json");
    let mut ph = PluginHost::open_or_create(&p_path, abi).unwrap();
    let imp = ph
        .install_bundle(&make_bundle("pkg_s4", "1.0.0"), "ns_s4")
        .unwrap();
    let reopened = PluginHost::open_or_create(&p_path, abi).unwrap();
    assert!(reopened
        .is_installed_in_namespace("pkg_s4", "ns_s4")
        .unwrap());
    ph.uninstall_by_owner("pkg_s4", "ns_s4", Some(&imp))
        .unwrap();
    let reopened2 = PluginHost::open_or_create(&p_path, abi).unwrap();
    assert!(!reopened2
        .is_installed_in_namespace("pkg_s4", "ns_s4")
        .unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}
