//! Wave 6 parity tests for `hbllm/network/{circuit_breaker,discovery/registry}.py`,
//! `hbllm/perception/providers/provider_provenance.py`, and fail-closed HTTP/command sandboxes.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_node::network_core::{
    CircuitBreaker, CircuitState, CommandSandboxPolicy, MockPerceptionProvider,
    NetworkCapabilityRegistry, OutboundHttpPolicy, PerceptionProviderPort, ProviderProvenance,
};

#[test]
fn w6_circuit_breaker_transitions_backoff_and_stale_generation_fencing() {
    let mut cb = CircuitBreaker::new("node-a", 2, 10.0, 40.0, 1).unwrap();
    assert_eq!(cb.state(), CircuitState::Closed);

    let g1 = cb.allow_request(0.0).unwrap();
    cb.record_failure(g1, 1.0);
    assert_eq!(cb.state(), CircuitState::Closed);
    cb.record_failure(g1, 2.0);
    assert_eq!(cb.state(), CircuitState::Open);
    assert!(cb.allow_request(5.0).is_none());

    // After recovery_timeout (10s), transitions to HalfOpen; stale gen ignored.
    let gh = cb.allow_request(13.0).unwrap();
    assert_eq!(cb.state(), CircuitState::HalfOpen);
    assert!(cb.allow_request(13.5).is_none()); // half_open_max_calls == 1
    cb.record_failure(g1, 14.0);
    assert_eq!(cb.stale_ignored, 1);
    assert_eq!(cb.state(), CircuitState::HalfOpen);

    // Failure in HalfOpen re-opens with doubled backoff (20s).
    cb.record_failure(gh, 15.0);
    assert_eq!(cb.state(), CircuitState::Open);
    assert!(cb.allow_request(30.0).is_none());
    let gh2 = cb.allow_request(36.0).unwrap();
    cb.record_success(gh2);
    assert_eq!(cb.state(), CircuitState::Closed);
}

#[test]
fn w6_network_capability_registry_ttl_eviction_and_ranking() {
    let mut reg = NetworkCapabilityRegistry::new(30.0);
    reg.register(
        "remote-fast",
        &["speech.asr"],
        "ws",
        50,
        12.0,
        0.2,
        false,
        10.0,
        None,
    );
    reg.register(
        "local-slow",
        &["speech.asr"],
        "inproc",
        80,
        25.0,
        0.1,
        true,
        10.0,
        None,
    );
    reg.register(
        "stale-node",
        &["speech.asr"],
        "ws",
        50,
        1.0,
        0.0,
        false,
        0.0,
        Some(5.0),
    );

    let hits = reg.lookup("speech.asr", 15.0);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].node_id, "local-slow"); // local preferred
    assert_eq!(hits[1].node_id, "remote-fast");

    assert_eq!(reg.prune_stale(15.0), 1);
    assert_eq!(reg.total_evictions, 1);
    assert!(reg.deregister("remote-fast"));
    assert_eq!(reg.lookup("speech.asr", 15.0).len(), 1);
}

#[test]
fn w6_provider_provenance_and_fail_closed_http_command_sandboxes() {
    let prov = ProviderProvenance {
        provider: "moonshine".into(),
        model: "moonshine-base".into(),
        version: "1.2.0".into(),
        device: "cpu".into(),
        extra: BTreeMap::new(),
    };
    assert_eq!(prov.identifier(), "moonshine/moonshine-base/v1.2.0");

    let provider = MockPerceptionProvider {
        prov: prov.clone(),
        modality: "audio".into(),
    };
    assert!(provider.infer(&[]).is_err());
    let ev = provider.infer(b"pcm-samples").unwrap();
    assert_eq!(ev.provenance, prov);
    assert!(ev.summary.starts_with("mock:"));

    // Outbound HTTP SSRF & allowlist guard.
    let http = OutboundHttpPolicy {
        allowed_hosts: BTreeSet::from(["api.example.com".to_string()]),
        allow_loopback: false,
    };
    assert_eq!(
        http.authorize_url("https://api.example.com/v1").unwrap(),
        "api.example.com"
    );
    assert!(http.authorize_url("http://api.example.com/v1").is_err());
    assert!(http.authorize_url("https://127.0.0.1/secret").is_err());
    assert!(http
        .authorize_url("https://169.254.169.254/latest")
        .is_err());
    assert!(http.authorize_url("https://evil.example.org/").is_err());

    // Command sandbox policy.
    let cmd = CommandSandboxPolicy {
        allowed_binaries: BTreeSet::from(["ffmpeg".to_string()]),
        max_timeout_ms: 5_000,
        max_args: 8,
    };
    assert!(cmd
        .validate_invocation(&["ffmpeg", "-version"], 1000)
        .is_ok());
    assert!(cmd.validate_invocation(&["sh", "-c", "id"], 1000).is_err());
    assert!(cmd.validate_invocation(&["/usr/bin/ffmpeg"], 1000).is_err());
    assert!(cmd.validate_invocation(&["ffmpeg", "a\0b"], 1000).is_err());
    assert!(cmd.validate_invocation(&["ffmpeg"], 99_999).is_err());
}

#[test]
fn w6_node_server_state_wires_profiles_circuit_breaker_and_outbound_policy() {
    use hbllm_node::{AtomicDocumentStore, AuthService, NodeServerState};
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w6_live_{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    let auth = AuthService::new("0123456789abcdef0123456789abcdef");
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = NodeServerState::new(auth, docs, dir.clone());

    assert_eq!(state.language_profiles.len(), 5);
    assert_eq!(
        state.language_profiles["ta"].preferred_adposition_surface("மேல்"),
        Some("மீது")
    );
    // Outbound HTTP fails closed by default.
    assert!(state
        .authorize_outbound_url("https://evil.example.org/")
        .is_err());
    // Per-peer circuit breaker opens after 3 failures and re-opens after recovery.
    for t in [0.0, 1.0, 2.0] {
        let g = state.allow_peer_request("peer-x", t).unwrap();
        state.record_peer_outcome("peer-x", g, false, t);
    }
    assert!(state.allow_peer_request("peer-x", 3.0).is_none());
    let gh = state.allow_peer_request("peer-x", 10.0).unwrap();
    state.record_peer_outcome("peer-x", gh, true, 10.0);
    assert!(state.allow_peer_request("peer-x", 11.0).is_some());

    let _ = std::fs::remove_dir_all(&dir);
}
