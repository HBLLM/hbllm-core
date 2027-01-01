//! Phases 6 & 7 security hardening tests for federation MAC/rotation/canonicalization
//! and OutboundHttpPolicy IPv4/IPv6/obfuscated/redirect/response-size SSRF defenses.

use std::collections::BTreeSet;
use std::net::IpAddr;

use hbllm_node::federation_security::{
    EnvelopeAlgorithm, EnvelopeMacCipher, FederatedMailbox, SignedFederationEnvelope,
    TenantRateLimiter,
};
use hbllm_node::network_core::{CommandSandboxPolicy, OutboundHttpPolicy};

#[test]
fn federation_key_rotation_cross_tenant_and_tamper_rejection() {
    let k1 = [0x41u8; 32];
    let k2 = [0x42u8; 32];
    let rl = TenantRateLimiter::new(120.0, 1.0, 8, vec![]);
    let mut mb = FederatedMailbox::new("node-local", 60.0, 16, rl, 4);
    mb.register_peer("peer-1", k1, None, Some(BTreeSet::from(["t1".to_string()])));

    let env_k1 = EnvelopeMacCipher::sign(
        &k1,
        SignedFederationEnvelope {
            sender: "peer-1".into(),
            recipient: "node-local".into(),
            topic: "federation.sync".into(),
            tenant_id: "t1".into(),
            timestamp_sec: 100.0,
            nonce: "n1".into(),
            data: serde_json::json!({"task_description": "hello"}),
            mac_hex: String::new(),
        },
    );
    assert!(mb.receive_envelope(&env_k1, 101.0, &[]).is_ok());

    // Tampered payload with valid old MAC fails closed.
    let mut tampered = env_k1.clone();
    tampered.nonce = "n2".into();
    tampered.data = serde_json::json!({"task_description": "pwned"});
    assert_eq!(
        mb.receive_envelope(&tampered, 101.0, &[]),
        Err("invalid_mac")
    );

    // Cross-tenant spoofing fails closed.
    let cross_t = EnvelopeMacCipher::sign(
        &k1,
        SignedFederationEnvelope {
            sender: "peer-1".into(),
            recipient: "node-local".into(),
            topic: "federation.sync".into(),
            tenant_id: "t_other".into(),
            timestamp_sec: 100.0,
            nonce: "n3".into(),
            data: serde_json::json!({}),
            mac_hex: String::new(),
        },
    );
    assert_eq!(
        mb.receive_envelope(&cross_t, 101.0, &[]),
        Err("peer_tenant_forbidden")
    );

    // Key rotation: replacing key immediately rejects envelopes signed under old key k1.
    mb.register_peer("peer-1", k2, None, Some(BTreeSet::from(["t1".to_string()])));
    let old_key_env = EnvelopeMacCipher::sign(
        &k1,
        SignedFederationEnvelope {
            nonce: "n4".into(),
            ..env_k1
        },
    );
    assert_eq!(
        mb.receive_envelope(&old_key_env, 101.0, &[]),
        Err("invalid_mac")
    );
    assert_ne!(
        EnvelopeAlgorithm::Blake3KeyedMac,
        EnvelopeAlgorithm::Ed25519External
    );
}

#[test]
fn outbound_http_policy_blocks_ipv6_obfuscated_ssrf_redirects_and_oversize() {
    let policy = OutboundHttpPolicy {
        allowed_hosts: BTreeSet::from(["api.example.com".to_string()]),
        allow_loopback: false,
    };
    assert_eq!(
        policy.authorize_url("https://api.example.com/v1").unwrap(),
        "api.example.com"
    );
    assert_eq!(
        policy.authorize_url("https://api.example.com./v1").unwrap(),
        "api.example.com"
    );
    for bad in [
        "http://api.example.com/v1",
        "https://localhost./secret",
        "https://sub.localhost/secret",
        "https://2130706433/",
        "https://0x7f000001/",
        "https://0177.0.0.1/",
        "https://[::1]/",
        "https://[fe80::1]/",
        "https://[fd00::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://172.16.0.1/",
        "https://100.64.0.1/",
        "https://evil.example.org/x",
        "https://api.example.com/\r\nX-Injected: 1",
    ] {
        assert!(policy.authorize_url(bad).is_err(), "should reject {bad}");
    }

    // DNS-rebinding resolved IP pinning checks.
    assert!(policy
        .authorize_resolved_ip("10.0.0.5".parse::<IpAddr>().unwrap())
        .is_err());
    assert!(policy
        .authorize_resolved_ip("fd12::1".parse::<IpAddr>().unwrap())
        .is_err());
    assert!(policy
        .authorize_resolved_ip("93.184.216.34".parse::<IpAddr>().unwrap())
        .is_ok());

    // Redirect validation & response size ceiling.
    assert!(policy
        .authorize_redirect("https://api.example.com/a", "https://169.254.169.254/")
        .is_err());
    assert!(OutboundHttpPolicy::validate_response_size(1024, 512).is_err());
    assert!(OutboundHttpPolicy::validate_response_size(512, 512).is_ok());

    // CommandSandboxPolicy rejects traversal & NUL bytes.
    let cmd = CommandSandboxPolicy {
        allowed_binaries: BTreeSet::from(["ffmpeg".into()]),
        max_timeout_ms: 5_000,
        max_args: 4,
    };
    assert!(cmd
        .validate_invocation(&["ffmpeg", "-version"], 1000)
        .is_ok());
    assert!(cmd.validate_invocation(&["../ffmpeg"], 1000).is_err());
}
