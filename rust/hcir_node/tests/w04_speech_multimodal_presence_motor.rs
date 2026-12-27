//! W04 acceptance test:
//! 1. VM `multimodal.synthesize_speech` shares the real pure-Rust WAV engine with HTTP
//!    `POST /v1/audio/synthesize` (matching RIFF/WAVE header, PCM16, byte length, sample rate),
//!    and self-generated audio (`allowed_use: "self_output"`) is rejected from self-reinforcement.
//! 2. VM `multimodal.learn_visual` rejects label-only shortcuts and routes real RGBA pixels
//!    through `MultimodalCycleLearner::observe_batch_fused`!
//! 3. Presence leases support register -> generation-checked heartbeat (stale gen rejected!)
//!    -> active filtering -> capability-based `best` -> single-owner acknowledged `handoff`
//!    (old device authority ends exactly once!).
//! 4. Motor dispatch routes through `DeviceDispatchOwner` (fail-closed without physical transport),
//!    and the idempotent reward consumer applies EXACTLY ONE learning delta across retry & restart!

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_vm::{RewardOutboxState, TransportOutcome, TrustedObservationRecord};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn http_json(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    token: &str,
    body: &serde_json::Value,
) -> (u16, serde_json::Value) {
    let raw = body.to_string();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, tail) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (
        code,
        serde_json::from_str(tail).unwrap_or(serde_json::Value::Null),
    )
}

#[test]
fn w04_wav_speech_mm_learner_presence_leases_motor_and_idempotent_reward() {
    let secret = "w04-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_w04_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-w04".into(),
            key: SessionKey {
                tenant_id: "t_w04".into(),
                workspace_id: "w_w04".into(),
                principal_id: "dana".into(),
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
            expires_at_ms: now_ms() + 120_000,
            issued_epoch: 0,
        })
        .unwrap();

    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
        let grant = state
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok, now_ms())
            .unwrap();
        let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
        let addr = srv.local_addr();

        // 1. Speech WAV parity between HTTP and MCP capability!
        let (hc, http_wav) = http_json(
            addr,
            "POST",
            "/v1/audio/synthesize",
            &tok,
            &serde_json::json!({"text": "hello world", "sample_rate": 16000}),
        );
        assert_eq!(hc, 200, "{http_wav}");
        let (_, vm_wav) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "multimodal.synthesize_speech",
                    "arguments": {"text": "hello world", "sample_rate": 16000}
                }
            }),
        );
        assert_eq!(vm_wav["result"]["status"], "ok", "{vm_wav}");
        assert_eq!(
            vm_wav["result"]["payload"]["bytes_len"],
            http_wav["bytes_len"]
        );
        assert_eq!(
            vm_wav["result"]["payload"]["audio_wav_b64"],
            http_wav["audio_base64"]
        );
        assert_eq!(vm_wav["result"]["payload"]["self_generated"], true);

        // Self-generated audio MUST be denied if fed back for learning!
        let (_, self_learn) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "multimodal.learn_speech",
                    "arguments": {
                        "label": "echo_self",
                        "wav_base64": vm_wav["result"]["payload"]["audio_wav_b64"],
                        "allowed_use": vm_wav["result"]["payload"]["allowed_use"],
                        "provenance": vm_wav["result"]["payload"]["provenance"]
                    }
                }
            }),
        );
        assert_eq!(self_learn["result"]["status"], "denied", "{self_learn}");
        assert_eq!(self_learn["result"]["effects_committed"], 0);

        // Label-only visual shortcut MUST be rejected!
        let (_, bad_vis) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "multimodal.learn_visual", "arguments": {"label": "fake"}}
            }),
        );
        assert_eq!(bad_vis["result"]["status"], "invalid_input", "{bad_vis}");

        // Valid real RGBA batch routes through MultimodalCycleLearner!
        let (_, good_vis) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "multimodal.learn_visual",
                    "arguments": {
                        "label": "block_red",
                        "width": 2,
                        "height": 2,
                        "rgba": [255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255]
                    }
                }
            }),
        );
        assert_eq!(good_vis["result"]["status"], "accepted", "{good_vis}");
        assert_eq!(
            good_vis["result"]["payload"]["routed_through"],
            "MultimodalCycleLearner"
        );

        // 2. Presence leases, generation-aware heartbeat, best selection, single-owner handoff!
        let (r1c, r1) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/register",
            &tok,
            &serde_json::json!({"device_id": "phone_1", "device_type": "mobile", "capabilities": ["audio", "mic"], "current_session_id": "sess_42", "lease_ttl_ms": 60000}),
        );
        assert_eq!(r1c, 200, "{r1}");
        let g1 = r1["generation"].as_u64().unwrap();
        let (r2c, _) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/register",
            &tok,
            &serde_json::json!({"device_id": "desk_1", "device_type": "desktop", "capabilities": ["audio", "display"], "lease_ttl_ms": 60000}),
        );
        assert_eq!(r2c, 200);

        // Stale heartbeat generation rejected!
        let (hc_stale, _) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/phone_1/heartbeat",
            &tok,
            &serde_json::json!({"generation": g1 + 99}),
        );
        assert_eq!(hc_stale, 409);

        let (hc_ok, hok) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/phone_1/heartbeat",
            &tok,
            &serde_json::json!({"generation": g1}),
        );
        assert_eq!(hc_ok, 200, "{hok}");

        let (_, best) = http_json(
            addr,
            "GET",
            "/v1/devices/presence/best?capabilities=audio,display",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(best["device_id"], "desk_1", "{best}");

        // Handoff without ack rejected!
        let (noack_c, _) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/handoff",
            &tok,
            &serde_json::json!({"session_id": "sess_42", "from_device": "phone_1", "to_device": "desk_1", "ack": false}),
        );
        assert_eq!(noack_c, 409);

        let (ho_c, ho) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/handoff",
            &tok,
            &serde_json::json!({"session_id": "sess_42", "from_device": "phone_1", "to_device": "desk_1", "ack": true}),
        );
        assert_eq!(ho_c, 200, "{ho}");
        assert_eq!(ho["handoff_ack"], true);

        // Second handoff from old device fails (old authority ended exactly once!).
        let (ho2_c, _) = http_json(
            addr,
            "POST",
            "/v1/devices/presence/handoff",
            &tok,
            &serde_json::json!({"session_id": "sess_42", "from_device": "phone_1", "to_device": "desk_1", "ack": true}),
        );
        assert_eq!(ho2_c, 409);

        // 3. Motor fails closed without physical transport; simulated -> outbox -> idempotent reward consumer!
        let (_, m_unavail) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "motor.activate", "arguments": {"target": "lamp_1"}}
            }),
        );
        assert_eq!(
            m_unavail["result"]["status"], "unavailable_provider",
            "{m_unavail}"
        );
        assert_eq!(m_unavail["result"]["effects_committed"], 0);

        state.set_device_transport(Some(Arc::new(|_| {
            TransportOutcome::VerifiedEffect("hw-ack-1".into())
        })));
        let part_key = state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .workspace()
            .partition()
            .canonical_id();
        let dev_gen = state.device_owner.grant_device("lamp_1", &part_key, "dana");
        let (_, m_live) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "motor.activate",
                    "arguments": {
                        "target": "lamp_1",
                        "operation_id": "op-w04-1",
                        "expected_postcondition_digest": "post-lamp-on"
                    }
                }
            }),
        );
        assert_eq!(m_live["result"]["status"], "accepted", "{m_live}");

        // Register trusted observer -> reconcile -> emit reward -> consume EXACTLY ONCE!
        state
            .device_owner
            .register_trusted_source("sensor-lux-1")
            .unwrap();
        state
            .device_owner
            .record_trusted_observation(TrustedObservationRecord {
                observation_id: "obs-lux-1".into(),
                partition_key: part_key.clone(),
                actuator_id: "lamp_1".into(),
                device_generation: dev_gen,
                source_id: "sensor-lux-1".into(),
                observed_at_ms: now_ms(),
                allowed_use: "live_verification".into(),
                observed_postcondition_digest: "post-lamp-on".into(),
                simulated: false,
            })
            .unwrap();
        state
            .device_owner
            .reconcile_scoped_observation_id(&part_key, "op-w04-1", "obs-lux-1")
            .unwrap();
        assert!(state
            .device_owner
            .issue_verified_reward_once(&part_key, "op-w04-1", now_ms())
            .unwrap());
        let (first_apply, total1) = state
            .consume_verified_reward_once(&grant, "op-w04-1", 1.5)
            .unwrap();
        assert!(first_apply);
        assert!((total1 - 1.5).abs() < 1e-9);
        assert_eq!(
            state.device_owner.record("op-w04-1").unwrap().reward_state,
            RewardOutboxState::Acknowledged
        );

        // Retry MUST NOT double-apply!
        let (second_apply, total2) = state
            .consume_verified_reward_once(&grant, "op-w04-1", 1.5)
            .unwrap();
        assert!(!second_apply);
        assert!((total2 - 1.5).abs() < 1e-9);

        drop(srv);
        drop(state);
    }

    // Restart check: reward consumer remains idempotent across restart!
    {
        let auth2 = AuthService::new(secret);
        let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
        let grant2 = state2
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok, now_ms())
            .unwrap();
        let (after_restart_apply, total3) = state2
            .consume_verified_reward_once(&grant2, "op-w04-1", 1.5)
            .unwrap();
        assert!(!after_restart_apply);
        assert!((total3 - 1.5).abs() < 1e-9);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
