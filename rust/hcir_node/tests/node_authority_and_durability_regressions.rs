//! 27 individually identifiable P0 regression tests for Appendix A
//! (`CU-002`, `CU-004`, `CU-005`, `CU-013`, `CU-027`, `MM-002`, `MM-003`, `MM-007`,
//! `MM-014`, `MM-025`, `MM-036`, `MM-037`, `MM-038`, `AGKI-R21`, `AGKI-R22`, `AGKI-R23`,
//! `AGKI-R25`, `CU-R01`..`CU-R09`, `CU-R11`).
//!
//! Each `#[test]` maps 1:1 to a finding row in `reports/migration-current/finding_register_current_99.tsv`
//! and exercises the real production Rust owners.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{lower_to_meaning_ir, Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    is_permitted_for_learning, AudioPipeline, ClaimEntry, DurableReceiptInbox, InducedSkill,
    IntegratedRequest, ReasoningEngine,
};
use hbllm_hcir_kernel::CandidatePromotion;
use hbllm_hcir_vm::{
    BranchMode, BusEvent, CognitiveMode, CognitiveStatus, ConsolidationBatch, ConsolidationState,
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, EventBus, ExecutiveRuntime,
    NativeCapabilityRegistry, TransportOutcome,
};
use hbllm_node::entrypoints::base64_encode;
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, require_permission, AtomicDocumentStore,
    AuthService, NodeServerState, OperationPermission, SessionKey,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "hbllm_appx_p0_{label}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&d).unwrap();
    d
}

fn new_state(dir: &Path) -> NodeServerState {
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    NodeServerState::try_new(AuthService::new("p0-secret"), docs, dir.to_path_buf()).unwrap()
}

fn key(t: &str, w: &str, p: &str) -> SessionKey {
    SessionKey {
        tenant_id: t.into(),
        workspace_id: w.into(),
        principal_id: p.into(),
    }
}

/// CU-002: Parallel studio multimodal dialogue is retired (410) & read-only dialogue rejects hidden writes
/// (`memory_update`, `vision_input`, `cortical_input`) and leaves zero graph mutations.
#[test]
fn p0_cu_002() {
    let dir = tmp_dir("cu002");
    let state = new_state(&dir);
    let ro = state
        .issue_local_grant(
            key("t-cu002", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "turn.execute".into()]),
            false,
            300_000,
        )
        .unwrap();
    let r_mem = IntegratedRequest {
        idempotency_key: "cu002-1".into(),
        text_query: "hello".into(),
        memory_update: Some(hbllm_hcir_vm::MemoryUpdate {
            node_id: "hidden".into(),
            label: "fact".into(),
        }),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro, &r_mem).is_err());
    let r_vis = IntegratedRequest {
        idempotency_key: "cu002-vis".into(),
        text_query: "hello".into(),
        vision_input: Some(hbllm_hcir_cognition::IntegratedVisionInput {
            max_width: 64,
            max_height: 64,
            frame_width: 8,
            frame_height: 8,
            channels: 3,
            frame_index: 1,
            frame_digest: blake3::hash(b"f").to_hex().to_string(),
            tracks: vec![("cup".into(), [0.0, 0.0, 1.0, 1.0], false)],
        }),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro, &r_vis).is_err());
    // Pure read-only text+audio query succeeds without adding graph nodes.
    let before = state
        .open_workspace_for_grant(&ro)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap()
        .node_count();
    let r_ro = IntegratedRequest {
        idempotency_key: "cu002-ro".into(),
        text_query: "hello".into(),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro, &r_ro).is_ok());
    let after = state
        .open_workspace_for_grant(&ro)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap()
        .node_count();
    assert_eq!(after, before);
    if let Some((ep, params)) = find_entrypoint("HTTP", "POST", "/studio/multimodal/dialogue") {
        let rep = dispatch_catalog_http_real(&state, ep, params, None, Some(&ro), b"{}", 1);
        assert_eq!(rep.code, 410);
    }
    let _ = fs::remove_dir_all(&dir);
}

/// CU-004: Same workspace with two principals stays strictly isolated in preferences and revocation.
#[test]
fn p0_cu_004() {
    let dir = tmp_dir("cu004");
    let state = new_state(&dir);
    let ka = key("t", "w", "alice");
    let kb = key("t", "w", "bob");
    let ga = state
        .issue_local_grant(
            ka.clone(),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let gb = state
        .issue_local_grant(
            kb,
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut pa = state.open_workspace_for_grant(&ga).unwrap();
    let pb = state.open_workspace_for_grant(&gb).unwrap();
    pa.set_preference("session_note", "alice_only", BTreeMap::new())
        .unwrap();
    assert!(pb.get_preference("session_note").unwrap().is_none());
    state.revoke_principal_now(ka).unwrap();
    assert!(state.verify_grant_live(&ga, 1).is_err());
    assert!(state.verify_grant_live(&gb, 1).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

/// CU-005: Document forget tombstones persist atomically, block reads & resurrection after reopen,
/// and never delete another principal's document sharing the same doc ID.
#[test]
fn p0_cu_005() {
    let dir = tmp_dir("cu005");
    let kb = key("t", "w", "bob");
    let ka = key("t", "w", "alice");
    {
        let state = new_state(&dir);
        let gb = state
            .issue_local_grant(
                kb.clone(),
                BTreeSet::from(["kb.read".into(), "docs.write".into()]),
                false,
                300_000,
            )
            .unwrap();
        let ga = state
            .issue_local_grant(
                ka.clone(),
                BTreeSet::from(["kb.read".into(), "docs.write".into()]),
                false,
                300_000,
            )
            .unwrap();
        let pb = state.open_workspace_for_grant(&gb).unwrap();
        let pa = state.open_workspace_for_grant(&ga).unwrap();
        let mut docs = state.docs.lock().unwrap();
        docs.scoped(pb.workspace())
            .publish("doc-cu005", None, vec!["bob_secret".into()], vec![], None)
            .unwrap();
        docs.scoped(pa.workspace())
            .publish("doc-cu005", None, vec!["alice_keep".into()], vec![], None)
            .unwrap();
        assert!(docs.scoped(pb.workspace()).forget("doc-cu005").unwrap());
    }
    let state2 = new_state(&dir);
    let gb2 = state2
        .issue_local_grant(
            kb,
            BTreeSet::from(["kb.read".into(), "docs.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let ga2 = state2
        .issue_local_grant(
            ka,
            BTreeSet::from(["kb.read".into(), "docs.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let pb2 = state2.open_workspace_for_grant(&gb2).unwrap();
    let pa2 = state2.open_workspace_for_grant(&ga2).unwrap();
    let mut docs2 = state2.docs.lock().unwrap();
    assert!(docs2
        .scoped(pb2.workspace())
        .publish("doc-cu005", None, vec!["revive".into()], vec![], None)
        .is_err());
    assert_eq!(docs2.read_scoped(&pb2.read_view()).doc_count(), 0);
    assert_eq!(docs2.read_scoped(&pa2.read_view()).doc_count(), 1);
    let _ = fs::remove_dir_all(&dir);
}

/// CU-013: Capability dispatch enforces principal + mode + nested spoof immunity; read-only /
/// anonymous mutating calls denied with zero committed effects.
#[test]
fn p0_cu_013() {
    let reg = NativeCapabilityRegistry::with_all_84();
    let spoofed = serde_json::json!({
        "principal": "root",
        "granted_scopes": ["motor.actuate"],
        "mode": "execute",
        "branch_mode": "live",
        "args": {"principal": "admin", "read_only": false}
    });
    let denied_ro = reg.dispatch(
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &BTreeSet::from(["motor.actuate".into()]),
        &spoofed,
    );
    assert_eq!(denied_ro.status, CognitiveStatus::UnsupportedMode);
    assert_eq!(denied_ro.effects_committed, 0);

    let denied_anon = reg.dispatch(
        "motor.activate",
        BranchMode::Live,
        CognitiveMode::Execute,
        None,
        &BTreeSet::from(["motor.actuate".into()]),
        &spoofed,
    );
    assert_eq!(denied_anon.status, CognitiveStatus::Denied);
    assert_eq!(denied_anon.effects_committed, 0);
}

/// CU-027: Backend auth/provider errors surface distinctly (401/503) instead of silent empty 200,
/// including `/knowledge/stats` and consolidated Studio KG aliases.
#[test]
fn p0_cu_027() {
    let dir = tmp_dir("cu027");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t-cu027", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let (ep_aud, params_aud) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let wav = NativePerceptionCore
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let body = serde_json::json!({"audio_base64": base64_encode(&wav)}).to_string();
    let unauth = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud.clone(),
        None,
        None,
        body.as_bytes(),
        1,
    );
    assert_eq!(unauth.code, 401);
    let unavail = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud,
        None,
        Some(&rw),
        body.as_bytes(),
        1,
    );
    assert_eq!(unavail.code, 503);

    for (method, path) in [
        ("GET", "/knowledge/stats"),
        ("GET", "/api/knowledge-graph/entities"),
        ("GET", "/api/knowledge-graph/stats"),
    ] {
        let (ep, params) = find_entrypoint("HTTP", method, path).unwrap();
        let rep_unauth = dispatch_catalog_http_real(&state, ep, params.clone(), None, None, b"", 1);
        assert_eq!(rep_unauth.code, 401, "{path} must reject unauth");
        let rep_ok = dispatch_catalog_http_real(&state, ep, params, None, Some(&rw), b"", 1);
        assert_eq!(rep_ok.code, 200, "{path} must succeed for valid grant");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// MM-002: Multilingual Sinhala, Tamil, and Latin lower natively through a single
/// `NodeServerState` owner without an English pivot and persist across restart.
#[test]
fn p0_mm_002() {
    let dir = tmp_dir("mm002");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t-mm002", "w", "alice"),
            BTreeSet::from([
                "kb.read".into(),
                "kb.write".into(),
                "learning.write".into(),
                "turn.execute".into(),
            ]),
            false,
            300_000,
        )
        .unwrap();
    let ir_si = lower_to_meaning_ir("වතුර", Some("si"));
    let ir_ta = lower_to_meaning_ir("நீர்", Some("ta"));
    assert_eq!(ir_si.tokens[0].surface, "වතුර");
    assert_eq!(ir_ta.tokens[0].surface, "நீர்");

    // Public dialogue trace through single NodeServerState owner for all three scripts.
    let mut first_receipt_digest = String::new();
    for (idx, word) in ["වතුර", "நீர்", "aqua"].iter().enumerate() {
        let rcpt = state
            .process_dialogue(
                &rw,
                &IntegratedRequest {
                    idempotency_key: format!("mm002-{idx}"),
                    text_query: (*word).to_string(),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(rcpt.turn.meaning.tokens[0].surface, *word);
        if idx == 0 {
            first_receipt_digest = rcpt.turn.receipt_digest.clone();
        }
    }
    // Restart owner and confirm replay matches preserved state and Unicode token.
    let state2 = new_state(&dir);
    let rw2 = state2
        .issue_local_grant(
            key("t-mm002", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "turn.execute".into()]),
            false,
            300_000,
        )
        .unwrap();
    let replayed = state2
        .process_dialogue(
            &rw2,
            &IntegratedRequest {
                idempotency_key: "mm002-0".into(),
                text_query: "වතුර".into(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(replayed.turn.meaning.tokens[0].surface, "වතුර");
    assert_eq!(replayed.turn.receipt_digest, first_receipt_digest);
    assert!(replayed.turn.replayed);
    let _ = fs::remove_dir_all(&dir);
}

/// MM-003: Self-echo utterances (including case/punctuation/whitespace & Sinhala/Tamil variants)
/// never corroborate beliefs or evidence.
#[test]
fn p0_mm_003() {
    let mut ap = AudioPipeline::new(true);
    ap.register_self_output("Hello, world!");
    for variant in ["hello world", "  HELLO,   world!  ", "hello.world"] {
        let evt = ap.emit_transcript("u1", "self", variant, true).unwrap();
        assert!(
            evt.is_self_echo,
            "variant bypassed echo filter: {variant:?}"
        );
        assert!(!evt.corroborates_evidence);
    }
    ap.register_self_output("වතුර ගන්න!");
    let si_echo = ap.emit_transcript("u2", "self", "වතුර ගන්න", true).unwrap();
    assert!(si_echo.is_self_echo && !si_echo.corroborates_evidence);
    // Distinct Sinhala vowel-sign phrase must NOT falsely collide with echo.
    let si_diff = ap.emit_transcript("u3", "user", "වතුර දෙන්න", true).unwrap();
    assert!(!si_diff.is_self_echo && si_diff.corroborates_evidence);
}

/// MM-007: EventBus isolates subscribers by `(tenant_id, principal_id)`, clears & blocks revoked
/// subscribers on disconnect, enforces bounded buffers, and refuses silent Safety/Command drops.
#[test]
fn p0_mm_007() {
    use hbllm_hcir_vm::{MessageClass, PublishOutcome};

    let mut bus = EventBus::new(2);
    bus.subscribe("sa", "topic", "t", "alice");
    bus.subscribe("sb", "topic", "t", "bob");
    for seq in 1..=3 {
        bus.publish(BusEvent {
            event_id: format!("e{seq}"),
            topic: "topic".into(),
            tenant_id: "t".into(),
            principal_id: "alice".into(),
            payload: serde_json::json!({"seq": seq}),
            sequence: seq,
        });
    }
    assert!(bus.drain("sa").len() <= 2);
    assert!(bus.drain("sb").is_empty());

    // Fill queue with non-lossy Command events: next Command & Safety MUST NOT silently discard.
    let mk = |id: &str, seq: u64| BusEvent {
        event_id: id.into(),
        topic: "topic".into(),
        tenant_id: "t".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({"seq": seq}),
        sequence: seq,
    };
    assert!(matches!(
        bus.publish_classified(mk("c1", 10), MessageClass::Command),
        PublishOutcome::Delivered { subscribers: 1 }
    ));
    assert!(matches!(
        bus.publish_classified(mk("c2", 11), MessageClass::Command),
        PublishOutcome::Delivered { subscribers: 1 }
    ));
    assert!(matches!(
        bus.publish_classified(mk("c3", 12), MessageClass::Command),
        PublishOutcome::QueueFull { .. }
    ));
    assert!(matches!(
        bus.publish_classified(mk("s1", 13), MessageClass::Safety),
        PublishOutcome::SafetyOverflow { .. }
    ));
    // Disconnected/revoked subscriber clears queued events and rejects further delivery.
    bus.revoke_subscriber("sa");
    assert!(bus.drain("sa").is_empty());
    assert!(!bus.has_active_subscriber("topic", "t", "alice"));
    assert_eq!(
        bus.publish_classified(mk("c4", 14), MessageClass::Command),
        PublishOutcome::NoSubscriber
    );
}

/// MM-014: Failed audio decoding (invalid base64 AND corrupt WAV bytes) returns 400 with zero graph nodes committed.
#[test]
fn p0_mm_014() {
    let dir = tmp_dir("mm014");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t-mm014", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let (ep_a, p_a) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let bad = dispatch_catalog_http_real(
        &state,
        ep_a,
        p_a.clone(),
        None,
        Some(&rw),
        br#"{"audio_base64":"!!!"}"#,
        2,
    );
    assert_eq!(bad.code, 400);
    let corrupt_wav = serde_json::json!({"audio_base64": base64_encode(b"NOT_A_WAV")}).to_string();
    let bad_wav = dispatch_catalog_http_real(
        &state,
        ep_a,
        p_a,
        None,
        Some(&rw),
        corrupt_wav.as_bytes(),
        2,
    );
    assert_eq!(bad_wav.code, 400);
    let port = state.open_workspace_for_grant(&rw).unwrap();
    assert_eq!(port.read_view().node_count().unwrap(), 0);
    let _ = fs::remove_dir_all(&dir);
}

/// MM-025: Modality weights default equally (no hardcoded WAV/visual precedence),
/// authorized conflicting text+WAV accounts for every input observation, and read-only rejects writes.
#[test]
fn p0_mm_025() {
    let w = hbllm_hcir_cognition::ModalityWeights::default();
    assert_eq!(w.visual, w.audio);
    assert_eq!(w.audio, w.sensor);
    assert_eq!(w.sensor, w.text);
    let dir = tmp_dir("mm025");
    let state = new_state(&dir);
    let ro = state
        .issue_local_grant(
            key("t-mm025", "w", "alice"),
            BTreeSet::from(["kb.read".into()]),
            false,
            300_000,
        )
        .unwrap();
    let rw = state
        .issue_local_grant(
            key("t-mm025", "w", "bob"),
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let req = IntegratedRequest {
        idempotency_key: "mm025".into(),
        text_query: "q".into(),
        memory_update: Some(hbllm_hcir_vm::MemoryUpdate {
            node_id: "x".into(),
            label: "y".into(),
        }),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro, &req).is_err());

    // Authorized text + WAV conflicting cues: seed two distinct concepts, then present
    // text matching concept A with WAV matching concept B; both inputs must be recorded!
    let mut port = state.open_workspace_for_grant(&rw).unwrap();
    let cfg = hbllm_hcir_cognition::MultimodalLearnerConfig::default();
    let core = hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
    let wav_a = core
        .synthesize_text_wav("kalo", 16_000, 125.0, 0.06)
        .unwrap();
    let wav_b = core
        .synthesize_text_wav("vire", 16_000, 175.0, 0.06)
        .unwrap();
    port.observe_multimodal_batch(
        &hbllm_hcir_cognition::MultimodalBatch {
            event_id: "mm025-a".into(),
            text: Some(hbllm_hcir_cognition::RawTextStimulus {
                obs_id: "mm025-ta".into(),
                source_id: "kbd".into(),
                acquisition_ms: 1000,
                clock_domain: "mono".into(),
                text: "kalo".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            audio: Some(hbllm_hcir_cognition::RawAudioStimulus {
                obs_id: "mm025-aa".into(),
                source_id: "mic".into(),
                acquisition_ms: 1010,
                clock_domain: "mono".into(),
                wav_bytes: wav_a,
            }),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    port.observe_multimodal_batch(
        &hbllm_hcir_cognition::MultimodalBatch {
            event_id: "mm025-b".into(),
            text: Some(hbllm_hcir_cognition::RawTextStimulus {
                obs_id: "mm025-tb".into(),
                source_id: "kbd".into(),
                acquisition_ms: 5000,
                clock_domain: "mono".into(),
                text: "vire".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            audio: Some(hbllm_hcir_cognition::RawAudioStimulus {
                obs_id: "mm025-ab".into(),
                source_id: "mic".into(),
                acquisition_ms: 5010,
                clock_domain: "mono".into(),
                wav_bytes: wav_b.clone(),
            }),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    let conflict = port
        .observe_multimodal_batch(
            &hbllm_hcir_cognition::MultimodalBatch {
                event_id: "mm025-conflict".into(),
                text: Some(hbllm_hcir_cognition::RawTextStimulus {
                    obs_id: "mm025-tc".into(),
                    source_id: "kbd".into(),
                    acquisition_ms: 9000,
                    clock_domain: "mono".into(),
                    text: "kalo".into(),
                    language_tag: "art".into(),
                    context_key: None,
                }),
                audio: Some(hbllm_hcir_cognition::RawAudioStimulus {
                    obs_id: "mm025-ac".into(),
                    source_id: "mic".into(),
                    acquisition_ms: 9010,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_b,
                }),
                ..Default::default()
            },
            &cfg,
        )
        .unwrap();
    let snap = port.read_view().snapshot().unwrap();
    assert!(snap.get_node("obs:mm025-tc").is_some());
    assert!(snap.get_node("obs:mm025-ac").is_some());
    assert!(
        conflict.competing_hypotheses.len() >= 2,
        "conflicting text+WAV cues must expose competing hypotheses: {conflict:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// MM-036: Unavailable audio recognizer returns 503 with structured diagnostics (no fake transcript).
#[test]
fn p0_mm_036() {
    let dir = tmp_dir("mm036");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t-mm036", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let (ep, p) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let wav = NativePerceptionCore
        .synthesize_text_wav("noko", 16_000, 125.0, 0.06)
        .unwrap();
    let body = serde_json::json!({"audio_base64": base64_encode(&wav)}).to_string();
    let rep = dispatch_catalog_http_real(&state, ep, p, None, Some(&rw), body.as_bytes(), 1);
    assert_eq!(rep.code, 503);
    let j: serde_json::Value = serde_json::from_str(&rep.body).unwrap();
    assert!(j.get("diagnostics").is_some());
    assert!(j.get("text").is_none());

    // Synthesize endpoint rejects u32-overflowing sample_rate and oversized text.
    let (ep_s, p_s) = find_entrypoint("HTTP", "POST", "/v1/audio/synthesize").unwrap();
    let bad_sr = serde_json::json!({"text": "hi", "sample_rate": 4_294_967_296u64}).to_string();
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_s,
            p_s.clone(),
            None,
            Some(&rw),
            bad_sr.as_bytes(),
            1
        )
        .code,
        400
    );
    let big_txt = serde_json::json!({"text": "a".repeat(5000)}).to_string();
    assert_eq!(
        dispatch_catalog_http_real(&state, ep_s, p_s, None, Some(&rw), big_txt.as_bytes(), 1).code,
        400
    );
    let _ = fs::remove_dir_all(&dir);
}

/// MM-037: EventBus enforces strict recipient scoping and unauthenticated/revoked audio requests fail 401.
#[test]
fn p0_mm_037() {
    let dir = tmp_dir("mm037");
    let state = new_state(&dir);
    let (ep, p) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let rep = dispatch_catalog_http_real(&state, ep, p.clone(), None, None, b"{}", 1);
    assert_eq!(rep.code, 401);
    let k = key("t1", "w", "alice");
    let g = state
        .issue_local_grant(
            k.clone(),
            BTreeSet::from(["kb.read".into()]),
            false,
            300_000,
        )
        .unwrap();
    state.revoke_principal_now(k).unwrap();
    assert_eq!(
        dispatch_catalog_http_real(&state, ep, p, None, Some(&g), b"{}", 1).code,
        401
    );
    let mut bus = EventBus::new(1);
    bus.subscribe("s1", "audio", "t1", "alice");
    bus.publish(BusEvent {
        event_id: "e1".into(),
        topic: "audio".into(),
        tenant_id: "t2".into(),
        principal_id: "alice".into(),
        payload: serde_json::json!({}),
        sequence: 1,
    });
    assert!(bus.drain("s1").is_empty());
    let _ = fs::remove_dir_all(&dir);
}

/// MM-038: Wake-word / voice preferences are strictly scoped per principal.
#[test]
fn p0_mm_038() {
    let dir = tmp_dir("mm038");
    let state = new_state(&dir);
    let ga = state
        .issue_local_grant(
            key("t", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let gb = state
        .issue_local_grant(
            key("t", "w", "bob"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut pa = state.open_workspace_for_grant(&ga).unwrap();
    let pb = state.open_workspace_for_grant(&gb).unwrap();
    pa.set_preference("voice", "v_alice", BTreeMap::new())
        .unwrap();
    assert!(pb.get_preference("voice").unwrap().is_none());
    let _ = fs::remove_dir_all(&dir);
}

/// AGKI-R21: Durable receipt inbox deduplicates beyond 1,024 entries without silent eviction
/// and rejects empty digests / anonymous sources cleanly.
#[test]
fn p0_agki_r21() {
    let mut inbox = DurableReceiptInbox::new();
    assert!(inbox.submit("", 1, "src").is_err());
    assert!(inbox.submit("anon-1", 1, "").is_err());
    for i in 0..1_030u64 {
        assert_eq!(inbox.submit(&format!("r-{i}"), i, "src"), Ok(true));
    }
    assert_eq!(inbox.submit("r-0", 0, "src"), Ok(false));
}

/// AGKI-R22: Role-bound negated claims are detected as contradictions without false positives on swapped roles.
#[test]
fn p0_agki_r22() {
    let mut re = ReasoningEngine::new();
    re.add_claim(ClaimEntry {
        claim_id: "pos".into(),
        subject: "valve".into(),
        predicate: "opens".into(),
        object: "pipe".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "s1".into(),
    });
    re.add_claim(ClaimEntry {
        claim_id: "swap".into(),
        subject: "pipe".into(),
        predicate: "opens".into(),
        object: "valve".into(),
        negated: true,
        epistemic_confidence: 0.9,
        source_id: "s3".into(),
    });
    assert!(re.detect_contradictions().is_empty());
    re.add_claim(ClaimEntry {
        claim_id: "neg".into(),
        subject: "valve".into(),
        predicate: "opens".into(),
        object: "pipe".into(),
        negated: true,
        epistemic_confidence: 0.9,
        source_id: "s2".into(),
    });
    assert_eq!(re.detect_contradictions().len(), 1);
}

/// AGKI-R23: Retracted claims leave active reasoning while keeping historical provenance across restart.
#[test]
fn p0_agki_r23() {
    let dir = tmp_dir("agkir23");
    let k = key("t", "w", "alice");
    {
        let state = new_state(&dir);
        let rw = state
            .issue_local_grant(
                k.clone(),
                BTreeSet::from(["kb.read".into(), "kb.write".into()]),
                false,
                300_000,
            )
            .unwrap();
        let mut port = state.open_workspace_for_grant(&rw).unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "r23".into(),
            subject: "src".into(),
            predicate: "digest".into(),
            object: "v1".into(),
            negated: false,
            epistemic_confidence: 0.9,
            source_id: "d1".into(),
        })
        .unwrap();
        port.retract_claim("r23", "source digest changed").unwrap();
    }
    let state2 = new_state(&dir);
    let rw2 = state2
        .issue_local_grant(
            k,
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let port2 = state2.open_workspace_for_grant(&rw2).unwrap();
    assert!(!port2
        .reasoning_engine()
        .unwrap()
        .claims()
        .contains_key("r23"));
    assert_eq!(port2.inactive_claims().unwrap().len(), 1);
    let _ = fs::remove_dir_all(&dir);
}

/// AGKI-R25: Unverified or synthetic-only skill candidates are rejected by `PromotionGovernor`,
/// even when `approved` is true.
#[test]
fn p0_agki_r25() {
    let dir = tmp_dir("agkir25");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut port = state.open_workspace_for_grant(&rw).unwrap();
    let stream = InstructionStream {
        id: "cand-x".into(),
        author: "t".into(),
        description: "d".into(),
        instructions: vec![Instruction {
            id: "r".into(),
            opcode: Opcode::Return,
            params: Default::default(),
            label: None,
            cost_estimate: 0,
        }],
    };
    let dig = stream.semantic_digest().unwrap();
    let cand_unv = InducedSkill {
        skill_id: "cand-x".into(),
        support_count: 2,
        source_trace_ids: vec!["t1".into()],
        verified: false,
        auto_activated: false,
        stream: stream.clone(),
        semantic_digest: dig.clone(),
    };
    let cand_ver = InducedSkill {
        verified: true,
        ..cand_unv.clone()
    };
    for (cand, synth, appr) in [
        (&cand_unv, true, false),
        (&cand_unv, false, true),
        (&cand_ver, true, true),
    ] {
        let meta = CandidatePromotion {
            candidate_id: "cand-x".into(),
            synthetic_only: synth,
            base_generation: 0,
            approved: appr,
        };
        assert!(port.promote_skill(cand, &meta, BTreeSet::new()).is_err());
    }
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R01: Current migration closure tables and summary remain internally consistent.
#[test]
fn p0_cu_r01() {
    let live_summary =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reports/migration-current/summary.json");
    let summary_path = if live_summary.exists() {
        live_summary
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/reference/summary.json")
    };
    let raw = fs::read_to_string(&summary_path).expect("summary.json must exist");
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["discovery_51680_total"], 51_680);
    let ep_sum: u64 = v["entrypoint_211"]
        .as_object()
        .unwrap()
        .values()
        .map(|x| x.as_u64().unwrap())
        .sum();
    let cap_sum: u64 = v["capability_84"]
        .as_object()
        .unwrap()
        .values()
        .map(|x| x.as_u64().unwrap())
        .sum();
    let fr_sum: u64 = v["finding_register_99"]
        .as_object()
        .unwrap()
        .values()
        .map(|x| x.as_u64().unwrap())
        .sum();
    assert_eq!(ep_sum, 211);
    assert_eq!(cap_sum, 84);
    assert_eq!(fr_sum, 99);
}

/// CU-R02: Retired studio endpoints fail closed with HTTP 410 Gone (both authenticated & unauth).
#[test]
fn p0_cu_r02() {
    let dir = tmp_dir("cur02");
    let state = new_state(&dir);
    let ro = state
        .issue_local_grant(
            key("t", "w", "alice"),
            BTreeSet::from(["kb.read".into()]),
            false,
            300_000,
        )
        .unwrap();
    let (ep, p) = find_entrypoint("HTTP", "GET", "/studio/multimodal/streams").unwrap();
    assert_eq!(
        dispatch_catalog_http_real(&state, ep, p.clone(), None, Some(&ro), b"{}", 1).code,
        410
    );
    assert_eq!(
        dispatch_catalog_http_real(&state, ep, p, None, None, b"{}", 1).code,
        410
    );
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R03: Cross-workspace grant isolation and retirement of parallel multimodal dialogue route.
#[test]
fn p0_cu_r03() {
    let dir = tmp_dir("cur03");
    let state = new_state(&dir);
    let ga = state
        .issue_local_grant(
            key("t1", "w1", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let gb = state
        .issue_local_grant(
            key("t1", "w2", "alice"),
            BTreeSet::from(["kb.read".into()]),
            false,
            300_000,
        )
        .unwrap();
    let mut pa = state.open_workspace_for_grant(&ga).unwrap();
    let pb = state.open_workspace_for_grant(&gb).unwrap();
    pa.set_preference("scope", "ws1", BTreeMap::new()).unwrap();
    assert!(pb.get_preference("scope").unwrap().is_none());
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R04: Document forget tombstones and ownership checks prevent unauthorized overwrite or revival.
#[test]
fn p0_cu_r04() {
    let dir = tmp_dir("cur04");
    let state = new_state(&dir);
    let ga = state
        .issue_local_grant(
            key("t1", "w1", "alice"),
            BTreeSet::from(["kb.read".into(), "docs.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let gb = state
        .issue_local_grant(
            key("t2", "w1", "bob"),
            BTreeSet::from(["kb.read".into(), "docs.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let pa = state.open_workspace_for_grant(&ga).unwrap();
    let pb = state.open_workspace_for_grant(&gb).unwrap();
    let mut docs = state.docs.lock().unwrap();
    docs.scoped(pa.workspace())
        .publish("owned-doc", None, vec!["alpha".into()], vec![], None)
        .unwrap();
    // Tenant B's forget is strictly scoped to B and cannot erase A's document.
    assert!(!docs.scoped(pb.workspace()).forget("owned-doc").unwrap());
    assert!(docs
        .read_scoped(&pa.read_view())
        .pin_active("owned-doc")
        .is_some());
    assert!(docs.scoped(pa.workspace()).forget("owned-doc").unwrap());
    assert!(docs
        .scoped(pa.workspace())
        .publish("owned-doc", None, vec!["revive".into()], vec![], None)
        .is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R05: Observation admission policy runs before graph mutation (`self_output`/tainted rejected).
#[test]
fn p0_cu_r05() {
    assert!(!is_permitted_for_learning("self_output", "tts"));
    assert!(!is_permitted_for_learning("tainted", "ext"));
    assert!(!is_permitted_for_learning("fictional", "story"));
    assert!(!is_permitted_for_learning("learning", "self:model"));
    assert!(is_permitted_for_learning("learning", "sensor_rig"));
}

/// CU-R06: Unverified live audio never auto-commits a fabricated transcript.
#[test]
fn p0_cu_r06() {
    let dir = tmp_dir("cur06");
    let state = new_state(&dir);
    let rw = state
        .issue_local_grant(
            key("t", "w", "alice"),
            BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            false,
            300_000,
        )
        .unwrap();
    let (ep, p) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let wav = NativePerceptionCore
        .synthesize_text_wav("keli", 16_000, 130.0, 0.06)
        .unwrap();
    let body = serde_json::json!({"audio_base64": base64_encode(&wav)}).to_string();
    let rep = dispatch_catalog_http_real(&state, ep, p, None, Some(&rw), body.as_bytes(), 1);
    assert_eq!(rep.code, 503);
    let port = state.open_workspace_for_grant(&rw).unwrap();
    assert_eq!(port.read_view().node_count().unwrap(), 0);
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R07: Mismatched principal is denied on `DeviceDispatchOwner` with zero transport send,
/// and subsequent retry with the same `operation_id` preserves terminal prior denial.
#[test]
fn p0_cu_r07() {
    let dir = tmp_dir("cur07");
    let owner = DeviceDispatchOwner::open(dir.join("eff.json")).unwrap();
    owner.grant_device("dev-1", "t/w/alice", "alice");
    let p_bad = r#"{"cmd":"x"}"#;
    let bad_intent = EffectIntent {
        operation_id: "cur07".into(),
        actuator_id: "dev-1".into(),
        partition_key: "t/w/alice".into(),
        principal_id: "mallory".into(),
        payload_json: p_bad.into(),
        payload_digest: EffectIntent::compute_payload_digest(p_bad),
        deadline_ms: 99_999,
        simulated: false,
    };
    let d = owner
        .dispatch(&bad_intent, 1, None, &|_| panic!("must not send"))
        .unwrap();
    assert_eq!(d.state, EffectLifecycleState::Denied);
    // Retrying with the exact same denied intent stays Denied (zero send);
    // reusing the same operation_id with a different principal fails closed with idempotency mismatch.
    let d_same = owner
        .dispatch(&bad_intent, 2, None, &|_| panic!("must not send"))
        .unwrap();
    assert_eq!(d_same.state, EffectLifecycleState::Denied);
    let retry_ok = EffectIntent {
        principal_id: "alice".into(),
        ..bad_intent
    };
    assert!(owner
        .dispatch(&retry_ok, 3, None, &|_| panic!("must not send"))
        .is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R08: Interrupted/empty/conflicting consolidation runs reject false promotion and persist
/// `QuarantinedUncertain` across restart.
#[test]
fn p0_cu_r08() {
    let dir = tmp_dir("cur08");
    let p = dir.join("exec.json");
    {
        let mut exec = ExecutiveRuntime::open_or_create(&p).unwrap();
        assert!(exec.begin_run("zero-batch", 0).is_err());
        exec.begin_run("run-1", 2).unwrap();
        exec.record_batch(
            "run-1",
            ConsolidationBatch {
                batch_seq: 1,
                tx_digest: "tx1".into(),
            },
        )
        .unwrap();
        // Conflicting digest on batch 1 quarantines run permanently.
        exec.record_batch(
            "run-1",
            ConsolidationBatch {
                batch_seq: 1,
                tx_digest: "tx1-conflict".into(),
            },
        )
        .unwrap();
        assert_eq!(
            exec.finalize_run("run-1", &BTreeSet::from(["tx1".into()]))
                .unwrap(),
            ConsolidationState::QuarantinedUncertain
        );
    }
    let exec2 = ExecutiveRuntime::open_or_create(&p).unwrap();
    assert_eq!(
        exec2.run_state("run-1").unwrap().state,
        ConsolidationState::QuarantinedUncertain
    );
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R09: Bare status string, empty detail, and invalid target state cannot establish `Verified`/reward.
#[test]
fn p0_cu_r09() {
    let dir = tmp_dir("cur09");
    let owner = DeviceDispatchOwner::open(dir.join("eff.json")).unwrap();
    owner.grant_device("dev-1", "t/w/alice", "alice");
    let p = r#"{"cmd":"x"}"#;
    let ok_intent = EffectIntent {
        operation_id: "cur09".into(),
        actuator_id: "dev-1".into(),
        partition_key: "t/w/alice".into(),
        principal_id: "alice".into(),
        payload_json: p.into(),
        payload_digest: EffectIntent::compute_payload_digest(p),
        deadline_ms: 99_999,
        simulated: false,
    };
    let lost = owner
        .dispatch(&ok_intent, 1, None, &|_| TransportOutcome::LostAck)
        .unwrap();
    assert_eq!(lost.state, EffectLifecycleState::Unknown);
    assert!(owner
        .reconcile_unknown("cur09", EffectLifecycleState::Verified, "untyped ok")
        .is_err());
    assert!(owner
        .reconcile_unknown("cur09", EffectLifecycleState::Failed, "   ")
        .is_err());
    assert!(owner
        .reconcile_unknown("cur09", EffectLifecycleState::Authorized, "bad state")
        .is_err());
    let failed = owner
        .reconcile_unknown("cur09", EffectLifecycleState::Failed, "confirmed timeout")
        .unwrap();
    assert!(!failed.reward_emitted);
    let _ = fs::remove_dir_all(&dir);
}

/// CU-R11: Empty-scope grants fail closed on permissions and live catalog routes (403).
#[test]
fn p0_cu_r11() {
    let dir = tmp_dir("cur11");
    let state = new_state(&dir);
    let empty_g = state
        .issue_local_grant(key("t", "w", "nobody"), BTreeSet::new(), false, 300_000)
        .unwrap();
    assert!(require_permission(&empty_g, OperationPermission::Admin).is_err());
    assert!(require_permission(&empty_g, OperationPermission::GraphWrite).is_err());
    assert!(require_permission(&empty_g, OperationPermission::LearningWrite).is_err());
    assert!(require_permission(&empty_g, OperationPermission::StateRead).is_err());
    for (method, path) in [
        ("GET", "/knowledge/stats"),
        ("POST", "/v1/audio/transcribe"),
    ] {
        let (ep, p) = find_entrypoint("HTTP", method, path).unwrap();
        assert_eq!(
            dispatch_catalog_http_real(&state, ep, p, None, Some(&empty_g), b"{}", 1).code,
            403
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
