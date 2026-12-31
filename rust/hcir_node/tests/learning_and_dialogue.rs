//! Integration tests for `/v1/learning/*` reusing HBLLM's existing Rust learning system
//! (`ConstructionGrammar`, `anti_unify_tokens`, `induce_repeated_skills`, `promote_skill`,
//! `fold_trace_with_library`, `resolve_4_step`), persistent `DialogueState`, unknown `claim_id`
//! rejection, true LRU session eviction, and `route_catalog()` completeness.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_node::learning_api::{
    handle_fold_trace, handle_list_constructions, handle_promote_skill, handle_record_trace,
    handle_resolve_unknown, handle_teach_construction,
};
use hbllm_node::server::{route_catalog, NodeServerState};
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("hbllm_learn_dlg_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn setup(label: &str) -> (PathBuf, Arc<NodeServerState>, hbllm_node::VerifiedGrant) {
    let dir = tmp_dir(label);
    let secret = "0123456789abcdef0123456789abcdef";
    let auth = AuthService::new(secret);
    let claims = AuthClaims {
        token_id: "tok_learn".into(),
        key: SessionKey {
            tenant_id: "t_test".into(),
            workspace_id: "ws_learn".into(),
            principal_id: "trainer".into(),
        },
        is_admin: false,
        scopes: [
            "kb.read",
            "kb.write",
            "state.read",
            "state.write",
            "learning.write",
            "turn.execute",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 300_000,
        issued_epoch: 0,
    };
    let tok = auth.mint_bearer_hs256(&claims).unwrap();
    let grant = auth.verify_bearer_grant(&tok, now_ms()).unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    (dir, state, grant)
}

fn sample_trace(id: &str, extra: bool) -> serde_json::Value {
    let mut ins = vec![
        serde_json::json!({"id": "i1", "opcode": "EXECUTE", "params": {"capability": "policy.verify"}, "cost_estimate": 1}),
        serde_json::json!({"id": "i2", "opcode": "EXECUTE", "params": {"capability": "draft.prepare"}, "cost_estimate": 1}),
    ];
    if extra {
        ins.push(serde_json::json!({"id": "i3", "opcode": "EXECUTE", "params": {"capability": "draft.notify"}, "cost_estimate": 1}));
    }
    ins.push(
        serde_json::json!({"id": "ret", "opcode": "RETURN", "params": {}, "cost_estimate": 0}),
    );
    serde_json::json!({
        "id": id,
        "author": "test",
        "description": "workflow trace",
        "instructions": ins,
    })
}

fn parse_body(reply: &hbllm_node::HttpReply) -> serde_json::Value {
    serde_json::from_str(&reply.body).unwrap()
}

#[test]
fn route_catalog_lists_all_learning_routes() {
    let routes: BTreeSet<(&str, &str)> = route_catalog()
        .into_iter()
        .map(|r| (r.method, r.path))
        .collect();
    for expected in [
        ("POST", "/v1/learning/teach-construction"),
        ("GET", "/v1/learning/constructions"),
        ("POST", "/v1/learning/trace"),
        ("POST", "/v1/learning/promote-skill"),
        ("POST", "/v1/learning/fold-trace"),
        ("POST", "/v1/learning/resolve-unknown"),
        ("POST", "/v1/learning/teach-reply"),
        ("POST", "/v1/learning/consolidate-experience"),
        ("POST", "/v1/learning/experience-feedback"),
        ("POST", "/v1/learning/train-batch"),
    ] {
        assert!(
            routes.contains(&expected),
            "route_catalog missing {expected:?}"
        );
    }
}

#[test]
fn rust_learning_pipeline_anti_unify_promote_fold_and_pattern_f() {
    let (dir, state, grant) = setup("pipeline");

    // 1. Teach construction via anti_unify_tokens (equal-length examples)
    let r_teach = handle_teach_construction(
        &state,
        &grant,
        &serde_json::json!({
            "language_tag": "en",
            "target_capability": "action.rfq_draft",
            "intent": "rfq_draft",
            "domain": "commerce",
            "slot_names": ["target"],
            "examples": ["wholesale quote for tea", "wholesale quote for cinnamon"],
        }),
    );
    assert_eq!(r_teach.code, 200, "{}", r_teach.body);
    let b_teach = parse_body(&r_teach);
    assert_eq!(
        b_teach["anti_unified_pattern"],
        serde_json::json!(["wholesale", "quote", "for", "?v0"])
    );
    assert_eq!(b_teach["trace_recorded"], true);

    // 1b. Unequal-length examples automatically use LCS anti-unification (`?*v0`).
    let r_lcs = handle_teach_construction(
        &state,
        &grant,
        &serde_json::json!({
            "language_tag": "en",
            "target_capability": "action.booking_request",
            "intent": "booking_request",
            "domain": "commerce",
            "examples": ["reserve room", "reserve deluxe ocean villa tonight"],
        }),
    );
    assert_eq!(r_lcs.code, 200, "{}", r_lcs.body);
    let b_lcs = parse_body(&r_lcs);
    assert_eq!(b_lcs["alignment"], "lcs_variable");
    assert_eq!(
        b_lcs["anti_unified_pattern"],
        serde_json::json!(["reserve", "?*v0"])
    );

    // 1c. ExperienceMemory rejects self_output, learns verified human replies, and induces LCS templates!
    let r_self = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "utterance": "hi",
            "verified_response": "hallucinated",
            "source_kind": "self_output",
        }),
    );
    assert_eq!(r_self.code, 403);
    let r_ep1 = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_greet_1",
            "language_tag": "en",
            "utterance": "hi",
            "verified_response": "Hello! Doing great — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    assert_eq!(r_ep1.code, 200, "{}", r_ep1.body);
    let r_ep2 = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_greet_2",
            "language_tag": "en",
            "utterance": "hi how are you today",
            "verified_response": "Hello! Doing great — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    assert_eq!(r_ep2.code, 200, "{}", r_ep2.body);
    let r_cons = hbllm_node::learning_api::handle_consolidate_experience(
        &state,
        &grant,
        &serde_json::json!({"min_support": 2}),
    );
    assert_eq!(r_cons.code, 200, "{}", r_cons.body);
    assert_eq!(parse_body(&r_cons)["induced_count"], 1);
    let r_fb = hbllm_node::learning_api::handle_experience_feedback(
        &state,
        &grant,
        &serde_json::json!({"episode_id": "ep_greet_2", "positive": true, "weight": 1.0}),
    );
    assert_eq!(r_fb.code, 200, "{}", r_fb.body);

    let r_list = handle_list_constructions(&state, &grant);
    assert_eq!(r_list.code, 200);
    assert_eq!(parse_body(&r_list)["count"], 2);

    // 2. Record repeated verified traces -> sleep_consolidate -> promote_skill -> fold_trace
    for i in 0..2 {
        let rt = handle_record_trace(
            &state,
            &grant,
            &serde_json::json!({
                "trace_id": format!("wf_{i}"),
                "stream": sample_trace(&format!("wf_{i}"), false),
            }),
        );
        assert_eq!(rt.code, 200, "{}", rt.body);
    }
    let summary = state
        .sleep_consolidate_detailed(&grant, Some("run_1"), 2, 2)
        .unwrap();
    // Pick the induced candidate whose mined body is [policy.verify, draft.prepare] (not a trailing-RETURN window).
    let snap = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    let skill_id = summary
        .induced_skill_ids
        .iter()
        .find(|sid| {
            snap.get_node(&format!("skill:cand:{sid}"))
                .and_then(|n| n.properties.get("stream_json"))
                .is_some_and(|s| s.contains("policy.verify") && s.contains("draft.prepare"))
        })
        .cloned()
        .expect("expected policy.verify+draft.prepare candidate");

    // Missing expected_generation -> 400 (strict optimistic concurrency!)
    let r_no_gen = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true}),
    );
    assert_eq!(r_no_gen.code, 400);
    // Unapproved -> 403
    let r_unapp = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": false, "expected_generation": 1}),
    );
    assert_eq!(r_unapp.code, 403);
    // Synthetic-only -> 409
    let r_synth = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true, "synthetic_only": true, "expected_generation": 1}),
    );
    assert_eq!(r_synth.code, 409);
    // Stale generation -> 409
    let r_stale = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true, "expected_generation": 0}),
    );
    assert_eq!(r_stale.code, 409);

    let live_rev = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let r_prom = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({
            "skill_id": skill_id,
            "approved": true,
            "synthetic_only": false,
            "expected_generation": live_rev,
        }),
    );
    assert_eq!(r_prom.code, 200, "{}", r_prom.body);
    assert_eq!(parse_body(&r_prom)["active"], true);

    let r_fold = handle_fold_trace(
        &state,
        &grant,
        &serde_json::json!({"stream": sample_trace("wf_new", true)}),
    );
    assert_eq!(r_fold.code, 200, "{}", r_fold.body);
    let b_fold = parse_body(&r_fold);
    assert!(b_fold["calls_folded"].as_u64().unwrap() >= 1);
    assert!(b_fold["folded_len"].as_u64().unwrap() < b_fold["original_len"].as_u64().unwrap());

    // 3. Pattern F resolve_4_step persists learned template and trace from workspace claim definition.
    state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .add_claim(ClaimEntry {
            claim_id: "c_def_tea".into(),
            subject: "ceylon".into(),
            predicate: "is".into(),
            object: "beverage".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "site:menu".into(),
        })
        .unwrap();
    let r_pf = handle_resolve_unknown(
        &state,
        &grant,
        &serde_json::json!({"text": "ceylon", "language_tag": "en"}),
    );
    assert_eq!(r_pf.code, 200, "{}", r_pf.body);
    let b_pf = parse_body(&r_pf);
    assert_eq!(b_pf["persisted"], true);
    assert_eq!(b_pf["resolution"]["status"], "resolved_and_learn");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chat_dialogue_state_persists_validates_claim_id_and_evicts_lru() {
    let (dir, state, grant) = setup("dialogue");
    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");

    // Seed one claim
    state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .add_claim(ClaimEntry {
            claim_id: "c_room".into(),
            subject: "room".into(),
            predicate: "costs".into(),
            object: "USD 120".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "site:rooms".into(),
        })
        .unwrap();

    // Unknown claim_id correction -> 404
    let r_unk = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
            "correction": true,
            "claim_id": "c_missing",
            "corrected_value": "USD 999",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_unk.code, 404, "{}", r_unk.body);

    // Valid correction persists across subsequent turn without flag
    let r_c1 = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
            "correction": true,
            "claim_id": "c_room",
            "corrected_value": "USD 150 seasonal",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_c1.code, 200, "{}", r_c1.body);
    assert!(r_c1.body.contains("USD 150 seasonal"));

    let r_c2 = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_c2.code, 200, "{}", r_c2.body);
    assert!(r_c2.body.contains("USD 150 seasonal"));

    // Without a loaded language pack, script-to-locale defaults to neutral `"und"` (zero hardcoded table in Rust!).
    let r_si = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_auto_si",
            "text_query": "වයි-ෆයි",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_si.code, 200, "{}", r_si.body);
    assert_eq!(parse_body(&r_si)["language_tag"], "und");

    // Learned ExperienceMemory answers `"Hi, How are you?"` with ZERO hardcoded greeting rules!
    let _ = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_hi",
            "language_tag": "en",
            "utterance": "hi",
            "verified_response": "Hello! I am well — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    let r_hi = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_hi",
            "text_query": "Hi, How are you?",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_hi.code, 200, "{}", r_hi.body);
    let b_hi = parse_body(&r_hi);
    assert_eq!(b_hi["matched_source"], "experience_memory", "{}", r_hi.body);
    assert!(
        b_hi["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("Hello! I am well"),
        "{}",
        r_hi.body
    );

    // True LRU eviction: create s_00..s_63, refresh s_00, then create s_64 -> s_01 evicted, s_00 kept!
    for i in 0..64 {
        let sid = format!("s_{i:02}");
        let r = dispatch_catalog_http_real(
            &state,
            ep,
            BTreeMap::new(),
            None,
            Some(&grant),
            serde_json::to_vec(&serde_json::json!({"session_id": sid, "text_query": "room"}))
                .unwrap()
                .as_slice(),
            now_ms(),
        );
        assert_eq!(r.code, 200, "{}", r.body);
    }
    // Refresh s_00 with a new turn (not an idempotent replay) so s_01 is now LRU.
    let _ = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({"session_id": "s_00", "text_query": "room price"}))
            .unwrap()
            .as_slice(),
        now_ms(),
    );
    let _ = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({"session_id": "s_64", "text_query": "room"}))
            .unwrap()
            .as_slice(),
        now_ms(),
    );
    let ops = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(ops.dialogue_states.len(), 64);
    assert!(
        ops.dialogue_states.contains_key("s_00"),
        "MRU session s_00 must NOT be evicted lexicographically!"
    );
    assert!(
        !ops.dialogue_states.contains_key("s_01"),
        "LRU session s_01 should be evicted!"
    );

    let _ = fs::remove_dir_all(&dir);
}

fn b64_encode(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[(n >> 18) & 63] as char);
        out.push(TBL[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 {
            TBL[(n >> 6) & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[n & 63] as char
        } else {
            '='
        });
    }
    out
}

#[test]
fn graph_nodes_forget_suspension_multimodal_pattern_f_and_train_batch() {
    use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
    use hbllm_hcir_cognition::{
        concept_to_node, forget_concept_in_graph, form_to_node, named_by_edge,
        render_synthetic_rgba, ConceptRecord, FormRecord, NODE_TYPE_CONSTRUCTION,
        NODE_TYPE_EPISODE, VALIDITY_ACTIVE,
    };

    let (dir, state, grant) = setup("graph_mm_batch");
    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");

    // 1. Seed a concept with a visual prototype + 3-word form_node ("ceylon green tea").
    let rgba = render_synthetic_rgba(32, 32, [20, 40, 20], [120, 210, 90], 1, 0, 7);
    let vis_desc = NativePerceptionCore
        .visual_descriptor_from_rgba(&rgba, 32, 32)
        .unwrap();
    let concept = ConceptRecord {
        concept_id: "concept:tea".into(),
        member_count: 1,
        visual_count: 1,
        audio_count: 0,
        sensor_count: 0,
        confidence: 0.92,
        visual_prototype: vis_desc.clone(),
        visual_prototypes: vec![vis_desc],
        audio_prototype: Vec::new(),
        audio_prototypes: Vec::new(),
        sensor_unit: None,
        sensor_mean: None,
        sensor_uncertainty: None,
        context_tags: BTreeSet::new(),
        independent_sources: BTreeSet::from(["test".to_string()]),
        contradiction_count: 0,
        prediction_hits: 0,
        prediction_total: 0,
        provisional: false,
        merged_into: None,
        split_from: None,
        created_ms: 1,
        last_observed_ms: 1,
    };
    let form = FormRecord {
        form_id: "form:tea_phrase".into(),
        modality: "text".into(),
        surface: "ceylon green tea".into(),
        language_tag: "en".into(),
        script_tag: "latn".into(),
        mfcc_frames: Vec::new(),
    };
    let mut port = state.open_workspace_for_grant(&grant).unwrap();
    port.mutate_graph_and_operational_checked(
        hbllm_node::OperationPermission::LearningWrite,
        move |rev, graph, _ops| {
            let cn = concept_to_node(&concept)?;
            let fn_node = form_to_node(&form)?;
            let edge = named_by_edge(&concept.concept_id, &form.form_id, None, 0.92, "test", rev);
            *graph = graph
                .with_node_added(cn)
                .with_node_added(fn_node)
                .with_edge_added(edge);
            Ok(())
        },
    )
    .unwrap();

    // 2. Pattern F multi-word phrase match (zero truncation collision!) -> construction_node + DEPENDS_ON.
    let r_phrase = handle_resolve_unknown(
        &state,
        &grant,
        &serde_json::json!({"text": "ceylon green tea", "language_tag": "en"}),
    );
    assert_eq!(r_phrase.code, 200, "{}", r_phrase.body);
    let b_phrase = parse_body(&r_phrase);
    assert_eq!(b_phrase["persisted"], true, "{}", r_phrase.body);
    assert_eq!(b_phrase["bound_concept_id"], "concept:tea");
    assert_eq!(b_phrase["bound_via"], "phrase_form_match");

    // 3. Pattern F multimodal visual grounding -> binds unknown utterance to concept:tea!
    let r_vis = handle_resolve_unknown(
        &state,
        &grant,
        &serde_json::json!({
            "text": "emerald leaf cup",
            "language_tag": "en",
            "vision_rgba_base64": b64_encode(&rgba),
            "vision_width": 32,
            "vision_height": 32,
        }),
    );
    assert_eq!(r_vis.code, 200, "{}", r_vis.body);
    let b_vis = parse_body(&r_vis);
    assert_eq!(b_vis["persisted"], true, "{}", r_vis.body);
    assert_eq!(b_vis["bound_concept_id"], "concept:tea");
    assert_eq!(b_vis["bound_via"], "multimodal:visual");

    let r_list = handle_list_constructions(&state, &grant);
    assert_eq!(r_list.code, 200);
    let b_list = parse_body(&r_list);
    assert!(b_list["graph_backed_count"].as_u64().unwrap() >= 2);

    // 4. Forgetting concept:tea suspends its dependent construction_nodes in GraphState.
    // Re-open workspace port so we read the latest revision committed by handle_resolve_unknown.
    let mut port = state.open_workspace_for_grant(&grant).unwrap();
    port.mutate_graph_and_operational_checked(
        hbllm_node::OperationPermission::LearningWrite,
        |rev, graph, _ops| {
            let next = forget_concept_in_graph(graph, "concept:tea", "gdpr_forget", rev)?;
            *graph = next;
            Ok(())
        },
    )
    .unwrap();
    let snap_after = port.read_view().snapshot().unwrap();
    let cxn_nodes = snap_after.nodes_of_type(NODE_TYPE_CONSTRUCTION);
    assert!(cxn_nodes.len() >= 2);
    assert!(
        cxn_nodes.iter().all(|n| n.lifecycle == "SUSPENDED"),
        "all construction_nodes depending on forgotten concept must be SUSPENDED"
    );
    let r_list_after = handle_list_constructions(&state, &grant);
    let b_list_after = parse_body(&r_list_after);
    assert_eq!(b_list_after["graph_backed_count"], 0);
    assert_eq!(b_list_after["count"], 0);
    assert!(b_list_after["suspended_count"].as_u64().unwrap() >= 2);

    // Chat must not match suspended constructions.
    let r_chat = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_post_forget",
            "text_query": "emerald leaf cup",
            "language_tag": "en",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_chat.code, 200);
    assert_ne!(
        parse_body(&r_chat)["matched_source"],
        "workspace_construction_grammar"
    );

    // 5. train-batch fails closed (403) on unpermitted source_kind with zero partial writes.
    let r_bad_batch = hbllm_node::learning_api::handle_train_batch(
        &state,
        &grant,
        &serde_json::json!({
            "episodes": [
                {"episode_id": "ok1", "utterance": "hello", "verified_response": "Hi!", "source_kind": "human_agent"},
                {"episode_id": "bad1", "utterance": "hello", "verified_response": "bad", "source_kind": "self_output"}
            ]
        }),
    );
    assert_eq!(r_bad_batch.code, 403, "{}", r_bad_batch.body);
    assert_eq!(
        port.read_view()
            .snapshot()
            .unwrap()
            .nodes_of_type(NODE_TYPE_EPISODE)
            .len(),
        0
    );

    // 6. train-batch atomically commits verified episodes + constructions + LCS induction.
    let r_batch = hbllm_node::learning_api::handle_train_batch(
        &state,
        &grant,
        &serde_json::json!({
            "consolidate": true,
            "min_support": 2,
            "episodes": [
                {"episode_id": "b1", "language_tag": "en", "utterance": "book a hotel", "verified_response": "Happy to help with hotel booking — which area?", "source_kind": "verified_corpus"},
                {"episode_id": "b2", "language_tag": "en", "utterance": "book a hotel in town", "verified_response": "Happy to help with hotel booking — which area?", "source_kind": "verified_corpus"},
                {"episode_id": "b3", "language_tag": "en", "utterance": "find me a train", "verified_response": "Sure, where are you travelling from and to?", "source_kind": "verified_corpus"}
            ],
            "constructions": [
                {
                    "id": "batch:cxn:1",
                    "language_tag": "en",
                    "target_capability": "action.booking_request",
                    "intent": "booking_request",
                    "domain": "multiwoz",
                    "parts": [
                        {"kind": "literal", "token": "reserve"},
                        {"kind": "slot", "name": "target"}
                    ]
                }
            ]
        }),
    );
    assert_eq!(r_batch.code, 200, "{}", r_batch.body);
    let b_batch = parse_body(&r_batch);
    assert_eq!(b_batch["episodes_added"], 3);
    assert_eq!(b_batch["constructions_added"], 1);
    assert_eq!(b_batch["induced_count"], 1);
    let snap_batch = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    let active_eps = snap_batch
        .nodes_of_type(NODE_TYPE_EPISODE)
        .into_iter()
        .filter(|n| n.lifecycle == VALIDITY_ACTIVE)
        .count();
    assert_eq!(active_eps, 3);

    let _ = fs::remove_dir_all(&dir);
}
