//! Native acceptance test verifying all 84 exact capability contracts from
//! `capability_contract_matrix.tsv`.

use std::collections::BTreeSet;

use hbllm_hcir_vm::{
    BranchMode, CapabilityClass, CognitiveMode, CognitiveStatus, NativeCapabilityRegistry,
    ALL_84_CAPABILITY_NAMES,
};

fn all_scopes() -> BTreeSet<String> {
    [
        "code.read",
        "math.propose",
        "math.read",
        "motor.actuate",
        "learning.write",
        "state.write",
        "io.read",
        "planning.read",
        "kb.read",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[test]
fn all_84_capabilities_match_matrix_and_enforce_modes_and_zero_effects_on_deny() {
    let reg = NativeCapabilityRegistry::with_all_84();
    assert_eq!(reg.len(), 84);
    assert_eq!(ALL_84_CAPABILITY_NAMES.len(), 84);

    // Cross-check exact names against live matrix if present, else self-contained rust/assets/reference/.
    let live_matrix = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/migration-progress/capability_contract_matrix.tsv");
    let matrix_path = if live_matrix.exists() {
        live_matrix
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../assets/reference/capability_contract_matrix.tsv")
    };
    let raw = std::fs::read_to_string(matrix_path).expect("read capability_contract_matrix.tsv");
    let matrix_names: BTreeSet<String> = raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').next().map(str::to_string))
        .collect();
    let reg_names: BTreeSet<String> = reg.names().into_iter().map(str::to_string).collect();
    assert_eq!(reg_names, matrix_names);

    let scopes = all_scopes();
    let empty_args = serde_json::json!({});

    for name in ALL_84_CAPABILITY_NAMES {
        let m = reg.get(name).expect("manifest exists");
        // 1. Missing principal must ALWAYS deny with zero effects.
        let no_principal = reg.dispatch(
            name,
            BranchMode::Live,
            CognitiveMode::Execute,
            None,
            &scopes,
            &empty_args,
        );
        assert_eq!(no_principal.effects_committed, 0, "{name} leaked effects");
        assert!(matches!(
            no_principal.status,
            CognitiveStatus::Denied | CognitiveStatus::UnsupportedMode
        ));

        // 2. Effectful classes must deny in ReadOnly with zero effects.
        if m.class.is_effectful() {
            let ro = reg.dispatch(
                name,
                BranchMode::Live,
                CognitiveMode::ReadOnly,
                Some("alice"),
                &scopes,
                &empty_args,
            );
            assert_eq!(ro.effects_committed, 0, "{name} wrote in ReadOnly");
            assert_eq!(ro.status, CognitiveStatus::UnsupportedMode);
        }

        // 3. External actions must deny in Simulation with zero effects.
        if m.class == CapabilityClass::ExternalAction {
            let sim = reg.dispatch(
                name,
                BranchMode::Simulation,
                CognitiveMode::Execute,
                Some("alice"),
                &scopes,
                &empty_args,
            );
            assert_eq!(sim.effects_committed, 0);
            assert_eq!(sim.status, CognitiveStatus::UnsupportedMode);
        }
    }

    // 4. Specific finding probes: code.python_ast unavailable, math.discover proposal-only,
    // CU-007/CU-008 fail-closed!
    assert_eq!(
        reg.dispatch(
            "code.python_ast",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &empty_args
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    let disc = reg.dispatch(
        "math.discover",
        BranchMode::Live,
        CognitiveMode::Propose,
        Some("alice"),
        &scopes,
        &empty_args,
    );
    assert_eq!(disc.status, CognitiveStatus::ProposalOnly);
    assert_eq!(disc.effects_committed, 0);

    let err_eval = reg.dispatch(
        "world.evaluate_error",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"predicted": 20.0, "observed": 23.0}),
    );
    assert_eq!(err_eval.status, CognitiveStatus::Ok);
    assert_eq!(err_eval.payload["abs_error"], 3.0);

    assert_eq!(
        reg.dispatch(
            "world.evaluate_error",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &empty_args
        )
        .status,
        CognitiveStatus::InvalidInput
    );
    assert_eq!(
        reg.dispatch(
            "world.predict",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &serde_json::json!({"kernel_present": false})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    assert_eq!(
        reg.dispatch(
            "planning.generate_candidates",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({"fail_closed_missing_solver": true})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    assert_eq!(
        reg.dispatch(
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({"cost": 50, "budget_limit": 10})
        )
        .status,
        CognitiveStatus::BudgetExhausted
    );
}

#[test]
fn all_18_math_alus_capability_syscall_router_and_hyperedge_unify() {
    use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
    use hbllm_hcir_kernel::Host;
    use hbllm_hcir_vm::{CapabilitySyscallRouter, HcirVm, VmConfig};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let reg = Arc::new(NativeCapabilityRegistry::with_all_84());
    let scopes = all_scopes();
    let call = |name: &str, args: serde_json::Value| {
        let out = reg.dispatch(
            name,
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &args,
        );
        assert!(
            matches!(
                out.status,
                CognitiveStatus::Ok | CognitiveStatus::ProposalOnly
            ),
            "{name} failed: {:?}",
            out
        );
        out.payload
    };

    // Exercise all 18 math.* ALUs with meaningful inputs & exact assertions.
    assert_eq!(
        call("math.eval", serde_json::json!({"a": 2.0, "b": 3.5}))["value"],
        5.5
    );
    assert!(
        (call("math.fuzzy.eval", serde_json::json!({"a": 0.5, "b": 0.8}))["grade"]
            .as_f64()
            .unwrap()
            - 0.4)
            .abs()
            < 1e-9
    );
    assert!(
        (call(
            "math.fuzzy.membership",
            serde_json::json!({"a": 0.5, "b": 0.6})
        )["grade"]
            .as_f64()
            .unwrap()
            - 0.3)
            .abs()
            < 1e-9
    );
    assert!(
        (call(
            "math.fuzzy.hedge",
            serde_json::json!({"grade": 0.5, "hedge": "very"})
        )["grade"]
            .as_f64()
            .unwrap()
            - 0.25)
            .abs()
            < 1e-9
    );
    let comp = call(
        "math.fuzzy.compose",
        serde_json::json!({"relation_a": [[0.8, 0.2]], "relation_b": [[0.5], [0.9]], "mode": "max_min"}),
    );
    assert!((comp["matrix"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-9);
    let bip = call(
        "math.fuzzy.bipolar",
        serde_json::json!({"positive": 0.7, "negative": 0.2}),
    );
    assert!((bip["net"].as_f64().unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(bip["coherent"], true);
    assert_eq!(
        call("math.discover", serde_json::json!({}))["proposal"],
        true
    );
    let bayes = call(
        "math.bayesian_posterior_update",
        serde_json::json!({"prior": 0.5, "likelihood": 0.9, "false_positive": 0.1}),
    );
    assert!((bayes["posterior"].as_f64().unwrap() - 0.9).abs() < 1e-9);
    let bell = call(
        "math.bellman_risk_backup",
        serde_json::json!({"values": [10.0, 0.0], "transitions": [0.5, 0.5], "gamma": 1.0, "risk_aversion": 0.0}),
    );
    assert!((bell["backed_up_value"].as_f64().unwrap() - 5.0).abs() < 1e-9);
    assert_eq!(
        call(
            "math.set_cardinality",
            serde_json::json!({"a": [1, 2], "b": [2, 3], "op": "union"})
        )["cardinality"],
        3
    );
    let prop = call(
        "math.cardinality_propagate",
        serde_json::json!({"lhs_min": 2, "lhs_max": 4, "rhs_min": 1, "rhs_max": 3, "op": "add"}),
    );
    assert_eq!(prop["min"], 3);
    assert_eq!(prop["max"], 7);
    assert_eq!(
        call(
            "math.connected_components",
            serde_json::json!({"nodes": ["a","b","c"], "edges": [["a","b"]]})
        )["component_count"],
        2
    );
    let geo = call(
        "math.geodesic_field",
        serde_json::json!({"height": 3, "width": 3, "goals": [[0,0]], "barriers": [[0,1]]}),
    );
    assert_eq!(geo["distances"][0][0], 0);
    assert_eq!(geo["distances"][0][1], -1);
    let cone = call(
        "math.collision_cone",
        serde_json::json!({"pos": [0.0,0.0], "vel": [1.0,0.0], "obs_pos": [5.0,0.0], "obs_vel": [0.0,0.0], "combined_radius": 1.0}),
    );
    assert_eq!(cone["collision"], true);
    assert!((cone["ttc"].as_f64().unwrap() - 4.0).abs() < 1e-9);
    let sym = call(
        "math.symmetry_score",
        serde_json::json!({"grid": [[1,2,1],[3,4,3]]}),
    );
    assert!((sym["horizontal"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    let cuts = call(
        "math.topology_cuts",
        serde_json::json!({"nodes": ["a","b","c"], "edges": [["a","b"],["b","c"]]}),
    );
    assert_eq!(cuts["articulation_points"], serde_json::json!(["b"]));
    let te = call(
        "math.term_eval",
        serde_json::json!({"term": {"op": "add", "args": [{"var": "x"}, 5]}, "env": {"x": 2.5}}),
    );
    assert!((te["value"].as_f64().unwrap() - 7.5).abs() < 1e-9);
    let uni = call(
        "math.term_unify",
        serde_json::json!({"lhs": {"fun": "f", "args": [{"var": "?x"}, 2]}, "rhs": {"fun": "f", "args": [1, {"var": "?y"}]}}),
    );
    assert_eq!(uni["unified"], true);
    assert_eq!(uni["substitutions"]["?x"], 1);
    assert_eq!(uni["substitutions"]["?y"], 2);
    // Occurs-check rejects cyclic unification.
    let uni_bad = call(
        "math.term_unify",
        serde_json::json!({"lhs": {"var": "?x"}, "rhs": {"fun": "f", "args": [{"var": "?x"}]}}),
    );
    assert_eq!(uni_bad["unified"], false);

    // CapabilitySyscallRouter wired into HcirVm + hyperedge ASSERT/QUERY/UNIFY across FORK & MERGE.
    let router = Arc::new(CapabilitySyscallRouter::new(
        Arc::clone(&reg),
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice".into()),
        scopes,
    ));
    let vm = HcirVm::new(router);
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    let stream = InstructionStream {
        id: "vm-edge-and-alu".into(),
        author: "test".into(),
        description: "capability router + hyperedge fork/merge".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Execute,
                params: BTreeMap::from([
                    ("capability".into(), serde_json::json!("math.eval")),
                    ("a".into(), serde_json::json!(4.0)),
                    ("b".into(), serde_json::json!(6.0)),
                    ("bind".into(), serde_json::json!("$r0")),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Fork,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "3".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::from([
                    ("id".into(), serde_json::json!("he-1")),
                    ("edge_type".into(), serde_json::json!("opens")),
                    ("sources".into(), serde_json::json!(["key-a"])),
                    ("targets".into(), serde_json::json!(["door-b", "latch-c"])),
                    ("weight".into(), serde_json::json!(0.9)),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "4".into(),
                opcode: Opcode::Unify,
                params: BTreeMap::from([
                    ("edge_type".into(), serde_json::json!("opens")),
                    ("source".into(), serde_json::json!("key-a")),
                    ("bind".into(), serde_json::json!("$r1")),
                ]),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "5".into(),
                opcode: Opcode::Merge,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "6".into(),
                opcode: Opcode::Return,
                params: BTreeMap::from([("yield".into(), serde_json::json!(["$r0", "$r1"]))]),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let res = vm
        .execute(&stream, &host, &ws, &VmConfig::default())
        .unwrap();
    assert_eq!(res.yielded["$r0"]["value"], 10.0);
    assert_eq!(res.yielded["$r1"]["id"], "he-1");
    assert_eq!(
        res.yielded["$r1"]["targets"],
        serde_json::json!(["door-b", "latch-c"])
    );
    assert!(ws.read_view().snapshot().unwrap().contains_edge("he-1"));
}

#[test]
fn non_math_active_capabilities_sandbox_workspace_world_multimodal_agents_and_modalities() {
    use hbllm_hcir_kernel::Host;
    use std::sync::Arc;

    let reg = Arc::new(NativeCapabilityRegistry::with_all_84());
    let scopes = all_scopes();
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    // 1. Sandboxed fs.read rejects path traversal & absolute escape without sandbox_root.
    let esc = reg.dispatch(
        "fs.read",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"path": "../secret.txt"}),
    );
    assert_eq!(esc.status, CognitiveStatus::Denied);
    assert_eq!(esc.effects_committed, 0);

    // Sandbox read inside temp dir works; escaping temp dir via .. is Denied.
    let tmp = std::env::temp_dir().join(format!("hbllm_cap_fs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("ok.txt"), "hello sandbox").unwrap();
    let ok_read = reg.dispatch(
        "fs.read",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"sandbox_root": tmp.to_str().unwrap(), "path": "ok.txt"}),
    );
    assert_eq!(ok_read.status, CognitiveStatus::Ok);
    assert_eq!(ok_read.payload["content"], "hello sandbox");
    let _ = std::fs::remove_dir_all(&tmp);

    // Shell command denied on execution.sandbox_run; pure sum allowed.
    assert_eq!(
        reg.dispatch(
            "execution.sandbox_run",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &serde_json::json!({"command": "ls"}),
        )
        .status,
        CognitiveStatus::Denied
    );
    let sb = reg.dispatch(
        "execution.sandbox_run",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"expr": "10+20+12"}),
    );
    assert_eq!(sb.payload["result"], 42);

    // Offline web allowlist keeps epistemic_support = retrieved_only.
    let web_bad = reg.dispatch(
        "web.fetch",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"url": "https://blocked.test/x", "allowed_domains": ["ok.test"]}),
    );
    assert_eq!(web_bad.status, CognitiveStatus::Denied);
    let web_ok = reg.dispatch(
        "web.fetch",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"url": "https://ok.test/doc", "allowed_domains": ["ok.test"], "offline_corpus": ["fact?"]}),
    );
    assert_eq!(web_ok.payload["epistemic_support"], "retrieved_only");
    assert_eq!(web_ok.payload["external_socket_used"], false);

    // 2. Workspace-backed memory.store/recall/forget & knowledge.ingest/explain.
    let st = reg.dispatch_with_workspace(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice"),
        &scopes,
        &serde_json::json!({"id": "m1", "label": "door", "value": "oak"}),
        Some(&ws),
    );
    assert_eq!(st.payload["graph_committed"], true);
    let rc = reg.dispatch_with_workspace(
        "memory.recall",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"id": "m1"}),
        Some(&ws),
    );
    assert_eq!(rc.payload["found"], true);
    let ing = reg.dispatch_with_workspace(
        "knowledge.ingest",
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice"),
        &scopes,
        &serde_json::json!({"id": "k1", "edges": [{"source": "a", "target": "b", "edge_type": "causes"}]}),
        Some(&ws),
    );
    assert_eq!(ing.payload["edges"], 1);
    let exp = reg.dispatch_with_workspace(
        "knowledge.explain",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"start": "a", "target": "b"}),
        Some(&ws),
    );
    assert_eq!(
        exp.payload["path"],
        serde_json::json!(["cap_kb:a", "cap_kb:b"])
    );
    let fg = reg.dispatch_with_workspace(
        "memory.forget",
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice"),
        &scopes,
        &serde_json::json!({"id": "m1"}),
        Some(&ws),
    );
    assert_eq!(fg.payload["forgotten"], true);

    // 3. World odometry, predictive coding, skill synthesis.
    let odom = reg.dispatch(
        "world.path_integrate_odometry",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"x": 0.0, "y": 0.0, "theta": 0.0, "deltas": [{"ds": 2.0, "dtheta": 0.0}]}),
    );
    assert!((odom.payload["x"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    let pc = reg.dispatch(
        "world.predictive_coding_cycle",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"predicted": 1.0, "observed": 3.0, "precision": 1.0, "learning_rate": 1.0}),
    );
    assert!((pc.payload["updated_prediction"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    let syn = reg.dispatch(
        "world.synthesize_skills",
        BranchMode::Live,
        CognitiveMode::Learn,
        Some("alice"),
        &scopes,
        &serde_json::json!({"skill_id": "s_test", "actions": ["motor.navigate"]}),
    );
    assert_eq!(syn.payload["verified"], true);
    assert_eq!(syn.payload["auto_activated"], false);

    // 4. Multimodal correlation, agents lifecycle, canvas patch/project via explicit
    // scoped simulator port (zero hidden process-local fallback!).
    let bare_mem = reg.dispatch(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice"),
        &scopes,
        &serde_json::json!({"id": "m_fallback", "value": "x"}),
    );
    assert_eq!(bare_mem.status, CognitiveStatus::UnavailableProvider);
    assert_eq!(bare_mem.effects_committed, 0);
    let bare_agent = reg.dispatch(
        "agents.register",
        BranchMode::Live,
        CognitiveMode::Execute,
        Some("alice"),
        &scopes,
        &serde_json::json!({"agent_id": "ag_fallback", "role": "planner"}),
    );
    assert_eq!(bare_agent.status, CognitiveStatus::UnavailableProvider);
    assert_eq!(bare_agent.effects_committed, 0);

    let corr = reg.dispatch(
        "multimodal.correlate_scene",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({
            "visual_vec": [1.0, 0.0],
            "audio_vec": [1.0, 0.0],
            "visual_event_id": "ev-1",
            "audio_event_id": "ev-1",
        }),
    );
    assert!((corr.payload["cosine_correlation"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(corr.payload["corroborated"], true);

    // Negative controls (§3):
    // (a) Simultaneous unrelated entities MUST NOT corroborate.
    let unrelated = reg.dispatch(
        "multimodal.correlate_scene",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({
            "visual_vec": [1.0, 0.0],
            "audio_vec": [1.0, 0.0],
            "clock_domain": "mono",
            "visual_ts_ms": 1000,
            "audio_ts_ms": 1000,
            "visual_entity_id": "obj-a",
            "audio_entity_id": "obj-b",
        }),
    );
    assert_eq!(unrelated.payload["corroborated"], false);
    assert_eq!(unrelated.payload["reason"], "conflicting_entity_or_event");

    // (b) Missing shared time/entity/event MUST NOT corroborate.
    let no_link = reg.dispatch(
        "multimodal.correlate_scene",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"visual_vec": [1.0, 0.0], "audio_vec": [1.0, 0.0]}),
    );
    assert_eq!(no_link.payload["corroborated"], false);

    // (c) Delayed matching entity DOES corroborate.
    let delayed = reg.dispatch(
        "multimodal.correlate_scene",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({
            "visual_vec": [0.8, 0.6],
            "audio_vec": [0.8, 0.6],
            "visual_entity_id": "obj-x",
            "audio_entity_id": "obj-x",
            "visual_ts_ms": 1000,
            "audio_ts_ms": 99_000,
        }),
    );
    assert_eq!(delayed.payload["corroborated"], true);

    // (d) Book verification: zero conflicts alone NEVER establishes physical corroboration.
    let book_uncorrob = reg.dispatch(
        "multimodal.verify_book_beliefs",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({
            "claims": [{"subject": "x", "predicate": "is", "object": "y", "entity_id": "obj-1"}]
        }),
    );
    assert_eq!(book_uncorrob.payload["contradictions"], 0);
    assert_eq!(book_uncorrob.payload["physical_corroboration"], false);

    // (e) Empty multimodal.dialogue rejected; bare port fails closed (never echoes digest/length!).
    let empty_dlg = reg.dispatch(
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"text": "   "}),
    );
    assert_eq!(empty_dlg.status, CognitiveStatus::InvalidInput);
    let bare_dlg = reg.dispatch(
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"text": "hello"}),
    );
    assert_eq!(bare_dlg.status, CognitiveStatus::UnavailableProvider);

    // (f) Curiosity splits pure read-only `estimate` from authoritative `resolve` (§2):
    //     rejects missing entropy/probs, invalid dists, missing evidence, duplicate IDs,
    //     hypothesis order mismatch, ReadOnly authoritative commits, and ambiguity remaining;
    //     verifies read-only estimate never consumes a future live receipt; verifies simulation
    //     deduplicates locally without touching live storage or blocking live commit!
    let mut cur_scopes = scopes.clone();
    cur_scopes.insert("learning.write".to_string());
    cur_scopes.insert("state.write".to_string());
    let mut sim_cur = hbllm_hcir_vm::InMemoryScopedPort::new(
        hbllm_hcir_vm::CapabilityAuthoritySnapshot::stateless(
            Some("alice"),
            &cur_scopes,
            100,
            10_000,
        ),
    );
    // Register typed question + positively linked evidence nodes with likelihoods (R2).
    reg.dispatch_scoped(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "id": "q2",
            "value": {
                "question_revision": 1,
                "hypothesis_ids": ["hA", "hB"],
                "prior_probs": [0.5, 0.5],
                "prior_evidence_ids": ["e-prior"]
            }
        }),
    );
    reg.dispatch_scoped(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({"id": "e-ok", "value": {"question_id": "q2", "likelihoods": [0.95, 0.05]}}),
    );
    reg.dispatch_scoped(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({"id": "e-prior", "value": {"question_id": "q2", "likelihoods": [0.5, 0.5]}}),
    );
    reg.dispatch_scoped(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({"id": "e-ambig", "value": {"question_id": "q2", "likelihoods": [0.55, 0.45]}}),
    );
    reg.dispatch_scoped(
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({"id": "e-unlinked", "value": {"likelihoods": [0.99, 0.01]}}),
    );
    let bad_cur = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({"question_id": "q1", "after_evidence_ids": ["e1"]}),
    );
    assert_eq!(bad_cur.status, CognitiveStatus::InvalidInput);
    let bad_dist = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({
            "question_id": "q1",
            "prior_probs": [0.9, 0.9],
            "posterior_probs": [0.5, 0.5],
            "after_evidence_ids": ["e1"],
        }),
    );
    assert_eq!(bad_dist.status, CognitiveStatus::InvalidInput);
    let no_ev = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({"question_id": "q1"}),
    );
    assert_eq!(no_ev.payload["resolved"], false);
    assert_eq!(no_ev.payload["reason"], "missing_evidence");
    assert_eq!(no_ev.payload["result_kind"], "estimate");
    assert_eq!(no_ev.payload["authoritative"], false);
    assert_eq!(no_ev.effects_committed, 0);
    let contra_cur = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({
            "question_id": "q1",
            "prior_probs": [0.9, 0.1],
            "posterior_probs": [0.5, 0.5],
            "after_evidence_ids": ["e-contra"],
        }),
    );
    assert_eq!(contra_cur.payload["uncertainty_increased"], true);
    assert_eq!(contra_cur.payload["resolved"], false);
    // Pure estimate in ReadOnly with a receipt_id MUST NOT consume the future live receipt!
    let est_ok = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({
            "action": "estimate",
            "question_id": "q2",
            "receipt_id": "rcpt-1",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(est_ok.status, CognitiveStatus::Ok);
    assert_eq!(est_ok.payload["result_kind"], "estimate");
    assert_eq!(est_ok.payload["authoritative"], false);
    assert_eq!(est_ok.effects_committed, 0);
    assert_eq!(est_ok.payload["resolved"], true);
    // Authoritative resolve is DENIED in ReadOnly mode!
    let ro_resolve = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-1",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(ro_resolve.status, CognitiveStatus::Denied);
    // Rejects mismatched hypothesis order, duplicate evidence, and prior-only evidence!
    let bad_ord = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-ord",
            "hypothesis_ids": ["hA", "hB"],
            "posterior_hypothesis_ids": ["hB", "hA"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(bad_ord.status, CognitiveStatus::InvalidInput);
    let dup_ev = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-dup-ev",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-ok", "e-ok"],
        }),
    );
    assert_eq!(dup_ev.status, CognitiveStatus::InvalidInput);
    let no_new_ev = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-old",
            "hypothesis_ids": ["hA", "hB"],
            "after_evidence_ids": ["e-prior"],
        }),
    );
    assert_eq!(no_new_ev.status, CognitiveStatus::Ok);
    assert_eq!(no_new_ev.payload["status"], "no_new_evidence");
    assert_eq!(no_new_ev.effects_committed, 0);
    // Unlinked evidence (missing question_id) MUST fail even with valid likelihoods!
    let unlinked_ev = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-unlinked",
            "after_evidence_ids": ["e-unlinked"],
        }),
    );
    assert_eq!(unlinked_ev.status, CognitiveStatus::InvalidInput);
    // Small entropy reduction leaving two plausible hypotheses stays unresolved!
    let ambig_res = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-ambig",
            "hypothesis_ids": ["hA", "hB"],
            "after_evidence_ids": ["e-ambig"],
        }),
    );
    assert_eq!(ambig_res.status, CognitiveStatus::Accepted);
    assert_eq!(ambig_res.payload["resolved"], false);
    assert_eq!(ambig_res.payload["reason"], "ambiguity_remains");
    assert_eq!(ambig_res.effects_committed, 1);
    // Live authoritative resolve succeeds with exact receipt `rcpt-1` (NOT consumed by estimate!).
    let first_ok = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-1",
            "hypothesis_ids": ["hA", "hB"],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(first_ok.status, CognitiveStatus::Accepted);
    assert_eq!(first_ok.payload["resolved"], true);
    assert_eq!(first_ok.payload["authoritative"], true);
    assert_eq!(first_ok.effects_committed, 1);
    let orig_rev = first_ok.payload["revision_after"].clone();
    // Identical replay returns duplicate_receipt=true, status=Ok, effects_committed=0, SAME revision_after (R1)!
    let dup_ok = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-1",
            "hypothesis_ids": ["hA", "hB"],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(dup_ok.status, CognitiveStatus::Ok, "{dup_ok:?}");
    assert_eq!(dup_ok.payload["duplicate_receipt"], true);
    assert_eq!(dup_ok.payload["revision_after"], orig_rev);
    assert_eq!(dup_ok.effects_committed, 0);
    // Changed payload with same receipt_id is a Conflict!
    let conflict_ok = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_cur,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q2",
            "receipt_id": "rcpt-1",
            "hypothesis_ids": ["hA", "hB"],
            "posterior_probs": [0.99, 0.01],
            "after_evidence_ids": ["e-ok"],
        }),
    );
    assert_eq!(conflict_ok.status, CognitiveStatus::Conflict);
    // Simulation records duplicates locally without mutating live revision or blocking live commit!
    let sim_dir = std::env::temp_dir().join(format!(
        "hbllm_vm_cur_sim_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&sim_dir).unwrap();
    let host = hbllm_hcir_kernel::Host::new();
    host.set_access("t_sim", "ws_sim", "alice", true).unwrap();
    let (sim_rt, _) = hbllm_hcir_kernel::WorkspaceRuntime::open_or_init(
        host.clone(),
        "t_sim",
        "ws_sim",
        "alice",
        sim_dir.join("ws.snap"),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    {
        let mut q_props = std::collections::HashMap::new();
        q_props.insert("question_revision".to_string(), "1".to_string());
        q_props.insert(
            "hypothesis_ids_json".to_string(),
            r#"["hA","hB"]"#.to_string(),
        );
        q_props.insert("prior_probs_json".to_string(), "[0.5,0.5]".to_string());
        sim_rt
            .workspace()
            .commit_port()
            .upsert_node(hbllm_hcir_graph::FastNode {
                id: "q-sim".to_string(),
                node_type: "curiosity_question".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: q_props,
                created_at: 100.0,
            })
            .unwrap();
        let mut e_props = std::collections::HashMap::new();
        e_props.insert("question_id".to_string(), "q-sim".to_string());
        e_props.insert("likelihoods_json".to_string(), "[0.95,0.05]".to_string());
        sim_rt
            .workspace()
            .commit_port()
            .upsert_node(hbllm_hcir_graph::FastNode {
                id: "e-sim".to_string(),
                node_type: "evidence_item".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: e_props,
                created_at: 200.0,
            })
            .unwrap();
    }
    let rev_before_sim = sim_rt.tx_revision().unwrap();
    let ws_for_sim = host.open("t_sim", "ws_sim", "alice").unwrap();
    let mut sim_overlay = hbllm_hcir_vm::InMemoryScopedPort::with_workspace(
        hbllm_hcir_vm::CapabilityAuthoritySnapshot::stateless(
            Some("alice"),
            &cur_scopes,
            100,
            10_000,
        ),
        ws_for_sim,
    )
    .with_simulation(true);
    let sim_first = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Simulation,
        CognitiveMode::Execute,
        &mut sim_overlay,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-sim",
            "receipt_id": "rcpt-sim-shared",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-sim"],
        }),
    );
    assert_eq!(sim_first.status, CognitiveStatus::Accepted);
    assert_eq!(sim_first.payload["simulated"], true);
    assert_eq!(sim_first.payload["authoritative"], false);
    assert_eq!(sim_first.effects_committed, 0);
    assert_eq!(sim_rt.tx_revision().unwrap(), rev_before_sim);
    let sim_dup = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Simulation,
        CognitiveMode::Execute,
        &mut sim_overlay,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-sim",
            "receipt_id": "rcpt-sim-shared",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-sim"],
        }),
    );
    assert_eq!(sim_dup.status, CognitiveStatus::Ok);
    assert_eq!(sim_dup.payload["duplicate_receipt"], true);
    assert_eq!(sim_dup.effects_committed, 0);
    assert_eq!(sim_rt.tx_revision().unwrap(), rev_before_sim);
    // Live port with the exact same workspace & receipt_id still commits cleanly (1 effect)!
    let ws_for_live = host.open("t_sim", "ws_sim", "alice").unwrap();
    let mut live_ws_port = hbllm_hcir_vm::InMemoryScopedPort::with_workspace(
        hbllm_hcir_vm::CapabilityAuthoritySnapshot::stateless(
            Some("alice"),
            &cur_scopes,
            100,
            10_000,
        ),
        ws_for_live,
    );
    let live_after_sim = reg.dispatch_scoped(
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut live_ws_port,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-sim",
            "receipt_id": "rcpt-sim-shared",
            "hypothesis_ids": ["hA", "hB"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["e-sim"],
        }),
    );
    assert_eq!(live_after_sim.status, CognitiveStatus::Accepted);
    assert_eq!(live_after_sim.effects_committed, 1);
    assert_eq!(
        sim_rt
            .workspace()
            .read_view()
            .get_node("q-sim")
            .unwrap()
            .unwrap()
            .properties
            .get("resolution_status")
            .map(String::as_str),
        Some("resolved")
    );
    let _ = std::fs::remove_dir_all(&sim_dir);

    let mut sim_port = hbllm_hcir_vm::InMemoryScopedPort::new(
        hbllm_hcir_vm::CapabilityAuthoritySnapshot::stateless(Some("alice"), &scopes, 100, 10_000),
    );
    reg.dispatch_scoped(
        "agents.register",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_port,
        &serde_json::json!({"agent_id": "ag1", "role": "planner"}),
    );
    let ags = reg.dispatch_scoped(
        "agents.list",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_port,
        &serde_json::json!({}),
    );
    assert_eq!(ags.payload["count"], 1);
    reg.dispatch_scoped(
        "canvas.emit_patch",
        BranchMode::Live,
        CognitiveMode::Execute,
        &mut sim_port,
        &serde_json::json!({"patch": {"shape": "circle"}}),
    );
    let proj = reg.dispatch_scoped(
        "canvas.project_graph",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &mut sim_port,
        &serde_json::json!({}),
    );
    assert_eq!(proj.payload["count"], 1);
}
