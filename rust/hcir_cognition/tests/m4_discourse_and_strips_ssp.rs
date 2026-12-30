//! M4 closure tests:
//! - Multilingual multi-turn discourse across English, Sinhala, and Tamil (context carryover,
//!   topic shift, ambiguity preservation/clearing, correction/negation/conflict downgrading).
//! - 4-step unknown-instruction resolution (exact, lexicon/definition/analogy, counterfactual sim,
//!   RequestEvidence, and commit reuse).
//! - STRIPS delete-before-add planning (duplicate ID reject, cost overflow, cycles, unreachable,
//!   search limit distinct from unreachable, competing plans, independent forward simulation).
//! - SSP Bellman risk-backup planning + Dirichlet risk posterior validation.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{LanguageProfile, LexicalIndex, LexicalSenseEntry, ScriptTag};
use hbllm_hcir_cognition::{
    solve_ssp_grid, solve_strips_plan, AnswerPlanner, ConstructionGrammar, ConstructionTemplate,
    DialogueState, DirichletRiskPosterior, EvidenceRetriever, RoleBoundClaim, SspGridRequest,
    StripsOperator, StripsPlanError, TemplatePart, UnknownResolution, WorldModel,
};
use hbllm_hcir_vm::EpistemicSupport;
use hbllm_structure_matcher::{Pattern, PatternEdge, TargetEdge, TargetGraph};

fn make_lexicon() -> LexicalIndex {
    let mut lex = LexicalIndex::new();
    lex.register_profile(LanguageProfile::for_language("en", ScriptTag::Latin));
    lex.register_profile(LanguageProfile::for_language("si", ScriptTag::Sinhala));
    lex.register_profile(LanguageProfile::for_language("ta", ScriptTag::Tamil));
    for (lang, surface, sense, sym) in [
        ("en", "bank", "sense:bank.river", "sym:riverbank"),
        ("en", "bank", "sense:bank.finance", "sym:finance"),
        ("en", "ball", "sense:ball.obj", "sym:ball"),
        ("si", "බෝලය", "sense:ball.obj", "sym:ball"),
        ("ta", "பந்து", "sense:ball.obj", "sym:ball"),
        ("en", "spin", "sense:spin.act", "motor.rotate"),
        ("si", "කරකවන්න", "sense:spin.act", "motor.rotate"),
        ("ta", "சுற்று", "sense:spin.act", "motor.rotate"),
    ] {
        lex.insert_sense(LexicalSenseEntry {
            language_tag: lang.into(),
            surface_normalized: surface.into(),
            sense_id: sense.into(),
            symbol_id: sym.into(),
            prior_weight: 0.5,
            ..Default::default()
        })
        .unwrap();
    }
    lex
}

#[test]
fn m4_multilingual_discourse_carryover_ambiguity_negation_and_conflicts() {
    let lex = make_lexicon();
    let mut ds = DialogueState::new();

    // Cross-lingual referent carryover maps EN/SI/TA onto the SAME shared symbol `sym:ball`.
    let m_en = ds.ingest_utterance("ball", Some("en"), &lex);
    assert_eq!(m_en.ir.language_tag, "en");
    assert_eq!(ds.resolve_referent("last_symbol"), Some("sym:ball"));
    assert!(ds.set_topic("sym:ball"));
    assert!(!ds.set_topic("sym:ball"));

    let m_si = ds.ingest_utterance("බෝලය", None, &lex);
    assert_eq!(m_si.ir.language_tag, "si");
    assert_eq!(ds.resolve_referent("last_symbol"), Some("sym:ball"));

    let m_ta = ds.ingest_utterance("பந்து", None, &lex);
    assert_eq!(m_ta.ir.language_tag, "ta");
    assert_eq!(ds.resolve_referent("last_symbol"), Some("sym:ball"));

    // Ambiguous homonym preserves ambiguity until explicitly cleared.
    ds.ingest_utterance("bank", Some("en"), &lex);
    assert!(ds.unresolved_ambiguities.contains(&"bank".to_string()));
    ds.clear_ambiguity("bank");
    assert!(!ds.unresolved_ambiguities.contains(&"bank".to_string()));

    // Topic shift recorded.
    assert!(ds.set_topic("sym:box"));
    assert_eq!(ds.topic_history, vec!["sym:ball", "sym:box"]);

    // Contradicting claims, negation, and correction all downgrade Entailed -> Uncertain.
    let c_pos = RoleBoundClaim {
        claim_id: "c1".into(),
        subject: "sym:ball".into(),
        relation: "on".into(),
        object: "sym:table".into(),
        polarity: "true".into(),
        timestamp_ms: Some(10),
        unit: None,
        provenance: "obs:1".into(),
        scope: "s1".into(),
        entailed: true,
        uncertainty: Some(0.1),
    };
    let c_neg = RoleBoundClaim {
        claim_id: "c2".into(),
        polarity: "false".into(),
        provenance: "obs:2".into(),
        ..c_pos.clone()
    };
    let c_corr = RoleBoundClaim {
        claim_id: "c3".into(),
        object: "sym:shelf".into(),
        provenance: "obs:3".into(),
        ..c_pos.clone()
    };
    let c_negated = RoleBoundClaim {
        claim_id: "c4".into(),
        object: "sym:floor".into(),
        provenance: "obs:4".into(),
        ..c_pos.clone()
    };
    ds.detect_conflicts(&[
        c_pos.clone(),
        c_neg.clone(),
        c_corr.clone(),
        c_negated.clone(),
    ]);
    assert!(ds.conflicted_claims.contains_key("c1"));
    assert!(ds.conflicted_claims.contains_key("c2"));
    ds.record_correction("c3", "ball moved to desk");
    ds.record_negation("c4");

    let plan = AnswerPlanner::new()
        .plan(
            "t1",
            "d1",
            &[&c_pos, &c_neg, &c_corr, &c_negated],
            &ds,
            "ok",
        )
        .unwrap();
    assert_eq!(plan.claims[0].support, EpistemicSupport::Uncertain);
    assert_eq!(plan.claims[0].polarity, "contested");
    assert!(plan.claims[0].citations.iter().any(|c| c == "conflict:c2"));
    assert_eq!(plan.claims[2].support, EpistemicSupport::Uncertain);
    assert_eq!(plan.claims[2].polarity, "corrected");
    assert_eq!(plan.claims[3].support, EpistemicSupport::Uncertain);
    assert_eq!(plan.claims[3].polarity, "negated");
    assert_eq!(plan.claims[3].citations, vec!["negation:c4"]);
}

#[test]
fn m4_four_step_unknown_instruction_resolution_en_si_ta() {
    let lex = make_lexicon();
    let mut grammar = ConstructionGrammar::new();
    grammar.learn(ConstructionTemplate {
        id: "cxn:en:move".into(),
        language_tag: "en".into(),
        parts: vec![
            TemplatePart::Literal {
                token: "move".into(),
            },
            TemplatePart::Slot {
                name: "target".into(),
            },
        ],
        target_capability: "motor.move".into(),
    });
    let mut retriever = EvidenceRetriever::new();
    retriever.index(RoleBoundClaim {
        claim_id: "def1".into(),
        subject: "twirl".into(),
        relation: "means".into(),
        object: "motor.rotate".into(),
        polarity: "true".into(),
        timestamp_ms: None,
        unit: None,
        provenance: "dict:1".into(),
        scope: "global".into(),
        entailed: true,
        uncertainty: None,
    });
    let scopes = BTreeSet::from(["global".to_string()]);
    let mut world = WorldModel::new();
    world
        .observe_transition_checked("law_bloop", "bloop", "ready", "done", true, true)
        .unwrap();
    let facts = BTreeSet::from(["ready".to_string()]);

    // Step 1: exact match.
    match grammar.resolve_4_step(
        "en",
        &["move", "ball"],
        &lex,
        &retriever,
        &scopes,
        None,
        &world,
        &facts,
    ) {
        UnknownResolution::Unified {
            template_id,
            target_capability,
            ..
        } => {
            assert_eq!(template_id, "cxn:en:move");
            assert_eq!(target_capability, "motor.move");
        }
        other => panic!("expected Unified, got {other:?}"),
    }

    // Step 2a: lexicon resolution in Sinhala & Tamil without hardcoded keyword tables.
    for (lang, tok) in [("en", "spin"), ("si", "කරකවන්න"), ("ta", "சுற்று")]
    {
        match grammar.resolve_4_step(
            lang,
            &[tok, "ball"],
            &lex,
            &retriever,
            &scopes,
            None,
            &world,
            &facts,
        ) {
            UnknownResolution::ResolvedAndLearn { commit, .. } => {
                assert_eq!(commit.resolved_via, "lexicon_lookup");
                assert_eq!(commit.template.target_capability, "motor.rotate");
            }
            other => panic!("expected lexicon resolution for {lang}, got {other:?}"),
        }
    }

    // Step 2b: definition lookup + Step 4 learn commit reused immediately in Step 1.
    let learned = match grammar.resolve_4_step(
        "en",
        &["twirl", "ball"],
        &lex,
        &retriever,
        &scopes,
        None,
        &world,
        &facts,
    ) {
        UnknownResolution::ResolvedAndLearn { commit, .. } => {
            assert_eq!(commit.resolved_via, "evidence_definition");
            commit
        }
        other => panic!("expected definition lookup, got {other:?}"),
    };
    grammar.learn(learned.template);
    assert!(matches!(
        grammar.resolve_4_step("en", &["twirl", "cube"], &lex, &retriever, &scopes, None, &world, &facts),
        UnknownResolution::Unified { target_capability, .. } if target_capability == "motor.rotate"
    ));

    // Step 2c: structural analogy match when lexicon/definitions miss.
    let pat_match = Pattern {
        variables: vec!["?a".into(), "?b".into()],
        edges: vec![PatternEdge {
            rel_type: "opens".into(),
            source_var: "?a".into(),
            target_var: "?b".into(),
            min_degree: Some(0.5),
        }],
        surface_distractors: vec![],
    };
    let tgt_match = TargetGraph {
        nodes: vec!["key".into(), "door".into()],
        edges: vec![TargetEdge {
            rel_type: "opens".into(),
            source: "key".into(),
            target: "door".into(),
            degree: 0.9,
        }],
    };
    match grammar.resolve_4_step(
        "en",
        &["glint"],
        &lex,
        &retriever,
        &scopes,
        Some((&pat_match, &tgt_match)),
        &world,
        &facts,
    ) {
        UnknownResolution::ResolvedAndLearn { commit, .. } => {
            assert_eq!(commit.resolved_via, "structural_analogy");
        }
        other => panic!("expected structural_analogy, got {other:?}"),
    }

    // Step 3a: counterfactual simulation fallback when analogy does not match.
    let pat_miss = Pattern {
        variables: vec!["?x".into(), "?y".into()],
        edges: vec![PatternEdge {
            rel_type: "nonexistent".into(),
            source_var: "?x".into(),
            target_var: "?y".into(),
            min_degree: Some(0.9),
        }],
        surface_distractors: vec![],
    };
    let tgt_miss = TargetGraph {
        nodes: vec![],
        edges: vec![],
    };
    match grammar.resolve_4_step(
        "en",
        &["bloop"],
        &lex,
        &retriever,
        &scopes,
        Some((&pat_miss, &tgt_miss)),
        &world,
        &facts,
    ) {
        UnknownResolution::ResolvedAndLearn { commit, .. } => {
            assert_eq!(commit.resolved_via, "counterfactual_sim");
        }
        other => panic!("expected counterfactual_sim, got {other:?}"),
    }

    // Step 3b: completely unknown term abstains with RequestEvidence.
    assert!(matches!(
        grammar.resolve_4_step(
            "en",
            &["blorfquax"],
            &lex,
            &retriever,
            &scopes,
            None,
            &world,
            &facts
        ),
        UnknownResolution::RequestEvidence { .. }
    ));
}

#[test]
fn m4_strips_delete_effects_and_ssp_bellman_with_dirichlet_risk() {
    // STRIPS: unlocking consumes key and deletes `locked` while adding `open`.
    // Re-checking `goal = {open, no_alarm}` verifies delete-before-add & cycle avoidance.
    let ops = vec![
        StripsOperator {
            id: "toggle_a".into(),
            capability: "swap".into(),
            preconditions: BTreeSet::from(["mode_a".into()]),
            add_effects: BTreeSet::from(["mode_b".into()]),
            delete_effects: BTreeSet::from(["mode_a".into()]),
            cost: 2,
        },
        StripsOperator {
            id: "toggle_b".into(),
            capability: "swap".into(),
            preconditions: BTreeSet::from(["mode_b".into()]),
            add_effects: BTreeSet::from(["mode_a".into()]),
            delete_effects: BTreeSet::from(["mode_b".into()]),
            cost: 1,
        },
        StripsOperator {
            id: "unlock_safe".into(),
            capability: "unlock".into(),
            preconditions: BTreeSet::from(["mode_b".into(), "locked".into()]),
            add_effects: BTreeSet::from(["open".into()]),
            delete_effects: BTreeSet::from(["locked".into()]),
            cost: 3,
        },
        StripsOperator {
            id: "self_refresh".into(),
            capability: "refresh".into(),
            preconditions: BTreeSet::from(["open".into()]),
            // Delete-before-add: deletes `open` and re-adds `open`, adds `sealed`.
            add_effects: BTreeSet::from(["open".into(), "sealed".into()]),
            delete_effects: BTreeSet::from(["open".into()]),
            cost: 1,
        },
        StripsOperator {
            id: "costly_shortcut".into(),
            capability: "shortcut".into(),
            preconditions: BTreeSet::from(["mode_a".into(), "locked".into()]),
            add_effects: BTreeSet::from(["open".into(), "sealed".into()]),
            delete_effects: BTreeSet::from(["locked".into()]),
            cost: 20,
        },
    ];
    let init = BTreeSet::from(["mode_a".into(), "locked".into()]);
    let goal = BTreeSet::from(["open".into(), "sealed".into()]);
    let res = solve_strips_plan(&init, &goal, &ops, 50).unwrap();
    assert_eq!(res.order, vec!["toggle_a", "unlock_safe", "self_refresh"]);
    assert_eq!(res.total_cost, 6);
    assert!(res.simulated_verified);
    assert!(!res.final_facts.contains("locked"));
    assert!(res.final_facts.contains("open"));

    // Unreachable goal because `locked` cannot be recovered once deleted.
    let unreach = solve_strips_plan(
        &BTreeSet::from(["mode_a".into()]),
        &BTreeSet::from(["open".into()]),
        &ops,
        50,
    );
    assert!(matches!(
        unreach,
        Err(StripsPlanError::NoFeasiblePlan { .. })
    ));

    // Duplicate ID rejected, overflow rejected, search limit distinct from unreachable.
    let mut dup = ops.clone();
    dup.push(ops[0].clone());
    assert!(matches!(
        solve_strips_plan(&init, &goal, &dup, 50),
        Err(StripsPlanError::InvalidInput(_))
    ));
    let ovf_ops = vec![
        StripsOperator {
            id: "o1".into(),
            capability: "a".into(),
            preconditions: BTreeSet::new(),
            add_effects: BTreeSet::from(["m".into()]),
            delete_effects: BTreeSet::new(),
            cost: u64::MAX,
        },
        StripsOperator {
            id: "o2".into(),
            capability: "b".into(),
            preconditions: BTreeSet::from(["m".into()]),
            add_effects: BTreeSet::from(["g".into()]),
            delete_effects: BTreeSet::new(),
            cost: 1,
        },
    ];
    assert!(matches!(
        solve_strips_plan(
            &BTreeSet::new(),
            &BTreeSet::from(["g".into()]),
            &ovf_ops,
            u64::MAX
        ),
        Err(StripsPlanError::CostOverflow(_))
    ));

    // Fanout hits search limit (distinct from NoFeasiblePlan).
    let fanout: Vec<StripsOperator> = (0..12)
        .map(|i| StripsOperator {
            id: format!("f{i}"),
            capability: "flip".into(),
            preconditions: BTreeSet::new(),
            add_effects: BTreeSet::from([format!("b{i}")]),
            delete_effects: BTreeSet::new(),
            cost: 1,
        })
        .collect();
    assert!(matches!(
        solve_strips_plan(
            &BTreeSet::new(),
            &BTreeSet::from(["unreachable".into()]),
            &fanout,
            100
        ),
        Err(StripsPlanError::SearchLimitExceeded { .. })
    ));

    // Dirichlet risk posterior feeds SSP Bellman grid: detours safely around high-risk cell (1,1).
    let mut post = DirichletRiskPosterior::new(1.0, 1.0).unwrap();
    post.observe_outcome(true, 9.0).unwrap();
    assert!((post.posterior_lethal_prob() - 10.0 / 11.0).abs() < 1e-9);
    let lethal = post.risk_cost(500.0).unwrap();
    assert!(post.observe_outcome(false, -1.0).is_err());
    assert!(DirichletRiskPosterior::new(0.0, 1.0).is_err());

    let ssp_req = SspGridRequest {
        height: 3,
        width: 3,
        start: (0, 0),
        target_cells: vec![(0, 2)],
        obstacles: vec![false; 9],
        // Center-top (0,1) is lethal; SSP must route down around row 1 -> (1,0),(1,1),(1,2),(0,2).
        lethal_costs: vec![0.0, lethal, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        action_kernels: vec![
            vec![(0, 1, 1.0)],  // 0: right
            vec![(0, -1, 1.0)], // 1: left
            vec![(1, 0, 1.0)],  // 2: down
            vec![(-1, 0, 1.0)], // 3: up
        ],
        first_blocked: vec![false; 4],
        adj_only: false,
        step_stride: 1,
        max_iters: 100,
        max_plan_len: 16,
    };
    let ssp = solve_ssp_grid(&ssp_req).unwrap();
    assert_eq!(ssp.solver, "rust_ssp_bellman_v1");
    assert_eq!(ssp.action_indices, vec![2, 0, 0, 3]);

    // Invalid probability sum & negative cost rejected.
    let mut bad_prob = ssp_req.clone();
    bad_prob.action_kernels[0] = vec![(0, 1, 0.4)];
    assert!(solve_ssp_grid(&bad_prob).is_err());
    let mut bad_cost = ssp_req;
    bad_cost.lethal_costs[1] = -1.0;
    assert!(solve_ssp_grid(&bad_cost).is_err());

    // Ensure unused import BTreeMap not flagged.
    let _ = BTreeMap::<String, String>::new();
}
