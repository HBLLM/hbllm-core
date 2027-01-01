//! Wave 5 parity tests for declarative language synonyms (incl. Tamil `ta_2` `மீது` <-> `மேல்`),
//! grounding primitives (Allen 13, ring buffer, concept prototypes, tracklet permanence),
//! and planning suite (`PlanEvaluationContract`, causal chaining, Dirichlet transitions, assignment).

use std::collections::BTreeSet;

use hbllm_hcir_codec::LanguageProfileDoc;
use hbllm_hcir_cognition::{
    build_plan_evaluation, classify_allen_relation, expand_tokens_with_profile_synonyms,
    resolve_causal_precondition_boosts, solve_linear_assignment_min_cost, AllenRelation,
    CausalUnlockRule, GroundedConceptStore, LanguageRuntime, RingObservationBuffer,
    StochasticTransitionModel, TrackletLifecycle, TrackletRegistry,
};

#[test]
fn w5_declarative_tamil_adposition_synonym_and_language_runtime() {
    let profiles_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/language_profiles");
    let profiles = LanguageProfileDoc::load_dir(&profiles_dir).unwrap();
    let ta = &profiles["ta"];
    assert_eq!(ta.canonical_adposition("மீது"), Some("located_on"));
    assert_eq!(ta.canonical_adposition("மேல்"), Some("located_on"));
    let syns = ta.adposition_synonyms("மேல்");
    assert!(syns.iter().any(|s| s == "மீது") && syns.iter().any(|s| s == "மேல்"));

    let expanded = expand_tokens_with_profile_synonyms(&["பந்து", "மேல்"], ta);
    assert!(expanded.contains("மீது") && expanded.contains("மேல்"));

    let en = &profiles["en"];
    let mut rt = LanguageRuntime::new(0.6);
    let facts =
        rt.ingest_declarative_text("Valve controls pressure.", en, &[("controls", "controls")]);
    assert_eq!(facts.len(), 1);
    assert!(rt.dialogue.discourse.salience_of("pressure") > 0.0);
    assert_eq!(rt.dialogue.salient_referent(), Some("pressure"));
}

#[test]
fn w5_grounding_allen_ring_concepts_and_tracklet_permanence() {
    assert_eq!(
        classify_allen_relation(0.0, 1.0, 2.0, 3.0, 1e-6).unwrap(),
        AllenRelation::Before
    );
    assert_eq!(
        classify_allen_relation(2.0, 3.0, 0.0, 1.0, 1e-6).unwrap(),
        AllenRelation::After
    );
    assert_eq!(
        classify_allen_relation(0.0, 1.0, 1.0, 2.0, 1e-6).unwrap(),
        AllenRelation::Meets
    );
    assert_eq!(
        classify_allen_relation(1.0, 2.0, 0.0, 1.0, 1e-6).unwrap(),
        AllenRelation::MetBy
    );
    assert_eq!(
        classify_allen_relation(0.0, 2.0, 1.0, 3.0, 1e-6).unwrap(),
        AllenRelation::Overlaps
    );
    assert_eq!(
        classify_allen_relation(1.0, 3.0, 0.0, 2.0, 1e-6).unwrap(),
        AllenRelation::OverlappedBy
    );
    assert_eq!(
        classify_allen_relation(0.0, 1.0, 0.0, 2.0, 1e-6).unwrap(),
        AllenRelation::Starts
    );
    assert_eq!(
        classify_allen_relation(0.0, 2.0, 0.0, 1.0, 1e-6).unwrap(),
        AllenRelation::StartedBy
    );
    assert_eq!(
        classify_allen_relation(1.0, 2.0, 0.0, 3.0, 1e-6).unwrap(),
        AllenRelation::During
    );
    assert_eq!(
        classify_allen_relation(0.0, 3.0, 1.0, 2.0, 1e-6).unwrap(),
        AllenRelation::Contains
    );
    assert_eq!(
        classify_allen_relation(1.0, 3.0, 0.0, 3.0, 1e-6).unwrap(),
        AllenRelation::Finishes
    );
    assert_eq!(
        classify_allen_relation(0.0, 3.0, 1.0, 3.0, 1e-6).unwrap(),
        AllenRelation::FinishedBy
    );
    assert_eq!(
        classify_allen_relation(0.0, 2.0, 0.0, 2.0, 1e-6).unwrap(),
        AllenRelation::Equals
    );
    assert!(classify_allen_relation(3.0, 1.0, 0.0, 2.0, 1e-6).is_err());

    let mut ring = RingObservationBuffer::new(3);
    for i in 0..5 {
        ring.push(i);
    }
    assert_eq!(ring.len(), 3);
    assert_eq!(ring.dropped_count(), 2);
    assert_eq!(ring.iter().copied().collect::<Vec<_>>(), vec![2, 3, 4]);

    let mut store = GroundedConceptStore::new();
    store.observe("t1", "cup", &[1.0, 0.0, 0.0]).unwrap();
    store.observe("t1", "mug", &[0.95, 0.05, 0.0]).unwrap();
    store.observe("t2", "secret", &[1.0, 0.0, 0.0]).unwrap();
    // Tenant isolation: t1 never matches t2's secret.
    assert_eq!(
        store.match_nearest("t1", &[1.0, 0.0, 0.0], 0.9).unwrap().0,
        "cup"
    );
    store.merge("t1", "mug", "cup").unwrap();
    assert_eq!(
        store
            .match_nearest("t1", &[0.96, 0.04, 0.0], 0.9)
            .unwrap()
            .0,
        "cup"
    );

    let mut tr = TrackletRegistry::new(2);
    tr.observe("obj1", (1.0, 1.0), 0);
    tr.observe("obj1", (2.0, 1.0), 1);
    assert_eq!(tr.get("obj1").unwrap().vel, (1.0, 0.0));
    tr.mark_unseen(2);
    assert_eq!(
        tr.get("obj1").unwrap().lifecycle,
        TrackletLifecycle::Occluded
    );
    assert_eq!(tr.get("obj1").unwrap().pos, (3.0, 1.0));
    tr.mark_unseen(4);
    assert_eq!(
        tr.get("obj1").unwrap().lifecycle,
        TrackletLifecycle::Expired
    );
    assert_eq!(tr.active_count(), 0);
}

#[test]
fn w5_planning_eval_causal_chain_stochastic_model_and_assignment() {
    let short_safe = build_plan_evaluation(0.95, 0, 0, 1.0, 2, true);
    let long_risky = build_plan_evaluation(0.95, 10, 3, 0.0, 20, false);
    assert!(short_safe.outcome_probability > long_risky.outcome_probability);
    assert!(short_safe.expected_utility > long_risky.expected_utility);
    assert!(long_risky.epistemic_uncertainty > short_safe.epistemic_uncertainty);

    // Multi-hop causal unlock chain: 1 -> 2 -> 3 (3 is blocked goal, 1 is reachable).
    let rules = vec![
        CausalUnlockRule {
            trigger_feature: 1,
            target_feature: 2,
            confidence: 0.9,
        },
        CausalUnlockRule {
            trigger_feature: 2,
            target_feature: 3,
            confidence: 0.9,
        },
    ];
    let boosts =
        resolve_causal_precondition_boosts(&rules, &BTreeSet::from([3]), &BTreeSet::from([1]), 0.5);
    assert_eq!(boosts[&1], 2);

    // Stochastic transition model detects non-determinism & computes bucket mean_value.
    let mut stm = StochasticTransitionModel::new(16);
    stm.record("s0", "a1", "s_win", 1.0, true, false);
    assert!(!stm.is_stochastic());
    stm.record("s0", "a1", "s_fail", -1.0, false, true);
    assert!(stm.is_stochastic());
    let dist = stm.distribution("s0", "a1");
    assert_eq!(dist.len(), 2);

    // Optimal min-cost assignment (beats greedy [0->0(1), 1->1(100)] = 101 vs [0->1(2), 1->0(3)] = 5).
    let cost = vec![vec![1.0, 2.0], vec![3.0, 100.0]];
    let (assign, total) = solve_linear_assignment_min_cost(&cost).unwrap();
    assert_eq!(assign, vec![1, 0]);
    assert!((total - 5.0).abs() < 1e-12);

    // Large-N (12x12) exercises 2-opt path.
    let big: Vec<Vec<f64>> = (0..12)
        .map(|i| (0..12).map(|j| if i == j { 0.0 } else { 10.0 }).collect())
        .collect();
    let (big_assign, big_total) = solve_linear_assignment_min_cost(&big).unwrap();
    assert_eq!(big_assign.len(), 12);
    assert!(big_total < 1e-12);
}
