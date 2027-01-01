//! Wave 4 parity tests for `reasoning_ops.rs` (`EvidenceBundle`, Bayesian odds, Horn deduction,
//! abduction, `predictive_reality.py` disagreement) and `language_core.rs` (discourse salience,
//! multilingual lexicon, profile-parameterized clause extraction).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::LanguageProfileDoc;
use hbllm_hcir_cognition::{
    analyze_disagreement, extract_declarative_clauses, forward_chain_deduction,
    rank_abductive_candidates, AbductiveCandidate, BayesianOddsUpdater, DiscourseStructure,
    EvidenceBundle, EvidenceItem, HornRule, MultilingualLexiconIndex, NavigatorTaskMode,
    PredictorOutput,
};

#[test]
fn w4_evidence_bundle_bayesian_deduction_abduction_and_disagreement() {
    let mk_item = |id: &str, tenant: &str, hash: &str, toks: usize, score: f64| EvidenceItem {
        span_id: id.to_string(),
        tenant_id: tenant.to_string(),
        doc_id: "doc1".to_string(),
        ordinal: 0,
        byte_start: 0,
        byte_end: 10,
        content_hash: hash.to_string(),
        section_path: vec!["s1".to_string()],
        text_excerpt: "sample".to_string(),
        token_estimate: toks,
        score,
    };
    let bundle = EvidenceBundle::build_bounded(
        "b1",
        "t1",
        "doc1",
        "q",
        NavigatorTaskMode::MultiHop,
        vec![
            mk_item("s1", "t1", "h1", 40, 0.9),
            mk_item("s2_dup", "t1", "h1", 40, 0.8),
            mk_item("s3_other_tenant", "t2", "h2", 10, 0.99),
            mk_item("s4_over_budget", "t1", "h3", 100, 0.95),
            mk_item("s5", "t1", "h4", 20, 0.7),
        ],
        70,
    );
    assert!(!bundle.abstained);
    assert_eq!(bundle.items.len(), 2);
    assert_eq!(bundle.total_tokens, 60);
    assert_eq!(bundle.bundle_digest.len(), 16);

    let empty = EvidenceBundle::build_bounded(
        "b2",
        "t1",
        "doc1",
        "q",
        NavigatorTaskMode::Local,
        vec![mk_item("x", "t2", "h9", 5, 1.0)],
        50,
    );
    assert!(empty.abstained);

    // Bayesian update.
    let post = BayesianOddsUpdater::update(0.5, 0.9, 0.1).unwrap();
    assert!((post - 0.9).abs() < 1e-12);
    assert!(BayesianOddsUpdater::update(1.5, 0.5, 0.5).is_err());

    // Horn forward chaining with cycle safety.
    let init = BTreeSet::from(["rain".to_string()]);
    let rules = vec![
        HornRule {
            rule_id: "r1".into(),
            body: vec!["rain".into()],
            head: "wet".into(),
        },
        HornRule {
            rule_id: "r2".into(),
            body: vec!["wet".into()],
            head: "slippery".into(),
        },
        HornRule {
            rule_id: "r3_cycle".into(),
            body: vec!["slippery".into()],
            head: "rain".into(),
        },
    ];
    let (derived, fired) = forward_chain_deduction(&init, &rules, 10);
    assert!(derived.contains("slippery"));
    assert_eq!(fired.len(), 3);

    // Abductive ranking prefers fewer assumptions when coverage ties.
    let obs = BTreeSet::from(["o1".to_string(), "o2".to_string()]);
    let ranked = rank_abductive_candidates(
        &[
            AbductiveCandidate {
                hypothesis_id: "complex".into(),
                explained_observations: obs.clone(),
                assumptions: 4,
                prior: 0.8,
            },
            AbductiveCandidate {
                hypothesis_id: "simple".into(),
                explained_observations: obs.clone(),
                assumptions: 1,
                prior: 0.8,
            },
        ],
        &obs,
    );
    assert_eq!(ranked[0].0, "simple");

    // Ensemble disagreement (predictive_reality.py).
    let outputs = BTreeMap::from([
        (
            "p1".to_string(),
            PredictorOutput {
                effects: BTreeSet::from(["door_open".to_string()]),
                scalars: BTreeMap::from([("lethal_prob".to_string(), 0.0)]),
                confidence: 0.9,
            },
        ),
        (
            "p2".to_string(),
            PredictorOutput {
                effects: BTreeSet::from(["alarm".to_string()]),
                scalars: BTreeMap::from([("lethal_prob".to_string(), 0.7)]),
                confidence: 0.3,
            },
        ),
    ]);
    let report = analyze_disagreement(&outputs);
    assert!(report.high_disagreement);
    assert!(report.max_divergence > 0.6);
    assert_eq!(report.conflicting_predictors, vec!["p1", "p2"]);
}

#[test]
fn w4_discourse_multilingual_lexicon_and_profile_clause_extraction() {
    let mut disc = DiscourseStructure::new(0.5);
    disc.observe_turn(&["pump_a"]);
    disc.observe_turn(&["valve_b"]);
    assert_eq!(disc.resolve_salient_referent(), Some("valve_b"));
    assert!(disc.salience_of("pump_a") < disc.salience_of("valve_b"));
    assert_eq!(disc.turn_index(), 2);

    let mut lex = MultilingualLexiconIndex::new();
    lex.bind_form("en", "pump", "c_pump");
    lex.bind_form("si", "පොම්පය", "c_pump");
    lex.bind_form("ta", "பம்ப்", "c_pump");
    lex.bind_hypernym("c_pump", "c_machine");
    lex.bind_hypernym("c_machine", "c_device");
    lex.bind_hypernym("c_device", "c_pump"); // cycle guard
    assert_eq!(lex.lookup("si", "පොම්පය"), vec!["c_pump"]);
    assert_eq!(lex.lookup("ta", "பம்ப்"), vec!["c_pump"]);
    assert_eq!(
        lex.hypernym_closure("c_pump"),
        BTreeSet::from(["c_machine".to_string(), "c_device".to_string()])
    );

    // Load bundled declarative profile from rust/assets/language_profiles/.
    let profiles_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/language_profiles");
    let profiles = LanguageProfileDoc::load_dir(&profiles_dir).unwrap();
    let en = &profiles["en"];
    let facts = extract_declarative_clauses(
        "Please rotor causes torque. Boiler is a vessel.",
        en,
        &[("causes", "causes"), ("is_a", "is a")],
    );
    assert_eq!(facts.len(), 2);
    assert_eq!(facts[0].relation, "causes");
    assert_eq!(facts[0].object, "torque");
    assert_eq!(facts[1].relation, "is_a");
    assert_eq!(facts[1].object, "vessel");
}
