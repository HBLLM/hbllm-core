//! Wave 2 parity tests for `hbllm/hcir/fuzzy.py` (ADR 006 Phase F0).

use std::collections::BTreeMap;

use hbllm_hcir_cognition::{
    aggregate_bipolar_evidence, apply_hedge, evaluate_membership_kernel,
    evaluate_membership_kernel_batch, normalize_by_reference_scale, AdaptiveMembershipModel,
    BipolarObservation, BipolarPolarity, FuzzyAssertion, FuzzyEvalExpr, FuzzyLogicProfile, Hedge,
    MembershipKernelFamily, NegationMode, ReferenceScaleKind, RelationCompositionPolicy, TNorm,
};

#[test]
fn w2_residuated_lattice_laws_and_adjunction() {
    let profiles = [TNorm::Godel, TNorm::Product, TNorm::Lukasiewicz];
    let vals = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
    for pid in profiles {
        let p = FuzzyLogicProfile::new(pid, NegationMode::Standard);
        for &a in &vals {
            assert!((p.t_norm(a, 1.0) - a).abs() < 1e-12);
            assert!(p.t_norm(a, 0.0).abs() < 1e-12);
            assert!((p.t_conorm(a, 0.0) - a).abs() < 1e-12);
            assert!((p.t_conorm(a, 1.0) - 1.0).abs() < 1e-12);
            for &b in &vals {
                assert!((p.t_norm(a, b) - p.t_norm(b, a)).abs() < 1e-12);
                assert!((p.t_conorm(a, b) - p.t_conorm(b, a)).abs() < 1e-12);
                for &c in &vals {
                    assert!(
                        (p.t_norm(p.t_norm(a, b), c) - p.t_norm(a, p.t_norm(b, c))).abs() < 1e-9
                    );
                    let lhs = p.t_norm(a, c) <= b + 1e-9;
                    let rhs = c <= p.residuum(a, b) + 1e-9;
                    if (p.t_norm(a, c) - b).abs() > 1e-7 && (c - p.residuum(a, b)).abs() > 1e-7 {
                        assert_eq!(lhs, rhs, "adjunction failed for {pid:?} ({a},{b},{c})");
                    }
                }
            }
        }
    }
    let strict = FuzzyLogicProfile::new(TNorm::Godel, NegationMode::StrictGodel);
    assert_eq!(strict.negate(0.3), 0.0);
    assert_eq!(strict.negate(0.0), 1.0);
}

#[test]
fn w2_fuzzy_assertion_forbids_confidence_and_validates_interval() {
    let with_conf = serde_json::json!({
        "assertion_id": "fa_1",
        "subject_ref": "ent_1",
        "semantics": "concept:CUP",
        "degree": 0.91,
        "model_id": "m_cup",
        "confidence": 0.88
    });
    assert!(serde_json::from_value::<FuzzyAssertion>(with_conf).is_err());

    let bad_interval = FuzzyAssertion {
        assertion_id: "fa_2".to_string(),
        subject_ref: "ent_1".to_string(),
        target_ref: None,
        semantics: "concept:CUP".to_string(),
        degree: 0.95,
        degree_interval: Some((0.6, 0.9)),
        profile_id: TNorm::Product,
        context_ref: "default".to_string(),
        model_id: "m_cup".to_string(),
        model_version: 1,
        evidence_refs: vec![],
        snapshot_sequence: 0,
    };
    assert!(bad_interval.validate().is_err());
}

#[test]
fn w2_bipolar_correlation_idempotence_and_paraconsistency() {
    let single = vec![BipolarObservation {
        evidence_id: "ev_0".to_string(),
        polarity: BipolarPolarity::Support,
        strength: 0.85,
        source_weight: 0.9,
        dependency_group: "dep_static".to_string(),
        source_channel_id: "cam_front".to_string(),
        tracklet_epoch: 1,
        timestamp: 10.0,
    }];
    let repeated: Vec<_> = (0..50)
        .map(|i| BipolarObservation {
            evidence_id: format!("ev_{i}"),
            timestamp: 10.0 + (i as f64) * 0.03,
            ..single[0].clone()
        })
        .collect();
    let s1 = aggregate_bipolar_evidence(&single, TNorm::Lukasiewicz, 2.0, 1.0, None).unwrap();
    let s50 = aggregate_bipolar_evidence(&repeated, TNorm::Lukasiewicz, 2.0, 1.0, None).unwrap();
    assert!((s1.support_mass - s50.support_mass).abs() < 1e-12);
    assert!((s1.ignorance - s50.ignorance).abs() < 1e-12);
    assert_eq!(s1.conflict, 0.0);

    let empty = aggregate_bipolar_evidence(&[], TNorm::Lukasiewicz, 2.0, 1.0, None).unwrap();
    assert!((empty.ignorance - 1.0).abs() < 1e-12);

    let mk = |id: &str, pol, st: f64, grp: &str, ch: &str| BipolarObservation {
        evidence_id: id.to_string(),
        polarity: pol,
        strength: st,
        source_weight: 1.0,
        dependency_group: grp.to_string(),
        source_channel_id: ch.to_string(),
        tracklet_epoch: 1,
        timestamp: 0.0,
    };
    let contested = vec![
        mk("s1", BipolarPolarity::Support, 0.9, "d1", "vision"),
        mk("s2", BipolarPolarity::Support, 0.8, "d2", "kinesthetic"),
        mk("r1", BipolarPolarity::Refute, 0.9, "d3", "tactile"),
        mk("r2", BipolarPolarity::Refute, 0.85, "d4", "laser"),
    ];
    let c = aggregate_bipolar_evidence(&contested, TNorm::Lukasiewicz, 2.0, 1.0, None).unwrap();
    assert!(c.conflict > 0.5);
    assert!(c.ignorance < empty.ignorance);
    assert!((c.support_share + c.refutation_share + c.ignorance - 1.0).abs() < 1e-9);
}

#[test]
fn w2_kernels_hedges_expr_adaptive_evolution_and_relation_composition() {
    // Hedges: very(0.8) < 0.8 < somewhat(0.8) == slightly(0.8)
    assert!(apply_hedge(0.8, Hedge::Very).unwrap() < 0.8);
    assert!(apply_hedge(0.8, Hedge::Somewhat).unwrap() > 0.8);
    assert!(
        (apply_hedge(0.8, Hedge::Slightly).unwrap() - apply_hedge(0.8, Hedge::Somewhat).unwrap())
            .abs()
            < 1e-12
    );

    // Kernels scalar vs batch parity.
    let xs = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5];
    let trap = BTreeMap::from([
        ("a".to_string(), 0.0),
        ("b".to_string(), 0.5),
        ("c".to_string(), 2.0),
        ("d".to_string(), 3.5),
    ]);
    let batch =
        evaluate_membership_kernel_batch(&xs, MembershipKernelFamily::Trapezoidal, &trap).unwrap();
    for (&x, &b) in xs.iter().zip(batch.iter()) {
        assert!(
            (b - evaluate_membership_kernel(x, MembershipKernelFamily::Trapezoidal, &trap)
                .unwrap())
            .abs()
                < 1e-12
        );
    }

    // Reference scale normalization + adaptive versioning non-retroactive replay.
    let ctx = BTreeMap::from([
        ("subject_extent".to_string(), 0.5),
        ("object_extent".to_string(), 0.5),
    ]);
    assert!(
        (normalize_by_reference_scale(1.5, ReferenceScaleKind::EntityExtent, &ctx) - 1.5).abs()
            < 1e-12
    );
    let m1 = AdaptiveMembershipModel {
        model_id: "rel_near".to_string(),
        target_id: "near".to_string(),
        contextual_scope: "manipulation".to_string(),
        kernel_family: MembershipKernelFamily::Trapezoidal,
        reference_scale_kind: ReferenceScaleKind::EntityExtent,
        learned_parameters: BTreeMap::from([
            ("a".to_string(), 0.0),
            ("b".to_string(), 0.5),
            ("c".to_string(), 1.0),
            ("d".to_string(), 2.0),
        ]),
        sample_count: 5,
        version: 1,
        parent_version: None,
        parent_hash: None,
        version_snapshots: BTreeMap::new(),
    };
    let d1 = m1.evaluate(1.5, &ctx).unwrap();
    assert!((d1 - 0.5).abs() < 1e-12);
    let m2 = m1.evolve(
        BTreeMap::from([
            ("a".to_string(), 0.0),
            ("b".to_string(), 0.5),
            ("c".to_string(), 2.0),
            ("d".to_string(), 4.0),
        ]),
        10,
    );
    assert_eq!(m2.version, 2);
    assert!((m2.evaluate_version(1, 1.5, &ctx).unwrap() - 0.5).abs() < 1e-12);
    assert!((m2.evaluate(1.5, &ctx).unwrap() - 1.0).abs() < 1e-12);

    // FuzzyEvalExpr AST (and lossless bridge from canonical codec wire AST).
    let expr = FuzzyEvalExpr {
        op: "and".to_string(),
        args: BTreeMap::new(),
        children: vec![
            FuzzyEvalExpr {
                op: "hedge".to_string(),
                args: BTreeMap::from([("hedge".to_string(), serde_json::json!("very"))]),
                children: vec![FuzzyEvalExpr {
                    op: "var".to_string(),
                    args: BTreeMap::from([("name".to_string(), serde_json::json!("near"))]),
                    children: vec![],
                }],
            },
            FuzzyEvalExpr {
                op: "var".to_string(),
                args: BTreeMap::from([("name".to_string(), serde_json::json!("large"))]),
                children: vec![],
            },
        ],
    };
    let ir_expr = hbllm_hcir_codec::FuzzyExpr::And {
        args: vec![
            hbllm_hcir_codec::FuzzyExpr::Hedge {
                hedge: "very".to_string(),
                arg: Box::new(hbllm_hcir_codec::FuzzyExpr::Atom {
                    name: "near".to_string(),
                }),
            },
            hbllm_hcir_codec::FuzzyExpr::Atom {
                name: "large".to_string(),
            },
        ],
    };
    assert_eq!(FuzzyEvalExpr::from(&ir_expr), expr);
    let bindings = BTreeMap::from([("near".to_string(), 0.8), ("large".to_string(), 0.5)]);
    assert!(
        (expr
            .evaluate(
                &bindings,
                &FuzzyLogicProfile::new(TNorm::Product, NegationMode::Standard)
            )
            .unwrap()
            - 0.32)
            .abs()
            < 1e-12
    );
    assert!(
        (expr
            .evaluate(
                &bindings,
                &FuzzyLogicProfile::new(TNorm::Godel, NegationMode::Standard)
            )
            .unwrap()
            - 0.5)
            .abs()
            < 1e-12
    );

    // RelationCompositionPolicy Sorites & scale guards.
    let policy = RelationCompositionPolicy::default_spatial_policy();
    let empty_ctx = BTreeMap::new();
    let r_in = policy.compose("inside", "inside", 0.92, 0.85, "default", &empty_ctx, None);
    assert!(r_in.allowed && r_in.composed_relation.as_deref() == Some("inside"));
    assert!((r_in.degree - 0.85).abs() < 1e-12);
    assert!(
        !policy
            .compose("near", "near", 0.9, 0.9, "default", &empty_ctx, None)
            .allowed
    );

    let small_ctx = BTreeMap::from([
        ("intermediate_diameter".to_string(), 0.1),
        ("reference_scale".to_string(), 1.0),
    ]);
    let r_ok = policy.compose("inside", "near", 0.95, 0.8, "default", &small_ctx, None);
    assert!(r_ok.allowed && r_ok.degree > 0.0 && r_ok.degree < 0.8);

    let big_ctx = BTreeMap::from([
        ("intermediate_diameter".to_string(), 20.0),
        ("reference_scale".to_string(), 10.0),
    ]);
    assert!(
        !policy
            .compose("inside", "near", 0.95, 0.8, "default", &big_ctx, None)
            .allowed
    );
}
