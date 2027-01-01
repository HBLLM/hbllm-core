//! Wave 1 pure-Rust ports of Python language profile, template validation,
//! morphology/stemming, polite-wrapper stripping, expository-marker detection,
//! core-priors domain purity, YAML<->HCIR seed parity, and resource-bounds tests.
//!
//! Covers key assertions from:
//! - `tests/unit/language/test_universal_declarative_grammar.py`
//! - `tests/unit/language/test_t1_ontology_bootstrap.py`
//! - `tests/unit/language/test_resource_bounds_f1.py`
//! - `hbllm/hcir/language/core/profile.py`
//! - `hbllm/hcir/seed/loader.py`

use std::fs;
use std::path::PathBuf;

use hbllm_hcir_codec::{
    assert_core_priors_domain_purity, parse_yaml_to_hcir, validate_core_priors_pure,
    validate_seed_bundle, HcirValue, LanguageProfileDoc, ParseLimits, RealizationTemplates,
    ALLOWED_TEMPLATE_PLACEHOLDERS, MAX_PROFILE_JSON_BYTES,
};

fn assets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../assets")
}

#[test]
fn all_five_declarative_language_profiles_load_validate_and_expose_typology() {
    let profiles = LanguageProfileDoc::load_dir(&assets_dir().join("language_profiles")).unwrap();
    assert_eq!(profiles.len(), 5, "expected de, en, fr, si, ta profiles");
    for iso in ["de", "en", "fr", "si", "ta"] {
        let p = profiles.get(iso).unwrap_or_else(|| panic!("missing {iso}"));
        assert_eq!(p.iso_code, iso);
        assert!(!p.name.is_empty());
        assert!(p.typology.validate().is_ok());
        assert!(p.templates.validate().is_ok());
    }
    assert_eq!(profiles["en"].typology.word_order, "SVO");
    assert_eq!(profiles["si"].typology.word_order, "SOV");
    assert_eq!(profiles["ta"].typology.word_order, "SOV");
    assert_eq!(profiles["si"].typology.adposition_type, "postposition");
    assert_eq!(profiles["ta"].typology.adposition_type, "postposition");
    assert_eq!(
        profiles["en"].closed_class.question_markers["where"]["target"],
        "location"
    );
    assert_eq!(
        profiles["en"].closed_class.question_markers["why"]["predicate"],
        "causes"
    );
    assert_eq!(
        profiles["en"].closed_class.question_markers["how"]["predicate"],
        "requires"
    );
}

#[test]
fn template_placeholder_validation_and_safe_rendering() {
    assert!(ALLOWED_TEMPLATE_PLACEHOLDERS.contains(&"theme"));
    let bad = RealizationTemplates {
        location_known: "{theme} is {forbidden_exec}.".into(),
        ..Default::default()
    };
    assert!(bad.validate().is_err(), "unknown placeholder must fail");

    let unclosed = RealizationTemplates {
        definition_template: "{subject is {definition}".into(),
        ..Default::default()
    };
    assert!(unclosed.validate().is_err(), "unclosed brace must fail");

    let stray_close = RealizationTemplates {
        command_receipt: "Done}".into(),
        ..Default::default()
    };
    assert!(
        stray_close.validate().is_err(),
        "unmatched close brace must fail"
    );

    let profiles = LanguageProfileDoc::load_dir(&assets_dir().join("language_profiles")).unwrap();
    let en = &profiles["en"];
    let rendered = en
        .templates
        .render(
            "cause_template",
            &[("effect", "torque"), ("cause", "rotor")],
        )
        .unwrap();
    assert_eq!(rendered, "torque occurs because rotor occurs.");
    assert!(en
        .templates
        .render("cause_template", &[("effect", "torque")])
        .is_err());
    assert!(en.templates.render("nonexistent_tpl", &[]).is_err());

    // Escaped literal braces must validate cleanly and emit single braces.
    let escaped = RealizationTemplates {
        command_receipt: "{{ok}}".into(),
        ..Default::default()
    };
    assert!(escaped.validate().is_ok());
    assert_eq!(escaped.render("command_receipt", &[]).unwrap(), "{ok}");
}

#[test]
fn declarative_morphology_polite_wrappers_and_expository_markers() {
    let profiles = LanguageProfileDoc::load_dir(&assets_dir().join("language_profiles")).unwrap();
    let en = &profiles["en"];
    assert_eq!(en.stem_token("berries"), "berry");
    assert_eq!(en.stem_token("boxes"), "boxe"); // matches en.json ["es", "e"] rule
    assert_eq!(en.stem_token("walking"), "walk");
    assert_eq!(en.stem_token("compasses"), "compasse");
    // Tiny words never collapse to empty strings.
    assert_eq!(en.stem_token("as"), "as");
    // Non-ASCII Unicode inputs stem cleanly without byte-boundary panics.
    assert!(!profiles["si"].stem_token("බෝලය").is_empty());
    assert!(!profiles["ta"].stem_token("பந்து").is_empty());

    assert_eq!(
        en.strip_polite_wrappers("please can you explain prism"),
        "explain prism"
    );
    assert_eq!(
        en.strip_polite_wrappers("kindly tell me about glacier"),
        "glacier"
    );

    let markers = en.match_expository_markers("Voltage causes rotor because it requires current.");
    let cats: Vec<&str> = markers.iter().map(|(c, _)| c.as_str()).collect();
    assert!(cats.contains(&"cause"));
    assert!(cats.contains(&"because"));
    assert!(cats.contains(&"require"));
}

#[test]
fn profile_parser_rejects_oversize_and_invalid_typology() {
    let oversized = " ".repeat(MAX_PROFILE_JSON_BYTES as usize + 1);
    assert!(LanguageProfileDoc::from_json_str(&oversized).is_err());

    let bad_order = r#"{"iso_code":"xx","name":"Test","typology":{"word_order":"OVS"}}"#;
    assert!(LanguageProfileDoc::from_json_str(bad_order).is_err());

    let bad_rule =
        r#"{"iso_code":"xx","name":"Test","morphology":{"stemming_rules":[["only_one"]]}}"#;
    assert!(LanguageProfileDoc::from_json_str(bad_rule).is_err());
}

#[test]
fn core_priors_domain_purity_and_all_yaml_hcir_seeds_validate_standalone() {
    let seed_dir = assets_dir().join("seed");
    let core_src = fs::read_to_string(seed_dir.join("core_priors.hcir")).unwrap();
    let summary = validate_core_priors_pure(&core_src, ParseLimits::default()).unwrap();
    assert!(summary.concept_count > 0 && summary.rule_count > 0);

    // Negative purity guards matching Python `hbllm/hcir/seed/loader.py::_FORBIDDEN_RE`.
    for poisoned in [
        "(concept \"bad\" :label \"lava\")",
        "(concept \"bad\" :label \"key\")",
        "(concept \"bad\" :label \"door\")",
        "(note \"color 5 is hazard\")",
        "(note \"action 3 = left\")",
        "(note \"action 12=jump\")",
    ] {
        assert!(
            assert_core_priors_domain_purity(poisoned).is_err(),
            "poisoned seed must be rejected: {poisoned}"
        );
    }
    // Prefixed namespace identifiers (`:door`) are permitted just like `(?<!:)`.
    assert!(assert_core_priors_domain_purity("(concept \"x\" :ref \"obj:door\")").is_ok());

    // All bundled `.hcir` construction seeds and `.yaml` mirrors parse cleanly without Python.
    for lang in ["en", "si", "ta"] {
        let hcir_src =
            fs::read_to_string(seed_dir.join(format!("constructions_{lang}.hcir"))).unwrap();
        let cs = validate_seed_bundle(&hcir_src, ParseLimits::default()).unwrap();
        assert_eq!(cs.bundle_kind, "constructions");
        assert_eq!(cs.language.as_deref(), Some(lang));
        assert!(cs.construction_count > 0);

        let yaml_src =
            fs::read_to_string(seed_dir.join(format!("constructions_{lang}.yaml"))).unwrap();
        let HcirValue::Map(_) = parse_yaml_to_hcir(&yaml_src).unwrap() else {
            panic!("constructions_{lang}.yaml must parse to map");
        };
    }
    let core_yaml = fs::read_to_string(seed_dir.join("core_priors.hcir.yaml")).unwrap();
    assert!(matches!(
        parse_yaml_to_hcir(&core_yaml).unwrap(),
        HcirValue::Map(_)
    ));
    let phon_yaml = fs::read_to_string(seed_dir.join("phonetic_priors.yaml")).unwrap();
    assert!(matches!(
        parse_yaml_to_hcir(&phon_yaml).unwrap(),
        HcirValue::Map(_)
    ));

    // All bundled evaluation suite YAMLs parse cleanly standalone.
    for suite in [
        "dev.yaml",
        "widened_dev.yaml",
        "independent.yaml",
        "novelty.yaml",
        "heldout.yaml",
        "language_heldout.yaml",
        "language_multilingual_heldout.yaml",
        "language_licc_dev_v1.yaml",
    ] {
        let src = fs::read_to_string(assets_dir().join("suites").join(suite)).unwrap();
        assert!(
            matches!(parse_yaml_to_hcir(&src).unwrap(), HcirValue::Map(_)),
            "{suite} must parse as YAML mapping"
        );
    }
}
