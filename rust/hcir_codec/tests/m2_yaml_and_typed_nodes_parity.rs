//! M2 shared-fixture YAML + typed-node parity tests against PyYAML + Python `sexpr.py`.

use std::fs;
use std::path::Path;

use hbllm_hcir_codec::{
    emit_yaml_canonical, parse_yaml_to_hcir, validate_allowed_keys, yaml_to_hcir_canonical,
    HcirValue,
};

#[test]
fn m2_yaml_and_typed_nodes_match_python_oracle_byte_for_byte() {
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/m2_yaml_and_typed_nodes_golden.json");
    let raw = fs::read_to_string(&fixture_path).expect("read yaml golden fixture");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse yaml golden JSON");

    let vectors = doc["vectors"].as_array().expect("vectors array");
    assert!(vectors.len() >= 11, "must cover >=11 typed categories");
    for v in vectors {
        let name = v["name"].as_str().unwrap();
        let yaml_src = v["yaml"].as_str().unwrap();
        let expected = v["expected_canonical"].as_str().unwrap();
        let actual = yaml_to_hcir_canonical(yaml_src)
            .unwrap_or_else(|e| panic!("vector {name} parse failed: {e}"));
        assert_eq!(actual, expected, "canonical mismatch for vector {name}");

        // Canonical YAML emission -> re-parse stability (byte-level deterministic round-trip!).
        let val = parse_yaml_to_hcir(yaml_src).unwrap();
        let emitted = emit_yaml_canonical(&val).unwrap();
        let reparsed_canon = yaml_to_hcir_canonical(&emitted)
            .unwrap_or_else(|e| panic!("vector {name} re-parse failed: {e}\nemitted:\n{emitted}"));
        assert_eq!(
            reparsed_canon, expected,
            "emit->reparse canonical mismatch for {name}"
        );
        let emitted_2 = emit_yaml_canonical(&parse_yaml_to_hcir(&emitted).unwrap()).unwrap();
        assert_eq!(
            emitted_2, emitted,
            "emit_yaml_canonical must be idempotent for {name}"
        );
    }

    // Invalid YAML inputs must all fail closed.
    for bad in doc["invalid_yaml"].as_array().unwrap() {
        let name = bad["name"].as_str().unwrap();
        let src = bad["yaml"].as_str().unwrap();
        assert!(
            parse_yaml_to_hcir(src).is_err(),
            "expected invalid YAML {name} to fail closed"
        );
    }

    // .nan must be rejected on canonical HCIR encoding identically to Python.
    let nan_yaml = doc["nan_yaml"].as_str().unwrap();
    assert!(doc["nan_rejected"].as_bool().unwrap());
    assert!(yaml_to_hcir_canonical(nan_yaml).is_err());

    // Schema unknown-field rejection.
    let obj = parse_yaml_to_hcir("id: sp_1\nutterance: \"hi\"\nextra_bad: true\n").unwrap();
    assert!(validate_allowed_keys(&obj, &["id", "utterance"], "case").is_err());
    let ok_obj = parse_yaml_to_hcir("id: sp_1\nutterance: \"hi\"\n").unwrap();
    assert!(validate_allowed_keys(&ok_obj, &["id", "utterance"], "case").is_ok());

    // Parse real repository benchmark suites (`language_heldout.yaml` & `language_multilingual_heldout.yaml`).
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for rel in [
        "benchmarks/suites/language_heldout.yaml",
        "benchmarks/suites/language_multilingual_heldout.yaml",
    ] {
        let path = repo_root.join(rel);
        let src = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let parsed = parse_yaml_to_hcir(&src).unwrap_or_else(|e| panic!("parse {rel}: {e}"));
        let HcirValue::Map(m) = parsed else {
            panic!("{rel} must parse to a mapping");
        };
        let Some(HcirValue::List(cases)) = m.get("cases") else {
            panic!("{rel} must contain cases list");
        };
        assert!(!cases.is_empty(), "{rel} cases empty");
    }
}
