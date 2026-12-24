//! M2/R1 acceptance tests for `hbllm_hcir_codec`:
//! real seed bundles (`core_priors`, `en`, `si`, `ta`), Rule-0 safety, bounded parsing,
//! canonical digests, multilingual exact byte spans, ISA v2 verification, `.hbpkg`
//! manifest negotiation, and standalone `hcir-codec` CLI execution.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use hbllm_hcir_codec::{
    format_canonical, lower_to_meaning_ir, parse_sexprs, snode_semantic_digest,
    tokenize_with_spans, validate_seed_bundle, verify_stream, HBPkgManifest, HcirValue,
    Instruction, InstructionStream, Opcode, ParseLimits, ScriptTag, SemVer, StreamLimits,
};

fn seed_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../hbllm/hcir/seed")
}

#[test]
fn real_seed_bundles_validate_and_roundtrip_identically() {
    let cases = [
        ("core_priors.hcir", "core-priors", None),
        ("constructions_en.hcir", "constructions", Some("en")),
        ("constructions_si.hcir", "constructions", Some("si")),
        ("constructions_ta.hcir", "constructions", Some("ta")),
    ];
    for (file, expected_kind, expected_lang) in cases {
        let path = seed_dir().join(file);
        let src = std::fs::read_to_string(&path).expect("read real seed file");
        let summary = validate_seed_bundle(&src, ParseLimits::default())
            .unwrap_or_else(|e| panic!("{file} failed validation: {e}"));
        assert_eq!(summary.version, 1, "{file}");
        assert_eq!(summary.bundle_kind, expected_kind, "{file}");
        assert_eq!(summary.language.as_deref(), expected_lang, "{file}");
        if expected_kind == "core-priors" {
            assert!(summary.concept_count > 0 && summary.rule_count > 0);
        } else {
            assert!(summary.construction_count > 0, "{file}");
        }

        // Canonical round-trip must produce an identical semantic BLAKE3 digest!
        let forms = parse_sexprs(&src, ParseLimits::default()).unwrap();
        assert_eq!(forms.len(), 1);
        let canon = format_canonical(&forms[0]).unwrap();
        let reparsed = parse_sexprs(&canon, ParseLimits::default()).unwrap();
        assert_eq!(reparsed.len(), 1);
        let d_orig = snode_semantic_digest(&forms[0]).unwrap();
        let d_rt = snode_semantic_digest(&reparsed[0]).unwrap();
        assert_eq!(
            d_orig, d_rt,
            "{file} semantic digest drifted across round-trip"
        );
        assert_eq!(d_orig, summary.semantic_digest, "{file}");
    }
}

#[test]
fn parser_enforces_rule0_bounds_utf16_and_numeric_invariants() {
    let lim = ParseLimits::default();
    for bad_head in ["defmacro", "eval", "lambda", "quote", "if"] {
        let src = format!("({bad_head} x y)");
        let forms = parse_sexprs(&src, lim).unwrap();
        assert!(
            forms[0].head_sym().is_err(),
            "must reject forbidden ({bad_head})"
        );
    }
    for bad in [
        "nan",
        "+nan",
        "-NaN",
        "$r9",
        "((unclosed",
        ")",
        "\"unterminated",
        "\"\\ud83d\"",
    ] {
        assert!(
            parse_sexprs(bad, lim).is_err(),
            "must reject malformed {bad:?}"
        );
    }
    // Negative zero normalizes to positive zero identically.
    let f_neg = parse_sexprs("-0.0", lim).unwrap();
    let f_pos = parse_sexprs("0.0", lim).unwrap();
    assert_eq!(format_canonical(&f_neg[0]).unwrap(), "0.0");
    assert_eq!(
        snode_semantic_digest(&f_neg[0]).unwrap(),
        snode_semantic_digest(&f_pos[0]).unwrap()
    );
    // Valid UTF-16 surrogate pair decodes cleanly.
    let emoji = parse_sexprs("\"\\uD83D\\uDE00\"", lim).unwrap();
    assert_eq!(format_canonical(&emoji[0]).unwrap(), "\"😀\"");
    // Bounded nesting depth rejects runaway input.
    let deep = "(".repeat(20) + "1" + &")".repeat(20);
    assert!(parse_sexprs(
        &deep,
        ParseLimits {
            max_depth: 8,
            ..lim
        }
    )
    .is_err());
    // Bounded token count rejects oversized token streams.
    assert!(parse_sexprs(
        "(1 2 3 4 5)",
        ParseLimits {
            max_tokens: 4,
            ..lim
        }
    )
    .is_err());
}

#[test]
fn value_bijection_and_canonical_map_digests_are_deterministic() {
    let mut m1 = BTreeMap::new();
    m1.insert("z".to_string(), HcirValue::Float(-0.0));
    m1.insert(
        "a".to_string(),
        HcirValue::List(vec![HcirValue::Int(1), HcirValue::Bool(true)]),
    );
    m1.insert("si".to_string(), HcirValue::Str("දොර අරින්න".to_string()));
    let mut m2 = BTreeMap::new();
    m2.insert("si".to_string(), HcirValue::Str("දොර අරින්න".to_string()));
    m2.insert(
        "a".to_string(),
        HcirValue::List(vec![HcirValue::Int(1), HcirValue::Bool(true)]),
    );
    m2.insert("z".to_string(), HcirValue::Float(0.0));
    let v1 = HcirValue::Map(m1);
    let v2 = HcirValue::Map(m2);
    assert_eq!(v1.semantic_digest().unwrap(), v2.semantic_digest().unwrap());
    let round = HcirValue::from_snode(&v1.to_snode().unwrap()).unwrap();
    assert_eq!(
        round.semantic_digest().unwrap(),
        v1.semantic_digest().unwrap()
    );
}

#[test]
fn multilingual_tokenizer_preserves_exact_byte_spans_without_english_pivot() {
    let samples = [
        ("Push the Door!", ScriptTag::Latin, "und-Latn"),
        ("දොර තල්ලු කරන්න!", ScriptTag::Sinhala, "si"),
        ("கதவை திறக்கவும்!", ScriptTag::Tamil, "ta"),
    ];
    for (text, expected_script, expected_lang) in samples {
        let toks = tokenize_with_spans(text);
        assert!(!toks.is_empty());
        for t in &toks {
            assert_eq!(&text[t.byte_start..t.byte_end], t.surface);
        }
        let ir = lower_to_meaning_ir(text, None);
        assert_eq!(ir.dominant_script, expected_script);
        assert_eq!(ir.language_tag, expected_lang);
    }
    // Unseen script keeps exact byte ranges and infers "und" without forcing English.
    let unseen = "Δαλβ + 42";
    let ir = lower_to_meaning_ir(unseen, None);
    for t in &ir.tokens {
        assert_eq!(&unseen[t.byte_start..t.byte_end], t.surface);
    }
    assert_eq!(ir.language_tag, "und");
}

#[test]
fn isa_v2_stream_verifier_and_semantic_digest() {
    assert_eq!(Opcode::ALL.len(), 12);
    let mut p_exec = BTreeMap::new();
    p_exec.insert("capability".to_string(), serde_json::json!("motor.move"));
    let mut p_br = BTreeMap::new();
    p_br.insert("target".to_string(), serde_json::json!("done"));
    let s1 = InstructionStream {
        id: "s1".to_string(),
        author: "alice".to_string(),
        description: "desc1".to_string(),
        instructions: vec![
            Instruction {
                id: "i1".to_string(),
                opcode: Opcode::Execute,
                params: p_exec.clone(),
                label: None,
                cost_estimate: 10,
            },
            Instruction {
                id: "i2".to_string(),
                opcode: Opcode::Branch,
                params: p_br,
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "i3".to_string(),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: Some("done".to_string()),
                cost_estimate: 0,
            },
        ],
    };
    assert!(verify_stream(&s1, StreamLimits::default()).is_ok());

    // Changing id/author/description keeps semantic_digest identical but changes exact_digest.
    let mut s2 = s1.clone();
    s2.id = "s2".to_string();
    s2.author = "bob".to_string();
    assert_eq!(s1.semantic_digest().unwrap(), s2.semantic_digest().unwrap());
    assert_ne!(s1.exact_digest().unwrap(), s2.exact_digest().unwrap());

    // Reject unknown branch label, missing capability, and invalid register.
    let mut bad = s1;
    let mut bad_p = BTreeMap::new();
    bad_p.insert("bind".to_string(), serde_json::json!("$r9"));
    bad.instructions.push(Instruction {
        id: "i4".to_string(),
        opcode: Opcode::Unify,
        params: bad_p,
        label: Some("done".to_string()), // duplicate!
        cost_estimate: 1,
    });
    bad.instructions.push(Instruction {
        id: "i5".to_string(),
        opcode: Opcode::Execute,
        params: BTreeMap::new(), // missing capability!
        label: None,
        cost_estimate: 1,
    });
    let errs = verify_stream(&bad, StreamLimits::default()).unwrap_err();
    assert!(errs.len() >= 3);
}

#[test]
fn hbpkg_manifest_validates_paths_semver_and_preserves_unknown_extensions() {
    let raw = r#"{
        "name": "wash-agent",
        "version": "1.2.0",
        "min_abi_version": "1.1.0",
        "asset_dirs": ["skills", "knowledge/en"],
        "permissions": ["read_memory", "write_knowledge"],
        "optional_extensions": {"future_vendor_meta": {"tier": 7, "tags": ["ok"]}},
        "unknown_top_level": {"keep": true}
    }"#;
    let m = HBPkgManifest::parse_json_validated(
        raw,
        SemVer {
            major: 1,
            minor: 3,
            patch: 0,
        },
        &[],
    )
    .unwrap();
    let saved = serde_json::to_string(&m).unwrap();
    let reloaded = HBPkgManifest::parse_json_validated(
        &saved,
        SemVer {
            major: 1,
            minor: 3,
            patch: 0,
        },
        &[],
    )
    .unwrap();
    assert_eq!(
        m.canonical_digest().unwrap(),
        reloaded.canonical_digest().unwrap()
    );
    assert_eq!(
        reloaded.optional_extensions["future_vendor_meta"]["tier"],
        7
    );
    assert_eq!(reloaded.extra_fields["unknown_top_level"]["keep"], true);

    // Incompatible major ABI rejected.
    assert!(HBPkgManifest::parse_json_validated(
        raw,
        SemVer {
            major: 2,
            minor: 0,
            patch: 0
        },
        &[]
    )
    .is_err());
    // Too-old minor ABI rejected.
    assert!(HBPkgManifest::parse_json_validated(
        raw,
        SemVer {
            major: 1,
            minor: 0,
            patch: 9
        },
        &[]
    )
    .is_err());
    // Path traversal rejected.
    let bad_path = raw.replace("\"knowledge/en\"", "\"../secret\"");
    assert!(HBPkgManifest::parse_json_validated(
        &bad_path,
        SemVer {
            major: 1,
            minor: 3,
            patch: 0
        },
        &[]
    )
    .is_err());
    // Unsupported required_features rejected.
    let bad_feat = r#"{"name":"p","version":"1.0.0","required_features":["quantum-x"]}"#;
    assert!(HBPkgManifest::parse_json_validated(
        bad_feat,
        SemVer {
            major: 1,
            minor: 0,
            patch: 0
        },
        &[]
    )
    .is_err());
}

#[test]
fn standalone_cli_validates_sinhala_seed_without_python() {
    let bin = env!("CARGO_BIN_EXE_hcir-codec");
    let si = seed_dir().join("constructions_si.hcir");
    let out = Command::new(bin)
        .args(["validate-seed", si.to_str().unwrap()])
        .output()
        .expect("run hcir-codec");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["language"], "si");
    assert_eq!(json["bundle_kind"], "constructions");
    assert!(json["construction_count"].as_u64().unwrap() > 0);
}

#[test]
fn r27_04_05_numeric_boundaries_and_golden_fixtures() {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/m2_golden.json");
    let raw = std::fs::read_to_string(fixture_path).expect("read m2_golden.json");
    let golden: serde_json::Value = serde_json::from_str(&raw).unwrap();

    // R27-04: Canonical cost_estimate preserves i64::MAX exactly and REJECTS i64::MAX + 1.
    let max_ok = golden["cost_boundaries"]["max_supported"].as_u64().unwrap();
    let first_bad = golden["cost_boundaries"]["first_rejected"]
        .as_u64()
        .unwrap();
    let mk_stream = |cost: u64| InstructionStream {
        id: "cost".to_string(),
        author: "t".to_string(),
        description: "".to_string(),
        instructions: vec![Instruction {
            id: "i1".to_string(),
            opcode: Opcode::Wait,
            params: BTreeMap::new(),
            label: None,
            cost_estimate: cost,
        }],
    };
    let d_max = mk_stream(max_ok).semantic_digest().unwrap();
    let d_max_minus_1 = mk_stream(max_ok - 1).semantic_digest().unwrap();
    assert_ne!(d_max, d_max_minus_1);
    assert!(
        mk_stream(first_bad).semantic_digest().is_err(),
        "cost_estimate above i64::MAX must fail explicitly instead of saturating"
    );

    // R27-05: Independent golden fixtures round-trip with identical digests & Unicode preserved.
    let lim = ParseLimits::default();
    for sample in golden["sexpr_samples"].as_array().unwrap() {
        let input = sample["input"].as_str().unwrap();
        let parsed = parse_sexprs(input, lim).unwrap();
        assert_eq!(parsed.len(), 1);
        if let Some(eq) = sample.get("equivalent").and_then(|v| v.as_str()) {
            let other = parse_sexprs(eq, lim).unwrap();
            assert_eq!(
                snode_semantic_digest(&parsed[0]).unwrap(),
                snode_semantic_digest(&other[0]).unwrap(),
                "sample {}",
                sample["name"]
            );
        }
        if let Some(canon) = sample.get("expected_canonical").and_then(|v| v.as_str()) {
            assert_eq!(
                format_canonical(&parsed[0]).unwrap(),
                canon,
                "sample {}",
                sample["name"]
            );
        }
        if let Some(keys) = sample.get("expected_map_keys").and_then(|v| v.as_array()) {
            let HcirValue::Map(map) = HcirValue::from_snode(&parsed[0]).unwrap() else {
                panic!("expected map");
            };
            let actual: Vec<String> = map.keys().cloned().collect();
            let expected: Vec<String> = keys
                .iter()
                .map(|k| k.as_str().unwrap().to_string())
                .collect();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn r28_16_cross_language_python_reference_golden_vectors() {
    use hbllm_hcir_codec::{exact_bytes_digest, format_float};
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/m2_cross_lang_golden.json");
    let raw = std::fs::read_to_string(path).expect("read m2_cross_lang_golden.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
    for sample in doc["samples"].as_array().unwrap() {
        if let Some(s) = sample.get("raw").and_then(|v| v.as_str()) {
            let expected_hex = sample["blake3"].as_str().unwrap();
            assert_eq!(
                exact_bytes_digest(s.as_bytes()),
                expected_hex,
                "cross-language BLAKE3 mismatch on {}",
                sample["name"]
            );
        } else if let Some(exp) = sample.get("expected_fmt").and_then(|v| v.as_str()) {
            let val = match sample["value"].as_str() {
                Some("inf") => f64::INFINITY,
                Some("-inf") => f64::NEG_INFINITY,
                _ => sample["value"].as_f64().unwrap(),
            };
            assert_eq!(format_float(val).unwrap(), exp, "sample {}", sample["name"]);
        }
    }
    let parsed = parse_sexprs(
        doc["sexpr_roundtrip"].as_str().unwrap(),
        ParseLimits::default(),
    )
    .unwrap();
    assert_eq!(
        format_canonical(&parsed[0]).unwrap(),
        doc["expected_canonical"].as_str().unwrap()
    );
    if let Some(cases) = doc.get("canonical_cases").and_then(|v| v.as_array()) {
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let input = case["input"].as_str().unwrap();
            let expected = case["expected_canonical"].as_str().unwrap();
            let forms = parse_sexprs(input, ParseLimits::default())
                .unwrap_or_else(|e| panic!("failed parsing golden case {name}: {e}"));
            assert_eq!(forms.len(), 1, "case {name}");
            let actual = format_canonical(&forms[0])
                .unwrap_or_else(|e| panic!("failed formatting golden case {name}: {e}"));
            assert_eq!(actual, expected, "canonical mismatch on case {name}");
        }
    }
    if let Some(invalids) = doc.get("invalid_inputs").and_then(|v| v.as_array()) {
        for case in invalids {
            let name = case["name"].as_str().unwrap();
            let input = case["input"].as_str().unwrap();
            assert!(
                case["python_rejected"].as_bool().unwrap_or(false),
                "Python must reject {name}"
            );
            assert!(
                parse_sexprs(input, ParseLimits::default()).is_err(),
                "Rust must reject invalid input {name}"
            );
        }
    }
    assert!(doc["nan_rejected"].as_bool().unwrap_or(false));
    assert!(format_float(f64::NAN).is_err());
}
