//! Wave 2 (M2 / R1) full acceptance tests covering:
//! 1. All 9 USCR canonical record types + cardinality/duplicate/finite/temporal invariants (`G01`).
//! 2. Typed `HcirDocument` S-expression bijection, multiline formatting, feature rejection,
//!    optional extension preservation, and exact vs semantic BLAKE3 digests (`G01`).
//! 3. `.hbpkg` quarantine checks, symbol remapping, dry-run conflicts, commit, undo, and export.
//! 4. Multilingual lexical index preserving ALL homonym senses for English, Sinhala, Tamil,
//!    and unseen scripts without English pivoting.
//! 5. Standalone `hcir-codec` CLI `inspect` and `quarantine-check` subcommands.

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{
    decode_hcir_document, document_exact_digest, document_semantic_digest, encode_hcir_document,
    format_hcir_multiline, lower_with_lexicon, parse_sexprs, snode_semantic_digest,
    uscr_canonical_digest, validate_proposition_against_relation, ContinuousValue, EdgePattern,
    EpisodeRecord, EvidenceDerivation, FuzzyExpr, GoalAndPlan, GraphPattern, HBPkgBundle,
    HBPkgManifest, HcirBody, HcirDocument, HcirEdgeRecord, HcirNodeKind, HcirNodeRecord, HcirValue,
    LanguageProfile, LexicalIndex, LexicalSenseEntry, NodePattern, PackageStore, ParseLimits,
    PermissionScope, Polarity, Proposition, QuarantineLimits, RelationDef, RoleSpec,
    RuleOrProcedure, ScriptTag, SemVer, SurfaceForm, UscrSense, UscrSymbol, HCIR_DOCUMENT_VERSION,
};

fn temp_file(label: &str, contents: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("hbllm_wave2_{label}_{nanos}"));
    fs::write(&path, contents).expect("write temp file");
    path
}

#[test]
fn g01_uscr_9_record_types_and_validation_invariants() {
    let sym = UscrSymbol {
        symbol_id: "sym:door".into(),
        kind: "object".into(),
        tags: vec!["physical".into()],
        extensions: BTreeMap::new(),
    };
    let sense = UscrSense {
        sense_id: "sense:door.entry".into(),
        symbol_id: sym.symbol_id.clone(),
        gloss: "movable barrier".into(),
        domain: Some("spatial".into()),
        extensions: BTreeMap::new(),
    };
    let sf_si = SurfaceForm {
        form_id: "sf:si:1".into(),
        sense_id: sense.sense_id.clone(),
        language_tag: "si".into(),
        surface: "දොර".into(),
        script: Some("Sinhala".into()),
        extensions: BTreeMap::new(),
    };
    let rel = RelationDef {
        relation_id: "rel:transfers".into(),
        roles: vec![
            RoleSpec {
                name: "agent".into(),
                min_cardinality: 1,
                max_cardinality: Some(1),
                value_kind: Some("symbol".into()),
            },
            RoleSpec {
                name: "theme".into(),
                min_cardinality: 1,
                max_cardinality: Some(3),
                value_kind: None,
            },
        ],
        symmetric: false,
        transitive: false,
        extensions: BTreeMap::new(),
    };
    let prop = Proposition {
        proposition_id: "prop:1".into(),
        relation_id: rel.relation_id.clone(),
        role_args: vec![
            ("agent".into(), HcirValue::Sym("sym:alice".into())),
            ("theme".into(), HcirValue::Sym("sym:key".into())),
            ("theme".into(), HcirValue::Sym("sym:note".into())),
        ],
        polarity: Polarity::True,
        uncertainty: Some(0.1),
        valid_from_ms: Some(100),
        valid_until_ms: Some(200),
        evidence_ids: vec!["ev:1".into()],
        extensions: BTreeMap::new(),
    };
    validate_proposition_against_relation(&prop, &rel).expect("valid repeated theme roles");
    assert_eq!(prop.role_args.len(), 3);
    assert_eq!(prop.role_args[1].1, HcirValue::Sym("sym:key".into()));
    assert_eq!(prop.role_args[2].1, HcirValue::Sym("sym:note".into()));

    // Duplicate single-cardinality role must fail BEFORE map collapse.
    let mut dup_agent = prop.clone();
    dup_agent
        .role_args
        .push(("agent".into(), HcirValue::Sym("sym:bob".into())));
    assert!(validate_proposition_against_relation(&dup_agent, &rel).is_err());

    // Unknown role rejected.
    let mut unknown_role = prop.clone();
    unknown_role
        .role_args
        .push(("instrument".into(), HcirValue::Sym("sym:wrench".into())));
    assert!(validate_proposition_against_relation(&unknown_role, &rel).is_err());

    // Below min cardinality rejected.
    let mut missing_theme = prop.clone();
    missing_theme.role_args.retain(|(role, _)| role != "theme");
    assert!(validate_proposition_against_relation(&missing_theme, &rel).is_err());

    // Non-finite uncertainty & inverted time interval rejected.
    let mut bad_u = prop.clone();
    bad_u.uncertainty = Some(f64::NAN);
    assert!(validate_proposition_against_relation(&bad_u, &rel).is_err());

    let mut inverted = prop.clone();
    inverted.valid_from_ms = Some(500);
    inverted.valid_until_ms = Some(200);
    assert!(validate_proposition_against_relation(&inverted, &rel).is_err());

    // ContinuousValue: None != Some(0.0), NaN/Inf rejected.
    let cv_none = ContinuousValue {
        value_id: "cv:1".into(),
        dimension: "mass".into(),
        scalar: None,
        unit: Some("kg".into()),
        variance: None,
        interval: None,
        extensions: BTreeMap::new(),
    };
    let cv_zero = ContinuousValue {
        scalar: Some(0.0),
        ..cv_none.clone()
    };
    cv_none.validate().expect("none valid");
    cv_zero.validate().expect("zero valid");
    assert_ne!(cv_none, cv_zero);
    assert_ne!(
        uscr_canonical_digest(&cv_none).unwrap(),
        uscr_canonical_digest(&cv_zero).unwrap()
    );
    let cv_nan = ContinuousValue {
        scalar: Some(f64::NAN),
        ..cv_none.clone()
    };
    assert!(cv_nan.validate().is_err());
    let cv_inf = ContinuousValue {
        scalar: Some(f64::INFINITY),
        ..cv_none.clone()
    };
    assert!(cv_inf.validate().is_err());

    // Remaining record types: EpisodeRecord, RuleOrProcedure, GoalAndPlan, EvidenceDerivation.
    let episode = EpisodeRecord {
        episode_id: "ep:1".into(),
        timestamp_ms: 150,
        modality: "vision".into(),
        participant_symbols: vec![sym.symbol_id.clone()],
        proposition_ids: vec![prop.proposition_id.clone()],
        continuous_values: vec![cv_zero],
        source_span_digest: Some(uscr_canonical_digest(&sf_si).unwrap()),
        extensions: BTreeMap::new(),
    };
    let rule_exec = RuleOrProcedure {
        rule_id: "r:1".into(),
        name: "open_door".into(),
        descriptive_only: false,
        revoked: false,
        preconditions: vec!["unlocked".into()],
        effects: vec!["open".into()],
        bytecode_digest: Some("abcd".into()),
        required_scopes: vec!["motor".into()],
        extensions: BTreeMap::new(),
    };
    assert!(rule_exec.can_authorize_privileged_execution());
    let rule_desc = RuleOrProcedure {
        descriptive_only: true,
        ..rule_exec.clone()
    };
    assert!(!rule_desc.can_authorize_privileged_execution());
    let rule_revoked = RuleOrProcedure {
        revoked: true,
        ..rule_exec.clone()
    };
    assert!(!rule_revoked.can_authorize_privileged_execution());

    let goal = GoalAndPlan {
        goal_id: "g:1".into(),
        objective_symbol: "sym:enter".into(),
        priority: 0.8,
        plan_steps: vec!["r:1".into()],
        status: "active".into(),
        extensions: BTreeMap::new(),
    };
    let deriv = EvidenceDerivation {
        evidence_id: "ev:1".into(),
        conclusion_id: prop.proposition_id.clone(),
        premise_ids: vec!["ep:1".into()],
        rule_id: Some(rule_exec.rule_id.clone()),
        confidence: Some(0.95),
        origin: "observed".into(),
        extensions: BTreeMap::new(),
    };

    // Deterministic canonical digests across all 9+1 types.
    for digest in [
        uscr_canonical_digest(&sym).unwrap(),
        uscr_canonical_digest(&sense).unwrap(),
        uscr_canonical_digest(&sf_si).unwrap(),
        uscr_canonical_digest(&rel).unwrap(),
        uscr_canonical_digest(&prop).unwrap(),
        uscr_canonical_digest(&episode).unwrap(),
        uscr_canonical_digest(&rule_exec).unwrap(),
        uscr_canonical_digest(&goal).unwrap(),
        uscr_canonical_digest(&deriv).unwrap(),
    ] {
        assert_eq!(digest.len(), 64);
    }
}

#[test]
fn g01_typed_hcir_document_bijection_multiline_features_and_extensions() {
    let mut props = BTreeMap::new();
    props.insert("script_hint".into(), HcirValue::Str("Sinhala".into()));
    props.insert("weight".into(), HcirValue::Float(2.5));

    let mut extra = BTreeMap::new();
    extra.insert("future_node_meta".into(), serde_json::json!({"v": 99}));

    let mut doc_exts = BTreeMap::new();
    doc_exts.insert(
        "studio_layout".into(),
        serde_json::json!({"x": 12, "y": 34}),
    );

    let node_doc = HcirDocument {
        version: HCIR_DOCUMENT_VERSION,
        required_features: vec!["typed_nodes_v1".into()],
        optional_extensions: doc_exts.clone(),
        body: HcirBody::Node(HcirNodeRecord {
            id: "concept-door-si".into(),
            kind: HcirNodeKind::Concept,
            label: "දොර අරින්න".into(),
            tags: vec!["affordance".into(), "physical".into()],
            confidence: Some(0.92),
            properties: props,
            extra_fields: extra,
        }),
    };

    let compact = encode_hcir_document(&node_doc, false).expect("encode compact");
    let pretty = encode_hcir_document(&node_doc, true).expect("encode multiline");
    assert!(
        pretty.contains('\n'),
        "multiline form expected for long doc"
    );

    // Formatting changes exact digest, NOT semantic digest.
    assert_ne!(
        document_exact_digest(&compact),
        document_exact_digest(&pretty)
    );

    let limits = ParseLimits::default();
    let decoded_compact =
        decode_hcir_document(&compact, limits, &["typed_nodes_v1"]).expect("decode compact");
    let decoded_pretty =
        decode_hcir_document(&pretty, limits, &["typed_nodes_v1"]).expect("decode pretty");
    assert_eq!(decoded_compact, node_doc);
    assert_eq!(decoded_pretty, node_doc);
    assert_eq!(
        decoded_pretty.optional_extensions.get("studio_layout"),
        doc_exts.get("studio_layout")
    );
    assert_eq!(
        document_semantic_digest(&decoded_compact).unwrap(),
        document_semantic_digest(&decoded_pretty).unwrap()
    );

    // Unknown required_features rejected.
    assert!(decode_hcir_document(&compact, limits, &[]).is_err());

    // Unsupported version rejected.
    let bad_ver = compact.replace(":version 1", ":version 99");
    assert!(decode_hcir_document(&bad_ver, limits, &["typed_nodes_v1"]).is_err());

    // Edge, Pattern, and FuzzyExpr round-trips.
    let edge_doc = HcirDocument::new(HcirBody::Edge(HcirEdgeRecord {
        id: "edge-1".into(),
        edge_type: "opens".into(),
        sources: vec!["n1".into()],
        targets: vec!["n2".into()],
        weight: 1.5,
        properties: BTreeMap::new(),
    }));
    let edge_s = encode_hcir_document(&edge_doc, false).unwrap();
    assert_eq!(
        decode_hcir_document(&edge_s, limits, &[]).unwrap(),
        edge_doc
    );

    let pat_doc = HcirDocument::new(HcirBody::Pattern(GraphPattern {
        nodes: vec![NodePattern {
            var: "?x".into(),
            node_type: Some("concept".into()),
            id: None,
            min_confidence: Some(0.5),
            tags: vec!["t".into()],
            attributes: BTreeMap::new(),
            fuzzy_memberships: BTreeMap::new(),
        }],
        edges: vec![EdgePattern {
            source: "?x".into(),
            edge_type: Some("is_a".into()),
            target: "?y".into(),
            min_weight: None,
            min_semantic_degree: None,
        }],
    }));
    let pat_s = encode_hcir_document(&pat_doc, false).unwrap();
    assert_eq!(decode_hcir_document(&pat_s, limits, &[]).unwrap(), pat_doc);

    let fuzzy_doc = HcirDocument::new(HcirBody::Fuzzy(FuzzyExpr::And {
        args: vec![
            FuzzyExpr::Atom {
                name: "near".into(),
            },
            FuzzyExpr::Literal { degree: 0.75 },
        ],
    }));
    let fuzzy_s = encode_hcir_document(&fuzzy_doc, false).unwrap();
    assert_eq!(
        decode_hcir_document(&fuzzy_s, limits, &[]).unwrap(),
        fuzzy_doc
    );

    // Multiline formatter preserves SNode semantic digest directly.
    let ast = parse_sexprs(&compact, limits).unwrap();
    let multi = format_hcir_multiline(&ast[0], 40).unwrap();
    let reparsed = parse_sexprs(&multi, limits).unwrap();
    assert_eq!(
        snode_semantic_digest(&ast[0]).unwrap(),
        snode_semantic_digest(&reparsed[0]).unwrap()
    );
}

#[test]
fn m2_hbpkg_quarantine_remap_dry_run_commit_undo_and_export() {
    let mut store = PackageStore::new();
    let host_abi = SemVer {
        major: 1,
        minor: 2,
        patch: 0,
    };
    let limits = QuarantineLimits::default();

    let mut files = BTreeMap::new();
    files.insert("skills/greet.hcir".into(), "(skill \"greet\")".into());
    let mut symbol_map = BTreeMap::new();
    symbol_map.insert("local_greet".into(), "greet".into());

    let safe_bundle = HBPkgBundle {
        manifest: HBPkgManifest {
            name: "safe_pkg".into(),
            version: "1.0.0".into(),
            min_abi_version: "1.0.0".into(),
            description: "learned skill pack".into(),
            capabilities: Vec::new(),
            permissions: vec![PermissionScope::ReadKnowledge],
            dependencies: BTreeMap::new(),
            asset_dirs: vec!["skills".into()],
            optional_extensions: BTreeMap::new(),
            required_features: Vec::new(),
            extra_fields: BTreeMap::new(),
        },
        files,
        symbol_map,
        optional_extensions: BTreeMap::new(),
    };

    // Privileged scope denied when learned_skills_only = true.
    let mut priv_bundle = safe_bundle.clone();
    priv_bundle
        .manifest
        .permissions
        .push(PermissionScope::Shell);
    assert!(store
        .verify_in_quarantine(&priv_bundle, host_abi, &[], &limits)
        .is_err());

    // Traversal path denied in bundle files.
    let mut trav_bundle = safe_bundle.clone();
    trav_bundle
        .files
        .insert("../escape.hcir".into(), "bad".into());
    assert!(store
        .verify_in_quarantine(&trav_bundle, host_abi, &[], &limits)
        .is_err());

    // Dry-run succeeds with remapped symbols and zero mutations.
    let dry = store
        .dry_run_import(&safe_bundle, "ns1", host_abi, &[], &limits)
        .expect("dry run");
    assert!(dry.quarantine_passed);
    assert_eq!(
        dry.remapped_symbols.get("local_greet").map(String::as_str),
        Some("ns1::greet")
    );
    assert!(store.files().is_empty());

    // Commit + deterministic export.
    let undo = store
        .commit_import(&safe_bundle, "ns1", host_abi, &[], &limits)
        .expect("commit");
    assert!(store.files().contains_key("ns1/skills/greet.hcir"));
    assert_eq!(
        store.symbols().get("ns1::greet").map(String::as_str),
        Some("local_greet")
    );
    let exported = store
        .export_bundle("safe_pkg", "ns1")
        .expect("export bundle");
    assert_eq!(exported.files, safe_bundle.files);
    assert_eq!(exported.symbol_map, safe_bundle.symbol_map);

    // Re-running dry-run detects file collision conflict.
    let dry_dup = store
        .dry_run_import(&safe_bundle, "ns1", host_abi, &[], &limits)
        .expect("dry run dup");
    assert!(!dry_dup.quarantine_passed);
    assert!(dry_dup.conflicts.iter().any(|c| c.kind == "file_exists"));

    // Undo restores store completely clean.
    store.undo_import(&undo).expect("undo");
    assert!(store.files().is_empty());
    assert!(store.symbols().is_empty());
    assert!(store.installed_packages().is_empty());
}

#[test]
fn m2_multilingual_lexicon_preserves_homonyms_without_english_pivot() {
    let mut lex = LexicalIndex::new();
    lex.register_profile(LanguageProfile::for_language("en", ScriptTag::Latin));
    lex.register_profile(LanguageProfile::for_language("si", ScriptTag::Sinhala));
    lex.register_profile(LanguageProfile::for_language("ta", ScriptTag::Tamil));

    // Homonym in English: "bank" -> two distinct senses preserved.
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "en".into(),
        surface_normalized: "bank".into(),
        sense_id: "sense:bank.river".into(),
        symbol_id: "sym:riverbank".into(),
        prior_weight: 0.4,
        ..Default::default()
    })
    .unwrap();
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "en".into(),
        surface_normalized: "bank".into(),
        sense_id: "sense:bank.finance".into(),
        symbol_id: "sym:bank_inst".into(),
        prior_weight: 0.6,
        ..Default::default()
    })
    .unwrap();
    // Direct Sinhala & Tamil entries (zero English pivot).
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "si".into(),
        surface_normalized: "දොර".into(),
        sense_id: "sense:door.entry".into(),
        symbol_id: "sym:door".into(),
        prior_weight: 1.0,
        ..Default::default()
    })
    .unwrap();
    lex.insert_sense(LexicalSenseEntry {
        language_tag: "ta".into(),
        surface_normalized: "கதவு".into(),
        sense_id: "sense:door.entry".into(),
        symbol_id: "sym:door".into(),
        prior_weight: 1.0,
        ..Default::default()
    })
    .unwrap();

    let en = lower_with_lexicon("bank", Some("en"), &lex);
    assert_eq!(en.token_senses[0].len(), 2);

    let si = lower_with_lexicon("දොර", None, &lex);
    assert_eq!(si.ir.language_tag, "si");
    assert_eq!(si.token_senses[0].len(), 1);
    assert_eq!(si.token_senses[0][0].symbol_id, "sym:door");

    let ta = lower_with_lexicon("கதவு", None, &lex);
    assert_eq!(ta.ir.language_tag, "ta");
    assert_eq!(ta.token_senses[0].len(), 1);
    assert_eq!(ta.token_senses[0][0].symbol_id, "sym:door");

    // Unseen script falls back gracefully with zero panics or English pivot.
    let unseen = lower_with_lexicon("こんにちは", None, &lex);
    assert_eq!(unseen.ir.language_tag, "und");
    assert!(!unseen.ir.tokens.is_empty());
    assert!(unseen.token_senses[0].is_empty());
}

#[test]
fn m2_hcir_codec_cli_inspect_and_quarantine_check() {
    let bin = env!("CARGO_BIN_EXE_hcir-codec");

    let doc = HcirDocument::new(HcirBody::Node(HcirNodeRecord {
        id: "cli-node-1".into(),
        kind: HcirNodeKind::Concept,
        label: "கதவு".into(),
        tags: vec!["cli".into()],
        confidence: Some(0.85),
        properties: BTreeMap::new(),
        extra_fields: BTreeMap::new(),
    }));
    let encoded = encode_hcir_document(&doc, true).unwrap();
    let doc_path = temp_file("doc.hcir", &encoded);

    let out = Command::new(bin)
        .args(["inspect", doc_path.to_str().unwrap()])
        .output()
        .expect("run inspect");
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let inspected: serde_json::Value = serde_json::from_slice(&out.stdout).expect("inspect JSON");
    assert_eq!(inspected["version"], 1);
    assert_eq!(
        inspected["semantic_digest"].as_str(),
        Some(document_semantic_digest(&doc).unwrap().as_str())
    );

    let bundle = HBPkgBundle {
        manifest: HBPkgManifest {
            name: "cli_pkg".into(),
            version: "1.0.0".into(),
            min_abi_version: "1.0.0".into(),
            description: "cli test".into(),
            capabilities: Vec::new(),
            permissions: vec![PermissionScope::ReadKnowledge],
            dependencies: BTreeMap::new(),
            asset_dirs: vec!["skills".into()],
            optional_extensions: BTreeMap::new(),
            required_features: Vec::new(),
            extra_fields: BTreeMap::new(),
        },
        files: BTreeMap::new(),
        symbol_map: BTreeMap::new(),
        optional_extensions: BTreeMap::new(),
    };
    let bundle_path = temp_file("bundle.json", &serde_json::to_string(&bundle).unwrap());
    let qout = Command::new(bin)
        .args(["quarantine-check", bundle_path.to_str().unwrap(), "1.0.0"])
        .output()
        .expect("run quarantine-check");
    assert!(
        qout.status.success(),
        "quarantine-check failed: {}",
        String::from_utf8_lossy(&qout.stderr)
    );
    let qjson: serde_json::Value = serde_json::from_slice(&qout.stdout).expect("quarantine JSON");
    assert_eq!(qjson["quarantine_passed"], true);

    let _ = fs::remove_file(doc_path);
    let _ = fs::remove_file(bundle_path);
}

#[test]
fn hcir_document_pure_sexpr_pattern_fuzzy_stream_and_legacy_compat() {
    use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};

    let limits = ParseLimits::default();

    // 1. Pattern emits pure S-expression (no embedded JSON braces inside quotes).
    let pat_doc = HcirDocument::new(HcirBody::Pattern(GraphPattern {
        nodes: vec![NodePattern {
            var: "?x".into(),
            node_type: Some("concept".into()),
            id: Some("n1".into()),
            min_confidence: Some(0.5),
            tags: vec!["phys".into()],
            attributes: BTreeMap::from([("kind".into(), HcirValue::Str("door".into()))]),
            fuzzy_memberships: BTreeMap::from([("open".into(), 0.75)]),
        }],
        edges: vec![EdgePattern {
            source: "?x".into(),
            edge_type: Some("opens".into()),
            target: "?y".into(),
            min_weight: Some(1.0),
            min_semantic_degree: Some(0.6),
        }],
    }));
    let pat_sexpr = encode_hcir_document(&pat_doc, false).expect("encode pure pattern");
    assert!(
        pat_sexpr.contains("(nodes (node-pat ") && pat_sexpr.contains("(edges (edge-pat "),
        "expected pure S-expr graph-pattern, got: {pat_sexpr}"
    );
    assert!(
        !pat_sexpr.contains("{\"nodes\""),
        "must not embed JSON string in graph-pattern"
    );
    assert_eq!(
        decode_hcir_document(&pat_sexpr, limits, &[]).unwrap(),
        pat_doc
    );

    // 2. FuzzyExpr emits pure S-expression (no embedded JSON).
    let fuzzy_doc = HcirDocument::new(HcirBody::Fuzzy(FuzzyExpr::Or {
        args: vec![
            FuzzyExpr::Hedge {
                hedge: "very".into(),
                arg: Box::new(FuzzyExpr::Atom {
                    name: "near".into(),
                }),
            },
            FuzzyExpr::Not {
                arg: Box::new(FuzzyExpr::Literal { degree: 0.25 }),
            },
        ],
    }));
    let fuzzy_sexpr = encode_hcir_document(&fuzzy_doc, false).expect("encode pure fuzzy");
    assert!(
        fuzzy_sexpr.contains("(fuzzy-expr (or (hedge \"very\" (atom \"near\")) (not (lit 0.25))))"),
        "unexpected fuzzy S-expr: {fuzzy_sexpr}"
    );
    assert_eq!(
        decode_hcir_document(&fuzzy_sexpr, limits, &[]).unwrap(),
        fuzzy_doc
    );

    // 3. InstructionStream emits pure S-expression (including high u64 cost & nested JSON params).
    let mut params = BTreeMap::new();
    params.insert("id".into(), serde_json::json!("door-1"));
    params.insert("arr".into(), serde_json::json!([1, true, null, "දොර"]));
    params.insert("obj".into(), serde_json::json!({"nested": [2, 3.5]}));
    params.insert("empty_arr".into(), serde_json::json!([]));
    params.insert("empty_obj".into(), serde_json::json!({}));
    let stream_doc = HcirDocument::new(HcirBody::Stream(InstructionStream {
        id: "s-pure-1".into(),
        author: "learner".into(),
        description: "pure sexpr stream".into(),
        instructions: vec![
            Instruction {
                id: "i1".into(),
                opcode: Opcode::Assert,
                params,
                label: Some("start".into()),
                cost_estimate: u64::MAX,
            },
            Instruction {
                id: "i2".into(),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    }));
    let stream_sexpr = encode_hcir_document(&stream_doc, true).expect("encode pure stream");
    assert!(
        stream_sexpr.contains("(instruction-stream")
            && stream_sexpr.contains("\"s-pure-1\"")
            && stream_sexpr.contains("(ins")
            && stream_sexpr.contains("ASSERT")
            && stream_sexpr.contains("(u64 \""),
        "unexpected stream S-expr: {stream_sexpr}"
    );
    assert_eq!(
        decode_hcir_document(&stream_sexpr, limits, &[]).unwrap(),
        stream_doc
    );

    // 4. Legacy JSON-string forms remain decodable for full backward compatibility.
    let HcirBody::Pattern(ref pat) = pat_doc.body else {
        unreachable!()
    };
    let legacy_pat = format!(
        "(hcir-doc :version 1 (graph-pattern {}))",
        serde_json::to_string(&serde_json::to_string(pat).unwrap()).unwrap()
    );
    assert_eq!(
        decode_hcir_document(&legacy_pat, limits, &[]).unwrap(),
        pat_doc
    );

    let HcirBody::Fuzzy(ref fz) = fuzzy_doc.body else {
        unreachable!()
    };
    let legacy_fz = format!(
        "(hcir-doc :version 1 (fuzzy-expr {}))",
        serde_json::to_string(&serde_json::to_string(fz).unwrap()).unwrap()
    );
    assert_eq!(
        decode_hcir_document(&legacy_fz, limits, &[]).unwrap(),
        fuzzy_doc
    );

    let HcirBody::Stream(ref st) = stream_doc.body else {
        unreachable!()
    };
    let legacy_st = format!(
        "(hcir-doc :version 1 (instruction-stream {}))",
        serde_json::to_string(&serde_json::to_string(st).unwrap()).unwrap()
    );
    assert_eq!(
        decode_hcir_document(&legacy_st, limits, &[]).unwrap(),
        stream_doc
    );
}

#[test]
fn appendix_d1_d2_uscr_value_kind_and_package_ownership_export_undo() {
    use hbllm_hcir_codec::{
        validate_proposition_against_relation, HBPkgBundle, HBPkgManifest, HcirValue, PackageStore,
        Polarity, Proposition, QuarantineLimits, RelationDef, RoleSpec, SemVer,
    };

    // D1: Duplicate RoleSpec rejected & value_kind enforced strictly.
    let dup_rel = RelationDef {
        relation_id: "r:dup".into(),
        roles: vec![
            RoleSpec {
                name: "x".into(),
                min_cardinality: 1,
                max_cardinality: Some(1),
                value_kind: Some("int".into()),
            },
            RoleSpec {
                name: "x".into(),
                min_cardinality: 1,
                max_cardinality: Some(1),
                value_kind: Some("str".into()),
            },
        ],
        symmetric: false,
        transitive: false,
        extensions: BTreeMap::new(),
    };
    let p_ok = Proposition {
        proposition_id: "p1".into(),
        relation_id: "r:dup".into(),
        role_args: vec![("x".into(), HcirValue::Int(5))],
        polarity: Polarity::True,
        uncertainty: None,
        valid_from_ms: None,
        valid_until_ms: None,
        evidence_ids: vec![],
        extensions: BTreeMap::new(),
    };
    assert!(validate_proposition_against_relation(&p_ok, &dup_rel).is_err());

    let rel = RelationDef {
        relation_id: "r:typed".into(),
        roles: vec![RoleSpec {
            name: "count".into(),
            min_cardinality: 1,
            max_cardinality: Some(1),
            value_kind: Some("int".into()),
        }],
        symmetric: false,
        transitive: false,
        extensions: BTreeMap::new(),
    };
    let p_bad = Proposition {
        relation_id: "r:typed".into(),
        role_args: vec![("count".into(), HcirValue::Str("five".into()))],
        ..p_ok.clone()
    };
    assert!(validate_proposition_against_relation(&p_bad, &rel).is_err());
    let p_good = Proposition {
        relation_id: "r:typed".into(),
        role_args: vec![("count".into(), HcirValue::Int(5))],
        ..p_ok
    };
    assert!(validate_proposition_against_relation(&p_good, &rel).is_ok());

    // D2: Export with blank prefix never leaks sibling package; extensions preserved; double-undo rejected.
    let mut store = PackageStore::new();
    let limits = QuarantineLimits::default();
    let abi = SemVer::parse("1.0.0").unwrap();
    let mk_bundle = |name: &str, file: &str, sym: &str, ext: &str| HBPkgBundle {
        manifest: HBPkgManifest {
            name: name.into(),
            version: "1.0.0".into(),
            min_abi_version: "1.0.0".into(),
            description: "".into(),
            capabilities: vec![],
            permissions: vec![],
            dependencies: BTreeMap::new(),
            asset_dirs: vec![],
            optional_extensions: BTreeMap::new(),
            required_features: vec![],
            extra_fields: BTreeMap::new(),
        },
        files: BTreeMap::from([(file.into(), "data".into())]),
        symbol_map: BTreeMap::from([(sym.into(), sym.into())]),
        optional_extensions: BTreeMap::from([("vendor.meta".into(), serde_json::json!(ext))]),
    };
    let u_a = store
        .commit_import(
            &mk_bundle("pkg-a", "a.hcir", "sym_a", "ext-a"),
            "ns",
            abi,
            &[],
            &limits,
        )
        .unwrap();
    let _u_b = store
        .commit_import(
            &mk_bundle("pkg-b", "b.hcir", "sym_b", "ext-b"),
            "ns",
            abi,
            &[],
            &limits,
        )
        .unwrap();
    let exp_a = store.export_bundle("pkg-a", "").unwrap();
    assert!(exp_a.files.contains_key("a.hcir"));
    assert!(!exp_a.files.contains_key("b.hcir"));
    assert_eq!(
        exp_a.optional_extensions.get("vendor.meta"),
        Some(&serde_json::json!("ext-a"))
    );
    store.undo_import(&u_a).unwrap();
    assert!(store.undo_import(&u_a).is_err());
}

#[test]
fn section3_lexical_index_lifecycle_determinism_relations_cycles_and_scripts() {
    use hbllm_hcir_codec::SenseStatus;
    use std::collections::BTreeSet;

    let mk = |lang: &str, surf: &str, sid: &str, sym: &str, conf: f64, prior: f64, ev: &[&str]| {
        LexicalSenseEntry {
            language_tag: lang.into(),
            surface_normalized: surf.into(),
            sense_id: sid.into(),
            symbol_id: sym.into(),
            confidence: conf,
            prior_weight: prior,
            source: "exp-src".into(),
            seen_evidence_ids: ev.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>(),
            ..Default::default()
        }
    };

    // 1. Insertion-order independence & stable tie-break (confidence DESC, prior DESC, sense_id ASC).
    let e_b = mk("en", "wave", "sense:wave.b", "sym:b", 0.7, 0.2, &["ev1"]);
    let e_a = mk("en", "wave", "sense:wave.a", "sym:a", 0.7, 0.2, &["ev2"]);
    let e_hi_conf = mk("en", "wave", "sense:wave.z", "sym:z", 0.9, 0.1, &["ev3"]);
    let e_lo_conf = mk("en", "wave", "sense:wave.c", "sym:c", 0.5, 9.0, &["ev4"]);

    let mut l1 = LexicalIndex::new();
    for e in [&e_lo_conf, &e_b, &e_a, &e_hi_conf] {
        assert_eq!(l1.try_insert_sense(e.clone()), Ok(true));
    }
    let mut l2 = LexicalIndex::new();
    for e in [&e_hi_conf, &e_a, &e_lo_conf, &e_b] {
        assert_eq!(l2.try_insert_sense(e.clone()), Ok(true));
    }
    let ids1: Vec<String> = l1
        .lookup_senses("en", "wave")
        .into_iter()
        .map(|s| s.sense_id)
        .collect();
    let ids2: Vec<String> = l2
        .lookup_senses("en", "wave")
        .into_iter()
        .map(|s| s.sense_id)
        .collect();
    assert_eq!(
        ids1,
        vec![
            "sense:wave.z", // conf 0.9 > 0.7 even with lower prior 0.1
            "sense:wave.a", // tie conf 0.7 prior 0.2, sense_id ASC
            "sense:wave.b",
            "sense:wave.c", // conf 0.5 < 0.7 even with prior 9.0
        ]
    );
    assert_eq!(ids1, ids2);

    // 2. Duplicate ingestion does NOT inflate support_count or bump revision.
    let rev_before = l1
        .lookup_senses("en", "wave")
        .into_iter()
        .find(|s| s.sense_id == "sense:wave.a")
        .unwrap()
        .revision;
    assert_eq!(l1.try_insert_sense(e_a.clone()), Ok(false));
    let after_dup = l1
        .lookup_senses("en", "wave")
        .into_iter()
        .find(|s| s.sense_id == "sense:wave.a")
        .unwrap();
    assert_eq!(after_dup.support_count, 1);
    assert_eq!(after_dup.revision, rev_before);

    // 3. Confidence decrease & retirement: default active-only excludes retired; historical includes it.
    assert_eq!(
        l1.revise_sense("sense:wave.z", Some(0.4), None, None, Some("correction")),
        Ok(true)
    );
    assert_eq!(l1.lookup_senses("en", "wave")[0].sense_id, "sense:wave.a");
    assert_eq!(l1.retire_sense("sense:wave.b", Some("obsolete")), Ok(true));
    assert!(!l1
        .lookup_senses("en", "wave")
        .iter()
        .any(|s| s.sense_id == "sense:wave.b"));
    let hist = l1.lookup_senses_with_options("en", "wave", true);
    assert!(hist
        .iter()
        .any(|s| s.sense_id == "sense:wave.b" && s.status == SenseStatus::Retired));

    // 4. Hypernym cycle rejection (self-loop + 2-hop cycle).
    l1.add_hypernym("sense:wave.a", "sense:wave.c").unwrap();
    assert!(l1.add_hypernym("sense:wave.a", "sense:wave.a").is_err());
    assert!(l1.add_hypernym("sense:wave.c", "sense:wave.a").is_err());

    // 5. Invalid weights/confidence rejected.
    assert!(l1
        .try_insert_sense(mk("en", "bad", "s:bad", "y", 1.5, 1.0, &[]))
        .is_err());
    assert!(l1
        .try_insert_sense(mk("en", "bad2", "s:bad2", "y", 0.5, f64::NAN, &[]))
        .is_err());

    // 6. Sinhala, Tamil, unfamiliar script, byte spans, pronunciations, alignments, inflection,
    //    transliteration, synonyms, antonyms, and thematic frames without English pivot.
    let mut multi = LexicalIndex::new();
    let si_text = "දොර විවෘත";
    let si_toks = hbllm_hcir_codec::tokenize_with_spans(si_text);
    assert_eq!(&si_text[si_toks[0].byte_start..si_toks[0].byte_end], "දොර");
    let mut si_entry = mk("si", "දොර", "s:si.door", "sym:door", 0.9, 1.0, &["e-si"]);
    si_entry.pronunciations = vec!["dora".into(), "d̪orə".into()];
    si_entry.aligned_sense_ids = vec!["s:ta.door".into(), "s:x.door".into()];
    si_entry.synonyms = vec!["ද්වාරය".into()];
    si_entry.antonyms = vec!["බිත්තිය".into()];
    si_entry.thematic_frames = vec!["patient:portal".into()];
    si_entry.byte_spans = vec![(si_toks[0].byte_start, si_toks[0].byte_end)];
    multi.try_insert_sense(si_entry).unwrap();

    let mut ta_entry = mk("ta", "கதவு", "s:ta.door", "sym:door", 0.9, 1.0, &["e-ta"]);
    ta_entry.aligned_sense_ids = vec!["s:si.door".into()];
    ta_entry.transliteration_of = Some("கதவு".into());
    multi.try_insert_sense(ta_entry).unwrap();

    let mut si_inflect = mk(
        "si",
        "දොරවල්",
        "s:si.doors",
        "sym:door",
        0.8,
        0.8,
        &["e-inf"],
    );
    si_inflect.inflection_of = Some("දොර".into());
    multi.try_insert_sense(si_inflect).unwrap();

    let x_entry = mk("x-dev", "𐐀𐐁", "s:x.door", "sym:door", 0.85, 1.0, &["e-x"]);
    multi.try_insert_sense(x_entry).unwrap();

    assert_eq!(
        multi.lookup_by_pronunciation("si", "d̪orə", false)[0].sense_id,
        "s:si.door"
    );
    assert_eq!(
        multi.lookup_aligned("s:ta.door", false)[0].sense_id,
        "s:si.door"
    );
    assert_eq!(
        multi.lookup_inflections("si", "දොර", false)[0].sense_id,
        "s:si.doors"
    );
    assert_eq!(multi.lookup_senses("x-dev", "𐐀𐐁")[0].sense_id, "s:x.door");

    // 7. Section 5: Stale replay over retired sense MUST fail; authorized reactivation succeeds;
    //    language tags normalize consistently; nonempty LexicalIndex round-trips through JSON!
    let orig_active = mk(
        "EN",
        "wave",
        "sense:wave.b",
        "sym:tampered",
        0.99,
        5.0,
        &["ev-old"],
    );
    assert!(l1.try_insert_sense(orig_active).is_err());
    // Also reject stale revision on active sense & unauthorized reactivation via revise_sense.
    let mut stale_rev = mk(
        "en",
        "wave",
        "sense:wave.a",
        "sym:old",
        0.2,
        0.1,
        &["ev-stale"],
    );
    stale_rev.revision = 0;
    assert!(l1.try_insert_sense(stale_rev).is_err());
    assert!(l1
        .revise_sense("sense:wave.b", None, None, Some(SenseStatus::Active), None)
        .is_err());
    assert!(l1
        .reactivate_sense_authorized("sense:wave.b", "", "why", "aud-1", None)
        .is_err());
    assert!(l1
        .reactivate_sense_authorized("sense:wave.b", "teacher-admin", "why", "", None)
        .is_err());
    assert_eq!(
        l1.reactivate_sense_authorized(
            "sense:wave.b",
            "teacher-admin",
            "verified-restore",
            "aud-restore-1",
            Some(0.65)
        ),
        Ok(true)
    );
    assert_eq!(l1.audit_log().len(), 1);
    assert_eq!(l1.audit_log()[0].audit_ref, "aud-restore-1");
    assert_eq!(l1.audit_log()[0].principal, "teacher-admin");

    // 8. R4: Centralized transition table blocks ALL inactive->Active and indirect escapes;
    //    multi-alias atomic pre-validation; equal-rev conflict; strict JSON deserialize checks!
    let mut tr = LexicalIndex::new();
    tr.try_insert_sense(mk("en", "alias1", "s:multi", "sym:m", 0.8, 1.0, &["e1"]))
        .unwrap();
    tr.try_insert_sense(mk("en", "alias2", "s:multi", "sym:m", 0.8, 1.0, &["e1"]))
        .unwrap();
    // Equal-revision conflicting replacement rejected cleanly without bumping revision.
    let mut eq_conf = mk("en", "alias1", "s:multi", "sym:other", 0.8, 1.0, &["e1"]);
    eq_conf.revision = 1;
    assert!(tr.try_insert_sense(eq_conf).is_err());
    assert_eq!(tr.lookup_senses("en", "alias1")[0].revision, 1);
    // Retiring both aliases succeeds atomically, then direct & indirect escapes MUST fail.
    assert_eq!(tr.retire_sense("s:multi", Some("retire")), Ok(true));
    for st in [
        SenseStatus::Active,
        SenseStatus::Deprecated,
        SenseStatus::Superseded,
    ] {
        assert!(
            tr.revise_sense("s:multi", None, None, Some(st), None)
                .is_err(),
            "Retired -> {st:?} must be rejected"
        );
    }
    // Deprecated -> Active and Superseded -> Active also rejected.
    tr.try_insert_sense(mk("en", "dep", "s:dep", "sym:d", 0.7, 1.0, &[]))
        .unwrap();
    tr.revise_sense("s:dep", None, None, Some(SenseStatus::Deprecated), None)
        .unwrap();
    assert!(tr
        .revise_sense("s:dep", None, None, Some(SenseStatus::Active), None)
        .is_err());
    tr.try_insert_sense(mk("en", "sup", "s:sup", "sym:s", 0.7, 1.0, &[]))
        .unwrap();
    tr.revise_sense("s:sup", None, None, Some(SenseStatus::Superseded), None)
        .unwrap();
    assert!(tr
        .revise_sense("s:sup", None, None, Some(SenseStatus::Active), None)
        .is_err());
    assert!(tr
        .revise_sense("s:sup", None, None, Some(SenseStatus::Deprecated), None)
        .is_err());
    // Atomic batch insert: if second entry conflicts, first valid entry MUST NOT mutate self!
    let mut bad_batch_item = mk("en", "dep", "s:dep", "sym:tamper", 0.99, 1.0, &[]);
    bad_batch_item.status = SenseStatus::Active;
    assert!(tr
        .try_insert_senses_atomic(vec![
            mk("en", "goodnew", "s:goodnew", "sym:g", 0.8, 1.0, &[]),
            bad_batch_item,
        ])
        .is_err());
    assert!(tr.lookup_senses("en", "goodnew").is_empty());

    // Deserialization rejects duplicate normalized buckets, bucket mismatch, bad evidence count,
    // and hypernym cycles!
    let dup_bucket_json = serde_json::json!({
        "entries": [
            {"language_tag": "EN", "surface_normalized": "Cat", "senses": [mk("en", "cat", "s:1", "y", 0.8, 1.0, &[])]},
            {"language_tag": "en", "surface_normalized": "cat", "senses": [mk("en", "cat", "s:2", "y", 0.9, 1.0, &[])]}
        ],
        "profiles": {}
    })
    .to_string();
    assert!(serde_json::from_str::<LexicalIndex>(&dup_bucket_json).is_err());
    let mismatch_json = serde_json::json!({
        "entries": [
            {"language_tag": "en", "surface_normalized": "cat", "senses": [mk("si", "cat", "s:1", "y", 0.8, 1.0, &[])]}
        ],
        "profiles": {}
    })
    .to_string();
    assert!(serde_json::from_str::<LexicalIndex>(&mismatch_json).is_err());
    let mut bad_ev = mk("en", "cat", "s:1", "y", 0.8, 1.0, &["e1", "e2"]);
    bad_ev.support_count = 1;
    let bad_ev_json = serde_json::json!({
        "entries": [{"language_tag": "en", "surface_normalized": "cat", "senses": [bad_ev]}],
        "profiles": {}
    })
    .to_string();
    assert!(serde_json::from_str::<LexicalIndex>(&bad_ev_json).is_err());
    let mut cyc1 = mk("en", "a", "s:a", "y", 0.8, 1.0, &[]);
    cyc1.hypernyms = vec!["s:b".into()];
    let mut cyc2 = mk("en", "b", "s:b", "y", 0.8, 1.0, &[]);
    cyc2.hypernyms = vec!["s:a".into()];
    let cyc_json = serde_json::json!({
        "entries": [
            {"language_tag": "en", "surface_normalized": "a", "senses": [cyc1]},
            {"language_tag": "en", "surface_normalized": "b", "senses": [cyc2]}
        ],
        "profiles": {}
    })
    .to_string();
    assert!(serde_json::from_str::<LexicalIndex>(&cyc_json).is_err());
    assert!(l1
        .lookup_senses("EN", "wave")
        .iter()
        .any(|s| s.sense_id == "sense:wave.b" && s.status == SenseStatus::Active));
    // Bad span rejected via checked insert.
    let mut bad_span = mk("en", "spanbad", "s:spanbad", "y", 0.5, 1.0, &[]);
    bad_span.byte_spans = vec![(10, 2)];
    assert!(l1.try_insert_sense(bad_span).is_err());
    // Nonempty JSON round-trip (must NOT fail on tuple map keys!).
    let json = serde_json::to_string(&multi).expect("LexicalIndex JSON serialize");
    let reloaded: LexicalIndex =
        serde_json::from_str(&json).expect("LexicalIndex JSON deserialize");
    assert_eq!(
        reloaded.lookup_by_pronunciation("SI", "d̪orə", false)[0].sense_id,
        "s:si.door"
    );
    assert_eq!(
        reloaded.lookup_aligned("s:ta.door", false)[0].sense_id,
        "s:si.door"
    );
    assert_eq!(
        reloaded.lookup_senses_with_options("si", "දොර", true).len(),
        1
    );
}

#[test]
fn m2_arbitrary_precision_ints_and_multiline_heads_parity() {
    use hbllm_hcir_codec::{
        format_canonical, normalize_bigint_str, SNode, MAX_BIGINT_DIGITS, MULTILINE_HEADS,
    };

    let limits = ParseLimits::default();

    // 1. Normalization: zero, -0, leading zeros, +, huge positive/negative, malformed, overflow.
    assert_eq!(normalize_bigint_str("0").unwrap(), "0");
    assert_eq!(normalize_bigint_str("-0").unwrap(), "0");
    assert_eq!(normalize_bigint_str("+00042").unwrap(), "42");
    assert_eq!(normalize_bigint_str("-00099").unwrap(), "-99");
    let beyond_u64 = "18446744073709551616000000000000000001";
    let neg_beyond_i64 = "-92233720368547758090000000000000000007";
    assert_eq!(normalize_bigint_str(beyond_u64).unwrap(), beyond_u64);
    assert_eq!(
        normalize_bigint_str(neg_beyond_i64).unwrap(),
        neg_beyond_i64
    );
    assert!(normalize_bigint_str("").is_err());
    assert!(normalize_bigint_str("12a3").is_err());
    assert!(normalize_bigint_str(&"9".repeat(MAX_BIGINT_DIGITS + 1)).is_err());

    // 2. Round-trip S-expression & HcirValue without silent clamping or wrapping.
    let src = format!(
        "(map (\"z\" 0) (\"nz\" -0) (\"i64max\" {}) (\"i64min\" {}) (\"bigpos\" {beyond_u64}) (\"bigneg\" {neg_beyond_i64}))",
        i64::MAX,
        i64::MIN
    );
    let parsed = parse_sexprs(&src, limits).unwrap();
    let val = HcirValue::from_snode(&parsed[0]).unwrap();
    let HcirValue::Map(ref map) = val else {
        panic!("expected map");
    };
    assert_eq!(map["z"], HcirValue::Int(0));
    assert_eq!(map["nz"], HcirValue::Int(0));
    assert_eq!(map["i64max"], HcirValue::Int(i64::MAX));
    assert_eq!(map["i64min"], HcirValue::Int(i64::MIN));
    assert_eq!(map["bigpos"], HcirValue::BigInt(beyond_u64.to_string()));
    assert_eq!(map["bigneg"], HcirValue::BigInt(neg_beyond_i64.to_string()));

    let rt_node = val.to_snode().unwrap();
    let rt_text = format_canonical(&rt_node).unwrap();
    assert!(rt_text.contains(beyond_u64));
    assert!(rt_text.contains(neg_beyond_i64));
    let reparsed = parse_sexprs(&rt_text, limits).unwrap();
    assert_eq!(
        val.semantic_digest().unwrap(),
        HcirValue::from_snode(&reparsed[0])
            .unwrap()
            .semantic_digest()
            .unwrap()
    );

    // Direct BigInt("42") and Int(42) MUST produce identical canonical encoding and digest.
    let bi42 = HcirValue::BigInt("+0042".to_string());
    let i42 = HcirValue::Int(42);
    assert_eq!(
        bi42.semantic_digest().unwrap(),
        i42.semantic_digest().unwrap()
    );
    assert_eq!(
        format_canonical(&bi42.to_snode().unwrap()).unwrap(),
        format_canonical(&i42.to_snode().unwrap()).unwrap()
    );

    // Exact cross-language BLAKE3 check: `["int",18446744073709551616000000000000000001]`
    let expected_bigpos_digest = blake3::hash(format!("[\"int\",{beyond_u64}]").as_bytes())
        .to_hex()
        .to_string();
    assert_eq!(
        HcirValue::BigInt(beyond_u64.to_string())
            .semantic_digest()
            .unwrap(),
        expected_bigpos_digest
    );
    let SNode::List(ref items, _) = parsed[0] else {
        panic!("expected list");
    };
    let SNode::List(ref bigpos_pair, _) = items[5] else {
        panic!("expected pair");
    };
    assert_eq!(
        snode_semantic_digest(&bigpos_pair[1]).unwrap(),
        expected_bigpos_digest
    );

    // Reject overflowing BigInt inside instruction JSON params rather than clamping/lossy f64.
    let bad_stream = format!(
        "(hcir-doc :version 1 (instruction-stream \"s1\" (instructions (ins \"i1\" ASSERT (params (\"n\" {beyond_u64}))))))"
    );
    assert!(decode_hcir_document(&bad_stream, limits, &[]).is_err());

    // 3. Every Python `_MULTILINE_HEADS` entry is present and forces multiline layout.
    let python_heads = [
        "hcir",
        "seed-bundle",
        "stream",
        "pattern",
        "nodes",
        "edges",
        "any-of",
        "none-of",
        "skill",
        "procedure",
        "rule",
        "construction",
        "concept",
        "adaptive-membership",
        "node-record",
        "composition-policy",
        "edge-def",
        "meta",
        "params",
        "body",
        "compiled-template",
        "concepts",
        "rules",
        "skills",
        "constructions",
        "lexical-rules",
        "slot-constraints",
        "semantic-mapping",
    ];
    for head in python_heads {
        assert!(
            MULTILINE_HEADS.contains(&head),
            "missing Python _MULTILINE_HEADS entry: {head}"
        );
        let sample = format!("({head} \"id1\" :k \"v\")");
        let ast = parse_sexprs(&sample, limits).unwrap();
        let formatted = format_hcir_multiline(&ast[0], 88).unwrap();
        assert!(
            formatted.contains('\n'),
            "head {head} must render multiline: {formatted}"
        );
        assert!(
            formatted.starts_with(&format!("({head} \"id1\"\n  :k \"v\")")),
            "head {head} layout mismatch: {formatted}"
        );
        let rep = parse_sexprs(&formatted, limits).unwrap();
        assert_eq!(
            snode_semantic_digest(&ast[0]).unwrap(),
            snode_semantic_digest(&rep[0]).unwrap()
        );
    }

    // 4. Nested typed-node values: empty collections, null, bool, float -0.0 normalization, UTF-8.
    let nested_doc = HcirDocument::new(HcirBody::Value(HcirValue::Map(BTreeMap::from([
        ("empty_list".into(), HcirValue::List(vec![])),
        ("empty_map".into(), HcirValue::Map(BTreeMap::new())),
        ("null_val".into(), HcirValue::Nil),
        ("flag".into(), HcirValue::Bool(false)),
        ("neg_zero".into(), HcirValue::Float(-0.0)),
        ("unicode".into(), HcirValue::Str("බෝලය / பந்து".into())),
        ("big".into(), HcirValue::BigInt(beyond_u64.to_string())),
    ]))));
    let enc = encode_hcir_document(&nested_doc, true).unwrap();
    let dec = decode_hcir_document(&enc, limits, &[]).unwrap();
    assert_eq!(
        document_semantic_digest(&nested_doc).unwrap(),
        document_semantic_digest(&dec).unwrap()
    );
    assert!(enc.contains("0.0"));
    assert!(!enc.contains("-0.0"));
}
