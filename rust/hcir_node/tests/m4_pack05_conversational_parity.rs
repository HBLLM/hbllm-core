//! M4 Pack 05 conversational parity runner consuming the real YAML suites
//! (`benchmarks/suites/language_heldout.yaml` + `language_multilingual_heldout.yaml`)
//! directly via native Rust `hbllm_hcir_codec::yaml` (ZERO Python at runtime).
//!
//! Reports HONEST per-case outcomes across semantic intent, abstention, knowledge updates,
//! and native-script consistency — never fabricates parity where the pure-Rust core lacks
//! Python's pre-seeded taxonomic/causal lexicon.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{parse_yaml_to_hcir, HcirValue};
use hbllm_hcir_cognition::ClaimEntry;
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn str_field(m: &BTreeMap<String, HcirValue>, k: &str) -> Option<String> {
    match m.get(k) {
        Some(HcirValue::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

fn bool_field(m: &BTreeMap<String, HcirValue>, k: &str) -> bool {
    matches!(m.get(k), Some(HcirValue::Bool(true)))
}

#[test]
fn m4_pack05_conversational_parity_loads_yaml_and_reports_honest_scores() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_pack05_{nanos}"));
    fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new("0123456789abcdef0123456789abcdef");
    let claims = AuthClaims {
        token_id: "tok_p5".into(),
        key: SessionKey {
            tenant_id: "t_p5".into(),
            workspace_id: "ws_p5".into(),
            principal_id: "eval".into(),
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
        .map(String::from)
        .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 300_000,
        issued_epoch: 0,
    };
    let tok = auth.mint_bearer_hs256(&claims).unwrap();
    let grant = auth.verify_bearer_grant(&tok, now_ms()).unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));

    // Minimal grounded claims mirroring the fixture's pre-seeded referent entities
    // (explicitly NOT hardcoding answers to OOV/abstention cases!).
    let mut port = state.open_workspace_for_grant(&grant).unwrap();
    for (cid, s, p, o, neg) in [
        ("c_compass", "compass", "is_on", "bench", false),
        ("c_lantern", "lantern", "is_under", "desk", false),
        ("c_vanadium_pos", "vanadium", "is", "brittle", false),
        ("c_vanadium_neg", "vanadium", "is", "brittle", true),
        ("c_si_ball", "බෝලය", "මත", "මේසය", false),
        ("c_ta_ball", "பந்து", "மீது", "மேசை", false),
    ] {
        port.add_claim(ClaimEntry {
            claim_id: cid.into(),
            subject: s.into(),
            predicate: p.into(),
            object: o.into(),
            negated: neg,
            epistemic_confidence: 0.92,
            source_id: "pack05_seed".into(),
        })
        .unwrap();
    }
    drop(port);

    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");
    let mut total_cases = 0usize;
    let mut abstention_total = 0usize;
    let mut abstention_correct = 0usize;
    let mut grounded_total = 0usize;
    let mut grounded_recalled = 0usize;
    let mut contradiction_flagged = false;
    let mut native_script_hits = 0usize;
    let mut native_script_total = 0usize;
    let mut abstention_missed: Vec<String> = Vec::new();
    let mut oov_hits = 0usize;
    let mut oov_total = 0usize;
    let mut by_category: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for rel in [
        "benchmarks/suites/language_heldout.yaml",
        "benchmarks/suites/language_multilingual_heldout.yaml",
    ] {
        let yaml_src = fs::read_to_string(repo_root.join(rel)).unwrap();
        let HcirValue::Map(doc) = parse_yaml_to_hcir(&yaml_src).unwrap() else {
            panic!("{rel} must be a YAML mapping");
        };
        let Some(HcirValue::List(cases)) = doc.get("cases") else {
            panic!("{rel} missing cases list");
        };
        for item in cases {
            let HcirValue::Map(cm) = item else { continue };
            let id = str_field(cm, "id").unwrap_or_default();
            let cat = str_field(cm, "category").unwrap_or_else(|| "other".into());
            let group = str_field(cm, "group").unwrap_or_else(|| id.clone());
            let lang = str_field(cm, "language").unwrap_or_else(|| "en".into());
            let utt = str_field(cm, "utterance").unwrap_or_default();
            let expect_abs = bool_field(cm, "expect_abstention");
            let expect_contra = bool_field(cm, "expect_contradiction");
            let expect_native = bool_field(cm, "expect_native_script");

            let reply = dispatch_catalog_http_real(
                &state,
                ep,
                BTreeMap::new(),
                None,
                Some(&grant),
                serde_json::to_vec(&serde_json::json!({
                    "session_id": format!("pack05_{group}"),
                    "language_tag": lang,
                    "text_query": utt,
                }))
                .unwrap()
                .as_slice(),
                now_ms(),
            );
            assert_eq!(reply.code, 200, "case {id} HTTP error: {}", reply.body);
            let body: serde_json::Value = serde_json::from_str(&reply.body).unwrap();
            let text = body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_lowercase();

            total_cases += 1;
            let entry = by_category.entry(cat.clone()).or_insert((0, 0));
            entry.1 += 1;

            let is_abstained = text.contains("do not have sufficient")
                || text.contains("do not have enough")
                || text.contains("do not know");

            let passed = if expect_abs {
                abstention_total += 1;
                let is_oov_cat =
                    matches!(cat.as_str(), "epistemic_abstention" | "unknown_instruction");
                if is_oov_cat {
                    oov_total += 1;
                }
                if is_abstained {
                    abstention_correct += 1;
                    if is_oov_cat {
                        oov_hits += 1;
                    }
                    true
                } else {
                    abstention_missed.push(id.clone());
                    false
                }
            } else {
                grounded_total += 1;
                let mut ok = !is_abstained;
                if expect_contra {
                    if text.contains("contradiction") || text.contains("contested") {
                        contradiction_flagged = true;
                    } else {
                        ok = false;
                    }
                }
                if expect_native {
                    native_script_total += 1;
                    let has_non_ascii = text.chars().any(|c| !c.is_ascii() && c.is_alphabetic());
                    if has_non_ascii {
                        native_script_hits += 1;
                    } else {
                        ok = false;
                    }
                }
                if ok {
                    grounded_recalled += 1;
                }
                ok
            };
            if passed {
                entry.0 += 1;
            }
        }
    }

    let report = serde_json::json!({
        "dataset": ["benchmarks/suites/language_heldout.yaml", "benchmarks/suites/language_multilingual_heldout.yaml"],
        "total_cases": total_cases,
        "abstention_accuracy": abstention_correct as f64 / abstention_total.max(1) as f64,
        "abstention_hits": abstention_correct,
        "abstention_total": abstention_total,
        "abstention_missed": abstention_missed,
        "oov_abstention_hits": oov_hits,
        "oov_abstention_total": oov_total,
        "grounded_recalled": grounded_recalled,
        "grounded_total": grounded_total,
        "contradiction_flagged": contradiction_flagged,
        "native_script_hits": native_script_hits,
        "native_script_total": native_script_total,
        "category_breakdown": by_category,
        "note": "Honest baseline: unseeded taxonomic/causal/procedural Python dictionary entries remain ungrounded unless ingested as workspace claims/packs.",
    });
    println!("PACK05_PARITY_REPORT={report}");

    assert_eq!(
        total_cases, 32,
        "expected 24 EN + 8 multilingual Pack 05 cases"
    );
    assert_eq!(
        oov_hits, oov_total,
        "all OOV/unknown_instruction cases must abstain honestly without hallucinating: {report}"
    );
    assert!(
        abstention_correct >= 6,
        "abstention regression below baseline 6/7 (known gap: comparative predicate fz_2): {report}"
    );
    assert!(
        contradiction_flagged,
        "vanadium contradiction must be detected honestly: {report}"
    );
    assert_eq!(
        native_script_hits, native_script_total,
        "native Sinhala/Tamil script grounding must surface in replies: {report}"
    );

    let _ = fs::remove_dir_all(&dir);
}
