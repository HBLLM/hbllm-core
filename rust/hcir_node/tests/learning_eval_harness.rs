//! Reproducible multilingual (en / si / ta) synthetic evaluation harness for `general_learner`.
//!
//! Strictly separates `train`, `validation`, `unseen_test`, and `adversarial` splits.
//! Explicitly marked `synthetic_eval_not_real_user_data` — does NOT claim real user corpus parity.

use hbllm_hcir_cognition::{
    anti_unify_lcs, is_permitted_experience_source, EpisodeRecordInput, ExperienceMemory,
};

struct EvalCase {
    lang: &'static str,
    query: &'static str,
    expected_response: &'static str,
}

#[test]
fn reproducible_en_si_ta_held_out_general_learner_evaluation() {
    let mut mem = ExperienceMemory::new();

    // ── TRAIN SPLIT (strictly disjoint from validation, unseen_test, and adversarial!) ──
    let train_rows = [
        // English
        ("tr_en_1", "en", "hi", "EN_GREET"),
        ("tr_en_2", "en", "hi good morning everyone", "EN_GREET"),
        ("tr_en_3", "en", "reserve deluxe suite", "EN_BOOK_ASK_DATE"),
        (
            "tr_en_4",
            "en",
            "reserve ocean villa tonight",
            "EN_BOOK_ASK_DATE",
        ),
        ("tr_en_5", "en", "wifi password please", "EN_WIFI_INFO"),
        (
            "tr_en_6",
            "en",
            "check wifi connection speed",
            "EN_WIFI_INFO",
        ),
        // Sinhala
        ("tr_si_1", "si", "ආයුබෝවන්", "SI_GREET"),
        ("tr_si_2", "si", "ආයුබෝවන් සුභ උදෑසනක්", "SI_GREET"),
        ("tr_si_3", "si", "කාමර වෙන් කරන්න", "SI_BOOK_ASK_DATE"),
        ("tr_si_4", "si", "සුඛෝපභෝගී කාමර අවශ්‍යයි", "SI_BOOK_ASK_DATE"),
        // Tamil
        ("tr_ta_1", "ta", "வணக்கம்", "TA_GREET"),
        ("tr_ta_2", "ta", "வணக்கம் காலை வணக்கம்", "TA_GREET"),
        ("tr_ta_3", "ta", "அறை முன்பதிவு வேண்டும்", "TA_BOOK_ASK_DATE"),
        ("tr_ta_4", "ta", "பெரிய அறை தேவை", "TA_BOOK_ASK_DATE"),
        // Background noise docs to make IDF active (>5 docs)
        ("bg_1", "en", "pool opening schedule", "EN_POOL"),
        ("bg_2", "en", "airport taxi fare", "EN_TAXI"),
        ("bg_3", "en", "breakfast buffet hours", "EN_BF"),
        ("bg_4", "si", "පිහිනුම් තටාකය විවෘත වේලාව", "SI_POOL"),
        ("bg_5", "ta", "நீச்சல் குளம் திறப்பு நேரம்", "TA_POOL"),
    ];
    for (id, lang, utt, resp) in train_rows {
        assert!(mem
            .record_episode_input(EpisodeRecordInput {
                episode_id: id,
                language_tag: lang,
                utterance: utt,
                verified_response: resp,
                source_kind: "human_agent",
                reward: 1.0,
                revision: 1,
            })
            .unwrap());
    }

    // 1. Pattern induction accuracy
    let induced = mem.induce_variable_templates(2);
    let has_en_greet = induced
        .iter()
        .any(|t| t.language_tag == "en" && t.pattern == vec!["hi", "?*v0"]);
    let has_si_greet = induced
        .iter()
        .any(|t| t.language_tag == "si" && t.pattern == vec!["ආයුබෝවන්", "?*v0"]);
    let has_ta_greet = induced
        .iter()
        .any(|t| t.language_tag == "ta" && t.pattern == vec!["வணக்கம்", "?*v0"]);
    let pattern_induction_acc =
        (u8::from(has_en_greet) + u8::from(has_si_greet) + u8::from(has_ta_greet)) as f64 / 3.0;
    assert_eq!(pattern_induction_acc, 1.0, "induced={induced:?}");

    // 2. Validation split (disjoint surface forms)
    let val_cases = [
        EvalCase {
            lang: "en",
            query: "hi team",
            expected_response: "EN_GREET",
        },
        EvalCase {
            lang: "si",
            query: "ආයුබෝවන් හිතවත",
            expected_response: "SI_GREET",
        },
        EvalCase {
            lang: "ta",
            query: "வணக்கம் நண்பரே",
            expected_response: "TA_GREET",
        },
    ];
    let val_hits = val_cases
        .iter()
        .filter(|vc| {
            mem.retrieve_best_response_checked(vc.query, 0.35, Some(vc.lang))
                .best
                .is_some_and(|m| m.response == vc.expected_response)
        })
        .count();
    assert_eq!(val_hits, val_cases.len());

    // 3. Unseen test split (NEVER seen in train or validation!)
    let unseen_test = [
        EvalCase {
            lang: "en",
            query: "Hi, how are you doing today?",
            expected_response: "EN_GREET",
        },
        EvalCase {
            lang: "en",
            query: "reserve suite",
            expected_response: "EN_BOOK_ASK_DATE",
        },
        EvalCase {
            lang: "en",
            query: "wifi speed check",
            expected_response: "EN_WIFI_INFO",
        },
        EvalCase {
            lang: "si",
            query: "ආයුබෝවන්, කොහොමද?",
            expected_response: "SI_GREET",
        },
        EvalCase {
            lang: "si",
            query: "කාමර අවශ්‍යයි",
            expected_response: "SI_BOOK_ASK_DATE",
        },
        EvalCase {
            lang: "ta",
            query: "வணக்கம், எப்படி?",
            expected_response: "TA_GREET",
        },
        EvalCase {
            lang: "ta",
            query: "அறை தேவை",
            expected_response: "TA_BOOK_ASK_DATE",
        },
    ];
    let mut gen_correct = 0usize;
    let mut false_abstain = 0usize;
    for tc in &unseen_test {
        match mem
            .retrieve_best_response_checked(tc.query, 0.35, Some(tc.lang))
            .best
        {
            Some(m) if m.response == tc.expected_response => gen_correct += 1,
            None => false_abstain += 1,
            Some(_) => {}
        }
    }
    let gen_acc = gen_correct as f64 / unseen_test.len() as f64;
    let false_abstain_rate = false_abstain as f64 / unseen_test.len() as f64;

    // 4. Adversarial split (unrelated noise -> must abstain; cross-lang mismatch -> must abstain!)
    let adv_noise = [
        ("en", "quantum chromodynamics lattice"),
        ("en", "compile kernel driver"),
        ("si", "අභ්‍යවකාශ යානයක එන්ජිම"),
        ("ta", "விண்கல இயந்திர பழுது"),
    ];
    let false_pos = adv_noise
        .iter()
        .filter(|(lang, q)| {
            mem.retrieve_best_response_checked(q, 0.35, Some(lang))
                .best
                .is_some()
        })
        .count();
    let fpr = false_pos as f64 / adv_noise.len() as f64;

    let cross_lang_blocked = [
        ("en", "ආයුබෝවන් කොහොමද"),
        ("ta", "hi good morning"),
        ("si", "வணக்கம் நண்பரே"),
    ]
    .iter()
    .filter(|(wrong_lang, q)| {
        mem.retrieve_best_response_checked(q, 0.35, Some(wrong_lang))
            .best
            .is_none()
    })
    .count();
    let cross_lang_iso_acc = cross_lang_blocked as f64 / 3.0;

    // 5. Ambiguity detection on conflicting equal-score labels
    let mut amb_mem = mem.clone();
    amb_mem
        .record_episode_input(EpisodeRecordInput {
            episode_id: "amb_1",
            language_tag: "en",
            utterance: "late checkout",
            verified_response: "Free until 14:00",
            source_kind: "human_agent",
            reward: 1.0,
            revision: 2,
        })
        .unwrap();
    amb_mem
        .record_episode_input(EpisodeRecordInput {
            episode_id: "amb_2",
            language_tag: "en",
            utterance: "late checkout",
            verified_response: "USD 30 fee",
            source_kind: "human_agent",
            reward: 1.0,
            revision: 3,
        })
        .unwrap();
    let amb_res = amb_mem.retrieve_best_response_checked("late checkout", 0.35, Some("en"));
    let amb_detected = u8::from(amb_res.ambiguous && amb_res.best.is_none()) as f64;

    // 6. Retention across serialization (restart simulation)
    let persisted = serde_json::to_string(&mem).unwrap();
    let reloaded: ExperienceMemory = serde_json::from_str(&persisted).unwrap();
    let retained_hits = unseen_test
        .iter()
        .filter(|tc| {
            reloaded
                .retrieve_best_response_checked(tc.query, 0.35, Some(tc.lang))
                .best
                .is_some_and(|m| m.response == tc.expected_response)
        })
        .count();
    let retention_rate = retained_hits as f64 / unseen_test.len() as f64;

    // 7. Contradiction / feedback demotion
    let mut dem_mem = mem.clone();
    for _ in 0..5 {
        dem_mem.apply_feedback("tr_en_5", false, 1.0);
        dem_mem.apply_feedback("tr_en_6", false, 1.0);
    }
    let demoted_ok = dem_mem
        .retrieve_best_response_checked("wifi password please", 0.35, Some("en"))
        .best
        .is_none();

    // 8. Non-allowlisted source rejection + zero common pattern check
    assert!(!is_permitted_experience_source("llm_generated"));
    assert!(anti_unify_lcs(&["sun", "moon"], &["cat", "dog"]).is_empty());

    let report = serde_json::json!({
        "dataset_kind": "synthetic_eval_not_real_user_data",
        "locales": ["en", "si", "ta"],
        "train_examples": train_rows.len(),
        "validation_examples": val_cases.len(),
        "unseen_test_examples": unseen_test.len(),
        "adversarial_examples": adv_noise.len(),
        "pattern_induction_accuracy": pattern_induction_acc,
        "generalization_accuracy": gen_acc,
        "false_positive_rate": fpr,
        "false_abstention_rate": false_abstain_rate,
        "ambiguity_detection_rate": amb_detected,
        "cross_language_isolation_accuracy": cross_lang_iso_acc,
        "learning_retention_rate": retention_rate,
        "contradiction_demotion_ok": demoted_ok,
    });
    println!("EVAL_HARNESS_REPORT={report}");

    assert!(pattern_induction_acc == 1.0);
    assert!(gen_acc >= 0.85, "gen_acc={gen_acc}");
    assert!(fpr == 0.0, "fpr={fpr}");
    assert!(amb_detected == 1.0);
    assert!(cross_lang_iso_acc == 1.0);
    assert!(retention_rate == gen_acc);
    assert!(demoted_ok);
}
