//! Reproducible multilingual (en / si / ta) synthetic evaluation harness for `general_learner`.
//!
//! Strictly separates `train`, `validation`, `unseen_test`, and `adversarial` splits.
//! Explicitly marked `synthetic_eval_not_real_user_data` and `semantic_understanding_claimed: false`:
//! successful retrieval/LCS matching MUST NOT be equated with real-world semantic understanding.

use hbllm_hcir_cognition::{
    anti_unify_lcs, is_permitted_experience_source, ConfidenceLevel, EpisodeRecordInput,
    ExperienceMemory, ScoreCalibrator,
};

struct EvalCase {
    category: &'static str,
    lang: &'static str,
    query: &'static str,
    expected_response: &'static str,
}

fn admit(mem: &mut ExperienceMemory, id: &str, lang: &str, utt: &str, resp: &str, rev: u64) {
    assert!(mem
        .record_episode_input(EpisodeRecordInput {
            episode_id: id,
            language_tag: lang,
            utterance: utt,
            verified_response: resp,
            source_kind: "human_agent",
            reward: 1.0,
            revision: rev,
        })
        .unwrap());
}

#[test]
fn reproducible_en_si_ta_held_out_general_learner_evaluation() {
    let mut mem = ExperienceMemory::new();

    // ── TRAIN SPLIT (strictly disjoint from validation, unseen_test, and adversarial!) ──
    let train_rows = [
        // English hospitality + commerce (cross-domain templates)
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
        (
            "tr_en_7",
            "en",
            "quote wholesale cinnamon order",
            "EN_RFQ_DRAFT",
        ),
        (
            "tr_en_8",
            "en",
            "quote wholesale pepper shipment",
            "EN_RFQ_DRAFT",
        ),
        (
            "tr_en_9",
            "en",
            "refund damaged invoice item",
            "EN_REFUND_INFO",
        ),
        (
            "tr_en_10",
            "en",
            "refund delayed shipment invoice",
            "EN_REFUND_INFO",
        ),
        // Sinhala (with base forms for morphological variation testing)
        ("tr_si_1", "si", "ආයුබෝවන්", "SI_GREET"),
        ("tr_si_2", "si", "ආයුබෝවන් සුභ උදෑසනක්", "SI_GREET"),
        ("tr_si_3", "si", "කාමර වෙන් කරන්න", "SI_BOOK_ASK_DATE"),
        ("tr_si_4", "si", "සුඛෝපභෝගී කාමර අවශ්‍යයි", "SI_BOOK_ASK_DATE"),
        ("tr_si_5", "si", "වයිෆයි මුරපදය දෙන්න", "SI_WIFI_INFO"),
        ("tr_si_6", "si", "වයිෆයි සම්බන්ධතා වේගය", "SI_WIFI_INFO"),
        // Tamil (with base forms for morphological variation testing)
        ("tr_ta_1", "ta", "வணக்கம்", "TA_GREET"),
        ("tr_ta_2", "ta", "வணக்கம் காலை வணக்கம்", "TA_GREET"),
        ("tr_ta_3", "ta", "அறை முன்பதிவு வேண்டும்", "TA_BOOK_ASK_DATE"),
        ("tr_ta_4", "ta", "பெரிய அறை தேவை", "TA_BOOK_ASK_DATE"),
        ("tr_ta_5", "ta", "வைஃபை கடவுச்சொல் தாருங்கள்", "TA_WIFI_INFO"),
        ("tr_ta_6", "ta", "வைஃபை இணைய வேகம்", "TA_WIFI_INFO"),
        // Background noise docs to make IDF active (>5 docs)
        ("bg_1", "en", "pool opening schedule", "EN_POOL"),
        ("bg_2", "en", "airport taxi fare", "EN_TAXI"),
        ("bg_3", "en", "breakfast buffet hours", "EN_BF"),
        ("bg_4", "en", "laundry pickup service", "EN_LAUNDRY"),
        ("bg_5", "si", "පිහිනුම් තටාකය විවෘත වේලාව", "SI_POOL"),
        ("bg_6", "ta", "நீச்சல் குளம் திறப்பு நேரம்", "TA_POOL"),
    ];
    for (id, lang, utt, resp) in train_rows {
        admit(&mut mem, id, lang, utt, resp, 1);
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
    let has_en_rfq = induced
        .iter()
        .any(|t| t.language_tag == "en" && t.pattern.contains(&"quote".to_string()));
    let pattern_induction_acc = (u8::from(has_en_greet)
        + u8::from(has_si_greet)
        + u8::from(has_ta_greet)
        + u8::from(has_en_rfq)) as f64
        / 4.0;
    assert_eq!(pattern_induction_acc, 1.0, "induced={induced:?}");

    // 2. Validation split (disjoint surface forms)
    let val_cases = [
        EvalCase {
            category: "greeting",
            lang: "en",
            query: "hi team",
            expected_response: "EN_GREET",
        },
        EvalCase {
            category: "greeting",
            lang: "si",
            query: "ආයුබෝවන් හිතවත",
            expected_response: "SI_GREET",
        },
        EvalCase {
            category: "greeting",
            lang: "ta",
            query: "வணக்கம் நண்பரே",
            expected_response: "TA_GREET",
        },
        EvalCase {
            category: "rfq",
            lang: "en",
            query: "quote wholesale cardamom lot",
            expected_response: "EN_RFQ_DRAFT",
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
    // Covers compositional, paraphrase, typo, cross-domain, and Si/Ta morphology.
    let unseen_test = [
        // Compositional generalization
        EvalCase {
            category: "compositional",
            lang: "en",
            query: "Hi, how are you doing today?",
            expected_response: "EN_GREET",
        },
        EvalCase {
            category: "compositional",
            lang: "en",
            query: "reserve suite",
            expected_response: "EN_BOOK_ASK_DATE",
        },
        EvalCase {
            category: "compositional",
            lang: "en",
            query: "quote wholesale organic turmeric crates",
            expected_response: "EN_RFQ_DRAFT",
        },
        EvalCase {
            category: "compositional",
            lang: "si",
            query: "ආයුබෝවන්, කොහොමද?",
            expected_response: "SI_GREET",
        },
        EvalCase {
            category: "compositional",
            lang: "ta",
            query: "வணக்கம், எப்படி?",
            expected_response: "TA_GREET",
        },
        // Paraphrase / reordered phrasing
        EvalCase {
            category: "paraphrase",
            lang: "en",
            query: "wifi speed check",
            expected_response: "EN_WIFI_INFO",
        },
        EvalCase {
            category: "paraphrase",
            lang: "en",
            query: "damaged invoice refund",
            expected_response: "EN_REFUND_INFO",
        },
        EvalCase {
            category: "paraphrase",
            lang: "en",
            query: "breakfast hours buffet",
            expected_response: "EN_BF",
        },
        // Typographical variation
        EvalCase {
            category: "typo",
            lang: "en",
            query: "wiffi pasword",
            expected_response: "EN_WIFI_INFO",
        },
        EvalCase {
            category: "typo",
            lang: "en",
            query: "brekfast bufet hours",
            expected_response: "EN_BF",
        },
        EvalCase {
            category: "typo",
            lang: "en",
            query: "airprt taxi fare",
            expected_response: "EN_TAXI",
        },
        // Cross-domain transfer (commerce template invoked with novel nouns)
        EvalCase {
            category: "cross_domain",
            lang: "en",
            query: "quote wholesale solar panels batch",
            expected_response: "EN_RFQ_DRAFT",
        },
        EvalCase {
            category: "cross_domain",
            lang: "en",
            query: "refund broken laptop invoice",
            expected_response: "EN_REFUND_INFO",
        },
        // Sinhala morphological variation (inflected/suffixed noun forms)
        EvalCase {
            category: "si_morphology",
            lang: "si",
            query: "කාමරය වෙන් කරන්න",
            expected_response: "SI_BOOK_ASK_DATE",
        },
        EvalCase {
            category: "si_morphology",
            lang: "si",
            query: "කාමරවල අවශ්‍යයි",
            expected_response: "SI_BOOK_ASK_DATE",
        },
        EvalCase {
            category: "si_morphology",
            lang: "si",
            query: "වයිෆයි මුරපදයක්",
            expected_response: "SI_WIFI_INFO",
        },
        // Tamil morphological variation (plural/accusative/genitive suffixes)
        EvalCase {
            category: "ta_morphology",
            lang: "ta",
            query: "அறைகள் முன்பதிவு வேண்டும்",
            expected_response: "TA_BOOK_ASK_DATE",
        },
        EvalCase {
            category: "ta_morphology",
            lang: "ta",
            query: "அறையை தேவை",
            expected_response: "TA_BOOK_ASK_DATE",
        },
        EvalCase {
            category: "ta_morphology",
            lang: "ta",
            query: "வைஃபை கடவுச்சொல்லை",
            expected_response: "TA_WIFI_INFO",
        },
    ];

    let mut tp = 0usize;
    let mut fp_wrong_label = 0usize;
    let mut fn_abstain = 0usize;
    let mut calib_correct_sum = 0.0f64;
    let mut calib_incorrect_sum = 0.0f64;
    let mut calib_incorrect_n = 0usize;
    let mut ece_bins = [(0usize, 0.0f64, 0.0f64); 5];
    let mut per_category: std::collections::BTreeMap<&'static str, (usize, usize)> =
        std::collections::BTreeMap::new();

    for tc in &unseen_test {
        let entry = per_category.entry(tc.category).or_insert((0, 0));
        entry.1 += 1;
        match mem
            .retrieve_best_response_checked(tc.query, 0.35, Some(tc.lang))
            .best
        {
            Some(m) => {
                let conf = m.score.clamp(0.0, 1.0);
                let ok = m.response == tc.expected_response;
                let bin = ((conf * 5.0).floor() as usize).min(4);
                ece_bins[bin].0 += 1;
                ece_bins[bin].1 += conf;
                ece_bins[bin].2 += if ok { 1.0 } else { 0.0 };
                if ok {
                    tp += 1;
                    entry.0 += 1;
                    calib_correct_sum += conf;
                } else {
                    fp_wrong_label += 1;
                    calib_incorrect_sum += conf;
                    calib_incorrect_n += 1;
                }
            }
            None => {
                fn_abstain += 1;
            }
        }
    }

    // 4. Adversarial split: OOD unknown concept rejection + cross-language isolation!
    let adv_noise = [
        ("en", "quantum chromodynamics lattice"),
        ("en", "compile kernel driver"),
        ("en", "photosynthesis chloroplast electron"),
        ("en", "kubernetes ingress controller yaml"),
        ("si", "අභ්‍යවකාශ යානයක එන්ජිම"),
        ("si", "න්‍යෂ්ටික ප්‍රතික්‍රියාකාරක සැලැස්ම"),
        ("ta", "விண்கல இயந்திர பழுது"),
        ("ta", "அணு உலை பாதுகாப்பு வடிவமைப்பு"),
    ];
    let mut ood_fp = 0usize;
    for (lang, q) in &adv_noise {
        if let Some(m) = mem.retrieve_best_response_checked(q, 0.35, Some(lang)).best {
            ood_fp += 1;
            let conf = m.score.clamp(0.0, 1.0);
            let bin = ((conf * 5.0).floor() as usize).min(4);
            ece_bins[bin].0 += 1;
            ece_bins[bin].1 += conf;
            calib_incorrect_sum += conf;
            calib_incorrect_n += 1;
        }
    }
    let total_pred_pos = tp + fp_wrong_label + ood_fp;
    let total_neg = adv_noise.len();
    let precision = if total_pred_pos == 0 {
        0.0
    } else {
        tp as f64 / total_pred_pos as f64
    };
    let recall = tp as f64 / unseen_test.len() as f64;
    let gen_acc = recall;
    let false_abstain_rate = fn_abstain as f64 / unseen_test.len() as f64;
    let fpr = ood_fp as f64 / total_neg as f64;
    let total_calib_n = total_pred_pos;
    let ece = if total_calib_n == 0 {
        0.0
    } else {
        ece_bins
            .iter()
            .filter(|(n, _, _)| *n > 0)
            .map(|(n, sum_conf, sum_acc)| {
                let nf = *n as f64;
                (nf / total_calib_n as f64) * ((sum_conf / nf) - (sum_acc / nf)).abs()
            })
            .sum::<f64>()
    };
    let mean_conf_correct = if tp == 0 {
        0.0
    } else {
        calib_correct_sum / tp as f64
    };
    let mean_conf_incorrect = if calib_incorrect_n == 0 {
        0.0
    } else {
        calib_incorrect_sum / calib_incorrect_n as f64
    };

    let cross_lang_cases = [
        ("en", "ආයුබෝවන් කොහොමද"),
        ("ta", "hi good morning"),
        ("si", "வணக்கம் நண்பரே"),
        ("en", "அறை முன்பதிவு"),
        ("ta", "කාමර වෙන් කරන්න"),
    ];
    let cross_lang_blocked = cross_lang_cases
        .iter()
        .filter(|(wrong_lang, q)| {
            mem.retrieve_best_response_checked(q, 0.35, Some(wrong_lang))
                .best
                .is_none()
        })
        .count();
    let cross_lang_iso_acc = cross_lang_blocked as f64 / cross_lang_cases.len() as f64;

    // 5. Ambiguity detection on conflicting equal-score labels
    let mut amb_mem = mem.clone();
    admit(
        &mut amb_mem,
        "amb_1",
        "en",
        "late checkout",
        "Free until 14:00",
        2,
    );
    admit(
        &mut amb_mem,
        "amb_2",
        "en",
        "late checkout",
        "USD 30 fee",
        3,
    );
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

    // 7. Negative-feedback correction: demote bad answer, replace with corrected answer.
    let mut dem_mem = mem.clone();
    for _ in 0..5 {
        dem_mem.apply_feedback("tr_en_5", false, 1.0);
        dem_mem.apply_feedback("tr_en_6", false, 1.0);
    }
    let demoted_ok = dem_mem
        .retrieve_best_response_checked("wifi password please", 0.35, Some("en"))
        .best
        .is_none();
    admit(
        &mut dem_mem,
        "tr_en_5_fix",
        "en",
        "wifi password please",
        "EN_WIFI_ROTATED_2026",
        10,
    );
    let corrected_ok = dem_mem
        .retrieve_best_response_checked("wifi password please", 0.35, Some("en"))
        .best
        .is_some_and(|m| m.response == "EN_WIFI_ROTATED_2026");

    // 8. Fit ScoreCalibrator strictly on held-out validation pairs (never unseen_test!)
    //    and report before/after ECE & Brier plus ConfidenceLevel separation.
    let mut val_calib_samples: Vec<(f64, bool)> = val_cases
        .iter()
        .map(|vc| {
            let lk = mem.retrieve_best_response_checked(vc.query, 0.35, Some(vc.lang));
            match lk.best {
                Some(m) => (m.score, m.response == vc.expected_response),
                None => (0.0, false),
            }
        })
        .collect();
    for (lang, q) in [("en", "unrelated tectonic geology"), ("si", "නොදන්නා වචනයක්")]
    {
        let lk = mem.retrieve_best_response_checked(q, 0.35, Some(lang));
        val_calib_samples.push((lk.best.map_or(0.0, |m| m.score), false));
    }
    let calibrator = ScoreCalibrator::fit(&val_calib_samples, 5, 1.0, 1.0);
    let mut test_calib_pairs: Vec<(f64, bool)> = Vec::new();
    let mut level_counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for tc in &unseen_test {
        let lk = mem.retrieve_best_response_checked(tc.query, 0.35, Some(tc.lang));
        let (raw, via_t, ok) = match &lk.best {
            Some(m) => (
                m.score,
                m.via_variable_template,
                m.response == tc.expected_response,
            ),
            None => (0.0, false, false),
        };
        if lk.best.is_some() {
            test_calib_pairs.push((raw, ok));
        }
        let lvl = match calibrator.classify(raw, via_t, lk.ambiguous, 0.45) {
            ConfidenceLevel::Known => "known",
            ConfidenceLevel::Inferred => "inferred",
            ConfidenceLevel::Uncertain => "uncertain",
            ConfidenceLevel::Unknown => "unknown",
        };
        *level_counts.entry(lvl).or_insert(0) += 1;
    }
    let cal_eval = calibrator.evaluate(&test_calib_pairs);

    // 9. Non-allowlisted source rejection + zero common pattern check
    assert!(!is_permitted_experience_source("llm_generated"));
    assert!(anti_unify_lcs(&["sun", "moon"], &["cat", "dog"]).is_empty());

    let category_scores: serde_json::Value = per_category
        .into_iter()
        .map(|(k, (h, n))| (k.to_string(), serde_json::json!({"hits": h, "total": n})))
        .collect::<serde_json::Map<_, _>>()
        .into();

    let report = serde_json::json!({
        "dataset_kind": "synthetic_eval_not_real_user_data",
        "semantic_understanding_claimed": false,
        "locales": ["en", "si", "ta"],
        "split_counts": {
            "train": train_rows.len(),
            "validation": val_cases.len(),
            "unseen_test": unseen_test.len(),
            "adversarial_ood": adv_noise.len(),
            "cross_lang_isolation": cross_lang_cases.len(),
        },
        "pattern_induction_accuracy": pattern_induction_acc,
        "generalization_accuracy": gen_acc,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_abstention_rate": false_abstain_rate,
        "wrong_label_count": fp_wrong_label,
        "ambiguity_detection_rate": amb_detected,
        "cross_language_isolation_accuracy": cross_lang_iso_acc,
        "learning_retention_rate": retention_rate,
        "negative_feedback_demotion_ok": demoted_ok,
        "negative_feedback_correction_ok": corrected_ok,
        "calibration": {
            "mean_confidence_correct": mean_conf_correct,
            "mean_confidence_incorrect": mean_conf_incorrect,
            "ece_5bin": ece,
            "predicted_positive_count": total_calib_n,
            "calibrator_report": cal_eval,
            "confidence_level_counts": level_counts,
        },
        "category_breakdown": category_scores,
    });
    println!("EVAL_HARNESS_REPORT={report}");

    assert_eq!(pattern_induction_acc, 1.0);
    assert!(gen_acc >= 0.80, "gen_acc={gen_acc}, report={report}");
    assert!(precision >= 0.90, "precision={precision}, report={report}");
    assert_eq!(fpr, 0.0, "fpr={fpr}, report={report}");
    assert_eq!(amb_detected, 1.0);
    assert_eq!(cross_lang_iso_acc, 1.0);
    assert_eq!(retention_rate, gen_acc);
    assert!(demoted_ok);
    assert!(corrected_ok);
}
