//! B2 semantic & calibration regression suite:
//! - Independent equal-error sensor readings reduce SEM uncertainty monotonically (`~1/sqrt(N)`).
//! - Word-boundary-preserving grapheme cluster segmentation keeps Sinhala/Tamil combining marks
//!   and virama/ZWJ sequences intact without crossing word boundaries or hardcoding vocabularies.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{
    discover_codepoint_bigrams, discover_grapheme_bigrams, node_to_concept,
    segment_grapheme_clusters, MultimodalBatch, MultimodalCycleLearner, MultimodalLearnerConfig,
    RawSensorStimulus, SensorSample,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};

static NEXT: AtomicU64 = AtomicU64::new(1);

fn open_rt(label: &str) -> (std::path::PathBuf, WorkspaceRuntime) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_b2_{label}_{}_{ts}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let host = Host::new();
    host.set_access("t", "w", "p", true).unwrap();
    let (rt, _) = WorkspaceRuntime::open_or_init(
        host,
        "t",
        "w",
        "p",
        d.join("ws.snap"),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    (d, rt)
}

#[test]
fn b2_sensor_sem_uncertainty_decreases_as_inverse_sqrt_n() {
    let (dir, mut rt) = open_rt("sem");
    let cfg = MultimodalLearnerConfig::default();
    let sigma = 1.0f64;
    let mut unc_at_1 = 0.0f64;
    let mut unc_at_4 = 0.0f64;
    for i in 0..4usize {
        let out = MultimodalCycleLearner::observe_batch_fused(
            &mut rt,
            &MultimodalBatch {
                event_id: format!("sem-{i}"),
                sensor: Some(RawSensorStimulus {
                    sample: SensorSample {
                        sample_id: format!("s-{i}"),
                        sensor_id: format!("th-{i}"),
                        value: Some(20.0),
                        timestamp_ms: (i as i64 + 1) * 5_000,
                        unit: "C".into(),
                        reference_frame: "lab".into(),
                        calibration_rev: 1,
                        uncertainty: sigma,
                    },
                    clock_domain: "mono".into(),
                }),
                ..Default::default()
            },
            &cfg,
            None,
        )
        .unwrap();
        let last_cid = out.concept_id;
        let rec = node_to_concept(
            rt.workspace()
                .read_view()
                .snapshot()
                .unwrap()
                .get_node(&last_cid)
                .unwrap(),
        )
        .unwrap();
        if i == 0 {
            unc_at_1 = rec.sensor_uncertainty.unwrap();
        } else if i == 3 {
            unc_at_4 = rec.sensor_uncertainty.unwrap();
            assert_eq!(rec.sensor_count, 4);
        }
    }
    assert!((unc_at_1 - 1.0).abs() < 1e-6);
    assert!(
        (unc_at_4 - 0.5).abs() < 1e-4,
        "4 independent sigma=1.0 readings must give SEM=0.5, got {unc_at_4}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b2_sinhala_tamil_grapheme_clusters_and_word_boundaries() {
    // Sinhala word with combining marks/al-lakuna & Tamil word with vowel signs + pulli.
    let phrase = "වතුර நீர் ◈⟡";
    let words = segment_grapheme_clusters(phrase);
    assert_eq!(
        words.len(),
        3,
        "word boundaries must be preserved: {words:?}"
    );
    // "වතුර" -> ["ව", "තු", "ර"] (combining ු attached to ත!).
    assert_eq!(words[0], vec!["ව", "තු", "ර"]);
    // "நீர்" -> ["நீ", "ர்"] (ீ attached to ந, ் attached to ர!).
    assert_eq!(words[1], vec!["நீ", "ர்"]);
    // Unfamiliar symbols preserved individually.
    assert_eq!(words[2], vec!["◈", "⟡"]);

    let g_bi = discover_grapheme_bigrams(phrase);
    assert!(
        g_bi.iter().all(|b| !b.contains(' ')),
        "grapheme bigrams must never cross word boundaries: {g_bi:?}"
    );
    assert!(g_bi.contains(&"වතු".to_string()));
    assert!(g_bi.contains(&"நீர்".to_string()));

    let cp_bi = discover_codepoint_bigrams("ab cd");
    assert_eq!(cp_bi, vec!["ab".to_string(), "cd".to_string()]);
}
