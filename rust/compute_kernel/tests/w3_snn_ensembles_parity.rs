//! Wave 3 parity tests completing SNN 14/14 (`audio_ensemble.py` + `visual_ensemble.py`).

use hbllm_compute::snn_core::{
    AudioPerceptionEnsemble, AudioSignals, PerceptionEventType, PerceptionProcessingLevel,
    VisualPerceptionEnsemble, VisualSignals,
};

#[test]
fn w3_audio_perception_ensemble_gates_silence_speech_and_bursts() {
    let mut ens = AudioPerceptionEnsemble::new();
    let silence = AudioSignals::default();
    let d0 = ens.step(&silence, 0.05, Some(0));
    assert!(!d0.should_process && d0.processing_level == PerceptionProcessingLevel::None);

    // Speech-dominant signal triggers SPEECH_ONSET at HIGH+ urgency.
    let speech = AudioSignals {
        energy: 0.4,
        spectral_centroid: 0.2,
        spectral_flux: 0.1,
        zero_crossing_rate: 0.2,
        speech_likelihood: 0.9,
    };
    let d1 = ens.step(&speech, 0.05, Some(1));
    assert!(d1.should_process);
    assert_eq!(d1.event_type, PerceptionEventType::SpeechOnset);
    assert!(matches!(
        d1.processing_level,
        PerceptionProcessingLevel::High | PerceptionProcessingLevel::Urgent
    ));

    // Strong burst fires multiple channels -> URGENT.
    ens.reset();
    let burst = AudioSignals {
        energy: 1.0,
        spectral_centroid: 0.9,
        spectral_flux: 1.0,
        zero_crossing_rate: 0.7,
        speech_likelihood: 0.1,
    };
    let d2 = ens.step(&burst, 0.05, Some(2));
    assert!(d2.should_process);
    assert_eq!(d2.processing_level, PerceptionProcessingLevel::Urgent);
}

#[test]
fn w3_visual_perception_ensemble_gates_calm_motion_and_scene_shifts() {
    let mut ens = VisualPerceptionEnsemble::new();
    let calm = VisualSignals::default();
    let d0 = ens.step(&calm, Some(0));
    assert!(!d0.should_process && d0.processing_level == PerceptionProcessingLevel::None);

    // Pure high motion triggers MOTION_EVENT.
    let motion = VisualSignals {
        motion: 0.8,
        intensity: 0.0,
        edge: 0.0,
        color: 0.0,
        texture: 0.0,
    };
    let d1 = ens.step(&motion, Some(1));
    assert!(d1.should_process);
    assert_eq!(d1.event_type, PerceptionEventType::MotionEvent);

    // Full scene shift fires multiple channels (scene + motion + entity + novelty).
    ens.reset();
    let scene = VisualSignals {
        motion: 0.9,
        intensity: 0.9,
        edge: 0.9,
        color: 0.9,
        texture: 0.9,
    };
    let d2 = ens.step(&scene, Some(2));
    assert!(d2.should_process);
    assert_eq!(d2.event_type, PerceptionEventType::SceneChange);
    assert_eq!(d2.processing_level, PerceptionProcessingLevel::Urgent);
    assert!(ens.state().contains_key("scene"));
}
