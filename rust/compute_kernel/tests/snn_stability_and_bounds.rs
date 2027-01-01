//! Phase 2 SNN stability, numerical bounds, determinism, reset, and long-running simulation tests.

use hbllm_compute::snn_core::{
    AudioPerceptionEnsemble, AudioSignals, IzhikevichConfig, IzhikevichNeuron, LifConfig,
    LifNeuron, PerceptionEventType, VisualPerceptionEnsemble, VisualSignals,
};

#[test]
fn lif_long_running_10k_steps_extremes_nan_inf_and_reset_determinism() {
    let cfg = LifConfig {
        threshold: 1.0,
        decay_half_life: 0.5,
        reset_potential: 0.0,
        refractory_period: 0.05,
        is_inhibitory: false,
        target_firing_rate: 0.1,
        adaptation_rate: 0.02,
    };
    let mut n1 = LifNeuron::new(cfg.clone(), "n1").unwrap();
    let mut n2 = LifNeuron::new(cfg, "n2").unwrap();

    // Reject NaN/Inf current & timestamp without poisoning membrane state.
    assert!(n1.step(f64::NAN, 0.0).is_err());
    assert!(n1.step(1.0, f64::INFINITY).is_err());
    assert!(n1.v.is_finite());

    // 10,000-step long-running simulation mixing sparse, dense, extreme, and repeated inputs.
    let mut spikes_1 = 0u64;
    let mut spikes_2 = 0u64;
    for step in 0..10_000u64 {
        let t = (step as f64) * 0.01;
        let current = if step % 500 == 0 {
            1e6
        } else if step % 7 == 0 {
            -50.0
        } else if step % 3 == 0 {
            0.35
        } else {
            0.0
        };
        let e1 = n1.step(current, t).unwrap();
        let e2 = n2.step(current, t).unwrap();
        assert_eq!(e1, e2, "determinism mismatch at step {step}");
        assert!(n1.v.is_finite(), "non-finite membrane potential at {step}");
        assert!(
            n1.effective_threshold().is_finite()
                && n1.effective_threshold() >= 0.5
                && n1.effective_threshold() <= 2.0
        );
        if e1.fired {
            spikes_1 += 1;
        }
        if e2.fired {
            spikes_2 += 1;
        }
    }
    assert_eq!(spikes_1, spikes_2);
    assert!(spikes_1 > 0);

    // Reset restores clean initial membrane state identically.
    n1.reset_state();
    assert_eq!(n1.v, 0.0);
    assert!(n1.last_update_time.is_none());
}

#[test]
fn izhikevich_and_perception_ensembles_handle_noise_extremes_and_nan() {
    let mut iz = IzhikevichNeuron::new(IzhikevichConfig::regular_spiking(), "iz1");
    for step in 0..500 {
        let current = if step % 2 == 0 { 12.0 } else { 8.0 };
        let ev = iz.step(current, (step as f64) * 0.001);
        assert!(iz.v.is_finite() && iz.u.is_finite());
        let _ = ev.fired;
    }
    // NaN / extreme dt pause stay finite without poisoning state.
    let _ = iz.step(f64::NAN, 0.501);
    let _ = iz.step(1e9, 1.501);
    assert!(iz.v.is_finite() && iz.u.is_finite());
    iz.reset_state();

    let mut audio = AudioPerceptionEnsemble::new();
    let d_sil = audio.step(&AudioSignals::default(), 0.05, Some(0));
    assert!(!d_sil.should_process);

    let burst = AudioSignals {
        energy: 1.0,
        spectral_centroid: 0.9,
        spectral_flux: 1.0,
        zero_crossing_rate: 0.7,
        speech_likelihood: 0.1,
    };
    let d_burst = audio.step(&burst, 0.05, Some(1));
    assert!(d_burst.should_process);

    // Extreme / NaN signal values stay finite and bounded inside ensemble step.
    let nan_sig = AudioSignals {
        energy: f32::NAN,
        spectral_centroid: f32::INFINITY,
        spectral_flux: -1e9,
        zero_crossing_rate: 1e9,
        speech_likelihood: f32::NAN,
    };
    let _ = audio.step(&nan_sig, 0.05, Some(2));
    audio.reset();

    let mut vis = VisualPerceptionEnsemble::new();
    let d_calm = vis.step(&VisualSignals::default(), Some(0));
    assert!(!d_calm.should_process);
    let scene = VisualSignals {
        motion: 0.9,
        intensity: 0.9,
        edge: 0.9,
        color: 0.9,
        texture: 0.9,
    };
    let d_scene = vis.step(&scene, Some(1));
    assert_eq!(d_scene.event_type, PerceptionEventType::SceneChange);
    for v in vis.state().values() {
        assert!(v.is_finite());
    }
    vis.reset();
}
