//! Wave 2 parity tests for `hbllm/hcir/snn/` (14 modules) on pure-Rust `hbllm_compute`.

use std::collections::BTreeMap;

use hbllm_compute::snn_core::{
    extract_audio_signals, IzhikevichConfig, IzhikevichNeuron, LayerProjection, LifConfig,
    LifNeuron, NeuromodulationEngine, NeuronLayer, PerceptionEventType, PerceptionGateDecision,
    PerceptionProcessingLevel, ReasoningNetwork, SpikeEvent, SpikingAccumulator, SpikingNetwork,
    SpikingReflexArc, StdpRule, SynapticConnection, VisualSignalExtractor,
};
use hbllm_compute::{
    snn_continuous_encode_core, snn_eligibility_step_core, snn_patch_forward_core,
    snn_sparse_wta_topk_core,
};

#[test]
fn w2_lif_monotonic_clock_refractory_decay_and_homeostasis() {
    assert!(LifConfig {
        threshold: 0.0,
        ..LifConfig::default()
    }
    .validate()
    .is_err());

    let mut acc = SpikingAccumulator::new(
        LifConfig {
            threshold: 1.0,
            decay_half_life: 1.0,
            refractory_period: 0.5,
            ..LifConfig::default()
        },
        "lif_0",
    )
    .unwrap();
    let s1 = acc.stimulate(0.6, 10.0).unwrap();
    assert!(!s1.fired);
    // Out-of-order earlier timestamp is ignored cleanly.
    let back = acc.stimulate(10.0, 9.5).unwrap();
    assert!(!back.fired && (back.timestamp - 10.0).abs() < 1e-12);
    // Pure projection after 1 half-life halves potential without mutation.
    assert!((acc.get_potential(11.0).unwrap() - 0.3).abs() < 1e-12);
    assert!((acc.neuron.v - 0.6).abs() < 1e-12);
    // Crossing threshold fires and starts refractory cooldown.
    let fire = acc.stimulate(0.8, 11.0).unwrap();
    assert!(fire.fired && fire.strength >= 1.0);
    let refr = acc.stimulate(2.0, 11.2).unwrap();
    assert!(!refr.fired);
    let after = acc.stimulate(1.2, 11.6).unwrap();
    assert!(after.fired);

    // Homeostatic plasticity raises threshold when firing continuously.
    let mut homeo = LifNeuron::new(
        LifConfig {
            threshold: 0.5,
            target_firing_rate: 0.1,
            adaptation_rate: 0.05,
            ..LifConfig::default()
        },
        "homeo",
    )
    .unwrap();
    for i in 0..60 {
        let _ = homeo.step(1.0, i as f64 * 0.01).unwrap();
    }
    assert!(homeo.effective_threshold() > 0.5);
}

#[test]
fn w2_izhikevich_presets_fire_and_reset() {
    let presets = [
        IzhikevichConfig::regular_spiking(),
        IzhikevichConfig::fast_spiking(),
        IzhikevichConfig::intrinsically_bursting(),
        IzhikevichConfig::chattering(),
        IzhikevichConfig::low_threshold_spiking(),
        IzhikevichConfig::resonator(),
        IzhikevichConfig::thalamo_cortical(),
    ];
    for (idx, cfg) in presets.into_iter().enumerate() {
        let mut n = IzhikevichNeuron::new(cfg.clone(), format!("iz_{idx}"));
        let mut spikes = 0usize;
        for step in 0..80 {
            if n.step(18.0, step as f64 * 0.001).fired {
                spikes += 1;
            }
        }
        assert!(spikes > 0, "preset {idx} failed to fire under drive");
        n.reset_state();
        assert!((n.v - cfg.c).abs() < 1e-12);
    }
}

#[test]
fn w2_stdp_neuromodulation_and_reflex_arc() {
    let rule = StdpRule {
        learning_rate: 0.1,
        time_constant: 0.5,
        w_min: 0.0,
        w_max: 2.0,
        pre_threshold: 0.1,
    };
    let mut conn = SynapticConnection::new("pre", "post", 0.5);
    // Non-finite inputs rejected (ADLI-021).
    assert_eq!(rule.update(&mut conn, true, true, f64::NAN, 1, 1.0), 0.0);
    assert_eq!(
        rule.update(&mut conn, true, true, 1.0, 1, f64::INFINITY),
        0.0
    );
    // Causal pre->post potentiates.
    let _ = rule.update(&mut conn, true, false, 1.0, 1, 1.0);
    let dp = rule.update(&mut conn, false, true, 1.1, 2, 1.0);
    assert!(dp > 0.0 && conn.weight > 0.5);
    // Anti-causal post->pre depresses.
    let mut conn2 = SynapticConnection::new("pre", "post", 0.5);
    let _ = rule.update(&mut conn2, false, true, 1.0, 1, 1.0);
    let dn = rule.update(&mut conn2, true, false, 1.1, 2, 1.0);
    assert!(dn < 0.0 && conn2.weight < 0.5);
    // Outside 5*tau window yields zero update.
    let mut conn3 = SynapticConnection::new("pre", "post", 0.5);
    let _ = rule.update(&mut conn3, true, false, 1.0, 1, 1.0);
    assert_eq!(rule.update(&mut conn3, false, true, 10.0, 2, 1.0), 0.0);

    // Neuromodulation factors + decay + sleep mode.
    let mut nm = NeuromodulationEngine::new(10.0, 0.0);
    assert!((nm.get_learning_rate_factor(0.0) - 1.25).abs() < 1e-12);
    nm.signal_reward(1.0, 0.0);
    assert!(nm.state.dopamine > 0.7);
    assert!(nm.get_exploration_rate(0.0) > 0.75);
    nm.signal_stress(1.0, 0.0);
    assert!(nm.get_threshold_factor(0.0) > 1.0);
    // After 1 half-life (10s), dopamine decays halfway back toward 0.5.
    let d_before = nm.state.dopamine;
    let _ = nm.get_learning_rate_factor(10.0);
    assert!((nm.state.dopamine - (0.5 + (d_before - 0.5) * 0.5)).abs() < 1e-9);
    nm.enter_sleep_mode(10.0);
    assert!(nm.get_consolidation_aggressiveness(10.0) > 1.5);
    assert!(nm.get_encoding_priority(10.0) < 0.4);
    nm.exit_sleep_mode(10.0);
    assert!((nm.state.dopamine - 0.5).abs() < 1e-12);

    // SpikingReflexArc: No-Go veto, Go habit after streak=3, surprise suppression.
    let mut arc = SpikingReflexArc::new(3, 64);
    arc.observe_outcome(b"s1", "bad", "g1", false, true, false);
    let d1 = arc.evaluate(b"s1", &["bad", "good"], "g1", 1.0);
    assert!(d1.vetoed_actions.contains("bad"));
    for _ in 0..3 {
        arc.observe_outcome(b"s1", "good", "g1", true, false, false);
    }
    let d2 = arc.evaluate(b"s1", &["bad", "good"], "g1", 1.0);
    assert_eq!(d2.habit_action.as_deref(), Some("good"));
    assert!(d2.habit_confidence > 0.7);
    arc.observe_outcome(b"s1", "good", "g1", false, false, true);
    assert!(arc
        .evaluate(b"s1", &["good"], "g1", 1.0)
        .habit_action
        .is_none());
    arc.reset(false);
    assert!(arc
        .evaluate(b"s1", &["bad"], "g1", 1.0)
        .vetoed_actions
        .is_empty());
}

#[test]
fn w2_network_projection_errors_and_reasoning_network() {
    let mut layer = NeuronLayer::new(
        "test",
        3,
        LifConfig {
            threshold: 0.3,
            ..LifConfig::default()
        },
    )
    .unwrap();
    assert!(layer.step(&[0.1, 0.2], 0.0).is_err());
    let spk = layer.step(&[0.5, 0.1, 0.8], 0.0).unwrap();
    assert!(spk[0].fired && !spk[1].fired && spk[2].fired);
    assert_eq!(layer.fired_count(), 2);
    assert_eq!(layer.get_spike_vector(), vec![true, false, true]);
    layer.reset();
    assert!(layer.get_spike_vector().is_empty());

    let mut proj = LayerProjection::new(
        "a",
        "b",
        1,
        1,
        Some(vec![vec![0.5]]),
        Some(StdpRule {
            learning_rate: 0.1,
            time_constant: 1.0,
            ..StdpRule::default()
        }),
    )
    .unwrap();
    let src = [SpikeEvent {
        fired: true,
        strength: 1.0,
        timestamp: 1.0,
    }];
    let tgt = [SpikeEvent {
        fired: true,
        strength: 1.0,
        timestamp: 1.1,
    }];
    assert!(proj.apply_stdp(&src, &tgt, 1.1, 1, 1.0) > 0);
    assert!((proj.get_weight_matrix()[0][0] - 0.5).abs() > 1e-6);

    let mut net = SpikingNetwork::new("test");
    net.add_layer(
        NeuronLayer::new(
            "input",
            3,
            LifConfig {
                threshold: 0.3,
                ..LifConfig::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    assert!(net
        .add_layer(NeuronLayer::new("input", 2, LifConfig::default()).unwrap())
        .is_err());
    assert!(net.connect("input", "missing", None, None).is_err());
    net.add_layer(
        NeuronLayer::new(
            "hidden",
            4,
            LifConfig {
                threshold: 0.5,
                ..LifConfig::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    net.add_layer(
        NeuronLayer::new(
            "output",
            2,
            LifConfig {
                threshold: 0.4,
                ..LifConfig::default()
            },
        )
        .unwrap(),
    )
    .unwrap();
    net.connect("input", "hidden", None, None).unwrap();
    net.connect("hidden", "output", None, None).unwrap();
    let order = net.layer_names();
    assert!(
        order.iter().position(|x| x == "input").unwrap()
            < order.iter().position(|x| x == "hidden").unwrap()
    );
    let res = net
        .step(
            &BTreeMap::from([("input".to_string(), vec![1.0, 1.0, 1.0])]),
            1.0,
            false,
            1.0,
        )
        .unwrap();
    assert_eq!(res["output"].len(), 2);
    assert_eq!(net.step_count, 1);

    // ReasoningNetwork scores strong short chain higher than weak long chain.
    let mut rn = ReasoningNetwork::new(3, Some(StdpRule::default()));
    let strong = rn.evaluate(0.95, 0.9, 0.9, 0.5, false, 10.0);
    let weak = rn.evaluate(0.1, 0.1, 0.1, 0.2, false, 20.0);
    assert!((0.0..=1.0).contains(&strong) && (0.0..=1.0).contains(&weak));
    assert!(strong >= weak, "expected strong={strong} >= weak={weak}");
}

#[test]
fn w2_perception_gate_audio_visual_signals_and_kernels() {
    let none = PerceptionGateDecision::from_spikes(&[], 0);
    assert!(!none.should_process && none.processing_level == PerceptionProcessingLevel::None);
    let hb = PerceptionGateDecision::heartbeat(1);
    assert!(hb.should_process && hb.event_type == PerceptionEventType::Heartbeat);
    let urgent = PerceptionGateDecision::from_spikes(
        &[
            (
                "novelty",
                SpikeEvent {
                    fired: true,
                    strength: 0.95,
                    timestamp: 1.0,
                },
            ),
            (
                "motion",
                SpikeEvent {
                    fired: true,
                    strength: 0.5,
                    timestamp: 1.0,
                },
            ),
            (
                "entity",
                SpikeEvent {
                    fired: true,
                    strength: 0.7,
                    timestamp: 1.0,
                },
            ),
        ],
        2,
    );
    assert_eq!(urgent.processing_level, PerceptionProcessingLevel::Urgent);
    assert_eq!(urgent.event_type, PerceptionEventType::NovelAppearance);

    // Audio signals: 1 kHz tone has strong speech-band likelihood; silence has zero.
    let (sil, _) = extract_audio_signals(&vec![0.0; 256], 16000, None);
    assert_eq!(sil.energy, 0.0);
    let tone_1khz: Vec<f32> = (0..256)
        .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin() * 0.5)
        .collect();
    let (sig1, spec1) = extract_audio_signals(&tone_1khz, 16000, None);
    assert!(sig1.energy > 0.5 && sig1.speech_likelihood > 0.5);
    let (sig2, _) = extract_audio_signals(&vec![0.0; 256], 16000, Some(&spec1));
    assert!(sig2.spectral_flux >= 0.0);

    // Visual signals: identical frames => 0 motion; changed frame => motion > 0.
    let mut ve = VisualSignalExtractor::new(2);
    let frame_a = vec![20u8; 16 * 16];
    let frame_b: Vec<u8> = (0..256)
        .map(|i| if i % 16 > 8 { 220 } else { 20 })
        .collect();
    let _ = ve.extract_gray(16, 16, &frame_a);
    assert_eq!(ve.extract_gray(16, 16, &frame_a).motion, 0.0);
    let moved = ve.extract_gray(16, 16, &frame_b);
    assert!(moved.motion > 0.1 && moved.edge > 0.0 && moved.texture > 0.0);

    // Verify existing kernels alongside snn_core.
    let e = snn_eligibility_step_core(vec![0.5, 0.01], 0.1, 1.0, &[1], 1.0, 0.05).unwrap();
    assert!(e[0] > 0.4 && e[1] >= 0.99);
    let wta = snn_sparse_wta_topk_core(&[1, 2], &[0, 2, 4], &[1, 2, 3, 4], &[1.0; 4], 5, 0.1, 0.05)
        .unwrap();
    assert_eq!(wta[0].0, 0);
    let (pf, _) = snn_patch_forward_core(
        &[0u8; 25],
        &[0.1f32; 25],
        &[0.5f32, -0.5],
        &vec![0.01f32; 2 * 100],
        &[0.01f32; 2 * 25],
        &[0.1f32; 2 * 2],
        &[0.0, 0.1],
        None,
        0.65,
        4,
        0.85,
    )
    .unwrap();
    assert_eq!(pf.len(), 2);
    let (cf, _) =
        snn_continuous_encode_core(&[0.5, -0.5], &[0.2; 4], &[0.0, 0.1], None, 0.65, 4, 0.85)
            .unwrap();
    assert_eq!(cf.len(), 2);
}
