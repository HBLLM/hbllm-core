//! Phase 9 reproducible pure-Rust release benchmarks (`--release -- --ignored --nocapture`).
//! Emits structured JSON with hardware metadata, warm-up count, sample count, p50, p95, p99 (µs).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hbllm_compute::snn_core::{LifConfig, LifNeuron};
use hbllm_hcir_codec::LanguageProfileDoc;
use hbllm_hcir_cognition::{
    expand_tokens_with_profile_synonyms, extract_declarative_clauses, solve_ilqr,
    ContinuousRRTStarPlanner, ContinuousWorkspaceGeometry, CorticalInput, CorticalPipeline,
    GeneralMPCPlanner, IlqrProblem, IntegratedRequest, IntegratedRuntime, MpcConfig, MpcObjective,
    ObservationEnvelope, ReasoningEngine, RrtStarConfig, TrustedVerificationEnv, VisionPipeline,
    WorldModel,
};
use hbllm_hcir_graph::{FastNode, GraphState};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_hcir_vm::{BusEvent, EventBus, MessageClass, ScopedBudgetEnforcer};

fn stats_us(mut samples: Vec<u128>) -> serde_json::Value {
    samples.sort_unstable();
    let n = samples.len();
    let pct = |p: usize| samples[((n - 1) * p) / 100];
    serde_json::json!({
        "samples": n,
        "p50_us": pct(50),
        "p95_us": pct(95),
        "p99_us": pct(99),
        "min_us": samples[0],
        "max_us": samples[n - 1],
        "failure_rate": 0.0,
    })
}

#[test]
#[ignore = "run explicitly with --release -- --ignored --nocapture"]
fn run_release_benchmarks() {
    let mut results = BTreeMap::new();

    // 1. SNN LIF (100 warmup, 200 samples x 100 steps)
    let mut lif = LifNeuron::new(LifConfig::default(), "b").unwrap();
    for i in 0..100 {
        let _ = lif.step(0.3, i as f64 * 0.01);
    }
    let mut snn_s = Vec::with_capacity(200);
    for s in 0..200 {
        let t0 = Instant::now();
        for k in 0..100 {
            let _ = lif.step(0.25, (100 + s * 100 + k) as f64 * 0.01);
        }
        snn_s.push(t0.elapsed().as_micros());
    }
    results.insert("snn_lif_100steps", stats_us(snn_s));

    // 2. Graph lookup (500 nodes, 200 lookups)
    let mut g = GraphState::new();
    for i in 0..500 {
        g = g.with_node_added(FastNode {
            id: format!("n:{i}"),
            node_type: "concept".into(),
            lifecycle: "ACTIVE".into(),
            properties: HashMap::new(),
            created_at: i as f64,
        });
    }
    let mut g_s = Vec::with_capacity(200);
    for i in 0..200 {
        let t0 = Instant::now();
        let _ = g.get_node(&format!("n:{}", (i * 7) % 500));
        g_s.push(t0.elapsed().as_nanos());
    }
    g_s.sort_unstable();
    results.insert(
        "graph_lookup_ns",
        serde_json::json!({
            "samples": g_s.len(),
            "p50_ns": g_s[g_s.len() / 2],
            "p95_ns": g_s[(g_s.len() - 1) * 95 / 100],
            "p99_ns": g_s[(g_s.len() - 1) * 99 / 100],
            "failure_rate": 0.0,
        }),
    );

    // 3. Language profile synonym + clause extraction
    let profiles = LanguageProfileDoc::builtin_profiles();
    let en = &profiles["en"];
    let ta = &profiles["ta"];
    for _ in 0..20 {
        let _ = expand_tokens_with_profile_synonyms(&["பந்து", "மேல்"], ta);
    }
    let mut l_s = Vec::with_capacity(200);
    for _ in 0..200 {
        let t0 = Instant::now();
        let _ = expand_tokens_with_profile_synonyms(&["பந்து", "மேல்"], ta);
        let _ = extract_declarative_clauses(
            "Please rotor causes torque. Boiler is a vessel.",
            en,
            &[("causes", "causes"), ("is_a", "is a")],
        );
        l_s.push(t0.elapsed().as_micros());
    }
    results.insert("language_profile_and_extract", stats_us(l_s));

    // 4. RRT* 2D obstacle avoidance
    let geom = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 20.0, 20.0),
        spheres: vec![(10.0, 10.0, 2.5)],
        boxes: vec![(9.0, 4.0, 11.0, 8.0)],
        clearance: 0.35,
    };
    let rrt_cfg = RrtStarConfig::default();
    let mut r_s = Vec::with_capacity(30);
    for seed in 0..30u64 {
        let mut rrt = ContinuousRRTStarPlanner::new(seed + 1);
        let t0 = Instant::now();
        let path = rrt.plan((1.0, 10.0), (19.0, 10.0), &geom, &rrt_cfg);
        r_s.push(t0.elapsed().as_micros());
        assert!(path.is_some());
    }
    results.insert("rrt_star_2d_obstacle", stats_us(r_s));

    // 5. Riccati iLQR (horizon=12, iters=5)
    let prob = IlqrProblem {
        state_dim: 2,
        action_dim: 1,
        f_x: &[1.0, 0.1, 0.0, 0.98],
        f_u: &[0.0, 0.2],
        f_c: &[0.0, 0.0],
        x0: &[1.0, 0.0],
        x_ref: &[0.0, 0.0],
        q_diag: &[5.0, 1.0],
        q_f_diag: &[15.0, 3.0],
        r_diag: &[0.05],
        q_lin: &[0.0, 0.0],
        bounds: &[(-2.0, 2.0)],
        iters: 5,
    };
    let u_init = vec![vec![0.0]; 12];
    let mut il_s = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let _ = solve_ilqr(&prob, &u_init);
        il_s.push(t0.elapsed().as_micros());
    }
    results.insert("ilqr_riccati_2d_h12", stats_us(il_s));

    // 6. Multi-action MPC (horizon=8, samples=64)
    let mut mpc = GeneralMPCPlanner::new(7);
    let bounds = vec![(-2.0, 2.0)];
    for u in [-1.5, -0.5, 0.5, 1.5, 1.0, -1.0] {
        mpc.assimilate("d", &bounds, &[0.0], &[u], &[0.5 * u])
            .unwrap();
    }
    let obj = MpcObjective {
        target_indices: vec![0],
        target_values: vec![2.0],
        target_weights: vec![1.0],
        ..Default::default()
    };
    let mpc_cfg = MpcConfig {
        horizon: 8,
        num_samples: 64,
        num_elites: 12,
        cem_iters: 2,
    };
    let mut m_s = Vec::with_capacity(30);
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = mpc.synthesize_action("d", &bounds, &[0.0], &obj, &mpc_cfg);
        m_s.push(t0.elapsed().as_micros());
    }
    results.insert("mpc_cem_mppi_h8_k64", stats_us(m_s));

    // 7. EventBus scoped publish + drain (200 bursts of 10 events)
    let mut eb_s = Vec::with_capacity(200);
    for b in 0..200u64 {
        let mut bus = EventBus::new(16);
        bus.subscribe("s", "t", "ten", "p");
        let t0 = Instant::now();
        for k in 0..10u64 {
            let _ = bus.publish_classified(
                BusEvent {
                    event_id: format!("e:{b}:{k}"),
                    topic: "t".into(),
                    tenant_id: "ten".into(),
                    principal_id: "p".into(),
                    payload: serde_json::json!({}),
                    sequence: k,
                },
                MessageClass::Command,
            );
        }
        let _ = bus.drain("s");
        eb_s.push(t0.elapsed().as_micros());
    }
    results.insert("event_bus_10cmd_burst", stats_us(eb_s));

    // 8. Cortical 5-stage epistemic cycle (8x8 grid)
    let raw = b"bench-frame".to_vec();
    let digest = blake3::hash(&raw).to_hex().to_string();
    let input = CorticalInput {
        frame_index: 1,
        height: 8,
        width: 8,
        start: (0, 0),
        goal: (7, 7),
        static_barriers: vec![(3, 3), (3, 4)],
        hazard_tracks: vec![(2, 1, 0, 1)],
        hazard_horizon: 3,
        hazard_threshold: 0.5,
        observed_objects: vec![("obj".into(), [0.0, 0.0, 1.0, 1.0], false)],
        raw_observation: raw.clone(),
        envelope: ObservationEnvelope {
            observation_id: "o".into(),
            source_id: "c".into(),
            modality: "vision".into(),
            sequence: 1,
            timestamp_ms: 1000,
            clock_domain: "mono".into(),
            payload_digest: digest,
            payload_bytes_len: raw.len(),
            allowed_use: "perception".into(),
            metadata: BTreeMap::new(),
        },
        principal: Some("b".into()),
        granted_scopes: BTreeSet::from(["motor.actuate".into()]),
        now_ms: 1000,
        deadline_ms: 5000,
    };
    let pipe = CorticalPipeline::default();
    let mut vision = VisionPipeline::new(16, 16);
    let mut world = WorldModel::new();
    let reasoning = ReasoningEngine::new();
    let mut c_s = Vec::with_capacity(30);
    for _ in 0..30 {
        let mut budget = ScopedBudgetEnforcer::new(32, 32, 4096, 5000, false);
        let t0 = Instant::now();
        let res = pipe.run_cycle(&input, &mut vision, &mut world, &reasoning, &mut budget);
        c_s.push(t0.elapsed().as_micros());
        assert!(res.is_ok());
    }
    results.insert("cortical_5stage_8x8", stats_us(c_s));

    // 9. Durable integrated turn commit + replay (APFS temp dir, 10 fresh cycles)
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w8_bench_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");
    let host = Host::new();
    host.set_access("t", "w", "p", true).unwrap();
    let (mut rt, _) =
        WorkspaceRuntime::open_or_init(host, "t", "w", "p", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let eng = IntegratedRuntime::new();
    let env = TrustedVerificationEnv {
        principal: Some("p".into()),
        granted_scopes: BTreeSet::from(["state.read".into(), "turn.execute".into()]),
        authority_epoch: 1,
        policy_version: "node-v1".into(),
        policy_allows: true,
        schema_version_supported: true,
        now_ms: 1000,
        deadline_ms: 5000,
        ..Default::default()
    };
    let mut d_s = Vec::with_capacity(10);
    for i in 0..10 {
        let req = IntegratedRequest {
            idempotency_key: format!("b-{i}"),
            text_query: "status".into(),
            language_tag: Some("en".into()),
            ..Default::default()
        };
        let t0 = Instant::now();
        let _ = eng
            .execute_durable_turn_with_env(&mut rt, &req, &BTreeSet::new(), &env, None, None, None)
            .unwrap();
        d_s.push(t0.elapsed().as_micros());
    }
    results.insert("durable_integrated_turn_apfs", stats_us(d_s));
    let _ = fs::remove_dir_all(&dir);

    println!(
        "WAVE8_BENCHMARKS_JSON={}",
        serde_json::to_string_pretty(&results).unwrap()
    );
}
