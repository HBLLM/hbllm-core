"""Comprehensive tests for the 5 SNN-for-AGI tracks (Rust parity & HCIR integration)."""

from __future__ import annotations

import hbllm_compute
import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import SkillNode
from hbllm.hcir.grounding.features.feature_extractor import SNNPerceptualFeatureExtractor
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.planning.universal import GoalSpec, SymbolicObservation, UniversalSymbolicPlanner
from hbllm.hcir.snn.associative_index import SpikingAssociativeIndex, _python_sparse_wta_topk
from hbllm.hcir.snn.eligibility import SpikingEligibilityTracker, _python_eligibility_step
from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine
from hbllm.hcir.snn.reflex import SpikingReflexArc
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase


def test_track1_rust_snn_patch_and_continuous_parity() -> None:
    ext_rust = SNNPerceptualFeatureExtractor()
    ext_py = SNNPerceptualFeatureExtractor()

    patch = [[(r + c) % 4 for c in range(5)] for r in range(5)]
    delta = [[0.2 if (r == c) else 0.0 for c in range(5)] for r in range(5)]
    scalars = (0.4, 0.25, 0.7, 1.0, 0.3)

    # Run Python fallback explicitly by computing with module helper patched temporarily
    import hbllm.hcir.grounding.features.feature_extractor as fe_mod

    orig_patch_fn = fe_mod._RUST_SNN_PATCH_FORWARD
    orig_cont_fn = fe_mod._RUST_SNN_CONTINUOUS_ENCODE
    try:
        fe_mod._RUST_SNN_PATCH_FORWARD = None
        fe_mod._RUST_SNN_CONTINUOUS_ENCODE = None
        py_norm, py_v = ext_py._forward_snn(patch, delta, scalars, init_v=[0.1] * 8)
        py_c1 = ext_py.extract_continuous("sensor_x", [0.8, -0.4, 0.2, 0.9, -0.1, 0.5])
        py_c2 = ext_py.extract_continuous("sensor_x", [0.8, -0.4, 0.2, 0.9, -0.1, 0.5])
    finally:
        fe_mod._RUST_SNN_PATCH_FORWARD = orig_patch_fn
        fe_mod._RUST_SNN_CONTINUOUS_ENCODE = orig_cont_fn

    rust_norm, rust_v = ext_rust._forward_snn(patch, delta, scalars, init_v=[0.1] * 8)
    assert rust_norm == pytest.approx(py_norm, abs=1e-5)
    assert rust_v == pytest.approx(py_v, abs=1e-5)

    rust_c1 = ext_rust.extract_continuous("sensor_x", [0.8, -0.4, 0.2, 0.9, -0.1, 0.5])
    rust_c2 = ext_rust.extract_continuous("sensor_x", [0.8, -0.4, 0.2, 0.9, -0.1, 0.5])
    assert rust_c1 == pytest.approx(py_c1, abs=1e-5)
    assert rust_c2 == pytest.approx(py_c2, abs=1e-5)
    assert ext_rust._membrane_traces["sensor_x"] == pytest.approx(
        ext_py._membrane_traces["sensor_x"], abs=1e-5
    )


def test_track2_eligibility_rust_parity_and_delayed_causal_promotion() -> None:
    traces = [1.0, 0.4, 0.03]
    rust_out = hbllm_compute.snn_eligibility_step_simd(traces, 1.5, 3.0, [1], 0.8, 0.05)
    py_out = _python_eligibility_step(traces, 1.5, 3.0, [1], 0.8, 0.05)
    assert rust_out == pytest.approx(py_out, abs=1e-5)

    kb = TransitionKnowledgeBase()
    tracker = SpikingEligibilityTracker(tau_steps=3.0, prune_floor=0.05)

    # Two delayed episodes where press_switch is followed 2 steps later by door_open
    for ep in range(2):
        base = ep * 10
        tracker.record_action("press_switch", step=base + 1)
        tracker.record_action("wait", step=base + 2)
        cands = tracker.attribute_effect(
            "door_open",
            step=base + 3,
            min_trace=0.2,
            promote_coincidences=2,
            transition_kb=kb,
        )
        assert any(c.action_key == "press_switch" and c.lag_steps == 2 for c in cands)
        tracker.reset(retain_coincidences=True)

    rules = kb.query_causal_rules("press_switch")
    assert any(
        r.effect_signature == "door_open" and r.evidence == "snn_eligibility_trace" for r in rules
    )


def test_track3_engine_neuromodulation_closed_loop_and_planner_meta_control() -> None:
    services = KernelServices.create_default(workspace=HCIRWorkspaceState())
    services.neuromodulation = NeuromodulationEngine()
    engine = AutonomousEpistemicEngine(enable_logging=False, services=services)

    # Step 1 -> failure raises stress (lowers serotonin) and lowers dopamine
    obs0 = SymbolicObservation(
        facts={"pos": "a", "hazard": 1},
        available_actions=("go_safe", "go_risky"),
        goals=(GoalSpec(goal_id="g1", target_facts={"pos": "goal"}),),
        goal_distance=5.0,
    )
    engine.step(obs0)
    assert engine.last_action_id is not None

    obs_fail = SymbolicObservation(
        facts={"pos": "a", "hazard": 1},
        available_actions=("go_safe", "go_risky"),
        goals=(GoalSpec(goal_id="g1", target_facts={"pos": "goal"}),),
        goal_distance=5.0,
        metadata={"terminal": "failure"},
    )
    engine.assimilate_feedback(obs_fail, is_failure=True)
    assert services.neuromodulation.state.dopamine < 0.5
    assert services.neuromodulation.state.serotonin < 0.5
    assert services.neuromodulation.get_threshold_factor() > 1.0

    # Surprising novelty elevates norepinephrine -> attention factor > 1.0
    services.neuromodulation.signal_novelty(1.0)
    assert services.neuromodulation.get_attention_factor() > 1.0

    # Planner scoring reflects exploration modulation without crashing
    base_score = engine.planner._score_candidate_exploration(
        obs0, "go_safe", None, neuromod_explore=1.0
    )
    boosted_score = engine.planner._score_candidate_exploration(
        obs0, "go_safe", None, neuromod_explore=1.5
    )
    assert boosted_score >= base_score


def test_track4_spiking_reflex_arc_veto_habit_and_suppression() -> None:
    arc = SpikingReflexArc(habit_threshold=3)
    state_sig = b"room_alpha_state_01"

    # Fatal action is immediately vetoed by No-Go LIF neuron
    arc.observe_outcome(state_sig, "step_lava", is_failure=True)
    dec_veto = arc.evaluate(state_sig, ["step_safe", "step_lava"])
    assert "step_lava" in dec_veto.vetoed_actions
    assert dec_veto.habit_action is None

    # Three consecutive successes trigger Go System-1 habitual firing
    for _ in range(3):
        arc.observe_outcome(
            state_sig, "step_safe", params={"dir": "N"}, goal_sig="exit", is_success=True
        )
    dec_habit = arc.evaluate(state_sig, ["step_safe", "step_lava"], goal_sig="exit")
    assert dec_habit.habit_action == "step_safe"
    assert dec_habit.habit_params == {"dir": "N"}
    assert dec_habit.habit_confidence > 0.7

    # Surprise suppresses habit immediately back to System-2
    arc.observe_outcome(state_sig, "step_safe", goal_sig="exit", is_surprising=True)
    dec_suppressed = arc.evaluate(state_sig, ["step_safe", "step_lava"], goal_sig="exit")
    assert dec_suppressed.habit_action is None

    # End-to-end UniversalSymbolicPlanner returns snn_system1_reflex when habit forms
    planner = UniversalSymbolicPlanner()
    obs = SymbolicObservation(
        facts={"room": "alpha"},
        available_actions=("step_safe", "step_alt"),
        goals=(GoalSpec(goal_id="g_exit", target_facts={"done": True}),),
    )
    next_obs = SymbolicObservation(
        facts={"room": "alpha", "done": True},
        available_actions=("step_safe", "step_alt"),
        goals=(GoalSpec(goal_id="g_exit", target_facts={"done": True}),),
    )
    for _ in range(3):
        planner.record_transition(
            prev_facts=obs.facts,
            action_id="step_safe",
            params=None,
            curr_facts=next_obs.facts,
            goals=obs.goals,
            is_success=True,
        )
    plan_exec = planner.plan(obs)
    assert plan_exec is not None
    assert plan_exec.branch == "snn_system1_reflex"
    assert plan_exec.steps[0].action_id == "step_safe"


@pytest.mark.asyncio
async def test_track5_sparse_wta_associative_index_and_vm_call() -> None:
    q_toks = [11, 22, 33]
    offsets = [0, 3, 6, 8]
    toks = [11, 22, 33, 11, 44, 55, 99, 100]
    weights = [1.0] * len(toks)
    rust_hits = hbllm_compute.snn_sparse_wta_topk(q_toks, offsets, toks, weights, 5, 0.2, 0.05)
    py_hits = _python_sparse_wta_topk(q_toks, offsets, toks, weights, 5, 0.2, 0.05)
    assert len(rust_hits) == len(py_hits)
    for (ri, rs), (pi, ps) in zip(rust_hits, py_hits):
        assert ri == pi
        assert rs == pytest.approx(ps, abs=1e-5)

    # Index 500 SkillNodes in workspace and verify HCIRInterpreter CALL resolves target skill
    ws = HCIRWorkspaceState()
    skills: list[SkillNode] = []
    for i in range(500):
        post = (
            {"intent": "unlock_door", "target": "?obj"}
            if i == 377
            else {"intent": f"task_variant_{i}", "slot": f"slot_{i}"}
        )
        skills.append(
            SkillNode(
                id=f"skill_{i}",
                skill_name=f"skill_{i}",
                postcondition_pattern=post,
                success_rate=0.9 if i == 377 else 0.5,
                bytecode_stream=InstructionStream(
                    author="test",
                    instructions=[
                        Instruction(opcode=Opcode.RETURN, params={"yield": [f"done_{i}"]})
                    ],
                ).model_dump(),
            )
        )

    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=s.id, node_data=s.model_dump()
            )
            for s in skills
        ],
        author="test",
    )

    idx = SpikingAssociativeIndex()
    idx.build(skills)
    retrieved = idx.retrieve({"intent": "unlock_door", "target": "blue_door"}, top_k=10)
    assert any(nid == "skill_377" for nid, _ in retrieved)

    services = KernelServices.create_default(workspace=ws)
    interp = HCIRInterpreter(services=services, workspace=ws)
    call_stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(
                opcode=Opcode.CALL,
                params={"goal_pattern": {"intent": "unlock_door", "target": "blue_door"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )
    res = await interp.execute(call_stream)
    assert res.success is True
    expected_key = (id(ws), ws.tenant_id, ((id(ws), ws.current_version),))
    assert expected_key in interp._skill_assoc_index
    assert interp._skill_assoc_index[expected_key].size == 500


def test_spiking_reflex_arc_context_lifted_hazard_generalization() -> None:
    """Context-conditioned No-Go weights transfer across unseen states and clear when safe."""
    from hbllm.hcir.snn.reflex import SpikingReflexArc

    arc = SpikingReflexArc()
    hazard_ctx = frozenset({9})
    # Two repeated failures adjacent to feature 9 lift hazard onto context_features
    arc.observe_outcome(
        b"room_a",
        "step_north",
        context_features=hazard_ctx,
        is_failure=True,
    )
    arc.observe_outcome(
        b"room_b",
        "step_north",
        context_features=hazard_ctx,
        is_failure=True,
    )
    # In unseen room_c with superset adjacent features {3, 9}, step_north is lifted-vetoed
    decision = arc.evaluate(
        b"room_c",
        ["step_north", "step_east"],
        context_features=frozenset({3, 9}),
    )
    assert "step_north" in decision.vetoed_actions
    assert "step_east" not in decision.vetoed_actions
    assert "lifted_nogo:step_north" in (decision.firing_potentials or {})

    # Safe state-changing transitions decay and clear lifted hazard cleanly
    for _ in range(2):
        arc.observe_outcome(
            b"room_c",
            "step_north",
            context_features=hazard_ctx,
            is_failure=False,
            is_surprising=False,
        )
    decision_after = arc.evaluate(
        b"room_d",
        ["step_north", "step_east"],
        context_features=hazard_ctx,
    )
    assert "step_north" not in decision_after.vetoed_actions
