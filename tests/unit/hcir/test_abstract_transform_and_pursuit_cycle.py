"""Unit tests for AbstractTransformPlanner, pursuit oscillation breaking, & class pruning."""

from __future__ import annotations

from hbllm.hcir.planning.abstract_transform_planner import AbstractTransformPlanner
from hbllm.hcir.planning.universal import (
    ActionSchema,
    GoalSpec,
    SymbolicObservation,
    TransitionEdge,
    UniversalSymbolicPlanner,
    canonical_param_key,
    canonical_state_signature,
)


def test_abstract_transform_planner_goal_descent_and_recovery() -> None:
    """Verify multi-step goal-distance descent and shortest-path recovery from regressions."""
    tp = AbstractTransformPlanner()
    s0 = b"state_0"
    s1 = b"state_1"  # better: d=2
    s2 = b"state_2"  # worse exploratory branch from s1: d=5
    s3 = b"state_3"  # solved from s1: d=0

    tgraph: dict[bytes, dict[tuple[str | int, str], TransitionEdge]] = {
        s0: {
            ("a1", ""): TransitionEdge(
                next_sig=s1, changed_count=1, is_failure=False, is_success=False
            )
        },
        s1: {
            ("a_bad", ""): TransitionEdge(
                next_sig=s2, changed_count=1, is_failure=False, is_success=False
            ),
            ("a_good", ""): TransitionEdge(
                next_sig=s3, changed_count=1, is_failure=False, is_success=False
            ),
        },
        s2: {
            ("a_undo", ""): TransitionEdge(
                next_sig=s1, changed_count=1, is_failure=False, is_success=False
            )
        },
    }
    preg: dict[str, dict[str, int] | None] = {"": None}

    tp.record_transition(
        prev_sig=s0, action_id="a1", param_key="", curr_sig=s1, prev_gdist=4.0, curr_gdist=2.0
    )
    tp.record_transition(
        prev_sig=s1,
        action_id="a_bad",
        param_key="",
        curr_sig=s2,
        prev_gdist=2.0,
        curr_gdist=5.0,
    )

    # Regressed at s2 (d=5.0 vs best d=2.0 at s1): recover via a_undo -> s1
    rec_path = tp.plan_goal_descent(
        start_sig=s2,
        curr_gdist=5.0,
        transition_graph=tgraph,
        state_visit_counts={s0: 1, s1: 1, s2: 1},
        param_registry=preg,
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
    )
    assert rec_path is not None
    assert rec_path[0][0] == "a_undo"

    # Multi-hop descent from s0 reaches s1 (d=2 < d=4) or s3 (d=0)
    tp.record_transition(
        prev_sig=s1,
        action_id="a_good",
        param_key="",
        curr_sig=s3,
        prev_gdist=2.0,
        curr_gdist=0.0,
    )
    desc = tp.plan_goal_descent(
        start_sig=s0,
        curr_gdist=4.0,
        transition_graph=tgraph,
        state_visit_counts={s0: 1},
        param_registry=preg,
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
    )
    assert desc is not None
    assert [step[0] for step in desc] in (["a1"], ["a1", "a_good"])


def test_pursuit_cycle_breaker_escapes_two_state_oscillation() -> None:
    """Verify _plan_entity_pursuit refuses to return a 2-state ping-pong step."""
    planner = UniversalSymbolicPlanner()
    planner._motion_vectors[(1, "")] = (-1, 0)
    planner._motion_vectors[(2, "")] = (1, 0)
    planner._motion_vectors[(3, "")] = (0, -1)
    planner._motion_vectors[(4, "")] = (0, 1)

    facts_a = {"state_hex": "aaa", "ego_r": 4, "ego_c": 4}
    facts_b = {"state_hex": "bbb", "ego_r": 3, "ego_c": 4}
    sig_a = canonical_state_signature(facts_a)
    sig_b = canonical_state_signature(facts_b)

    # Populate oscillating transition & trajectory A <-> B under action 1 and 2
    planner.transition_graph[sig_a] = {
        (1, ""): TransitionEdge(
            next_sig=sig_b, changed_count=1, is_failure=False, is_success=False
        ),
    }
    planner.transition_graph[sig_b] = {
        (2, ""): TransitionEdge(
            next_sig=sig_a, changed_count=1, is_failure=False, is_success=False
        ),
    }
    planner._state_visit_counts[sig_a] = 3
    planner._state_visit_counts[sig_b] = 3
    for _ in range(3):
        planner.episode_trajectory.append((sig_a, 1, "", sig_b, 1, 2.0, facts_a))
        planner.episode_trajectory.append((sig_b, 2, "", sig_a, 1, 2.0, facts_b))

    # Moving fake entity above triggers spacetime pursuit toward north (action 1 -> sig_b),
    # which reverses sig_b -> sig_a and must be rejected as oscillating!
    pg = {
        "shape": (10, 10),
        "ego": (4, 4),
        "mover_feat": 2,
        "barriers": [],
        "entities": [
            {
                "feat": 5,
                "pos": (1, 4),
                "cells": [(1, 4)],
                "size": 1,
                "reachable": True,
                "geo_dist": 3,
            }
        ],
    }
    obs = SymbolicObservation(
        facts=facts_a,
        available_actions=(1, 2, 3, 4),
        state_signature=sig_a,
        metadata={"perceptual_graph": pg},
    )
    planner._entity_tracker.observe(
        {
            "shape": (10, 10),
            "ego": (5, 4),
            "entities": [{"feat": 5, "pos": (1, 5), "cells": [(1, 5)], "size": 1}],
        },
        ego_pos=(5.0, 4.0),
    )
    planner._entity_tracker.observe(pg, ego_pos=(4.0, 4.0))

    res = planner.plan(obs, execute_in_vm=False)
    # Must NOT get stuck taking the already-looped (action=1) spacetime step if untried moves exist
    assert res is not None
    assert res.steps[0].action_id in (3, 4) or res.branch != "spacetime_pursuit"


def test_lifted_class_pruning_and_affordance_priority() -> None:
    """Inert lifted classes rank below positive-affordance & high-prior click candidates."""
    planner = UniversalSymbolicPlanner()
    dead_prm = {"a": 2, "b": 2}
    prod_prm = {"a": 20, "b": 20}
    mm_prm = {"a": 24, "b": 24}

    dead_attr = {"feat": 9, "size_b": 2, "count_b": "many", "interior": True}
    prod_attr = {
        "feat": 4,
        "size_b": 1,
        "count_b": "many",
        "interior": True,
        "control_group": "grp_active",
        "affordance_prior": 0.55,
    }
    mm_attr = {
        "feat": 3,
        "size_b": 1,
        "count_b": "pair",
        "interior": True,
        "control_group": "grp_active",
        "affordance_prior": 1.40,
    }

    b_attrs = {
        canonical_param_key(dead_prm): dead_attr,
        canonical_param_key(prod_prm): prod_attr,
        canonical_param_key(mm_prm): mm_attr,
    }
    obs = SymbolicObservation(
        facts={"state_hex": "s0", "delta_count": 4},
        available_actions=(ActionSchema(action_id="interact", name="INTERACT"),),
        candidate_bindings=(("interact", dead_prm), ("interact", prod_prm), ("interact", mm_prm)),
        goals=(GoalSpec(goal_id="target_alignment", target_facts={"delta_count": 0}),),
        goal_distance=4.0,
        metadata={"binding_attributes": b_attrs},
    )
    # Record 3 zero-effect misses on dead_attr signature
    sig_dead = canonical_state_signature(dead_attr)
    planner._lifted_class_stats[("interact", sig_dead)] = [3.0, 0.0, 0.0]

    s_dead = planner._score_candidate_exploration(obs, "interact", dead_prm)
    s_prod = planner._score_candidate_exploration(obs, "interact", prod_prm)
    s_mm = planner._score_candidate_exploration(obs, "interact", mm_prm)
    assert s_dead < s_prod < s_mm


def test_exogenous_drift_and_resource_replenishment() -> None:
    """Monotonic action-invariant timer/energy drift is separated and replenishment boosted."""
    planner = UniversalSymbolicPlanner()
    acts = ["step_a", "step_b", "recharge"]
    # 3 consecutive steps across 2 distinct actions decrement timer without controllable change
    for i, aid in enumerate(acts[:2] + acts[:1]):
        rec = planner.record_transition(
            prev_facts={"state_hex": f"h{i}", "battery": 10 - i, "door_open": False},
            action_id=aid,
            params=None,
            curr_facts={"state_hex": f"h{i + 1}", "battery": 9 - i, "door_open": False},
            goals=(),
        )
        assert rec is not None

    assert planner._causal_affordance.is_exogenous_key("battery")
    # Next drift-only transition has changed_count == 0
    s_cur = {"state_hex": "h3", "battery": 7, "door_open": False}
    s_nxt = {"state_hex": "h4", "battery": 6, "door_open": False}
    planner.record_transition(prev_facts=s_cur, action_id="step_b", params=None, curr_facts=s_nxt)
    edge = planner.transition_graph[canonical_state_signature(s_cur)][("step_b", "")]
    assert edge.changed_count == 0

    # Recharge at adjacent station increases depleting exogenous key -> recorded as replenisher
    planner.record_transition(
        prev_facts={"state_hex": "h4", "battery": 6, "nbr_station": 9},
        action_id="recharge",
        params=None,
        curr_facts={"state_hex": "h5", "battery": 10, "nbr_station": 9},
    )
    # When battery < 35% of peak (3 < 3.5) near station, replenish_bonus boosts 'recharge'
    low_facts = {"state_hex": "h6", "battery": 3, "nbr_station": 9}
    assert planner._causal_affordance.replenish_bonus("recharge", low_facts) > 0.0

    # Controllable scalar advancing under a single repeated action or pausing on others is NOT exogenous
    for step_i in range(5):
        planner.record_transition(
            prev_facts={
                "state_hex": f"m{step_i}",
                "agent_x": float(step_i),
                "progress_val": step_i,
            },
            action_id="move_east",
            params=None,
            curr_facts={
                "state_hex": f"m{step_i + 1}",
                "agent_x": float(step_i + 1),
                "progress_val": step_i + 1,
            },
        )
    planner.record_transition(
        prev_facts={"state_hex": "m5", "agent_x": 5.0, "progress_val": 5},
        action_id="wait",
        params=None,
        curr_facts={"state_hex": "m5", "agent_x": 5.0, "progress_val": 5},
    )
    assert not planner._causal_affordance.is_exogenous_key("agent_x")
    assert not planner._causal_affordance.is_exogenous_key("progress_val")


def test_control_group_epistemic_override_and_context_precondition() -> None:
    """Read-only control groups lose untrusted priors; novel contexts waive global inertness."""
    planner = UniversalSymbolicPlanner()
    ro_prm = {"slot": 1}
    act_prm = {"slot": 2}
    meta = {
        "binding_attributes": {
            canonical_param_key(ro_prm): {
                "feat": 3,
                "control_group": "display_panel",
                "affordance_prior": 1.25,
            },
            canonical_param_key(act_prm): {
                "feat": 3,
                "control_group": "control_panel",
                "affordance_prior": 0.40,
            },
        }
    }
    # 2 clicks in display_panel yield zero mutations -> read-only override suppresses prior
    for _ in range(2):
        planner.record_transition(
            prev_facts={"state_hex": "s0"},
            action_id="select",
            params=ro_prm,
            curr_facts={"state_hex": "s0"},
            prev_metadata=meta,
        )
    obs = SymbolicObservation(
        facts={"state_hex": "s0"},
        available_actions=("select",),
        candidate_bindings=(("select", ro_prm), ("select", act_prm)),
        metadata=meta,
    )
    sc_ro = planner._score_candidate_exploration(obs, "select", ro_prm)
    sc_act = planner._score_candidate_exploration(obs, "select", act_prm)
    assert sc_ro < sc_act

    # Non-parametric action 'toggle' fails in context A (nbr_u=0), then succeeds when adjacent in context B (nbr_u=5)
    planner.record_transition(
        prev_facts={"state_hex": "ca", "nbr_u": 0},
        action_id="toggle",
        params=None,
        curr_facts={"state_hex": "ca", "nbr_u": 0},
    )
    bonus_ctx_a, waive_a = planner._causal_affordance.context_precondition_adjustment(
        "toggle", {"nbr_u": 0}, 1, 0
    )
    bonus_ctx_b, waive_b = planner._causal_affordance.context_precondition_adjustment(
        "toggle", {"nbr_u": 5}, 1, 0
    )
    assert bonus_ctx_a < 0.0 and not waive_a
    assert bonus_ctx_b > 0.0 and waive_b


def test_counterfactual_var_model_escapes_local_minimum() -> None:
    """Empirical variable-delta forward model solves coupled toggles needing temporary regression."""
    tp = AbstractTransformPlanner()
    target = {"v0": 1, "v1": 1, "v2": 1}
    p0 = {"id": 0}
    p1 = {"id": 1}
    k0 = canonical_param_key(p0)
    k1 = canonical_param_key(p1)

    # Op0 flips {v0, v1} (0<->1); Op1 flips {v1, v2} (0<->1)
    # Observe Op0 forward & backward, and Op1 forward & backward across training transitions
    tp.observe_var_transition({"v0": 0, "v1": 0, "v2": 0}, "act", k0, {"v0": 1, "v1": 1, "v2": 0})
    tp.observe_var_transition({"v0": 1, "v1": 1, "v2": 0}, "act", k0, {"v0": 0, "v1": 0, "v2": 0})
    tp.observe_var_transition({"v0": 0, "v1": 0, "v2": 0}, "act", k1, {"v0": 0, "v1": 1, "v2": 1})
    tp.observe_var_transition({"v0": 0, "v1": 1, "v2": 1}, "act", k1, {"v0": 0, "v1": 0, "v2": 0})
    tp.observe_var_transition({"v0": 1, "v1": 1, "v2": 0}, "act", k1, {"v0": 1, "v1": 0, "v2": 1})
    tp.observe_var_transition({"v0": 1, "v1": 0, "v2": 1}, "act", k1, {"v0": 1, "v1": 1, "v2": 0})

    # Start at {v0: 0, v1: 1, v2: 0} (d=2): any single op stays at d=2 or worsens!
    # Exact 2-step sequence [Op0 -> {1,0,0} (d=2), Op1 -> {1,1,1} (d=0)] solves it!
    plan = tp.plan_counterfactual_var_descent(
        curr_vars={"v0": 0, "v1": 1, "v2": 0},
        target_vars=target,
        available_candidates=[("act", p0), ("act", p1)],
        param_key_fn=canonical_param_key,
        start_sig=b"cur",
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
    )
    assert plan is not None
    assert len(plan) == 2
    assert [step[1] for step in plan] == [p0, p1]


def test_outcome_driven_terminal_goal_induction() -> None:
    """Winning without explicit goals induces a transferable GoalSpec for subsequent episodes."""
    planner = UniversalSymbolicPlanner()
    planner.record_transition(
        prev_facts={"state_hex": "w0", "unpaired_count": 1, "beacon_locked": False},
        action_id="align",
        params=None,
        curr_facts={"state_hex": "w1", "unpaired_count": 0, "beacon_locked": True},
        goals=(),
        is_success=True,
    )
    goal, dist = planner._causal_affordance.synthesize_induced_goal(
        {"state_hex": "next", "unpaired_count": 2, "beacon_locked": False}
    )
    assert goal is not None
    assert goal.goal_id == "induced_terminal_goal"
    assert goal.target_facts["unpaired_count"] == 0
    assert dist == 3.0


def test_lifted_relational_operator_generalizes_to_unseen_actuators() -> None:
    """Probing 2 actuators lifts relative stencil law to solve an untouched 3rd actuator."""
    tp = AbstractTransformPlanner()
    base_vars = {f"v_{r}_{c}": 0 for r in range(3) for c in range(3)}

    def _toggle_plus(state: dict[str, int], ar: int, ac: int) -> dict[str, int]:
        nxt = dict(state)
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            k = f"v_{ar + dr}_{ac + dc}"
            if k in nxt:
                nxt[k] = 1 - nxt[k]
        return nxt

    p_a = {"slot": 0}
    p_b = {"slot": 1}
    p_unseen = {"slot": 2}
    # Observe only (1, 1) and (0, 0) in shared control_group 'switch_bank'
    s1 = _toggle_plus(base_vars, 1, 1)
    tp.observe_var_transition(
        base_vars,
        "press",
        canonical_param_key(p_a),
        s1,
        control_group="switch_bank",
        var_anchor="v_1_1",
    )
    s2 = _toggle_plus(s1, 0, 0)
    tp.observe_var_transition(
        s1,
        "press",
        canonical_param_key(p_b),
        s2,
        control_group="switch_bank",
        var_anchor="v_0_0",
    )

    # Now ask planner to reach target obtained by pressing UNTOUCHED actuator at (2, 2)
    target = _toggle_plus(base_vars, 2, 2)
    b_attrs = {
        canonical_param_key(p_a): {"control_group": "switch_bank", "var_anchor": "v_1_1"},
        canonical_param_key(p_b): {"control_group": "switch_bank", "var_anchor": "v_0_0"},
        canonical_param_key(p_unseen): {"control_group": "switch_bank", "var_anchor": "v_2_2"},
    }
    plan = tp.plan_counterfactual_var_descent(
        curr_vars=base_vars,
        target_vars=target,
        available_candidates=[("press", p_a), ("press", p_b), ("press", p_unseen)],
        param_key_fn=canonical_param_key,
        start_sig=b"rel_s0",
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
        binding_attributes=b_attrs,
    )
    assert plan is not None
    assert len(plan) == 1
    assert plan[0][1] == p_unseen


def test_resource_replenish_subgoal_and_precondition_chaining() -> None:
    """Depleting resource triggers replenish subgoal; proven precondition triggers chained action."""
    planner = UniversalSymbolicPlanner()
    ca = planner._causal_affordance
    for i, aid in enumerate(("move_a", "move_b", "move_a")):
        ca.observe_fact_drift(
            prev_facts={"energy": 10 - i, "ego_r": 2, "ego_c": 2},
            action_id=aid,
            param_key="",
            curr_facts={"energy": 9 - i, "ego_r": 2, "ego_c": 3},
        )
    # Replenish at station feature 7 / pos (4, 4)
    ca.observe_fact_drift(
        prev_facts={"energy": 7, "ego_r": 4, "ego_c": 4, "nbr_u": 7},
        action_id="charge",
        param_key="",
        curr_facts={"energy": 10, "ego_r": 4, "ego_c": 4, "nbr_u": 7},
    )
    needed, feats, positions = ca.should_seek_replenish({"energy": 3})
    assert needed is True
    assert 7 in feats and (4, 4) in positions

    # Action 'activate' fails in open context (nbr_u=0), succeeds when adjacent to feature 6
    ca.observe_context_outcome("activate", {"nbr_u": 0}, mutated=False)
    ca.observe_context_outcome("activate", {"nbr_u": 6}, mutated=True)
    assert 6 in ca.get_precondition_target_features({"activate"})
    assert ca.get_precondition_ready_action({"activate"}, {"nbr_u": 6}, {}) == "activate"


def test_global_set_dynamics_non_ego_navigation() -> None:
    """GlobalSetDynamicsModel learns collective multi-entity shifts without an ego anchor."""
    planner = UniversalSymbolicPlanner()
    gd = planner._global_dynamics

    def _pg(pts: list[tuple[int, int, int]]) -> dict[str, object]:
        return {
            "shape": (8, 8),
            "ego": None,
            "barriers": [],
            "entities": [{"feat": f, "pos": (r, c)} for f, r, c in pts],
        }

    # Observe two distinct global shift actions ('shift_down' -> (+1,0), 'shift_right' -> (0,+1))
    s0 = _pg([(3, 2, 2), (4, 3, 4)])
    s1 = _pg([(3, 3, 2), (4, 4, 4)])
    s2 = _pg([(3, 4, 2), (4, 5, 4)])
    s3 = _pg([(3, 4, 3), (4, 5, 5)])
    s4 = _pg([(3, 4, 4), (4, 5, 6)])
    gd.observe_transition(s0, "shift_down", s1)
    gd.observe_transition(s1, "shift_down", s2)
    gd.observe_transition(s2, "shift_right", s3)
    gd.observe_transition(s3, "shift_right", s4)

    plan = gd.plan_non_ego_action(
        pg=s4,
        avail_ids=("shift_down", "shift_right"),
        is_blocked_fn=lambda _: False,
        goal_target_positions=[(6, 6)],
    )
    assert plan is not None
    assert plan[0][0] == "shift_down"


def test_rust_python_counterfactual_search_parity_and_cache() -> None:
    """Native Rust counterfactual search matches pure-Python fallback and populates search cache."""
    tp = AbstractTransformPlanner()
    target = {"v0": 1, "v1": 1, "v2": 1}
    p0, p1 = {"id": 0}, {"id": 1}
    k0, k1 = canonical_param_key(p0), canonical_param_key(p1)

    tp.observe_var_transition({"v0": 0, "v1": 0, "v2": 0}, "act", k0, {"v0": 1, "v1": 1, "v2": 0})
    tp.observe_var_transition({"v0": 1, "v1": 1, "v2": 0}, "act", k0, {"v0": 0, "v1": 0, "v2": 0})
    tp.observe_var_transition({"v0": 0, "v1": 0, "v2": 0}, "act", k1, {"v0": 0, "v1": 1, "v2": 1})
    tp.observe_var_transition({"v0": 0, "v1": 1, "v2": 1}, "act", k1, {"v0": 0, "v1": 0, "v2": 0})

    cur = {"v0": 0, "v1": 1, "v2": 0}
    cands = [("act", p0), ("act", p1)]
    res_rs = tp.plan_counterfactual_var_descent(
        curr_vars=cur,
        target_vars=target,
        available_candidates=cands,
        param_key_fn=canonical_param_key,
        start_sig=b"par",
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
        use_native=True,
    )
    res_py = tp.plan_counterfactual_var_descent(
        curr_vars=cur,
        target_vars=target,
        available_candidates=cands,
        param_key_fn=canonical_param_key,
        start_sig=b"par",
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
        use_native=False,
    )
    assert res_rs == res_py
    assert res_rs is not None and [s[1] for s in res_rs] == [p0, p1]
    assert len(tp._search_cache) >= 2


def test_counterfactual_exogenous_rejects_active_progress_counts() -> None:
    """Monotonic controllable counters changing alongside other state vars are NOT exogenous."""
    planner = UniversalSymbolicPlanner()
    ca = planner._causal_affordance
    # Clicking 3 distinct controls decrements count_a while changing target_delta -> NOT exogenous
    for i in range(4):
        ca.observe_fact_drift(
            prev_facts={"count_a": 10 - i, "delta_val": 10 - i},
            action_id="interact",
            param_key=f"p{i}",
            curr_facts={"count_a": 9 - i, "delta_val": 9 - i},
        )
    assert not ca.is_exogenous_key("count_a")
    assert not ca.is_exogenous_key("delta_val")

    # By contrast, a key ticking when actuation_rejected=True is exogenous after >= 2 distinct ops
    for j in range(2):
        ca.observe_fact_drift(
            prev_facts={"timer_bar": 8 - j, "panel_a": 1},
            action_id="interact",
            param_key=f"q{j}",
            curr_facts={"timer_bar": 7 - j, "panel_a": 1},
            actuation_rejected=(j == 1),
        )
    assert ca.is_exogenous_key("timer_bar")


def test_factored_global_dynamics_handles_static_clutter_and_inplace_flip() -> None:
    """Factored set dynamics ignores static features and learns in-place mode flips."""
    planner = UniversalSymbolicPlanner()
    gd = planner._global_dynamics

    def _pg(active_pos: tuple[int, int], mode_feat: int) -> dict[str, object]:
        # Static clutter feat=9 never moves; feat=2 moves; feat=mode_feat flips in place at (0,0)
        return {
            "shape": (8, 8),
            "ego": None,
            "barriers": [],
            "entities": [
                {"feat": 9, "pos": (7, 7)},
                {"feat": 9, "pos": (7, 6)},
                {"feat": 2, "pos": active_pos},
                {"feat": mode_feat, "pos": (0, 0)},
            ],
        }

    # Action 'up' moves feat=2 by (-1, 0) while feat=9 stays stationary
    gd.observe_transition(_pg((4, 4), 5), "up", _pg((3, 4), 5))
    gd.observe_transition(_pg((3, 4), 5), "up", _pg((2, 4), 5))
    # Action 'flip' flips entity at (0, 0) between feat=5 and feat=6 in place
    gd.observe_transition(_pg((2, 4), 5), "flip", _pg((2, 4), 6))

    pred_up = gd.predict_next_entities(
        ((0, 0, 5), (2, 2, 4), (9, 7, 6), (9, 7, 7)),
        "up",
        set(),
        (8, 8),
    )
    assert pred_up == ((0, 0, 5), (2, 1, 4), (9, 7, 6), (9, 7, 7))
    plan = gd.plan_non_ego_action(
        pg=_pg((2, 4), 6),
        avail_ids=("up", "flip"),
        is_blocked_fn=lambda _: False,
        goal_target_positions=[(1, 4)],
    )
    assert plan is not None
    assert plan[0][0] == "up"


def test_single_probe_local_toggle_lifting_and_partial_var_overlap() -> None:
    """One pure local self-toggle lifts across unseen anchors in the same control_group."""
    tp = AbstractTransformPlanner()
    v0 = {"v_0_0": 1, "v_0_1": 1, "v_1_0": 2, "v_1_1": 1}
    v1 = {"v_0_0": 2, "v_0_1": 1, "v_1_0": 2, "v_1_1": 1}
    p_a = {"slot": 0}
    p_b = {"slot": 1}
    tp.observe_var_transition(
        v0,
        "tap",
        canonical_param_key(p_a),
        v1,
        control_group="panel_main",
        var_anchor="v_0_0",
    )
    target = {"v_0_0": 2, "v_0_1": 2, "v_1_0": 2, "v_1_1": 1}
    b_attrs = {
        canonical_param_key(p_a): {"control_group": "panel_main", "var_anchor": "v_0_0"},
        canonical_param_key(p_b): {"control_group": "panel_main", "var_anchor": "v_0_1"},
    }
    plan = tp.plan_counterfactual_var_descent(
        curr_vars=v1,
        target_vars=target,
        available_candidates=[("tap", p_a), ("tap", p_b)],
        param_key_fn=canonical_param_key,
        start_sig=b"local1",
        is_blocked_fn=lambda *_: False,
        is_oscillating_fn=lambda *_: False,
        binding_attributes=b_attrs,
    )
    assert plan is not None
    assert len(plan) == 1
    assert plan[0][1] == p_b


def test_relational_terminal_goal_and_state_transform_dependency() -> None:
    """Winning via mode transform + entity alignment induces relational GoalSpec & dependency."""
    planner = UniversalSymbolicPlanner()
    ca = planner._causal_affordance
    # Step 1: agent touches modifier feat=7 -> avatar_patch_sig mutates
    ca.observe_fact_drift(
        prev_facts={"avatar_patch_sig": "mode_a", "nbr_r": 7},
        action_id="move",
        param_key="",
        curr_facts={"avatar_patch_sig": "mode_b", "nbr_r": 7},
    )
    # Step 2: winning transition brings feat=4 and feat=5 into pair alignment without count->0
    p_meta = {
        "perceptual_graph": {
            "ego": (2, 2),
            "entities": [{"feat": 4, "pos": (2, 6)}, {"feat": 5, "pos": (6, 2)}],
        }
    }
    c_meta = {
        "perceptual_graph": {
            "ego": (2, 3),
            "entities": [{"feat": 4, "pos": (2, 4)}, {"feat": 5, "pos": (2, 5)}],
        }
    }
    planner.record_transition(
        prev_facts={"avatar_patch_sig": "mode_b"},
        action_id="move",
        params=None,
        curr_facts={"avatar_patch_sig": "mode_b"},
        prev_metadata=p_meta,
        curr_metadata=c_meta,
        is_success=True,
    )
    assert ca.requires_state_transform is True
    assert 7 in ca.state_modifier_features
    assert any(r[0] == "pair_align" for r in ca.induced_win_relations)

    # New episode: before transforming mode, modifier feature 7 is returned as dependency target
    planner.reset_episode(retain_knowledge=True, is_same_context=True)
    assert 7 in ca.get_dependency_target_features({"avatar_patch_sig": "mode_a"})
    ind_g, ind_d = ca.synthesize_induced_goal({"avatar_patch_sig": "mode_a"}, curr_metadata=p_meta)
    assert ind_g is not None and ind_g.goal_id == "induced_relational_goal"
    assert ind_d is not None and ind_d > 0.0


def test_rust_entity_set_search_matches_python_fallback_and_handles_flips() -> None:
    """Native Rust entity-set search matches pure-Python BFS on both translation and attribute flips."""
    from hbllm.hcir.planning.global_dynamics import GlobalSetDynamicsModel

    gd = GlobalSetDynamicsModel()
    # Learn action 1 moves active feat=3 right while feat=9 clutter stays fixed
    p0 = {
        "ego": None,
        "shape": (6, 6),
        "barriers": [(1, 3)],
        "entities": [{"feat": 3, "pos": (1, 1)}, {"feat": 9, "pos": (5, 5)}],
    }
    p1 = {
        "ego": None,
        "shape": (6, 6),
        "barriers": [(1, 3)],
        "entities": [{"feat": 3, "pos": (1, 2)}, {"feat": 9, "pos": (5, 5)}],
    }
    gd.observe_transition(p0, 1, p1)
    # Learn action 2 moves active feat=3 down
    p2 = {
        "ego": None,
        "shape": (6, 6),
        "barriers": [(1, 3)],
        "entities": [{"feat": 3, "pos": (2, 2)}, {"feat": 9, "pos": (5, 5)}],
    }
    gd.observe_transition(p1, 2, p2)

    rust_plan = gd.plan_non_ego_action(
        pg=p0,
        avail_ids=[1, 2],
        is_blocked_fn=lambda _: False,
        goal_target_positions=[(2, 3)],
        use_native=True,
    )
    py_plan = gd.plan_non_ego_action(
        pg=p0,
        avail_ids=[1, 2],
        is_blocked_fn=lambda _: False,
        goal_target_positions=[(2, 3)],
        use_native=False,
    )
    assert rust_plan is not None and py_plan is not None
    assert [s[0] for s in rust_plan] == [s[0] for s in py_plan]

    # Also test pure in-place flip search via Rust ALU
    gd2 = GlobalSetDynamicsModel()
    f0 = {
        "ego": None,
        "shape": (5, 5),
        "entities": [{"feat": 5, "pos": (2, 2)}, {"feat": 1, "pos": (0, 0)}],
    }
    f1 = {
        "ego": None,
        "shape": (5, 5),
        "entities": [{"feat": 6, "pos": (2, 2)}, {"feat": 1, "pos": (0, 0)}],
    }
    f2 = {
        "ego": None,
        "shape": (5, 5),
        "entities": [{"feat": 7, "pos": (2, 2)}, {"feat": 1, "pos": (0, 0)}],
    }
    gd2.observe_transition(f0, 10, f1)
    gd2.observe_transition(f1, 11, f2)
    f_q = {
        "ego": None,
        "shape": (5, 5),
        "entities": [{"feat": 5, "pos": (3, 3)}, {"feat": 1, "pos": (0, 0)}],
    }
    gd2._visited_set_sigs[((1, 0, 0), (6, 3, 3))] = None
    flip_rust = gd2.plan_non_ego_action(
        pg=f_q, avail_ids=[10, 11], is_blocked_fn=lambda _: False, use_native=True
    )
    flip_py = gd2.plan_non_ego_action(
        pg=f_q, avail_ids=[10, 11], is_blocked_fn=lambda _: False, use_native=False
    )
    assert flip_rust is not None and flip_py is not None
    assert [s[0] for s in flip_rust] == [s[0] for s in flip_py] == [10, 11]


def test_frontier_discovery_prunes_proven_inert_attribute_classes() -> None:
    """Proven-inert lifted classes (>= 2 attempts, 0 mutations) are filtered ahead of active candidates."""
    planner = UniversalSymbolicPlanner()
    p_inert_a = {"x": 1, "y": 1}
    p_inert_b = {"x": 2, "y": 2}
    p_active = {"x": 5, "y": 5}
    meta = {
        "binding_attributes": {
            f"click:{canonical_param_key(p_inert_a)}": {
                "shape": (2, 2),
                "color": 4,
                "control_group": "g_inert",
            },
            f"click:{canonical_param_key(p_inert_b)}": {
                "shape": (2, 2),
                "color": 4,
                "control_group": "g_inert",
            },
            f"click:{canonical_param_key(p_active)}": {
                "shape": (1, 1),
                "color": 8,
                "control_group": "g_active",
            },
        }
    }
    # Record 2 zero-mutation trials on p_inert_a -> marks (shape=2x2, color=4) & g_inert as proven inert
    for _ in range(2):
        planner.record_transition(
            prev_facts={"v": 0},
            action_id="click",
            params=p_inert_a,
            curr_facts={"v": 0},
            prev_metadata=meta,
            curr_metadata=meta,
        )
    # Ask frontier discovery between p_inert_b (same inert class!) and p_active
    obs = SymbolicObservation(
        facts={"v": 0},
        available_actions=("click",),
        candidate_bindings=(("click", p_inert_b), ("click", p_active)),
        metadata=meta,
    )
    exec_plan = planner._plan_frontier_discovery(obs, [("click", p_inert_b), ("click", p_active)])
    assert exec_plan is not None
    assert exec_plan.steps[0].params == p_active
