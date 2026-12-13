"""Unit tests for tenant-safe LearnedRuleNode commits and lifted attribute generalization."""

from __future__ import annotations

from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import SymbolicObservation, canonical_param_key
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory
from hbllm.hcir.world.causal.transition_kb import CausalEffectRule
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.arc_agi_adapter.arc_perception import ARCPerceptionAdapter


def test_symbolic_world_theory_learned_rule_sync_never_reverts_on_none_tenant() -> None:
    """`HCIRSymbolicWorldTheory.sync_to_workspace` stamps `default` tenant on LearnedRuleNode."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="tenant_rule_sync", seed=0, enable_logging=False, memory_dir=None
        )
    )
    tw = getattr(sys, "tiered_workspace", None)
    brain_ws = tw.brain if tw is not None else sys.workspace
    sys_grant = getattr(tw, "system_grant", None)

    class _NoTenantProxy:
        tenant_id = None

        def commit_operations(self, ops: Any, **kwargs: Any) -> Any:
            return brain_ws.commit_operations(
                ops,
                author=kwargs.get("author", "test"),
                grant=sys_grant,
                tenant_id=kwargs.get("tenant_id"),
            )

    theory = HCIRSymbolicWorldTheory()
    theory.transition_kb._causal_rules[("step_ok", "eff=goal_delta")] = CausalEffectRule(
        trigger_key="step_ok",
        effect_signature="eff=goal_delta",
        occurrences=2,
        confidence=0.9,
    )
    committed = theory.sync_to_workspace(_NoTenantProxy())
    assert committed >= 1
    nid = (
        theory.transition_kb._causal_rules[("step_ok", "eff=goal_delta")].to_learned_rule_node().id
    )
    node = brain_ws.get_node(nid)
    assert node is not None
    assert node.scope.tenant_id == "default"


def test_lifted_attribute_generalization_guides_unseen_bindings() -> None:
    """Learning an inert vs mutating attribute class transfers to unseen coordinates."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)

    def _obs(step: int, mutated_score: int) -> SymbolicObservation:
        prm_inert_1 = {"x": 2, "y": 2}
        prm_inert_2 = {"x": 4, "y": 4}
        prm_inert_new = {"x": 6, "y": 6}
        prm_active_1 = {"x": 10, "y": 10}
        prm_active_new = {"x": 14, "y": 14}
        attrs = {
            canonical_param_key(prm_inert_1): {"feat": 3, "role": "decor"},
            canonical_param_key(prm_inert_2): {"feat": 3, "role": "decor"},
            canonical_param_key(prm_inert_new): {"feat": 3, "role": "decor"},
            canonical_param_key(prm_active_1): {"feat": 5, "role": "switch"},
            canonical_param_key(prm_active_new): {"feat": 5, "role": "switch"},
        }
        return SymbolicObservation(
            facts={"step": step, "score": mutated_score},
            available_actions=(6,),
            candidate_bindings=(
                (6, prm_inert_new),
                (6, prm_active_new),
            ),
            goal_distance=float(max(0, 5 - mutated_score)),
            metadata={"binding_attributes": attrs},
        )

    p0 = _obs(0, 0)
    engine.planner.record_transition(
        prev_facts={"step": 0, "score": 0},
        prev_sig=b"s0",
        action_id=6,
        params={"x": 2, "y": 2},
        curr_facts={"step": 0, "score": 0},
        curr_sig=b"s0",
        goal_distance=5.0,
        prev_metadata=p0.metadata,
        curr_metadata=p0.metadata,
    )
    engine.planner.record_transition(
        prev_facts={"step": 0, "score": 0},
        prev_sig=b"s0",
        action_id=6,
        params={"x": 4, "y": 4},
        curr_facts={"step": 0, "score": 0},
        curr_sig=b"s0",
        goal_distance=5.0,
        prev_metadata=p0.metadata,
        curr_metadata=p0.metadata,
    )
    engine.planner.record_transition(
        prev_facts={"step": 0, "score": 0},
        prev_sig=b"s0",
        action_id=6,
        params={"x": 10, "y": 10},
        curr_facts={"step": 1, "score": 1},
        curr_sig=b"s1",
        goal_distance=4.0,
        prev_metadata=p0.metadata,
        curr_metadata=p0.metadata,
    )

    unseen_obs = _obs(1, 1)
    _, meta = engine.step(unseen_obs)
    assert meta["params"] == {"x": 14, "y": 14}


def test_arc_perception_emits_binding_attributes_cleanly() -> None:
    """ARCPerceptionAdapter emits domain-blind binding_attributes and composite groups cleanly."""
    adapter = ARCPerceptionAdapter()
    grid = np.zeros((20, 20), dtype=int)
    grid[4:8, 2:6] = 2
    grid[4:8, 12:16] = 2
    grid[5, 13] = 0
    grid[6, 14] = 0
    sym = adapter.lift_to_symbolic_observation(grid, available_actions=[6], context_id="tpl")
    assert sym.goals == ()
    assert "template_diff" not in sym.facts
    attrs = sym.metadata.get("binding_attributes")
    assert isinstance(attrs, dict)
    assert len(attrs) >= 2
    assert all("feat" in meta and "control_group" in meta for meta in attrs.values())
