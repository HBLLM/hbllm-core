"""
Unit tests for Commit 7 of Phase 11 — Predictive World Kernel Integration.
Tests World Capabilities and WorldKernel integration.
"""

from __future__ import annotations

from hbllm.hcir.capabilities.world_capabilities import WORLD_MANIFESTS, execute_world_capability
from hbllm.hcir.graph import ActionNode
from hbllm.hcir.kernel.cognitive_abi import CapabilityCall
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world_kernel import WorldKernel


def test_world_capability_manifests_and_execution():
    assert len(WORLD_MANIFESTS) == 5
    manifest_names = [m.name for m in WORLD_MANIFESTS]
    assert "world.predict" in manifest_names
    assert "world.select_action" in manifest_names

    # Fail closed when WorldKernel is absent (CU-008)
    call_pred = CapabilityCall(
        capability_name="world.predict", arguments={"action_intent": "reduce_speed"}
    )
    assert execute_world_capability(call_pred).status == "UNAVAILABLE"

    call_select = CapabilityCall(
        capability_name="world.select_action",
        arguments={"candidate_intents": ["reduce_speed", "ignore"]},
    )
    assert execute_world_capability(call_select).status == "UNAVAILABLE"

    # Real WorldKernel executes and distinguishes predicted vs recommendation
    kernel = WorldKernel(HCIRWorkspaceState())
    res = execute_world_capability(call_pred, kernel=kernel)
    assert res.status == "SUCCESS"
    assert "predicted_outcome" in res.output
    assert res.output["epistemic_kind"] == "predicted"

    res_select = execute_world_capability(call_select, kernel=kernel)
    assert res_select.status == "SUCCESS"
    assert res_select.output["evaluated"] is True
    assert res_select.output["selected_action_intent"] in {"reduce_speed", "ignore"}


def test_world_kernel_integration():
    ws = HCIRWorkspaceState()
    kernel = WorldKernel(ws)

    state = kernel.get_current_world_state()
    assert state.environment_name == "default_env"

    action = ActionNode(intent="optimize_cooling")
    pred_node = kernel.predict(action)
    assert pred_node.id.startswith("pred_")
    assert "optimize_cooling" in pred_node.claim


async def test_world_kernel_governed_capability_execution():
    from hbllm.hcir.capabilities.world_capabilities import (
        WorldKernelCapabilityExecutor,
        execute_world_capability,
    )

    ws = HCIRWorkspaceState()
    kernel = WorldKernel(ws)

    call_pred = CapabilityCall(
        capability_name="world.predict", arguments={"action_intent": "reduce_speed"}
    )
    res = execute_world_capability(call_pred, kernel=kernel)
    assert res.status == "SUCCESS"
    assert "reduce_speed" in res.output["predicted_outcome"]
    assert res.output["confidence"] > 0.0

    call_twin = CapabilityCall(
        capability_name="world.sync_twin",
        arguments={"variable_name": "temp", "value": 72.5},
    )
    res_twin = execute_world_capability(call_twin, kernel=kernel)
    assert res_twin.status == "SUCCESS"
    assert res_twin.output["synced"] is True

    executor = WorldKernelCapabilityExecutor(kernel)
    assert executor.is_available is True
    out = await executor.execute({"action_intent": "throttle_down"})
    assert out["status"] == "simulated"
    assert "throttle_down" in out["claim"]


def test_world_kernel_unifies_predictive_reality_with_transition_kb() -> None:
    """Verify WorldKernel surfaces TransitionKB causal rules and empirical beliefs in predict()."""
    from hbllm.hcir.world.causal.transition_kb import TransitionOutcome

    ws = HCIRWorkspaceState()
    kernel = WorldKernel(ws)
    kernel.transition_kb.record_causal_rule(
        trigger_key="open_valve",
        effect_signature="pressure_drops",
        confidence=0.94,
    )
    for _ in range(3):
        kernel.transition_kb.record_outcome("open_valve", TransitionOutcome.TRAVERSED)

    pred_node = kernel.predict(ActionNode(intent="open_valve"))
    pred_state = pred_node.properties["predicted_state"]
    assert pred_state["predicted_effects"] == ["pressure_drops"]
    assert pred_state["traversability_posterior"] > 0.5
    assert pred_node.uncertainty.confidence > 0.85
