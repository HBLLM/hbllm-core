"""Strict baseline red probes for HBLLM Cognitive Unification (CU-001..CU-027).

Each probe reproduces an observed P0/P1 defect on the baseline ``master`` branch
(``a9839785``) before remediation begins in Packages C1–C8. All probes are marked
``@pytest.mark.xfail(strict=True)`` so CI catches any unexpected pass if a defect
is already resolved or mis-scoped.

As each package fixes a finding, remove its ``xfail`` marker and promote the
probe into a permanent regression gate.
"""

from __future__ import annotations

import inspect
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hbllm.hcir.capabilities.planning_capabilities import execute_planning_capability
from hbllm.hcir.capabilities.world_capabilities import execute_world_capability
from hbllm.hcir.kernel.autonomy_tracker import EpistemicCalibrator
from hbllm.hcir.kernel.cognitive_abi import CapabilityCall, CapabilityResult
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.safety_corrigibility import ValueUncertaintyArbiter
from hbllm.hcir.personalization import PersonalizationService, _slug
from hbllm.hcir.reasoning.unified_runtime import _SpeculativeCapabilityResolver
from hbllm.hcir.types import SecurityLevel, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.cognitive_scheduler import ScheduledTask
from hbllm.serving.proactive import ProactiveEvent
from hbllm.serving.studio.helpers import resolve_studio_workspace


@pytest.mark.xfail(strict=True, reason="CU-001 baseline red — remediate in C1")
def test_cu001_studio_workspace_isolated_per_tenant() -> None:
    ws_a = resolve_studio_workspace("tenant_alpha")
    ws_b = resolve_studio_workspace("tenant_beta")
    assert ws_a is not ws_b


@pytest.mark.xfail(strict=True, reason="CU-004 baseline red — remediate in C1")
def test_cu004_session_turns_scoped_by_principal() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        sig = inspect.signature(reg.record_session_turn)
        assert "principal_id" in sig.parameters or "principal" in sig.parameters
    finally:
        reg.close()


@pytest.mark.xfail(strict=True, reason="CU-006 baseline red — remediate in C2")
def test_cu006_speculative_resolver_rejects_math_discover_by_effect() -> None:
    assert _SpeculativeCapabilityResolver._is_pure_math_alu("math.discover") is False


@pytest.mark.xfail(strict=True, reason="CU-007 baseline red — remediate in C4")
def test_cu007_planning_generate_candidates_fails_closed_on_solver_error() -> None:
    failing_planner = MagicMock()
    failing_planner.evaluate_and_select_sync.side_effect = RuntimeError("solver boom")
    call = CapabilityCall(
        capability_name="planning.generate_candidates",
        arguments={
            "goal": {"id": "g1", "description": "test"},
            "candidate_actions": [
                {"id": "cand_a", "action_type": "ACT_A"},
                {"id": "cand_b", "action_type": "ACT_B"},
            ],
        },
    )
    res = execute_planning_capability(call, planner=failing_planner)
    assert res.status != "SUCCESS"


@pytest.mark.xfail(strict=True, reason="CU-008 baseline red — remediate in C4")
def test_cu008_world_capability_fails_closed_without_kernel() -> None:
    pred = execute_world_capability(
        CapabilityCall(capability_name="world.predict", arguments={"action_intent": "move"}),
        kernel=None,
    )
    sync = execute_world_capability(
        CapabilityCall(
            capability_name="world.sync_twin",
            arguments={"variable_name": "temp", "value": 42},
        ),
        kernel=None,
    )
    sel = execute_world_capability(
        CapabilityCall(
            capability_name="world.select_action",
            arguments={"candidate_intents": ["a", "b"]},
        ),
        kernel=None,
    )
    assert pred.status != "SUCCESS"
    assert not (sync.output or {}).get("synced")
    assert (sel.output or {}).get("utility_score") != 0.85


@pytest.mark.xfail(strict=True, reason="CU-009 baseline red — remediate in C2")
def test_cu009_cognitive_abi_has_no_optimistic_defaults() -> None:
    call = CapabilityCall(capability_name="example.op")
    res = CapabilityResult(capability_name="example.op")
    assert call.context_id != "default_ctx"
    assert res.status != "SUCCESS"
    assert res.receipt_id != "rcpt_abi_0"


@pytest.mark.xfail(strict=True, reason="CU-013 baseline red — remediate in C1/C2")
def test_cu013_registry_execute_capability_requires_principal_and_mode() -> None:
    sig = inspect.signature(CognitiveSystemRegistry.execute_capability)
    assert "principal" in sig.parameters
    assert "read_only" in sig.parameters or "mode" in sig.parameters


@pytest.mark.xfail(strict=True, reason="CU-015 baseline red — remediate in C1")
def test_cu015_safety_arbiter_fails_closed_on_nan_variance() -> None:
    arbiter = ValueUncertaintyArbiter()
    approved, req = arbiter.evaluate_action_safety(
        action_id="a1",
        action_type="motor.act",
        expected_value=1.0,
        epistemic_variance=float("nan"),
        is_hazard_cone=True,
    )
    assert approved is False
    assert req is not None


@pytest.mark.xfail(strict=True, reason="CU-016 baseline red — remediate in C1/C5")
def test_cu016_personalization_slug_collision_and_reserved_metadata() -> None:
    assert _slug("a-b") != _slug("a_b")
    ws = HCIRWorkspaceState()
    svc = PersonalizationService(workspace=ws)
    principal = PrincipalContext(
        principal_id="user_alice",
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    ok, _code, _msg, node_id = svc.set_preference(
        tenant_id="tenant_1",
        dimension="verbosity",
        weight=0.2,
        principal=principal,
        scope_level=SecurityLevel.USER,
        value_metadata={"owner_principal_id": "forged_admin", "min_trust_tier": 0},
    )
    assert ok and node_id is not None
    node = ws.graph.get_node(node_id)
    assert node is not None
    assert node.properties.get("owner_principal_id") == "user_alice"


@pytest.mark.xfail(strict=True, reason="CU-017 baseline red — remediate in C7")
def test_cu017_executive_runtime_rejects_missing_terminal_reward() -> None:
    src = Path(inspect.getfile(ExecutiveRuntime)).read_text(encoding="utf-8")
    assert 'getattr(traj, "terminal_reward", 1.0)' not in src


@pytest.mark.xfail(strict=True, reason="CU-018 baseline red — remediate in C1/C8")
def test_cu018_proactive_event_carries_principal_audience() -> None:
    field_names = {f.name for f in fields(ProactiveEvent)}
    assert "principal_id" in field_names or "audience" in field_names


@pytest.mark.xfail(strict=True, reason="CU-019 baseline red — remediate in C4/C8")
def test_cu019_scheduled_task_carries_scope_and_generation() -> None:
    field_names = {f.name for f in fields(ScheduledTask)}
    assert {"tenant_id", "principal_id", "generation"}.issubset(field_names)


@pytest.mark.xfail(strict=True, reason="CU-020 baseline red — remediate in C2")
def test_cu020_autonomy_tracker_rejects_string_false_outcome() -> None:
    cal = EpistemicCalibrator()
    with pytest.raises((TypeError, ValueError)):
        cal.evaluate_calibration("test_domain", [0.9], ["false"])  # type: ignore[list-item]


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, reason="CU-027 baseline red — remediate in C1/C7")
async def test_cu027_studio_kg_surfaces_backend_error_instead_of_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException

    from hbllm.serving.studio import knowledge_graph as kg_mod

    fake_bus = SimpleNamespace(request=AsyncMock(side_effect=RuntimeError("bus down")))
    fake_brain = SimpleNamespace(bus=fake_bus)
    fake_req = SimpleNamespace(state=SimpleNamespace(tenant_id="tenant_a"))
    monkeypatch.setattr(kg_mod, "get_brain", lambda: fake_brain)

    with pytest.raises(HTTPException):
        await kg_mod.get_knowledge_graph_entities(fake_req)  # type: ignore[arg-type]
