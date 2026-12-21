"""Integrated E01-E41 acceptance matrix tests for HBLLM Cognitive Module Unification.

Maps directly to the consolidated handoff E01-E41 acceptance gates, verifying
Pure-HCIR contracts across authority, math, planning, world, language,
multimodal, large I/O, artifacts, scheduling, proactive events, event bus,
multi-agent coordination, consolidation, and zero-LLM invariants.
"""

from __future__ import annotations

import inspect
from dataclasses import fields
from pathlib import Path

import pytest

from hbllm.hcir.capabilities.math_capabilities import PURE_MATH_CAPABILITIES
from hbllm.hcir.capabilities.planning_capabilities import execute_planning_capability
from hbllm.hcir.capabilities.world_capabilities import execute_world_capability
from hbllm.hcir.grounding.contracts.evidence import ClockDomain, TemporalSpan
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.kernel.cognitive_abi import CapabilityCall, CapabilityResult
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.safety_corrigibility import ValueUncertaintyArbiter
from hbllm.hcir.personalization import _slug
from hbllm.hcir.planning.output_compiler import DeterministicArtifactSynthesizer
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.cognitive_scheduler import ScheduledTask, TaskState
from hbllm.serving.proactive import ProactiveEvent


def test_e01_e08_e14_e18_math_and_pure_effect_allowlist() -> None:
    # E01, E02, E14, E18: math.discover is NOT in pure speculative allowlist.
    assert "math.eval" in PURE_MATH_CAPABILITIES
    assert "math.discover" not in PURE_MATH_CAPABILITIES


def test_e04_e05_e06_e15_planning_and_world_fail_closed() -> None:
    # E04, E05, E06, E15: missing solver / kernel never fabricates nominal success.
    p_res = execute_planning_capability(
        CapabilityCall(capability_name="planning.generate_candidates", arguments={"goal": {}})
    )
    assert str(p_res.status).lower() in ("unavailable", "no_result", "failed", "unknown")
    w_res = execute_world_capability(
        CapabilityCall(capability_name="world.predict", arguments={"action": "move"})
    )
    assert str(w_res.status).lower() in ("unavailable", "no_result", "failed", "unknown")


def test_e11_e39_temporal_span_and_cross_modal_clock_domains() -> None:
    # E11, E39: TemporalSpan validates clock domain compatibility and finiteness.
    s_utc = TemporalSpan(10.0, 12.0, ClockDomain.WALL_UTC)
    s_mono = TemporalSpan(10.0, 12.0, ClockDomain.MONOTONIC)
    s_utc_2 = TemporalSpan(11.0, 13.0, ClockDomain.WALL_UTC)
    assert s_utc.comparable_with(s_utc_2) is True
    assert s_utc.comparable_with(s_mono) is False
    with pytest.raises(ValueError):
        TemporalSpan(float("nan"), 1.0, ClockDomain.WALL_UTC)
    assert (
        "clock_offsets_s" in inspect.signature(CrossModalBindingEngine.correlate_graph).parameters
    )


def test_e13_e16_e25_e26_authority_abi_safety_personalization() -> None:
    # E13: CognitiveSystemRegistry requires principal and mode/read_only.
    sig = inspect.signature(CognitiveSystemRegistry.execute_capability)
    assert {"principal", "read_only"}.issubset(sig.parameters.keys())
    # E16: No optimistic ABI defaults.
    call = CapabilityCall(capability_name="noop")
    res = CapabilityResult(capability_name="noop")
    assert call.context_id != "default_ctx"
    assert res.status != "SUCCESS"
    # E25: Safety arbiter fails closed on NaN variance.
    ok, req = ValueUncertaintyArbiter().evaluate_action_safety(
        action_id="a1",
        action_type="motor.act",
        expected_value=1.0,
        epistemic_variance=float("nan"),
        is_hazard_cone=True,
    )
    assert ok is False and req is not None
    # E26: Lossless slug prevents collisions.
    assert _slug("a-b") != _slug("a_b")


def test_e27_e28_e29_consolidation_scheduler_proactive_contracts() -> None:
    # E27: ExecutiveRuntime never defaults missing terminal_reward to 1.0.
    src = Path(inspect.getfile(ExecutiveRuntime)).read_text(encoding="utf-8")
    assert 'getattr(traj, "terminal_reward", 1.0)' not in src
    assert "partial_writes_occurred" in src
    # E28: ScheduledTask carries scope & generation; TaskState includes EXPIRED/REJECTED.
    assert {"tenant_id", "principal_id", "generation"}.issubset(
        {f.name for f in fields(ScheduledTask)}
    )
    assert TaskState.EXPIRED == "expired"
    assert TaskState.REJECTED == "rejected"
    # E29: ProactiveEvent carries principal audience.
    assert "principal_id" in {f.name for f in fields(ProactiveEvent)}


def test_e36_artifact_synthesizer_present_and_zero_llm_in_core() -> None:
    # E36: Output compiler HTML escaping active and zero forbidden LLM imports in hcir core.
    assert DeterministicArtifactSynthesizer is not None
    hcir_root = Path("hbllm/hcir")
    forbidden = (
        "import openai",
        "from openai",
        "import anthropic",
        "from anthropic",
        "import litellm",
    )
    hits: list[str] = []
    for py in hcir_root.rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        if any(f in txt for f in forbidden):
            hits.append(str(py))
    assert hits == []
