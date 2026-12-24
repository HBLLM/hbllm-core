"""Integration tests for Pure-HCIR SNN wiring.

Verifies that:
  1. SNNReasoningOperator runs ReasoningNetwork directly (no silent list/dict
     fallback) and applies neuromodulated R-STDP updates.
  2. EpistemicCuriosityController reads norepinephrine/attention to adapt its
     research threshold and signals reward/novelty back to NeuromodulationEngine.
  3. ExecutiveRuntime.run_offline_consolidation() enters/exits sleep mode and
     scales hippocampal replay depth via get_consolidation_aggressiveness().
  4. PerceptionFuser(enable_snn_gating=True) drops NONE-level frames and emits
     snn_gate_level metadata for high-salience visual/audio signals.
  5. AudioPerceptionRuntime(snn_gate=...) short-circuits silent buffers before
     calling expensive speech/event providers.
  6. build_cognitive_system() shares one NeuromodulationEngine across services,
     SNNReasoningOperator, and EpistemicCuriosityController.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController
from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIREdgeType
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.nodes import BeliefNode
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.snn_reasoning import SNNReasoningOperator
from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine
from hbllm.hcir.snn.perception.audio_ensemble import AudioPerceptionEnsemble
from hbllm.hcir.snn.perception.audio_signals import AudioSignals
from hbllm.hcir.snn.perception.visual_signals import VisualSignals
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.messages import Message, MessageType
from hbllm.perception.audio_perception_runtime import AudioPerceptionRuntime
from hbllm.perception.perception_fuser import PerceptionFuser
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


class _FakeResolver:
    def __init__(self, *, ok: bool = True, propositions: int = 2) -> None:
        self._ok = ok
        self._propositions = propositions
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def has_capability(self, name: str) -> bool:
        return name in ("web.search", "web.fetch")

    async def resolve_and_execute(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, params))
        if not self._ok:
            return {"ok": False, "error": "upstream unavailable"}
        return {
            "ok": True,
            "propositions_ingested": self._propositions,
            "results": [{"url": "https://example.org", "snippet": "causal explanation"}],
        }


class _SpyReplayCortex:
    def __init__(self, n_trajectories: int = 6) -> None:
        self.successful_trajectories = [
            SimpleNamespace(
                steps=[{"step": i}],
                terminal_reward=1.0,
                verified=True,
                outcome_verified=True,
            )
            for i in range(n_trajectories)
        ]
        self.replayed: list[Any] = []

    def replay_forward_and_reverse(self, traj: Any, *, terminal_reward: float = 1.0) -> None:
        self.replayed.append(traj)


class _CountingSpeechProvider:
    provider_id = "spy_speech:v1"

    def __init__(self) -> None:
        self.calls = 0

    async def transcribe(self, audio: Any) -> Any:
        self.calls += 1

        class _Res:
            transcript = "hello world"
            language = "en"
            confidence = 0.9
            speaker = None
            paralinguistic = None

        return _Res()


def _build_causal_test_graph() -> CognitiveGraph:
    g = CognitiveGraph()
    for nid in ("a", "b", "c", "d", "e", "x", "y"):
        g.add_node(BeliefNode(id=nid, claim=f"event {nid}"))

    # Strong short chain: a -> b (w=0.95)
    g.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["a"], targets=["b"], weight=0.95))

    # Longer weak chain with higher fan-out: c -> d -> e (0.65 * 0.65 = 0.4225), plus fan-out edges
    g.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["c"], targets=["d"], weight=0.65))
    g.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["d"], targets=["e"], weight=0.65))
    g.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["c"], targets=["x"], weight=0.5))
    g.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["c"], targets=["y"], weight=0.5))
    return g


def test_snn_reasoning_operator_uses_spiking_network_and_rstdp() -> None:
    neuro = NeuromodulationEngine()
    neuro.signal_reward(0.8)  # elevate dopamine -> R-STDP scaling > 1.0

    op = SNNReasoningOperator(neuromodulation=neuro)
    assert op._snn_network is not None

    graph = _build_causal_test_graph()
    view = FrozenGraphView.from_graph(graph)
    problem = ReasoningProblem(
        problem_type=ProblemType.CAUSAL,
        focus_node_ids=("a", "c"),
    )
    ctx = CognitiveContext(graph_view=view, problem=problem)

    result = op.execute(problem, ctx)
    assert result.status == ResultStatus.SUCCESS
    assert result.metadata["snn_network_active"] is True

    # Read-only evaluations must NOT trigger STDP weight mutation (NCIO-010 purity)
    op.execute(problem, ctx)
    assert op._snn_network.network.step_count > 0
    assert result.metadata["stdp_updates"] == 0
    assert op._snn_network.network.get_total_updates() == 0

    # Explicit learn=True with elevated dopamine triggers R-STDP synaptic plasticity
    op._snn_network.evaluate(
        {"chain_probability": 0.95, "chain_length": 0.9, "recency": 0.9, "diversity": 0.8},
        learn=True,
    )
    assert op._snn_network.network.get_total_updates() > 0

    top = result.conclusions["top_chains"]
    strong = next(c for c in top if c["source"] == "a" and c["target"] == "b")
    weak = next(c for c in top if c["source"] == "c" and c["target"] == "e")
    assert strong["snn_confidence"] > weak["snn_confidence"]


@pytest.mark.asyncio
async def test_epistemic_curiosity_neuromodulation_feedback_loop() -> None:
    neuro = NeuromodulationEngine()
    resolver = _FakeResolver(ok=True, propositions=2)
    ctrl = EpistemicCuriosityController(
        capability_resolver=resolver,
        uncertainty_threshold=0.75,
        neuromodulation=neuro,
    )

    # At baseline attention (1.0), 0.65 < 0.75 -> skip research
    assert ctrl.should_research("quantum_optics", uncertainty=0.65) is False

    # Elevated novelty boosts norepinephrine -> raises attention factor -> lowers threshold
    neuro.signal_novelty(1.0)
    neuro.signal_novelty(1.0)
    assert ctrl.should_research("quantum_optics", uncertainty=0.65) is True

    baseline_da = neuro.state.dopamine
    baseline_ach = neuro.state.acetylcholine
    res = await ctrl.research_concept("quantum_optics", uncertainty=0.65)
    assert res.researched is True
    assert res.propositions_ingested == 2
    # ADLI-014: unverified web snippet ingestion is testimony, NOT dopamine reward.
    assert neuro.state.dopamine == baseline_da
    assert neuro.state.acetylcholine > baseline_ach

    # Failed lookup raises novelty instead of reward
    fail_neuro = NeuromodulationEngine()
    fail_ctrl = EpistemicCuriosityController(
        capability_resolver=_FakeResolver(ok=False),
        neuromodulation=fail_neuro,
    )
    base_ne = fail_neuro.state.norepinephrine
    fail_res = await fail_ctrl.research_concept("unknown_topic", uncertainty=0.9)
    assert fail_res.researched is False
    assert fail_neuro.state.norepinephrine > base_ne


@pytest.mark.asyncio
async def test_executive_runtime_consolidation_modulates_sleep_and_replay_window() -> None:
    ws = HCIRWorkspaceState()
    neuro = NeuromodulationEngine()
    # High GABA before sleep yields maximum consolidation aggressiveness (~1.25..2.0)
    neuro.signal_inhibition(1.0)
    neuro.signal_inhibition(1.0)
    services = KernelServices.create_default(workspace=ws)
    services.neuromodulation = neuro

    runtime = ExecutiveRuntime(services=services)
    spy_cortex = _SpyReplayCortex(n_trajectories=6)
    runtime.attach_episodic_cortex(spy_cortex)

    tx = await runtime.run_offline_consolidation()
    assert tx is not None
    # enter_sleep_mode -> high GABA (0.9) -> replay_window = round(3 * (0.5 + 1.5*0.9)) = 6
    assert len(spy_cortex.replayed) == 6
    # finally block exits sleep mode back to waking baseline
    assert neuro.state.gaba == pytest.approx(0.5)
    assert neuro.state.acetylcholine == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_perception_fuser_snn_gating_drops_noise_and_passes_salient() -> None:
    fuser = PerceptionFuser(enable_snn_gating=True)

    silent_msg = Message(
        type=MessageType.EVENT,
        source_node_id="cam_0",
        topic="perception.vision",
        payload={
            "text": "static wall",
            "visual_signals": VisualSignals(
                motion=0.0, intensity=0.0, edge=0.0, color=0.0, texture=0.0
            ),
        },
    )
    await fuser.on_perception_event(silent_msg)
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()
    assert fuser._gated_dropped_events == 1
    assert len(fuser.get_current_window()) == 0

    salient_vis = Message(
        type=MessageType.EVENT,
        source_node_id="cam_0",
        topic="perception.vision",
        payload={
            "text": "person entered room",
            "visual_signals": VisualSignals(
                motion=0.9, intensity=0.6, edge=0.7, color=0.4, texture=0.5
            ),
        },
    )
    await fuser.on_perception_event(salient_vis)
    salient_aud = Message(
        type=MessageType.EVENT,
        source_node_id="mic_0",
        topic="perception.audio",
        payload={
            "text": "speech onset detected",
            "audio_signals": AudioSignals(
                energy=0.85,
                spectral_centroid=0.4,
                spectral_flux=0.8,
                zero_crossing_rate=0.3,
                speech_likelihood=0.95,
            ),
        },
    )
    await fuser.on_perception_event(salient_aud)
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()

    window = fuser.get_current_window()
    assert len(window) == 2
    assert all("snn_gate_level" in ev.metadata for ev in window)


@pytest.mark.asyncio
async def test_audio_perception_runtime_snn_gate_short_circuits_silence() -> None:
    speech = _CountingSpeechProvider()
    runtime = AudioPerceptionRuntime(
        speech=speech,  # type: ignore[arg-type]
        snn_gate=AudioPerceptionEnsemble(),
    )

    silent_pcm = np.zeros(1024, dtype=np.float32)
    silent_assessment = await runtime.perceive(silent_pcm)
    assert speech.calls == 0
    assert silent_assessment.speech is None

    # Generate loud 1000 Hz tone inside speech band (300-3400 Hz)
    t = np.arange(1600, dtype=np.float32) / 16000.0
    speech_band_wave = 0.8 * np.sin(2.0 * math.pi * 1000.0 * t).astype(np.float32)
    active_assessment = await runtime.perceive(speech_band_wave)
    assert speech.calls == 1
    assert active_assessment.speech is not None
    assert active_assessment.speech.transcript == "hello world"


def test_build_cognitive_system_shares_neuromodulation_across_subsystems(tmp_path) -> None:
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="snn_wire_test",
            memory_dir=tmp_path / "mem",
            enable_grounding=False,
            enable_autonomous_curiosity=True,
            load_core_priors=False,
        )
    )
    neuro = sys_obj.services.neuromodulation
    assert isinstance(neuro, NeuromodulationEngine)

    snn_op = sys_obj.reasoning_runtime.registry.get("snn_reasoning")
    assert isinstance(snn_op, SNNReasoningOperator)
    assert snn_op._neuromodulation is neuro
    assert snn_op._snn_network is not None
    assert snn_op._snn_network._neuromodulation is neuro

    curiosity = sys_obj.services.curiosity_controller
    assert isinstance(curiosity, EpistemicCuriosityController)
    assert curiosity._neuromodulation is neuro
