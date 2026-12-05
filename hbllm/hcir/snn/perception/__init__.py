"""SNN Perception — temporal gating for grounded perception."""

from __future__ import annotations

from hbllm.hcir.snn.perception.audio_ensemble import AudioPerceptionEnsemble
from hbllm.hcir.snn.perception.gate import PerceptionGateDecision
from hbllm.hcir.snn.perception.visual_ensemble import PerceptionEnsemble

__all__ = [
    "AudioPerceptionEnsemble",
    "PerceptionEnsemble",
    "PerceptionGateDecision",
]
