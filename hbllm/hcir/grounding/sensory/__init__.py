"""Universal Bidirectional Sensory Substrate & Cross-Modal Binding."""

from __future__ import annotations

from hbllm.hcir.grounding.sensory.committer import (
    SensoryHypothesisCommitter,
    SensoryPromotionResult,
)
from hbllm.hcir.grounding.sensory.cross_modal import (
    CrossModalBindingEngine,
    CrossModalCorrelation,
)
from hbllm.hcir.grounding.sensory.de_renderer import (
    RawFieldPrimitive,
    RawPointCluster,
    RawSignalPrimitive,
    SensoryDeRenderResult,
    SensoryToSymbolicDeRenderer,
)
from hbllm.hcir.grounding.sensory.evidence_store import SensoryEvidenceBlobStore
from hbllm.hcir.grounding.sensory.metrics import evaluate_sensory_verification
from hbllm.hcir.grounding.sensory.projector import (
    SensorySynthesisVerificationResult,
    SymbolicSensoryProjector,
)

__all__ = [
    "CrossModalBindingEngine",
    "CrossModalCorrelation",
    "RawFieldPrimitive",
    "RawPointCluster",
    "RawSignalPrimitive",
    "SensoryDeRenderResult",
    "SensoryEvidenceBlobStore",
    "SensoryHypothesisCommitter",
    "SensoryPromotionResult",
    "SensorySynthesisVerificationResult",
    "SensoryToSymbolicDeRenderer",
    "SymbolicSensoryProjector",
    "evaluate_sensory_verification",
]
