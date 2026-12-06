"""Universal Bidirectional Sensory Substrate & Cross-Modal Binding."""

from __future__ import annotations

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
    "SensorySynthesisVerificationResult",
    "SensoryToSymbolicDeRenderer",
    "SymbolicSensoryProjector",
]
