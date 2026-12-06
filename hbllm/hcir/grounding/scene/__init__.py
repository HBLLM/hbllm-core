"""Bidirectional Image + OCR <-> Symbolic Object Graph <-> Real-Time Canvas package."""

from __future__ import annotations

from hbllm.hcir.grounding.scene.de_renderer import (
    DeRenderResult,
    ImageToSymbolicDeRenderer,
    RawPrimitive,
)
from hbllm.hcir.grounding.scene.projector import (
    SymbolicSceneProjector,
    SynthesisVerificationResult,
)

__all__ = [
    "DeRenderResult",
    "ImageToSymbolicDeRenderer",
    "RawPrimitive",
    "SymbolicSceneProjector",
    "SynthesisVerificationResult",
]
