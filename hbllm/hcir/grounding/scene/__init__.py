"""Bidirectional Image + OCR <-> Symbolic Object Graph <-> Real-Time Canvas package."""

from __future__ import annotations

from hbllm.hcir.grounding.scene.committer import (
    VisualHypothesisCommitter,
    VisualPromotionResult,
    build_transform_invariant_check,
)
from hbllm.hcir.grounding.scene.de_renderer import (
    DeRenderResult,
    ImageToSymbolicDeRenderer,
    RawPrimitive,
    build_formal_topology_edges,
)
from hbllm.hcir.grounding.scene.evidence_store import VisualEvidenceBlobStore
from hbllm.hcir.grounding.scene.metrics import evaluate_visual_verification
from hbllm.hcir.grounding.scene.ocr import extract_ocr_regions_tesseract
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
    "VisualEvidenceBlobStore",
    "VisualHypothesisCommitter",
    "VisualPromotionResult",
    "build_formal_topology_edges",
    "build_transform_invariant_check",
    "evaluate_visual_verification",
    "extract_ocr_regions_tesseract",
]
