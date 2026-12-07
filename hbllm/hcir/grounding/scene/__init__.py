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
from hbllm.hcir.grounding.scene.visual_concepts import (
    NaturalVisualRegion,
    UnknownVisualStructure,
    VisualConceptGroundingEngine,
    VisualConceptMatch,
    VisualPatchDescriptor,
    VisualRecognitionResult,
    extract_multiscale_patch_descriptors,
    extract_natural_visual_regions,
    extract_visual_descriptor,
    match_multiscale_patch_bags,
)

__all__ = [
    "DeRenderResult",
    "ImageToSymbolicDeRenderer",
    "NaturalVisualRegion",
    "RawPrimitive",
    "SymbolicSceneProjector",
    "SynthesisVerificationResult",
    "UnknownVisualStructure",
    "VisualConceptGroundingEngine",
    "VisualConceptMatch",
    "VisualEvidenceBlobStore",
    "VisualHypothesisCommitter",
    "VisualPatchDescriptor",
    "VisualPromotionResult",
    "VisualRecognitionResult",
    "build_formal_topology_edges",
    "build_transform_invariant_check",
    "evaluate_visual_verification",
    "extract_multiscale_patch_descriptors",
    "extract_natural_visual_regions",
    "extract_ocr_regions_tesseract",
    "extract_visual_descriptor",
    "match_multiscale_patch_bags",
]
