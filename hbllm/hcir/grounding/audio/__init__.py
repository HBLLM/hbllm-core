"""Bidirectional Audio (general sounds + speech) <-> Symbolic Sound Graph <-> Soundscape."""

from __future__ import annotations

from hbllm.hcir.grounding.audio.de_renderer import (
    AudioDeRenderResult,
    AudioToSymbolicDeRenderer,
    RawAudioPrimitive,
)
from hbllm.hcir.grounding.audio.discovery import (
    AcousticDiscoveryResult,
    AcousticStructureAssessor,
    build_structural_vector,
)
from hbllm.hcir.grounding.audio.evidence_store import AudioEvidenceBlobStore
from hbllm.hcir.grounding.audio.metrics import (
    compute_audio_temporal_alignment,
    compute_segmented_audio_residuals,
    evaluate_audio_verification,
    extract_audio_window_signature,
    extract_residual_audio_primitives,
)
from hbllm.hcir.grounding.audio.projector import (
    AudioSynthesisVerificationResult,
    SymbolicAudioProjector,
)
from hbllm.hcir.grounding.audio.refiner import (
    AudioRefinementResult,
    RefinementCandidateOutcome,
    SymbolicAudioRefiner,
)

__all__ = [
    "AcousticDiscoveryResult",
    "AcousticStructureAssessor",
    "AudioDeRenderResult",
    "AudioEvidenceBlobStore",
    "AudioRefinementResult",
    "AudioSynthesisVerificationResult",
    "AudioToSymbolicDeRenderer",
    "RawAudioPrimitive",
    "RefinementCandidateOutcome",
    "SymbolicAudioProjector",
    "SymbolicAudioRefiner",
    "build_structural_vector",
    "compute_audio_temporal_alignment",
    "compute_segmented_audio_residuals",
    "evaluate_audio_verification",
    "extract_audio_window_signature",
    "extract_residual_audio_primitives",
]
