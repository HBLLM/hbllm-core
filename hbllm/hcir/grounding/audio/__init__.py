"""Bidirectional Audio (general sounds + speech) <-> Symbolic Sound Graph <-> Soundscape."""

from __future__ import annotations

from hbllm.hcir.grounding.audio.causal_grounding import (
    CausalCrossModalGrounder,
    CausalGroundingAssessment,
    CausalGroundingResult,
    summarize_grounding_evidence,
)
from hbllm.hcir.grounding.audio.committer import (
    AudioHypothesisCommitter,
    AudioPromotionResult,
)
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
from hbllm.hcir.grounding.audio.motif_learner import (
    AcousticMotifDescriptor,
    EmergentAcousticSymbolLearner,
    MotifConsolidationResult,
    MotifMatchResult,
    MotifRepresentationMode,
    motif_distance,
)
from hbllm.hcir.grounding.audio.predictor import (
    AcousticPrediction,
    AcousticTransitionPredictor,
    PredictiveVerificationResult,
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
    "AcousticMotifDescriptor",
    "AcousticPrediction",
    "AcousticStructureAssessor",
    "AcousticTransitionPredictor",
    "AudioDeRenderResult",
    "AudioEvidenceBlobStore",
    "AudioHypothesisCommitter",
    "AudioPromotionResult",
    "AudioRefinementResult",
    "AudioSynthesisVerificationResult",
    "AudioToSymbolicDeRenderer",
    "CausalCrossModalGrounder",
    "CausalGroundingAssessment",
    "CausalGroundingResult",
    "EmergentAcousticSymbolLearner",
    "MotifConsolidationResult",
    "MotifMatchResult",
    "MotifRepresentationMode",
    "PredictiveVerificationResult",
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
    "motif_distance",
    "summarize_grounding_evidence",
]
