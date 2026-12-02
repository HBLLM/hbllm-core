"""Isolated LLM teacher scaffold plugin (outside hbllm/hcir/).

Provides temporary fallback & verified parallel distillation into HCIR
until Pure-HCIR autonomy reaches the retirement threshold (>= 98%).
"""

from __future__ import annotations

from plugins.llm_scaffold.dense_vector_plugin import (
    OpenAICompatibleDenseVectorIndex,
    attach_dense_vector_index_from_env,
)
from plugins.llm_scaffold.local_teacher import LocalHFTeacher, parse_teacher_json
from plugins.llm_scaffold.nvidia_teacher import (
    DEFAULT_NVIDIA_BASE_URL,
    DEFAULT_NVIDIA_MODEL,
    NvidiaNIMTeacher,
)
from plugins.llm_scaffold.teacher import (
    DEFAULT_LOCAL_CHECKPOINT,
    AutonomyTracker,
    LLMTeacherScaffold,
)
from plugins.llm_scaffold.transducer_provider import (
    MAX_TRANSDUCER_CONTEXT_TOKENS,
    BoundedArtifactUnitSynthesizer,
    BoundedEvidenceRealizer,
    BoundedLLMTransducerProvider,
    BoundedNeuralClaimExtractor,
    attach_bounded_transducer_from_env,
)

__all__ = [
    "DEFAULT_LOCAL_CHECKPOINT",
    "DEFAULT_NVIDIA_BASE_URL",
    "DEFAULT_NVIDIA_MODEL",
    "MAX_TRANSDUCER_CONTEXT_TOKENS",
    "AutonomyTracker",
    "BoundedArtifactUnitSynthesizer",
    "BoundedEvidenceRealizer",
    "BoundedLLMTransducerProvider",
    "BoundedNeuralClaimExtractor",
    "LLMTeacherScaffold",
    "LocalHFTeacher",
    "NvidiaNIMTeacher",
    "OpenAICompatibleDenseVectorIndex",
    "attach_bounded_transducer_from_env",
    "attach_dense_vector_index_from_env",
    "parse_teacher_json",
]
