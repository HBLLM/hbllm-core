"""Vision Perception Adapter — concrete UnifiedPerceptionProvider wrapping SigLIP.

Converts visual inputs into typed VisualAssessment observations without coupling
the vision model directly to HCIR.
"""

from __future__ import annotations

import logging
from typing import Any

from hbllm.hcir.types import Provenance
from hbllm.perception.providers.evidence import (
    CandidateRanking,
    EpistemicEvidenceProfile,
    VisualAssessment,
    VisualEvidence,
)
from hbllm.perception.providers.siglip_provider import SigLIPVisionProvider
from hbllm.runtime.providers.capability import ProviderCapability

logger = logging.getLogger(__name__)


class VisionPerceptionAdapter:
    """Concrete perception adapter wrapping SigLIPVisionProvider.

    Conforms to ``UnifiedPerceptionProvider``.
    Produces ``VisualAssessment`` instances that ``EvidenceNormalizer``
    converts to canonical ``PerceptualEvidenceNode`` objects.

    Usage::

        adapter = VisionPerceptionAdapter()
        await adapter.initialize()
        assessments = await adapter.observe(image_input)
    """

    def __init__(
        self,
        provider_id: str = "siglip_vision",
        model_name: str = "google/siglip-base-patch16-224",
        device: str | None = None,
        underlying_provider: SigLIPVisionProvider | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._model_name = model_name
        self._device = device
        self._provider = underlying_provider or SigLIPVisionProvider(
            model_name=model_name,
            device=device,
        )

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for SigLIP visual embedding perception."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="perception",
            capabilities=["visual_embedding"],
            modalities=["visual"],
            latency_profile="low",
            quality_profile="high",
            memory_requirement_mb=400,
            hardware_requirements=["cpu", "cuda", "mps"],
            requires_network=False,
            precision="fp32",
        )

    async def initialize(self) -> None:
        """Delegate initialization to underlying provider when available."""
        init_fn = getattr(self._provider, "initialize", None)
        if callable(init_fn):
            await init_fn()
        logger.info("Initializing VisionPerceptionAdapter (model=%s)", self._model_name)

    async def shutdown(self) -> None:
        """Release vision model resources via provider shutdown lifecycle."""
        shutdown_fn = getattr(self._provider, "shutdown", None)
        if callable(shutdown_fn):
            await shutdown_fn()
        else:
            self._provider._model = None
            self._provider._processor = None
        logger.info("Shutdown VisionPerceptionAdapter (%s)", self._provider_id)

    async def observe(self, input_data: Any) -> list[VisualAssessment]:
        """Produce typed visual observations from input image data without fabricated rankings."""
        try:
            embedding = await self._provider.encode(input_data)
            actual_engine = getattr(embedding, "model_id", "") or self._model_name
            evidence = VisualEvidence(
                embedding=embedding,
                provenance=Provenance(
                    created_by=self._provider_id,
                    engine=actual_engine,
                    source_type="observed",
                ),
                image_hash=getattr(embedding, "image_hash", ""),
            )

            assessment = VisualAssessment(
                evidence=evidence,
                candidate_concepts=[],
                ranking=CandidateRanking.from_scores([]),
                epistemic_profile=EpistemicEvidenceProfile(
                    label_provenance=0.0,
                    perceptual_similarity=0.0,
                    evidence_strength=0.0,
                    source_reliability=0.95,
                ),
            )
            return [assessment]
        except Exception as e:
            logger.error("VisionPerceptionAdapter observation failed: %s", e)
            return []
