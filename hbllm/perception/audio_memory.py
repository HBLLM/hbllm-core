"""Audio Memory — acoustic embedding index for one-shot learning.

Analogous to VisualMemory. Stores audio embeddings and supports
cosine-similarity search for observation matching and concept
prototype acceleration.

Architecture:
    Observation-first index:
        All embeddings are stored as observations.
        Concept prototypes are derived from observations.

    Memory never mutates HCIR. It is a local index that the
    AudioPerceptionRuntime queries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from hbllm.perception.providers.audio_types import AudioEmbedding

logger = logging.getLogger(__name__)


@dataclass
class AudioObservationEntry:
    """A stored audio observation in the memory index.

    Attributes:
        observation_id: Unique observation ID.
        embedding: The audio embedding vector.
        concept_label: Label (if assigned to a concept).
        metadata: Additional metadata.

    """

    observation_id: str = ""
    embedding: np.ndarray = field(default_factory=lambda: np.array([]))
    concept_label: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    tenant_id: str = "default"
    principal_id: str | None = None
    model_name: str = ""
    embedding_dim: int = 0


@dataclass
class AudioConceptPrototype:
    """Running-average prototype for an acoustic concept.

    Attributes:
        concept_label: The label for this concept.
        prototype: L2-normalized centroid of all exemplars.
        observation_count: Number of exemplars.
        exemplar_refs: References to exemplar observation IDs.

    """

    concept_label: str = ""
    prototype: np.ndarray = field(default_factory=lambda: np.array([]))
    observation_count: int = 0
    exemplar_refs: list[str] = field(default_factory=list)
    tenant_id: str = "default"
    principal_id: str | None = None
    model_name: str = ""
    embedding_dim: int = 0


@dataclass
class AudioSearchResult:
    """Result of a similarity search.

    Attributes:
        observation_id: Matched observation ID.
        similarity: Cosine similarity score.
        concept_label: Label of matched observation (if any).

    """

    observation_id: str = ""
    similarity: float = 0.0
    concept_label: str | None = None


class AudioMemory:
    """Audio embedding index — observation-first with prototype acceleration.

    Usage::

        memory = AudioMemory()
        memory.store_observation("obs1", embedding, concept_label="doorbell")
        results = memory.search_observations(query_embedding, top_k=5)

    """

    def __init__(
        self,
        max_exemplars_per_concept: int = 20,
        *,
        max_observations: int = 10_000,
    ) -> None:
        self._observations: dict[str, AudioObservationEntry] = {}
        self._prototypes: dict[str, AudioConceptPrototype] = {}
        self._max_exemplars = max_exemplars_per_concept
        self._max_observations = max(1, int(max_observations))

    @staticmethod
    def _entry_model(embedding: AudioEmbedding) -> str:
        model = str(
            getattr(embedding, "model_id", "")
            or getattr(embedding, "model_name", "")
            or getattr(embedding, "model", "")
            or ""
        )
        space = str(getattr(embedding, "space_id", "") or "")
        return f"{model}::{space}" if space else model

    # ── Observation storage ────────────────────────────────────────────

    def store_observation(
        self,
        observation_id: str,
        embedding: AudioEmbedding,
        concept_label: str | None = None,
        metadata: dict[str, str] | None = None,
        *,
        tenant_id: str = "default",
        principal_id: str | None = None,
    ) -> None:
        """Store a tenant/principal-scoped audio observation with bounded retention (MM-048)."""
        vec = np.array(embedding.vector, dtype=np.float32)
        if (
            observation_id not in self._observations
            and len(self._observations) >= self._max_observations
        ):
            oldest_id = next(iter(self._observations))
            self._observations.pop(oldest_id, None)
        entry = AudioObservationEntry(
            observation_id=observation_id,
            embedding=vec,
            concept_label=concept_label,
            metadata=metadata or {},
            tenant_id=tenant_id,
            principal_id=principal_id,
            model_name=self._entry_model(embedding),
            embedding_dim=int(vec.shape[0]) if vec.ndim >= 1 else 0,
        )
        self._observations[observation_id] = entry

    def search_observations(
        self,
        query: AudioEmbedding,
        top_k: int = 5,
        concept_filter: str | None = None,
        *,
        tenant_id: str = "default",
        principal_id: str | None = None,
    ) -> list[AudioSearchResult]:
        """Search compatible observations within tenant/principal scope by cosine similarity."""
        query_vec = np.array(query.vector, dtype=np.float32)
        query_model = self._entry_model(query)
        results: list[AudioSearchResult] = []

        for entry in self._observations.values():
            if entry.tenant_id != tenant_id:
                continue
            if principal_id is not None and entry.principal_id != principal_id:
                continue
            if concept_filter and entry.concept_label != concept_filter:
                continue
            if query_model and entry.model_name and entry.model_name != query_model:
                continue
            if query_vec.shape != entry.embedding.shape:
                continue
            sim = float(np.dot(query_vec, entry.embedding))
            results.append(
                AudioSearchResult(
                    observation_id=entry.observation_id,
                    similarity=sim,
                    concept_label=entry.concept_label,
                ),
            )

        results.sort(key=lambda r: r.similarity, reverse=True)
        return results[:top_k]

    # ── Prototype management ───────────────────────────────────────────

    def store_prototype(
        self,
        concept_label: str,
        embedding: AudioEmbedding,
        *,
        tenant_id: str = "default",
        principal_id: str | None = None,
    ) -> None:
        """Store or initialize a tenant/principal-scoped concept prototype."""
        vec = np.array(embedding.vector, dtype=np.float32)
        self._prototypes[concept_label] = AudioConceptPrototype(
            concept_label=concept_label,
            prototype=vec,
            observation_count=1,
            exemplar_refs=[],
            tenant_id=tenant_id,
            principal_id=principal_id,
            model_name=self._entry_model(embedding),
            embedding_dim=int(vec.shape[0]) if vec.ndim >= 1 else 0,
        )

    def update_prototype(
        self,
        concept_label: str,
        new_embedding: AudioEmbedding,
        *,
        tenant_id: str = "default",
        principal_id: str | None = None,
    ) -> None:
        """Update prototype with running average (preserving scope & model compatibility)."""
        if concept_label not in self._prototypes:
            self.store_prototype(
                concept_label, new_embedding, tenant_id=tenant_id, principal_id=principal_id
            )
            return

        proto = self._prototypes[concept_label]
        if proto.tenant_id != tenant_id:
            return
        if principal_id is not None and proto.principal_id != principal_id:
            return
        new_model = self._entry_model(new_embedding)
        if new_model and proto.model_name and proto.model_name != new_model:
            return
        new_vec = np.array(new_embedding.vector, dtype=np.float32)
        if new_vec.shape != proto.prototype.shape:
            return
        n = proto.observation_count
        updated = (proto.prototype * n + new_vec) / (n + 1)
        norm = np.linalg.norm(updated)
        if norm > 0:
            updated = updated / norm
        proto.prototype = updated
        proto.observation_count = n + 1

    def search_prototypes(
        self,
        query: AudioEmbedding,
        top_k: int = 5,
        *,
        tenant_id: str = "default",
        principal_id: str | None = None,
    ) -> list[AudioSearchResult]:
        """Search compatible concept prototypes within tenant/principal scope."""
        query_vec = np.array(query.vector, dtype=np.float32)
        query_model = self._entry_model(query)
        results: list[AudioSearchResult] = []

        for proto in self._prototypes.values():
            if proto.tenant_id != tenant_id:
                continue
            if principal_id is not None and proto.principal_id != principal_id:
                continue
            if query_model and proto.model_name and proto.model_name != query_model:
                continue
            if query_vec.shape != proto.prototype.shape:
                continue
            sim = float(np.dot(query_vec, proto.prototype))
            results.append(
                AudioSearchResult(
                    observation_id="",
                    similarity=sim,
                    concept_label=proto.concept_label,
                ),
            )

        results.sort(key=lambda r: r.similarity, reverse=True)
        return results[:top_k]

    def add_exemplar(
        self,
        concept_label: str,
        observation_id: str,
        embedding: AudioEmbedding,
        min_diversity: float = 0.1,
    ) -> bool:
        """Add an exemplar to a concept with diversity enforcement.

        Args:
            concept_label: Concept to add to.
            observation_id: The observation being added.
            embedding: Embedding of the new exemplar.
            min_diversity: Minimum distance from existing exemplars.

        Returns:
            True if added, False if too similar or at capacity.

        """
        if concept_label not in self._prototypes:
            return False

        proto = self._prototypes[concept_label]
        if len(proto.exemplar_refs) >= self._max_exemplars:
            return False

        # Check diversity against existing exemplars
        new_vec = np.array(embedding.vector, dtype=np.float32)
        for ref in proto.exemplar_refs:
            if ref in self._observations:
                existing = self._observations[ref].embedding
                sim = float(np.dot(new_vec, existing))
                if 1.0 - sim < min_diversity:
                    return False

        proto.exemplar_refs.append(observation_id)
        self.update_prototype(concept_label, embedding)
        return True

    # ── Stats ──────────────────────────────────────────────────────────

    @property
    def observation_count(self) -> int:
        """Total observations in memory."""
        return len(self._observations)

    @property
    def concept_count(self) -> int:
        """Total concepts with prototypes."""
        return len(self._prototypes)
