"""Tests for Audio Memory — Wave A3."""

from __future__ import annotations

import numpy as np

from hbllm.perception.audio_memory import AudioMemory

# ═══════════════════════════════════════════════════════════════════════════
# Audio Memory
# ═══════════════════════════════════════════════════════════════════════════


class TestAudioMemory:
    """Tests for AudioMemory — observation-first index."""

    def _make_embedding(self, seed: int = 0, dim: int = 8):
        from hbllm.perception.providers.audio_types import AudioEmbedding

        rng = np.random.RandomState(seed)  # noqa: NPY002
        vec = rng.randn(dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        return AudioEmbedding(
            vector=vec.tolist(),
            model_id="test",
            space_id="test",
            dimensions=dim,
        )

    def test_store_and_search(self) -> None:
        memory = AudioMemory()
        emb = self._make_embedding(seed=42)
        memory.store_observation("obs1", emb, concept_label="doorbell")

        results = memory.search_observations(emb, top_k=5)
        assert len(results) == 1
        assert results[0].observation_id == "obs1"
        assert results[0].similarity > 0.99

    def test_search_sorted(self) -> None:
        memory = AudioMemory()
        for i in range(5):
            memory.store_observation(f"obs{i}", self._make_embedding(seed=i))

        query = self._make_embedding(seed=2)
        results = memory.search_observations(query, top_k=3)
        assert len(results) == 3
        # First result should be the exact match
        assert results[0].observation_id == "obs2"
        assert results[0].similarity > results[1].similarity

    def test_concept_filter(self) -> None:
        memory = AudioMemory()
        memory.store_observation("obs1", self._make_embedding(0), "doorbell")
        memory.store_observation("obs2", self._make_embedding(1), "alarm")

        results = memory.search_observations(
            self._make_embedding(0),
            concept_filter="doorbell",
        )
        assert len(results) == 1
        assert results[0].concept_label == "doorbell"

    def test_prototype_store_and_search(self) -> None:
        memory = AudioMemory()
        emb = self._make_embedding(seed=10)
        memory.store_prototype("siren", emb)

        results = memory.search_prototypes(emb)
        assert len(results) == 1
        assert results[0].concept_label == "siren"
        assert results[0].similarity > 0.99

    def test_prototype_running_average(self) -> None:
        memory = AudioMemory()
        e1 = self._make_embedding(seed=10)
        e2 = self._make_embedding(seed=11)
        memory.store_prototype("test", e1)
        memory.update_prototype("test", e2)

        assert memory._prototypes["test"].observation_count == 2

    def test_exemplar_diversity(self) -> None:
        memory = AudioMemory()
        emb = self._make_embedding(seed=0)
        memory.store_prototype("test", emb)
        memory._prototypes["test"].exemplar_refs = []

        # Add first exemplar
        obs_emb = self._make_embedding(seed=0)
        memory.store_observation("obs0", obs_emb)
        added = memory.add_exemplar("test", "obs0", obs_emb)
        assert added

        # Try adding identical — too similar
        obs_emb2 = self._make_embedding(seed=0)
        memory.store_observation("obs1", obs_emb2)
        added2 = memory.add_exemplar("test", "obs1", obs_emb2)
        assert not added2

    def test_observation_count(self) -> None:
        memory = AudioMemory()
        assert memory.observation_count == 0
        memory.store_observation("obs1", self._make_embedding(0))
        assert memory.observation_count == 1

    def test_concept_count(self) -> None:
        memory = AudioMemory()
        assert memory.concept_count == 0
        memory.store_prototype("doorbell", self._make_embedding(0))
        assert memory.concept_count == 1
