"""Tests for Perception Providers — V1.

Validates:
    - VisionNode fallback embedding behavior
    - VisualObservationNode and VisualConceptNode HCIR integration
"""

from __future__ import annotations

from hbllm.hcir.graph import (
    NODE_TYPE_REGISTRY,
    HCIRNodeType,
    VisualConceptNode,
    VisualObservationNode,
)

# ═══════════════════════════════════════════════════════════════════════════
# HCIR Visual Node Types
# ═══════════════════════════════════════════════════════════════════════════


class TestVisualObservationNode:
    def test_creation(self) -> None:
        node = VisualObservationNode(
            embedding_ref="vobs_abc123",
            embedding_space="siglip-image",
            embedding_model="siglip",
            image_hash="hash456",
        )
        assert node.node_type == HCIRNodeType.VISUAL_OBSERVATION
        assert node.embedding_ref == "vobs_abc123"
        assert node.embedding_space == "siglip-image"

    def test_inherits_observation(self) -> None:
        from hbllm.hcir.graph import ObservationNode

        node = VisualObservationNode()
        assert isinstance(node, ObservationNode)

    def test_in_registry(self) -> None:
        assert HCIRNodeType.VISUAL_OBSERVATION in NODE_TYPE_REGISTRY
        assert NODE_TYPE_REGISTRY[HCIRNodeType.VISUAL_OBSERVATION] is VisualObservationNode


class TestVisualConceptNode:
    def test_creation(self) -> None:
        node = VisualConceptNode(
            label="screwdriver",
            definition="A hand tool for screws",
            prototype_ref="vproto_abc",
            embedding_space="siglip-image",
            observation_count=3,
            exemplar_refs=["vobs_1", "vobs_2", "vobs_3"],
        )
        assert node.node_type == HCIRNodeType.VISUAL_CONCEPT
        assert node.label == "screwdriver"
        assert node.prototype_ref == "vproto_abc"
        assert len(node.exemplar_refs) == 3

    def test_inherits_concept(self) -> None:
        from hbllm.hcir.graph import ConceptNode

        node = VisualConceptNode()
        assert isinstance(node, ConceptNode)

    def test_in_registry(self) -> None:
        assert HCIRNodeType.VISUAL_CONCEPT in NODE_TYPE_REGISTRY
        assert NODE_TYPE_REGISTRY[HCIRNodeType.VISUAL_CONCEPT] is VisualConceptNode

    def test_default_fields(self) -> None:
        node = VisualConceptNode()
        assert node.observation_count == 0
        assert node.exemplar_refs == []
        assert node.aliases == []
        assert node.contexts == []
        assert node.last_seen == 0.0


# ═══════════════════════════════════════════════════════════════════════════
# VisionNode Provider Delegation
# ═══════════════════════════════════════════════════════════════════════════


class TestVisionNodeProviderDelegation:
    def test_default_no_provider(self) -> None:
        """VisionNode fails closed without provider; explicit opt-in enables hash fallback (MM-027)."""
        from hbllm.perception.vision_node import VisionNode

        node = VisionNode("test_vision")
        assert node._vision_provider is None
        assert node._embed_image("test_image_path") == []

        opt_in = VisionNode("test_vision_opt_in", allow_hash_embedding_fallback=True)
        result = opt_in._embed_image("test_image_path")
        assert len(result) == 768
