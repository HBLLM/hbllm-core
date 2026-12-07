"""Governed Layer-0 multimodal correlation & book-knowledge bridge capabilities.

Exposes:
- ``multimodal.correlate_scene``: Commit ``CORRELATES_WITH`` edges across Vision, Motion,
  Audio, and Sensory percepts within temporal proximity via ``CrossModalBindingEngine``.
- ``multimodal.bind_book_knowledge``: Bind scene percepts & words to book ``ConceptNode``s
  and ``GroundedConceptNode``s via ``MultimodalKnowledgeBridge``.
- ``multimodal.verify_book_beliefs``: Verify book ``BeliefNode`` claims empirically against
  live measurements and emit ``SUPPORTS`` / ``CONTRADICTS`` + ``PredictionErrorNode``s.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.workspace import HCIRWorkspaceState

MULTIMODAL_CAPABILITIES: tuple[str, ...] = (
    "multimodal.correlate_scene",
    "multimodal.bind_book_knowledge",
    "multimodal.verify_book_beliefs",
)


class MultimodalCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``multimodal.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "multimodal.correlate_scene",
        workspace: HCIRWorkspaceState | None = None,
        bridge: MultimodalKnowledgeBridge | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._bridge = bridge or MultimodalKnowledgeBridge()

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"
        ws = params.get("workspace") or self._workspace
        if ws is None:
            raise ValueError(f"{cap} requires a workspace instance")

        if cap == "multimodal.correlate_scene":
            gap_s = float(params.get("max_temporal_gap_s", 2.0))
            max_edges = int(params.get("max_edges", 128))
            corrs = CrossModalBindingEngine(max_temporal_gap_s=gap_s).commit_correlations(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
                max_edges=max_edges,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "correlations_count": len(corrs),
            }

        if cap == "multimodal.bind_book_knowledge":
            raw_labels = params.get("ostensive_labels")
            ostensive: dict[str, Sequence[str]] | None = None
            if isinstance(raw_labels, Mapping):
                ostensive = {
                    str(k): ([str(v)] if isinstance(v, str) else [str(x) for x in v])
                    for k, v in raw_labels.items()
                }
            res = self._bridge.commit_scene_to_book_knowledge(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
                lexicon=params.get("lexicon"),
                ostensive_labels=ostensive,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "linked_concept_ids": list(res.linked_concept_ids),
                "grounded_concept_ids": list(res.grounded_concept_ids),
                "linked_percept_ids": list(res.linked_percept_ids),
                "bound_words": list(res.bound_words),
            }

        if cap == "multimodal.verify_book_beliefs":
            checks = self._bridge.commit_book_verification(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "checks": [
                    {
                        "belief_id": c.belief_id,
                        "statement": c.statement,
                        "verdict": c.verdict,
                        "evidence_node_ids": list(c.evidence_node_ids),
                        "measured_value": c.measured_value,
                        "expected_summary": c.expected_summary,
                    }
                    for c in checks
                ],
            }

        raise ValueError(f"Unsupported multimodal capability: {cap!r}")


__all__ = ["MULTIMODAL_CAPABILITIES", "MultimodalCapabilityExecutor"]
