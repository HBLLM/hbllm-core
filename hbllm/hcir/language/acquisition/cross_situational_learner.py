"""Cross-Situational Learner & State Transition Grounding (A17, LICC-020)."""

from __future__ import annotations

from typing import Any

from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    EvidenceSourceType,
    LexicalEvidence,
    LexicalHypothesisSet,
    LexicalTargetType,
)
from hbllm.hcir.language.acquisition.scoring import apply_evidence_to_candidate


class CrossSituationalLearner:
    """Discovers lexical groundings across scenes, transitions, and contexts."""

    def __init__(
        self,
        graph: CognitiveGraph,
        concept_registry: GroundedConceptRegistry | None = None,
    ) -> None:
        self._graph = graph
        self._concept_registry = concept_registry or GroundedConceptRegistry(graph)

    def observe_situated_token(
        self,
        token: str,
        hypothesis_set: LexicalHypothesisSet,
        visible_entity_ids: list[str],
        spatial_edges: list[tuple[str, str, str]] | None = None,
        state_delta: dict[str, Any] | None = None,
        language: str = "en",
        timestamp: float = 0.0,
        *,
        speaker: str = "observer",
        scene_id: str = "",
        correlation_group: str = "",
        source_trust: float = 1.0,
    ) -> list[LexicalEvidence]:
        """Process a situated token once per scene per distinct candidate target."""
        if hypothesis_set.language != language:
            raise ValueError(
                f"hypothesis_set.language '{hypothesis_set.language}' does not match '{language}'"
            )

        unique_entity_ids = list(dict.fromkeys(visible_entity_ids))
        generated_evidence: list[LexicalEvidence] = []
        seen_scene_targets: set[tuple[LexicalTargetType, str]] = set()

        def _emit_positive(
            *,
            source_type: EvidenceSourceType,
            target_type: LexicalTargetType,
            target_id: str,
            cand_value: Any,
            ev_value: Any,
            ev_delta: dict[str, Any] | None = None,
        ) -> None:
            key = (target_type, target_id)
            if key in seen_scene_targets:
                return
            seen_scene_targets.add(key)
            cand = hypothesis_set.add_or_get_candidate(
                target_type=target_type,
                target_id=target_id,
                target_value=cand_value,
                timestamp=timestamp,
            )
            ev = LexicalEvidence(
                source_type=source_type,
                token=token,
                language=language,
                target_type=target_type,
                target_id=target_id,
                target_value=ev_value,
                is_positive=True,
                context_entities=unique_entity_ids,
                state_delta=dict(ev_delta or {}),
                speaker=speaker,
                tenant_id=hypothesis_set.tenant_id,
                scene_id=scene_id,
                correlation_group=correlation_group,
                source_trust=source_trust,
                timestamp=timestamp,
            )
            apply_evidence_to_candidate(cand, ev)
            generated_evidence.append(ev)

        # 1. Candidate generation deduplicated per candidate in a shared scene (LICC-020)
        for entity_id in unique_entity_ids:
            entity = self._graph.get_node(entity_id)
            if not isinstance(entity, PhysicalEntityNode):
                continue
            props = (
                entity.properties
                if hasattr(entity, "properties") and isinstance(entity.properties, dict)
                else entity.observed_properties
            )
            _emit_positive(
                source_type=EvidenceSourceType.CROSS_SITUATIONAL,
                target_type=LexicalTargetType.INDIVIDUAL,
                target_id=entity_id,
                cand_value={"entity_type": entity.entity_type},
                ev_value=entity_id,
            )
            cat_name = entity.entity_type
            _emit_positive(
                source_type=EvidenceSourceType.CROSS_SITUATIONAL,
                target_type=LexicalTargetType.CONCEPT,
                target_id=cat_name,
                cand_value={"shape": props.get("shape", cat_name)},
                ev_value=cat_name,
            )
            for prop_key, prop_val in props.items():
                if prop_key in ("freshness", "timestamp", "location", "shape") or not isinstance(
                    prop_val, (str, int, float)
                ):
                    continue
                _emit_positive(
                    source_type=EvidenceSourceType.CROSS_SITUATIONAL,
                    target_type=LexicalTargetType.PROPERTY,
                    target_id=f"{prop_key}:{prop_val}",
                    cand_value={prop_key: prop_val},
                    ev_value={prop_key: prop_val},
                )

        # 2. Spatial relations
        if spatial_edges:
            for src_id, rel_type, tgt_id in spatial_edges:
                _emit_positive(
                    source_type=EvidenceSourceType.SPATIAL_RELATIONAL,
                    target_type=LexicalTargetType.RELATION,
                    target_id=f"relation:{rel_type.lower()}",
                    cand_value={"relation": rel_type, "source": src_id, "target": tgt_id},
                    ev_value=rel_type,
                )

        # 3. State transitions (Actions & Events)
        if state_delta:
            action_name = str(
                state_delta.get("action", state_delta.get("transition", "transition"))
            )
            is_agentive = state_delta.get("agentive", True)
            target_type = LexicalTargetType.ACTION if is_agentive else LexicalTargetType.EVENT
            _emit_positive(
                source_type=EvidenceSourceType.ACTION_TRANSITION,
                target_type=target_type,
                target_id=f"transition:{action_name.lower()}",
                cand_value=state_delta,
                ev_value=state_delta,
                ev_delta=state_delta,
            )

        # 4. Distractor pruning for absent individual instances
        for candidate in hypothesis_set.candidates:
            if (
                candidate.target_type == LexicalTargetType.INDIVIDUAL
                and candidate.target_id not in unique_entity_ids
            ):
                ev_neg = LexicalEvidence(
                    source_type=EvidenceSourceType.CROSS_SITUATIONAL,
                    token=token,
                    language=language,
                    target_type=LexicalTargetType.INDIVIDUAL,
                    target_id=candidate.target_id,
                    target_value=candidate.target_id,
                    is_positive=False,
                    context_entities=unique_entity_ids,
                    speaker=speaker,
                    tenant_id=hypothesis_set.tenant_id,
                    scene_id=scene_id,
                    source_trust=source_trust,
                    timestamp=timestamp,
                )
                apply_evidence_to_candidate(candidate, ev_neg)
                generated_evidence.append(ev_neg)

        return generated_evidence
