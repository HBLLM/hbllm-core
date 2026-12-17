"""Unified Lexicon Acquisition Loop (A17, HB-073, LICC-019, LICC-020).

Orchestrates cross-situational observation, ostensive teaching, contrastive
learning, teacher mistake revision, and durable sense/construction commits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, ConstructionNode, NodeLifecycle
from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.language.acquisition.construction_inducer import CompositionalConstructionLearner
from hbllm.hcir.language.acquisition.contrastive_learner import ContrastiveLearner
from hbllm.hcir.language.acquisition.cross_situational_learner import CrossSituationalLearner
from hbllm.hcir.language.acquisition.grounded_lexicon import (
    GroundedLexicon,
    GroundingResult,
    RealizationResult,
)
from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    LexicalCandidateStatus,
    LexicalEvidence,
    LexicalHypothesisSet,
    LexicalTargetType,
)
from hbllm.hcir.language.acquisition.ostensive_teacher import OstensiveTeacher
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

logger = logging.getLogger(__name__)


@dataclass
class AcquisitionCycleResult:
    """Summary metrics of a lexical acquisition cycle."""

    evidences_processed: int = 0
    hypotheses_updated: int = 0
    senses_committed: int = 0
    senses_contradicted: int = 0


class LexiconAcquisitionLoop:
    """Top-level lexical acquisition loop connecting situated learning to HCIR."""

    def __init__(
        self,
        graph: CognitiveGraph,
        concept_registry: GroundedConceptRegistry | None = None,
        *,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        tenant_id: str = "default",
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace
        self._tenant_id = tenant_id or "default"
        self._concept_registry = concept_registry or GroundedConceptRegistry(graph)
        self._lexicon = GroundedLexicon(
            graph,
            workspace=workspace,
            tiered_workspace=tiered_workspace,
            tenant_id=self._tenant_id,
        )
        self._cross_situational = CrossSituationalLearner(graph, self._concept_registry)
        self._contrastive = ContrastiveLearner()
        self._ostensive = OstensiveTeacher(graph)
        self._construction_learner = CompositionalConstructionLearner(
            graph, tenant_id=self._tenant_id
        )
        self._event_log: list[LexicalEvidence] = []
        self._seen_event_ids: set[str] = set()

    @property
    def lexicon(self) -> GroundedLexicon:
        return self._lexicon

    @property
    def cross_situational_learner(self) -> CrossSituationalLearner:
        return self._cross_situational

    @property
    def contrastive_learner(self) -> ContrastiveLearner:
        return self._contrastive

    @property
    def ostensive_teacher(self) -> OstensiveTeacher:
        return self._ostensive

    @property
    def construction_learner(self) -> CompositionalConstructionLearner:
        return self._construction_learner

    @property
    def event_history(self) -> list[LexicalEvidence]:
        return list(self._event_log)

    def sync_workspace(
        self,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        """Attach writable stores and hydrate durable lexical state."""
        if workspace is not None:
            self._workspace = workspace
        if tiered_workspace is not None:
            self._tiered_workspace = tiered_workspace
        self._lexicon.sync_workspace(workspace=workspace, tiered_workspace=tiered_workspace)

    def _append_unique_events(self, events: list[LexicalEvidence]) -> None:
        for ev in events:
            if ev.id not in self._seen_event_ids:
                self._seen_event_ids.add(ev.id)
                self._event_log.append(ev)

    def _sync_winner_sense(
        self,
        *,
        token: str,
        language: str,
        hyp_set: LexicalHypothesisSet,
        timestamp: float,
        min_margin: float = 0.15,
    ) -> None:
        winner = hyp_set.winner
        if winner and winner.status == LexicalCandidateStatus.GROUNDED:
            if hyp_set.margin_of_victory >= min_margin:
                self._lexicon.commit_sense(
                    token=token,
                    target_type=winner.target_type,
                    target_id=winner.target_id,
                    language=language,
                    target_value=winner.target_value,
                    supporting_evidence_ids=winner.evidence_ids,
                    contradicting_evidence_ids=winner.contradiction_ids,
                    comprehension_confidence=winner.confidence,
                    generation_confidence=max(0.0, winner.confidence - 0.05),
                    status=LexicalCandidateStatus.GROUNDED,
                    timestamp=timestamp,
                    independent_source_count=max(1, len(winner.independent_sources)),
                    effective_sample_size=max(1.0, winner.effective_sample_size),
                    extra_nodes=[self._lexicon._hyp_set_to_concept_node(hyp_set)],
                )
                return
        self._lexicon.persist_hypothesis_set(hyp_set)

    # ── High-Level Learning APIs ──────────────────────────────────────

    def observe_scene(
        self,
        utterance_tokens: list[str],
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
        """Observe unique tokens spoken in a situated scene."""
        all_evidence: list[LexicalEvidence] = []
        unique_tokens = list(dict.fromkeys(t.strip() for t in utterance_tokens if t and t.strip()))

        for token in unique_tokens:
            if token.lower() in ("the", "a", "an", "this", "that", "it", "is", "look", "at"):
                continue

            hyp_set = self._lexicon.get_or_create_hypothesis_set(token, language=language)
            evidences = self._cross_situational.observe_situated_token(
                token=token,
                hypothesis_set=hyp_set,
                visible_entity_ids=visible_entity_ids,
                spatial_edges=spatial_edges,
                state_delta=state_delta,
                language=language,
                timestamp=timestamp,
                speaker=speaker,
                scene_id=scene_id,
                correlation_group=correlation_group,
                source_trust=source_trust,
            )
            all_evidence.extend(evidences)
            self._append_unique_events(evidences)
            self._sync_winner_sense(
                token=token,
                language=language,
                hyp_set=hyp_set,
                timestamp=timestamp,
                min_margin=0.15,
            )

        return all_evidence

    def teach_ostensive(
        self,
        token: str,
        entity_id: str,
        language: str = "en",
        timestamp: float = 0.0,
        *,
        speaker: str = "teacher",
        scene_id: str = "",
        source_trust: float = 1.0,
    ) -> LexicalEvidence:
        """Explicit teacher presentation: 'This is a <token>'."""
        hyp_set = self._lexicon.get_or_create_hypothesis_set(token, language=language)
        ev = self._ostensive.teach_positive(
            token=token,
            hypothesis_set=hyp_set,
            entity_id=entity_id,
            language=language,
            speaker=speaker,
            timestamp=timestamp,
            scene_id=scene_id,
            source_trust=source_trust,
        )
        self._append_unique_events([ev])
        self._sync_winner_sense(
            token=token,
            language=language,
            hyp_set=hyp_set,
            timestamp=timestamp,
            min_margin=0.0,
        )
        return ev

    def _deprecate_dependent_constructions(
        self,
        *,
        token: str,
        incorrect_target: str,
        language: str,
    ) -> None:
        target_ws, grant = self._lexicon._persist_target()
        if target_ws is None:
            return
        g = getattr(target_ws, "graph", None)
        if g is None:
            return
        norm = token.strip().lower()
        ops: list[TransactionOperation] = []
        for node in g.nodes_by_type(HCIRNodeType.CONSTRUCTION):
            if not isinstance(node, ConstructionNode):
                continue
            if node.language != language:
                continue
            if norm not in {t.lower() for t in node.trigger_tokens}:
                continue
            mapping = node.semantic_mapping or {}
            if (
                mapping.get("default_action") == incorrect_target
                or mapping.get("target_id") == incorrect_target
                or incorrect_target in (node.syntactic_template or "")
            ):
                updated = node.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=updated.id,
                        node_data=updated.model_dump(),
                    )
                )
        if ops:
            try:
                target_ws.commit_operations(
                    ops,
                    author="lexicon_correction",
                    grant=grant,
                    tenant_id=self._tenant_id,
                )
            except (PermissionError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Dependent construction deprecation deferred: %s", exc)

    def correct_mistake(
        self,
        token: str,
        incorrect_target: str,
        correct_token: str | None = None,
        correct_target: str | None = None,
        language: str = "en",
        timestamp: float = 0.0,
        *,
        speaker: str = "teacher",
        scene_id: str = "",
        source_trust: float = 1.0,
    ) -> list[LexicalEvidence]:
        """Explicit negative feedback: atomically deprecates incorrect senses & revises indexes."""
        hyp_set = self._lexicon.get_or_create_hypothesis_set(token, language=language)
        resolved_correct_token = correct_token if correct_token is not None else token
        correct_hyp_set = (
            self._lexicon.get_or_create_hypothesis_set(resolved_correct_token, language=language)
            if resolved_correct_token != token
            else None
        )

        # Materialize candidate snapshot if committed sense exists without active candidate
        existing_sense = self._lexicon.get_committed_sense(
            token, LexicalTargetType.CONCEPT, incorrect_target, language=language
        )
        added_temp_cand = False
        if (
            existing_sense is not None
            and hyp_set.get_candidate(LexicalTargetType.CONCEPT, incorrect_target) is None
        ):
            cand = hyp_set.add_or_get_candidate(
                LexicalTargetType.CONCEPT,
                incorrect_target,
                target_value=existing_sense.target_value,
                timestamp=existing_sense.first_observed_event,
            )
            cand.support_weight = max(0.8, existing_sense.comprehension_confidence)
            cand.status = existing_sense.status
            added_temp_cand = True

        try:
            ev_list = self._ostensive.teach_negative_correction(
                token=token,
                incorrect_target=incorrect_target,
                hypothesis_set=hyp_set,
                correct_token=correct_token,
                correct_target=correct_target,
                language=language,
                speaker=speaker,
                timestamp=timestamp,
                correct_hypothesis_set=correct_hyp_set,
                scene_id=scene_id,
                source_trust=source_trust,
            )
        except Exception:
            if added_temp_cand:
                hyp_set.candidates = [
                    c for c in hyp_set.candidates if c.target_id != incorrect_target
                ]
            raise

        self._append_unique_events(ev_list)

        neg_ids = [ev.id for ev in ev_list if not ev.is_positive]
        # Synchronize committed senses: deprecate wrong sense, preserve unrelated polysemy (LICC-019)
        self._lexicon.revise_sense(
            token=token,
            target_id=incorrect_target,
            language=language,
            new_status=LexicalCandidateStatus.DEPRECATED,
            contradicting_evidence_ids=neg_ids,
            superseded_by=correct_target,
            timestamp=timestamp,
            reason="teacher_correction",
            persist=True,
        )
        self._deprecate_dependent_constructions(
            token=token, incorrect_target=incorrect_target, language=language
        )
        self._lexicon.persist_hypothesis_set(hyp_set)

        if correct_target:
            target_hs = correct_hyp_set if correct_hyp_set is not None else hyp_set
            self._sync_winner_sense(
                token=resolved_correct_token,
                language=language,
                hyp_set=target_hs,
                timestamp=timestamp,
                min_margin=0.0,
            )

        return ev_list

    # ── Inference / Query APIs ────────────────────────────────────────

    def understand(
        self,
        token: str,
        language: str = "en",
        *,
        context_sense: str | None = None,
    ) -> GroundingResult:
        """Ground token to meaning (comprehension)."""
        return self._lexicon.ground_token(token, language=language, context_sense=context_sense)

    def produce(
        self,
        target_id: str,
        target_type: LexicalTargetType = LexicalTargetType.CONCEPT,
        language: str = "en",
    ) -> RealizationResult:
        """Realize meaning to language token (generation)."""
        return self._lexicon.realize_target(target_id, target_type=target_type, language=language)

    def learn_verb_construction(
        self,
        verb_token: str,
        skill_id: str,
        *,
        workspace: Any,
        language: str = "en",
        tenant_id: str = "default",
    ) -> ConstructionNode:
        """Persist a learned `(verb_token <-> CALL(skill_id))` ConstructionNode transactionally."""
        clean = verb_token.strip().lower()
        tpl: list[dict[str, Any]] = [
            {
                "opcode": "UNIFY",
                "cost_estimate": 5,
                "params": {"pattern": {"id": "{target_ref}"}, "bind": "$r0"},
            },
            {
                "opcode": "CALL",
                "cost_estimate": 15,
                "params": {
                    "skill_id": skill_id,
                    "args": {"target": "$r0", "target_ref": "{target_ref}"},
                    "bind": "$r1",
                },
            },
            {"opcode": "RETURN", "params": {"yield": ["$r1"]}},
        ]
        cxn = ConstructionNode(
            id=f"cxn_{language}_{clean}",
            construction_name=f"acquired_{clean}",
            language=language,
            intent_type="act",
            syntactic_template="{action} {target}",
            trigger_tokens=[clean],
            semantic_mapping={"default_action": clean, "target_id": skill_id},
            compiled_hcir_template=tpl,
            alpha_success=2.0,
            beta_failure=1.0,
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="lexicon_acquisition"),
            scope=Scope(tenant_id=tenant_id),
            tags=["learned_construction", clean],
        )
        workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cxn.id, node_data=cxn.model_dump()
                )
            ],
            author="lexicon_acquisition",
            tenant_id=tenant_id,
        )
        return cxn
