"""Grounded Lexicon, Durable Sense Revision & Realization (A17, LICC-019, LICC-020).

Manages active hypothesis sets and durably persisted LexicalSenses in HCIR.
Supports scoped canonical sense keys, immutable version history, index
synchronization/cache invalidation on corrections, polysemy preservation, and
epistemically honest realization.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIRNodeType, NodeLifecycle
from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    LexicalCandidate,
    LexicalCandidateStatus,
    LexicalHypothesisSet,
    LexicalSense,
    LexicalTargetType,
    compute_sense_id,
    compute_sense_key,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel

logger = logging.getLogger(__name__)


@dataclass
class GroundingResult:
    """Result of attempting to ground a lexical token into HCIR semantics."""

    token: str
    target_type: LexicalTargetType
    target_id: str
    target_value: Any = None
    confidence: float = 0.0
    status: LexicalCandidateStatus = LexicalCandidateStatus.HYPOTHESIS
    is_grounded: bool = False
    is_tentative: bool = False
    runner_up_id: str | None = None
    runner_up_type: LexicalTargetType | None = None
    margin: float = 0.0
    sense_id: str | None = None
    revision: int = 0
    needs_clarification: bool = False
    candidate_targets: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class RealizationResult:
    """Result of realizing an HCIR semantic structure into surface language."""

    target_id: str
    token: str
    language: str
    confidence: float = 0.0
    is_produced: bool = False
    sense_id: str | None = None
    revision: int = 0


class GroundedLexicon:
    """Durable, versioned repository of learned lexical mappings in HCIR."""

    def __init__(
        self,
        graph: CognitiveGraph,
        *,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        tenant_id: str = "default",
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace or (
            getattr(workspace, "_tiered_workspace", None) if workspace is not None else None
        )
        self._tenant_id = tenant_id or "default"
        # key -> LexicalHypothesisSet
        self._hypothesis_sets: dict[str, LexicalHypothesisSet] = {}
        # sense_id -> LexicalSense
        self._committed_senses: dict[str, LexicalSense] = {}
        # sense_key -> sense_id
        self._key_to_sense_id: dict[str, str] = {}
        # (language, target_type, target_id) -> list[sense_id] for realization
        self._target_to_senses: dict[tuple[str, str, str], list[str]] = {}
        # Cache invalidation revision counter
        self._cache_revision: int = 0
        self.hydrate_from_graph()

    @property
    def revision(self) -> int:
        return self._cache_revision

    def sync_workspace(
        self,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        """Attach writable workspace / TieredWorkspace and hydrate durable state."""
        if workspace is not None:
            self._workspace = workspace
        if tiered_workspace is not None:
            self._tiered_workspace = tiered_workspace
        self.hydrate_from_graph()

    def _candidate_graphs(self) -> list[CognitiveGraph]:
        graphs: list[CognitiveGraph] = []
        seen: set[int] = set()
        if self._tiered_workspace is not None:
            for tier_name in ("persistent", "working_state", "brain"):
                ws = getattr(self._tiered_workspace, tier_name, None)
                g = getattr(ws, "graph", None)
                if g is not None and id(g) not in seen:
                    graphs.append(g)
                    seen.add(id(g))
        ws_graph = getattr(self._workspace, "graph", None)
        if ws_graph is not None and id(ws_graph) not in seen:
            graphs.append(ws_graph)
            seen.add(id(ws_graph))
        if id(self._graph) not in seen:
            graphs.append(self._graph)
        return graphs

    def _persist_target(self) -> tuple[Any | None, Any | None]:
        if self._tiered_workspace is not None:
            target = (
                getattr(self._tiered_workspace, "persistent", None)
                or getattr(self._tiered_workspace, "working_state", None)
                or self._workspace
            )
            grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
                target, "system_grant", None
            )
            if target is not None and hasattr(target, "commit_operations"):
                return target, grant
        if self._workspace is not None and hasattr(self._workspace, "commit_operations"):
            return self._workspace, getattr(self._workspace, "system_grant", None)
        return None, None

    def _rebuild_indexes(self) -> None:
        """Synchronize lookup indexes deterministically and bump cache revision."""
        self._key_to_sense_id.clear()
        self._target_to_senses.clear()
        ordered = sorted(
            self._committed_senses.values(),
            key=lambda s: (
                0 if s.status == LexicalCandidateStatus.GROUNDED else 1,
                -float(s.generation_confidence),
                -int(s.revision),
                s.id,
            ),
        )
        for sense in ordered:
            self._key_to_sense_id[sense.sense_key] = sense.id
            rel_key = (sense.language, sense.target_type.value, sense.target_id)
            bucket = self._target_to_senses.setdefault(rel_key, [])
            if sense.id not in bucket:
                bucket.append(sense.id)
        self._cache_revision += 1

    @staticmethod
    def _serialize_hypothesis_set(hyp_set: LexicalHypothesisSet) -> dict[str, Any]:
        cands_raw: list[dict[str, Any]] = []
        for c in hyp_set.candidates:
            cands_raw.append(
                {
                    "target_type": c.target_type.value,
                    "target_id": c.target_id,
                    "target_value": c.target_value,
                    "support_weight": float(c.support_weight),
                    "contradiction_weight": float(c.contradiction_weight),
                    "predictive_score": float(c.predictive_score),
                    "evidence_ids": list(c.evidence_ids),
                    "contradiction_ids": list(c.contradiction_ids),
                    "evidence_fingerprints": {
                        k: list(v) for k, v in c.evidence_fingerprints.items()
                    },
                    "first_observed": float(c.first_observed),
                    "last_updated": float(c.last_updated),
                    "status": c.status.value,
                    "independent_sources": sorted(c.independent_sources),
                    "source_support_totals": dict(c.source_support_totals),
                    "correlated_group_counts": dict(c.correlated_group_counts),
                    "scene_signature_counts": dict(c.scene_signature_counts),
                    "last_scene_sig": c.last_scene_sig,
                    "effective_positive_samples": float(c.effective_positive_samples),
                }
            )
        return {
            "token": hyp_set.token,
            "language": hyp_set.language,
            "tenant_id": hyp_set.tenant_id,
            "candidates": cands_raw,
        }

    @staticmethod
    def _deserialize_hypothesis_set(props: dict[str, Any]) -> LexicalHypothesisSet:
        hyp_set = LexicalHypothesisSet(
            token=str(props.get("token", "")),
            language=str(props.get("language", "en")),
            tenant_id=str(props.get("tenant_id", "default")),
        )
        for raw_c in props.get("candidates") or ():
            if not isinstance(raw_c, dict):
                continue
            cand = LexicalCandidate(
                target_type=LexicalTargetType(str(raw_c.get("target_type", "concept"))),
                target_id=str(raw_c.get("target_id", "")),
                target_value=raw_c.get("target_value"),
                support_weight=float(raw_c.get("support_weight", 0.0)),
                contradiction_weight=float(raw_c.get("contradiction_weight", 0.0)),
                predictive_score=float(raw_c.get("predictive_score", 0.5)),
                evidence_ids=[str(x) for x in (raw_c.get("evidence_ids") or ())],
                contradiction_ids=[str(x) for x in (raw_c.get("contradiction_ids") or ())],
                evidence_fingerprints={
                    str(k): tuple(v)
                    for k, v in (raw_c.get("evidence_fingerprints") or {}).items()
                    if isinstance(v, (list, tuple))
                },
                first_observed=float(raw_c.get("first_observed", 0.0)),
                last_updated=float(raw_c.get("last_updated", 0.0)),
                status=LexicalCandidateStatus(str(raw_c.get("status", "hypothesis"))),
                independent_sources={str(x) for x in (raw_c.get("independent_sources") or ())},
                source_support_totals={
                    str(k): float(v) for k, v in (raw_c.get("source_support_totals") or {}).items()
                },
                correlated_group_counts={
                    str(k): int(v) for k, v in (raw_c.get("correlated_group_counts") or {}).items()
                },
                scene_signature_counts={
                    str(k): int(v) for k, v in (raw_c.get("scene_signature_counts") or {}).items()
                },
                last_scene_sig=str(raw_c.get("last_scene_sig", "")),
                effective_positive_samples=float(raw_c.get("effective_positive_samples", 0.0)),
            )
            hyp_set.candidates.append(cand)
        return hyp_set

    def _sense_to_concept_node(self, sense: LexicalSense) -> ConceptNode:
        lifecycle = (
            NodeLifecycle.ACTIVE
            if sense.status in (LexicalCandidateStatus.GROUNDED, LexicalCandidateStatus.TENTATIVE)
            else NodeLifecycle.ARCHIVED
        )
        return ConceptNode(
            id=f"lex_{sense.id}",
            label=f"{sense.token}@{sense.language}->{sense.target_id}",
            definition=f"Grounded lexical mapping '{sense.token}' -> {sense.target_type.value}:{sense.target_id}",
            domain="lexical_sense",
            lifecycle=lifecycle,
            scope=Scope(
                tenant_id=sense.tenant_id or self._tenant_id, security_level=SecurityLevel.USER
            ),
            provenance=Provenance(created_by="grounded_lexicon"),
            tags=[
                "grounded_lexical_sense",
                f"lang:{sense.language}",
                f"token:{sense.token}",
                f"status:{sense.status.value}",
            ],
            properties={
                "sense_id": sense.id,
                "sense_key": sense.sense_key,
                "tenant_id": sense.tenant_id,
                "token": sense.token,
                "language": sense.language,
                "target_type": sense.target_type.value,
                "target_id": sense.target_id,
                "target_value": sense.target_value,
                "supporting_evidence_ids": list(sense.supporting_evidence_ids),
                "contradicting_evidence_ids": list(sense.contradicting_evidence_ids),
                "contrast_ids": list(sense.contrast_ids),
                "predictive_score": float(sense.predictive_score),
                "comprehension_confidence": float(sense.comprehension_confidence),
                "generation_confidence": float(sense.generation_confidence),
                "status": sense.status.value,
                "first_observed_event": float(sense.first_observed_event),
                "last_updated_event": float(sense.last_updated_event),
                "revision": int(sense.revision),
                "version_history": list(sense.version_history),
                "evidence_events": list(sense.evidence_events),
                "independent_source_count": int(sense.independent_source_count),
                "effective_sample_size": float(sense.effective_sample_size),
                "superseded_by": sense.superseded_by,
            },
        )

    def _hyp_set_to_concept_node(self, hyp_set: LexicalHypothesisSet) -> ConceptNode:
        payload = self._serialize_hypothesis_set(hyp_set)
        key_id = compute_sense_id(
            json.dumps(
                ["hyp", hyp_set.tenant_id or self._tenant_id, hyp_set.language, hyp_set.token],
                separators=(",", ":"),
            )
        )
        return ConceptNode(
            id=f"lexhyp_{key_id}",
            label=f"hyp:{hyp_set.token}@{hyp_set.language}",
            definition="Lexical hypothesis set state",
            domain="lexical_hypothesis_set",
            lifecycle=NodeLifecycle.VALIDATED,
            scope=Scope(
                tenant_id=hyp_set.tenant_id or self._tenant_id,
                security_level=SecurityLevel.USER,
            ),
            provenance=Provenance(created_by="grounded_lexicon"),
            tags=["lexical_hypothesis_set", f"lang:{hyp_set.language}", f"token:{hyp_set.token}"],
            properties=payload,
        )

    def _commit_nodes(self, nodes: list[ConceptNode]) -> bool:
        target_ws, grant = self._persist_target()
        if target_ws is None or not nodes:
            return False
        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(),
            )
            for node in nodes
        ]
        try:
            res = target_ws.commit_operations(
                ops,
                author="grounded_lexicon",
                grant=grant,
                tenant_id=self._tenant_id,
            )
            return bool(res.is_committed)
        except (PermissionError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("GroundedLexicon durable commit deferred: %s", exc)
            return False

    def hydrate_from_graph(self) -> int:
        """Restore committed LexicalSenses and hypothesis sets from HCIR stores."""
        loaded = 0
        for g in self._candidate_graphs():
            for node in g.nodes_by_type(HCIRNodeType.CONCEPT):
                if not isinstance(node, ConceptNode):
                    continue
                node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default")
                if node_tenant != self._tenant_id:
                    continue
                props = node.properties or {}
                if node.domain == "lexical_sense":
                    sid = str(props.get("sense_id", ""))
                    if not sid:
                        continue
                    rev = int(props.get("revision", 1) or 1)
                    existing = self._committed_senses.get(sid)
                    if existing is not None and existing.revision >= rev:
                        continue
                    sense = LexicalSense(
                        id=sid,
                        sense_key=str(props.get("sense_key", "")),
                        tenant_id=str(props.get("tenant_id", self._tenant_id)),
                        token=str(props.get("token", "")).lower(),
                        language=str(props.get("language", "en")),
                        target_type=LexicalTargetType(str(props.get("target_type", "concept"))),
                        target_id=str(props.get("target_id", "")),
                        target_value=props.get("target_value"),
                        supporting_evidence_ids=[
                            str(x) for x in (props.get("supporting_evidence_ids") or ())
                        ],
                        contradicting_evidence_ids=[
                            str(x) for x in (props.get("contradicting_evidence_ids") or ())
                        ],
                        contrast_ids=[str(x) for x in (props.get("contrast_ids") or ())],
                        predictive_score=float(props.get("predictive_score", 0.5)),
                        comprehension_confidence=float(props.get("comprehension_confidence", 0.0)),
                        generation_confidence=float(props.get("generation_confidence", 0.0)),
                        status=LexicalCandidateStatus(str(props.get("status", "tentative"))),
                        first_observed_event=float(props.get("first_observed_event", 0.0)),
                        last_updated_event=float(props.get("last_updated_event", 0.0)),
                        revision=rev,
                        version_history=[
                            dict(v)
                            for v in (props.get("version_history") or ())
                            if isinstance(v, dict)
                        ],
                        evidence_events=[
                            dict(e)
                            for e in (props.get("evidence_events") or ())
                            if isinstance(e, dict)
                        ],
                        independent_source_count=int(props.get("independent_source_count", 1) or 1),
                        effective_sample_size=float(props.get("effective_sample_size", 1.0)),
                        superseded_by=props.get("superseded_by"),
                    )
                    self._committed_senses[sense.id] = sense
                    loaded += 1
                elif node.domain == "lexical_hypothesis_set":
                    hs = self._deserialize_hypothesis_set(props)
                    key = f"{hs.token.lower()}:{hs.language}"
                    prev_hs = self._hypothesis_sets.get(key)
                    if prev_hs is None or sum(len(c.evidence_ids) for c in hs.candidates) > sum(
                        len(c.evidence_ids) for c in prev_hs.candidates
                    ):
                        self._hypothesis_sets[key] = hs

        if loaded or self._committed_senses:
            self._rebuild_indexes()
        return loaded

    def get_or_create_hypothesis_set(
        self, token: str, language: str = "en"
    ) -> LexicalHypothesisSet:
        """Get or initialize the competing hypothesis set for a token."""
        norm = token.lower()
        key = f"{norm}:{language}"
        if key not in self._hypothesis_sets:
            self._hypothesis_sets[key] = LexicalHypothesisSet(
                token=norm, language=language, tenant_id=self._tenant_id
            )
        return self._hypothesis_sets[key]

    def persist_hypothesis_set(self, hyp_set: LexicalHypothesisSet) -> bool:
        """Persist a hypothesis set atomically when a writable workspace is wired."""
        return self._commit_nodes([self._hyp_set_to_concept_node(hyp_set)])

    def all_hypothesis_sets(self) -> list[LexicalHypothesisSet]:
        return list(self._hypothesis_sets.values())

    def all_committed_senses(self) -> list[LexicalSense]:
        return list(self._committed_senses.values())

    def get_committed_sense(
        self,
        token: str,
        target_type: LexicalTargetType,
        target_id: str,
        language: str = "en",
    ) -> LexicalSense | None:
        key = compute_sense_key(
            tenant_id=self._tenant_id,
            language=language,
            token=token,
            target_type=target_type,
            target_id=target_id,
        )
        sid = self._key_to_sense_id.get(key)
        return self._committed_senses.get(sid) if sid else None

    # ── Lexical Commitment & Transactional Revision ───────────────────

    def commit_sense(
        self,
        token: str,
        target_type: LexicalTargetType,
        target_id: str,
        language: str = "en",
        target_value: Any = None,
        supporting_evidence_ids: list[str] | None = None,
        contradicting_evidence_ids: list[str] | None = None,
        contrast_ids: list[str] | None = None,
        comprehension_confidence: float = 0.85,
        generation_confidence: float = 0.80,
        status: LexicalCandidateStatus = LexicalCandidateStatus.GROUNDED,
        timestamp: float = 0.0,
        *,
        independent_source_count: int = 1,
        effective_sample_size: float = 1.0,
        extra_nodes: list[ConceptNode] | None = None,
    ) -> LexicalSense:
        """Commit or monotonically revise an authoritative scoped LexicalSense atomically."""
        norm_tok = token.lower()
        s_key = compute_sense_key(
            tenant_id=self._tenant_id,
            language=language,
            token=norm_tok,
            target_type=target_type,
            target_id=target_id,
        )
        s_id = compute_sense_id(s_key)
        existing = self._committed_senses.get(s_id)

        merged_sup = list(
            dict.fromkeys(
                (existing.supporting_evidence_ids if existing else [])
                + list(supporting_evidence_ids or [])
            )
        )
        merged_con = list(
            dict.fromkeys(
                (existing.contradicting_evidence_ids if existing else [])
                + list(contradicting_evidence_ids or [])
            )
        )
        merged_cst = list(
            dict.fromkeys((existing.contrast_ids if existing else []) + list(contrast_ids or []))
        )

        if existing is not None:
            is_noop = (
                existing.status == status
                and abs(existing.comprehension_confidence - comprehension_confidence) < 1e-6
                and abs(existing.generation_confidence - generation_confidence) < 1e-6
                and merged_sup == existing.supporting_evidence_ids
                and merged_con == existing.contradicting_evidence_ids
                and existing.target_value == target_value
            )
            if is_noop:
                return existing
            history = list(existing.version_history)
            history.append(
                {
                    "revision": existing.revision,
                    "status": existing.status.value,
                    "comprehension_confidence": existing.comprehension_confidence,
                    "generation_confidence": existing.generation_confidence,
                    "timestamp": existing.last_updated_event,
                    "reason": "commit_revision",
                }
            )
            sense = LexicalSense(
                id=s_id,
                sense_key=s_key,
                tenant_id=self._tenant_id,
                token=norm_tok,
                language=language,
                target_type=target_type,
                target_id=target_id,
                target_value=target_value if target_value is not None else existing.target_value,
                supporting_evidence_ids=merged_sup,
                contradicting_evidence_ids=merged_con,
                contrast_ids=merged_cst,
                comprehension_confidence=comprehension_confidence,
                generation_confidence=generation_confidence,
                status=status,
                first_observed_event=existing.first_observed_event or timestamp,
                last_updated_event=timestamp or existing.last_updated_event,
                revision=existing.revision + 1,
                version_history=history[-32:],
                evidence_events=list(existing.evidence_events),
                independent_source_count=max(
                    existing.independent_source_count, independent_source_count
                ),
                effective_sample_size=max(existing.effective_sample_size, effective_sample_size),
                superseded_by=None
                if status == LexicalCandidateStatus.GROUNDED
                else existing.superseded_by,
            )
        else:
            sense = LexicalSense(
                id=s_id,
                sense_key=s_key,
                tenant_id=self._tenant_id,
                token=norm_tok,
                language=language,
                target_type=target_type,
                target_id=target_id,
                target_value=target_value,
                supporting_evidence_ids=merged_sup,
                contradicting_evidence_ids=merged_con,
                contrast_ids=merged_cst,
                comprehension_confidence=comprehension_confidence,
                generation_confidence=generation_confidence,
                status=status,
                first_observed_event=timestamp,
                last_updated_event=timestamp,
                revision=1,
                independent_source_count=independent_source_count,
                effective_sample_size=effective_sample_size,
            )

        self._committed_senses[sense.id] = sense
        self._rebuild_indexes()
        nodes = [self._sense_to_concept_node(sense)] + list(extra_nodes or ())
        self._commit_nodes(nodes)
        return sense

    def revise_sense(
        self,
        *,
        token: str,
        target_id: str,
        language: str = "en",
        new_status: LexicalCandidateStatus = LexicalCandidateStatus.DEPRECATED,
        contradicting_evidence_ids: list[str] | None = None,
        superseded_by: str | None = None,
        timestamp: float = 0.0,
        reason: str = "teacher_correction",
        persist: bool = True,
    ) -> list[LexicalSense]:
        """Deprecate/revoke matching active senses and refresh lookup indexes."""
        norm_tok = token.lower()
        revised: list[LexicalSense] = []
        nodes_to_commit: list[ConceptNode] = []

        for sid, sense in list(self._committed_senses.items()):
            if (
                sense.token != norm_tok
                or sense.language != language
                or sense.target_id != target_id
            ):
                continue
            merged_con = list(
                dict.fromkeys(
                    list(sense.contradicting_evidence_ids) + list(contradicting_evidence_ids or ())
                )
            )
            history = list(sense.version_history)
            history.append(
                {
                    "revision": sense.revision,
                    "status": sense.status.value,
                    "comprehension_confidence": sense.comprehension_confidence,
                    "generation_confidence": sense.generation_confidence,
                    "timestamp": sense.last_updated_event,
                    "reason": reason,
                }
            )
            updated = LexicalSense(
                id=sense.id,
                sense_key=sense.sense_key,
                tenant_id=sense.tenant_id,
                token=sense.token,
                language=sense.language,
                target_type=sense.target_type,
                target_id=sense.target_id,
                target_value=sense.target_value,
                supporting_evidence_ids=list(sense.supporting_evidence_ids),
                contradicting_evidence_ids=merged_con,
                contrast_ids=list(sense.contrast_ids),
                predictive_score=max(0.05, sense.predictive_score * 0.25),
                comprehension_confidence=min(0.15, sense.comprehension_confidence * 0.2),
                generation_confidence=0.0,
                status=new_status,
                first_observed_event=sense.first_observed_event,
                last_updated_event=timestamp or sense.last_updated_event,
                revision=sense.revision + 1,
                version_history=history[-32:],
                evidence_events=list(sense.evidence_events),
                independent_source_count=sense.independent_source_count,
                effective_sample_size=sense.effective_sample_size,
                superseded_by=superseded_by or sense.superseded_by,
            )
            self._committed_senses[sid] = updated
            revised.append(updated)
            nodes_to_commit.append(self._sense_to_concept_node(updated))

        if revised:
            self._rebuild_indexes()
            if persist:
                self._commit_nodes(nodes_to_commit)
        return revised

    # ── Lexical Grounding (Comprehension: Token -> Meaning) ───────────

    def _superseded_targets(self, token: str, language: str) -> set[tuple[LexicalTargetType, str]]:
        norm_tok = token.lower()
        return {
            (s.target_type, s.target_id)
            for s in self._committed_senses.values()
            if s.token == norm_tok
            and s.language == language
            and s.status
            in (
                LexicalCandidateStatus.DEPRECATED,
                LexicalCandidateStatus.CONTRADICTED,
                LexicalCandidateStatus.REJECTED,
            )
        }

    def ground_token(
        self,
        token: str,
        language: str = "en",
        context_sense: str | None = None,
    ) -> GroundingResult:
        """Resolve a surface language token into its highest-authority valid target."""
        norm_token = token.lower()
        blocked = self._superseded_targets(norm_token, language)

        # 1. Check authoritative GROUNDED committed senses first
        matching_senses = sorted(
            [
                s
                for s in self._committed_senses.values()
                if s.token == norm_token
                and s.language == language
                and s.status == LexicalCandidateStatus.GROUNDED
            ],
            key=lambda s: (-float(s.comprehension_confidence), -int(s.revision), s.id),
        )

        if matching_senses:
            chosen = matching_senses[0]
            if context_sense and len(matching_senses) > 1:
                for s in matching_senses:
                    if s.target_id == context_sense:
                        chosen = s
                        break
            runner = next((s for s in matching_senses if s.id != chosen.id), None)
            return GroundingResult(
                token=norm_token,
                target_type=chosen.target_type,
                target_id=chosen.target_id,
                target_value=chosen.target_value,
                confidence=chosen.comprehension_confidence,
                status=LexicalCandidateStatus.GROUNDED,
                is_grounded=True,
                is_tentative=False,
                runner_up_id=runner.target_id if runner else None,
                runner_up_type=runner.target_type if runner else None,
                sense_id=chosen.id,
                revision=chosen.revision,
                candidate_targets=tuple(s.target_id for s in matching_senses),
            )

        # 2. Check active hypothesis sets excluding contradicted/rejected/deprecated candidates
        key = f"{norm_token}:{language}"
        hyp_set = self._hypothesis_sets.get(key)
        if not hyp_set or not hyp_set.candidates:
            has_deprecated = bool(blocked)
            return GroundingResult(
                token=norm_token,
                target_type=LexicalTargetType.CONCEPT,
                target_id="",
                confidence=0.0,
                status=(
                    LexicalCandidateStatus.DEPRECATED
                    if has_deprecated
                    else LexicalCandidateStatus.UNKNOWN
                ),
                is_grounded=False,
                is_tentative=False,
                needs_clarification=has_deprecated,
            )

        viable = [
            c
            for c in hyp_set.ranked_candidates()
            if (c.target_type, c.target_id) not in blocked
            and c.status
            not in (
                LexicalCandidateStatus.CONTRADICTED,
                LexicalCandidateStatus.REJECTED,
                LexicalCandidateStatus.DEPRECATED,
            )
            and c.support_weight > 0.0
        ]
        if not viable:
            return GroundingResult(
                token=norm_token,
                target_type=LexicalTargetType.CONCEPT,
                target_id="",
                confidence=0.0,
                status=LexicalCandidateStatus.CONTRADICTED,
                is_grounded=False,
                is_tentative=False,
                needs_clarification=True,
            )

        winner = viable[0]
        runner_up = viable[1] if len(viable) > 1 else None
        margin = (
            max(0.0, winner.raw_score - runner_up.raw_score)
            if runner_up
            else max(0.0, winner.raw_score)
        )

        if winner.status == LexicalCandidateStatus.GROUNDED:
            return GroundingResult(
                token=norm_token,
                target_type=winner.target_type,
                target_id=winner.target_id,
                target_value=winner.target_value,
                confidence=winner.confidence,
                status=LexicalCandidateStatus.GROUNDED,
                is_grounded=True,
                is_tentative=False,
                runner_up_id=runner_up.target_id if runner_up else None,
                runner_up_type=runner_up.target_type if runner_up else None,
                margin=margin,
            )

        return GroundingResult(
            token=norm_token,
            target_type=winner.target_type,
            target_id=winner.target_id,
            target_value=winner.target_value,
            confidence=winner.confidence,
            status=winner.status,
            is_grounded=False,
            is_tentative=True,
            runner_up_id=runner_up.target_id if runner_up else None,
            runner_up_type=runner_up.target_type if runner_up else None,
            margin=margin,
            needs_clarification=(runner_up is not None and margin < 0.15),
            candidate_targets=tuple(c.target_id for c in viable[:4]),
        )

    # ── Lexical Realization (Generation: Meaning -> Token) ────────────

    def realize_target(
        self,
        target_id: str,
        target_type: LexicalTargetType = LexicalTargetType.CONCEPT,
        language: str = "en",
        min_confidence: float = 0.50,
    ) -> RealizationResult:
        """Produce surface language token ONLY from valid non-deprecated senses."""
        rel_key = (language, target_type.value, target_id)
        sense_ids = self._target_to_senses.get(rel_key, [])

        # Check active GROUNDED committed senses strictly (LICC-019)
        for sid in sense_ids:
            sense = self._committed_senses.get(sid)
            if (
                sense is not None
                and sense.status == LexicalCandidateStatus.GROUNDED
                and sense.generation_confidence >= min_confidence
            ):
                return RealizationResult(
                    target_id=target_id,
                    token=sense.token,
                    language=language,
                    confidence=sense.generation_confidence,
                    is_produced=True,
                    sense_id=sense.id,
                    revision=sense.revision,
                )

        # Fallback: non-deprecated hypothesis winners matching threshold
        for hyp_set in sorted(self._hypothesis_sets.values(), key=lambda h: h.token):
            if hyp_set.language != language:
                continue
            blocked = self._superseded_targets(hyp_set.token, language)
            if (target_type, target_id) in blocked:
                continue
            winner = hyp_set.winner
            if (
                winner is not None
                and winner.target_type == target_type
                and winner.target_id == target_id
                and winner.status
                in (LexicalCandidateStatus.GROUNDED, LexicalCandidateStatus.TENTATIVE)
                and winner.confidence >= min_confidence
            ):
                return RealizationResult(
                    target_id=target_id,
                    token=hyp_set.token,
                    language=language,
                    confidence=winner.confidence,
                    is_produced=True,
                )

        return RealizationResult(
            target_id=target_id,
            token="",
            language=language,
            confidence=0.0,
            is_produced=False,
        )

    # ── Compositional Grounding ───────────────────────────────────────

    def ground_compositional_phrase(
        self,
        tokens: list[str],
        language: str = "en",
    ) -> dict[str, Any]:
        """Compose learned lexical primitives into multi-slot structured semantics."""
        parsed_components: dict[str, Any] = {
            "modifiers": [],
            "head": None,
            "heads": [],
            "action": None,
            "actions": [],
            "relation": None,
            "relations": [],
            "unresolved": [],
            "senses": [],
        }

        for tok in tokens:
            if tok.lower() in ("the", "a", "an", "this", "that", "it"):
                continue

            grounded = self.ground_token(tok, language=language)
            if not grounded.is_grounded and not grounded.is_tentative:
                parsed_components["unresolved"].append(tok)
                continue

            parsed_components["senses"].append(
                {
                    "token": tok.lower(),
                    "target_type": grounded.target_type.value,
                    "target_id": grounded.target_id,
                    "is_grounded": grounded.is_grounded,
                }
            )
            if grounded.target_type == LexicalTargetType.PROPERTY:
                parsed_components["modifiers"].append(grounded.target_id)
            elif grounded.target_type == LexicalTargetType.CONCEPT:
                parsed_components["heads"].append(grounded.target_id)
                parsed_components["head"] = grounded.target_id
            elif grounded.target_type in (LexicalTargetType.ACTION, LexicalTargetType.EVENT):
                parsed_components["actions"].append(grounded.target_id)
                parsed_components["action"] = grounded.target_id
            elif grounded.target_type == LexicalTargetType.RELATION:
                parsed_components["relations"].append(grounded.target_id)
                parsed_components["relation"] = grounded.target_id

        return parsed_components

    def ground_compositional_plan(
        self,
        tokens: list[str],
        language: str = "en",
    ) -> dict[str, Any]:
        """Decompose multi-phrase / multi-clause utterances into typed MeaningIR roles."""
        clauses: list[dict[str, Any]] = []
        current_mods: list[str] = []
        np_phrases: list[dict[str, Any]] = []
        actions: list[str] = []
        relations: list[str] = []
        unresolved: list[str] = []

        for tok in tokens:
            low = tok.strip().lower()
            if not low or low in ("the", "a", "an"):
                continue
            grounded = self.ground_token(low, language=language)
            if not grounded.is_grounded and not grounded.is_tentative:
                unresolved.append(tok)
                continue
            if grounded.target_type == LexicalTargetType.PROPERTY:
                current_mods.append(grounded.target_id)
            elif grounded.target_type == LexicalTargetType.CONCEPT:
                np_phrases.append(
                    {
                        "head": grounded.target_id,
                        "modifiers": list(current_mods),
                        "role": (
                            "agent"
                            if not np_phrases and not actions
                            else ("location" if relations else "theme")
                        ),
                    }
                )
                current_mods.clear()
            elif grounded.target_type in (LexicalTargetType.ACTION, LexicalTargetType.EVENT):
                actions.append(grounded.target_id)
            elif grounded.target_type == LexicalTargetType.RELATION:
                relations.append(grounded.target_id)

        if np_phrases or actions or relations:
            clauses.append(
                {
                    "actions": list(actions),
                    "relations": list(relations),
                    "arguments": np_phrases,
                }
            )
        return {
            "meaning_ir_version": "2.0",
            "clauses": clauses,
            "np_phrases": np_phrases,
            "actions": actions,
            "relations": relations,
            "dangling_modifiers": current_mods,
            "unresolved": unresolved,
        }
