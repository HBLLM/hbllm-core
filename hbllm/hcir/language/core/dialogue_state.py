"""Transactional Multi-Turn Conversational State & Speaker Episodic Memory (C1).

Word-blind & domain-agnostic state tracking:
- Stores per-(tenant_id, speaker_id, session_id) conversational salience as a
  working-tier ``ConceptNode(domain="dialogue_context")``.
- Records conversational turns as ``EpisodeNode``s tagged with
  ``modality="conversational_context"`` (ADR 009 taint isolation — never writes
  to or overwrites verified ``BeliefNode``s).
- Zero ad-hoc engine attributes; every mutation goes through ``commit_operations``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, ConceptNode, EpisodeNode, HCIRNodeType, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel

logger = logging.getLogger(__name__)

_MAX_TOPICS = 8
_MAX_ACTS = 8
_MAX_CONSTRUCTIONS = 6
_MAX_SLOTS = 16


@dataclass(frozen=True)
class DialogueContextSnapshot:
    """Immutable view of current conversational state for a speaker/session."""

    tenant_id: str
    speaker_id: str
    session_id: str
    turn_index: int = 0
    active_topics: tuple[str, ...] = ()
    recent_acts: tuple[str, ...] = ()
    recent_construction_ids: tuple[str, ...] = ()
    speaker_slots: dict[str, str] = field(default_factory=dict)
    last_user_utterance: str = ""
    last_system_response: str = ""
    pending_unknown_utterance: str = ""


class DialogueStateManager:
    """Reads and transactionally updates conversational context & speaker episodes."""

    def __init__(
        self,
        *,
        graph: CognitiveGraph,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace

    def sync_tiered_workspace(self, tiered_workspace: Any | None) -> None:
        """Attach or refresh the parent TieredWorkspace when wired post-init."""
        if tiered_workspace is not None:
            self._tiered_workspace = tiered_workspace

    @staticmethod
    def context_node_id(
        tenant_id: str,
        speaker_id: str,
        session_id: str = "default",
        *,
        principal_id: str = "",
    ) -> str:
        """Collision-free canonical ID isolating (tenant, principal, speaker, session)."""
        import json as _json

        canonical = _json.dumps(
            [tenant_id, principal_id or "", speaker_id, session_id],
            separators=(",", ":"),
        )
        digest = hashlib.blake2b(canonical.encode("utf-8"), digest_size=12).hexdigest()
        return f"dialogue_ctx_{digest}"

    def _candidate_graphs(self) -> list[CognitiveGraph]:
        graphs: list[CognitiveGraph] = []
        seen: set[int] = set()
        if self._tiered_workspace is not None:
            for tier_name in ("working_state", "persistent", "brain"):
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

    def _commit_target(self) -> tuple[Any | None, Any | None]:
        """Return ``(working_ws, episodic_ws)`` supporting ``commit_operations``."""
        if self._tiered_workspace is not None:
            w_ws = getattr(self._tiered_workspace, "working_state", None) or self._workspace
            e_ws = getattr(self._tiered_workspace, "persistent", None) or w_ws
            return w_ws, e_ws
        return self._workspace, self._workspace

    def _grant_for(self, ws: Any | None) -> Any | None:
        if self._tiered_workspace is not None:
            g = getattr(self._tiered_workspace, "system_grant", None)
            if g is not None:
                return g
        if ws is not None:
            return getattr(ws, "system_grant", None)
        return None

    def get_context(
        self,
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        *,
        principal_id: str = "",
        turn_context: Any | None = None,
    ) -> DialogueContextSnapshot:
        """Read immutable conversational snapshot strictly scoped to ``(tenant_id, principal_id, speaker, session)``."""
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            session_id = turn_context.session_id or session_id
            principal_id = turn_context.effective_principal_id()
        ctx_id = self.context_node_id(tenant_id, speaker_id, session_id, principal_id=principal_id)
        for g in self._candidate_graphs():
            node = g.get_node(ctx_id)
            if node is None:
                continue
            node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default")
            if node_tenant != tenant_id:
                continue
            props = getattr(node, "properties", {}) or {}
            if str(props.get("tenant_id", tenant_id)) != tenant_id:
                continue
            if str(props.get("principal_id", "")) != (principal_id or ""):
                continue
            if str(props.get("speaker_id", speaker_id)) != speaker_id:
                continue
            if str(props.get("session_id", session_id)) != session_id:
                continue
            raw_slots = props.get("speaker_slots")
            slots = (
                {str(k): str(v) for k, v in raw_slots.items()}
                if isinstance(raw_slots, dict)
                else {}
            )
            return DialogueContextSnapshot(
                tenant_id=tenant_id,
                speaker_id=speaker_id,
                session_id=session_id,
                turn_index=int(props.get("turn_index", 0) or 0),
                active_topics=tuple(str(x) for x in (props.get("active_topics") or ())),
                recent_acts=tuple(str(x) for x in (props.get("recent_acts") or ())),
                recent_construction_ids=tuple(
                    str(x) for x in (props.get("recent_construction_ids") or ())
                ),
                speaker_slots=slots,
                last_user_utterance=str(props.get("last_user_utterance", "")),
                last_system_response=str(props.get("last_system_response", "")),
                pending_unknown_utterance=str(props.get("pending_unknown_utterance", "")),
            )
        return DialogueContextSnapshot(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
        )

    def record_turn(
        self,
        *,
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        language: str = "en",
        pragmatic_act: str = "",
        construction_id: str = "",
        template_key: str = "",
        utterance: str = "",
        response: str = "",
        bindings: dict[str, str] | None = None,
        persist_slots: Sequence[str] = (),
        topic_hint: str = "",
        pending_unknown: bool = False,
        turn_context: Any | None = None,
    ) -> str | None:
        """Commit updated context & speaker episode transactionally; return EpisodeNode ID."""
        working_ws, episodic_ws = self._commit_target()
        if working_ws is None or not hasattr(working_ws, "commit_operations"):
            return None

        eff_principal_id = turn_context.effective_principal_id() if turn_context is not None else ""
        prev = self.get_context(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            principal_id=eff_principal_id,
            turn_context=turn_context,
        )
        next_turn = prev.turn_index + 1

        # Merge topics (bounded FIFO)
        topics = list(prev.active_topics)
        clean_topic = topic_hint.strip()
        if clean_topic and (not topics or topics[-1] != clean_topic):
            if clean_topic in topics:
                topics.remove(clean_topic)
            topics.append(clean_topic)
        if bindings:
            for k, v in bindings.items():
                val = str(v).strip()
                if k not in persist_slots and val and k != "utterance":
                    if val in topics:
                        topics.remove(val)
                    topics.append(val)
        topics = topics[-_MAX_TOPICS:]

        # Merge speaker-persistent slots (e.g. speaker_name, speaker_mood)
        slots = dict(prev.speaker_slots)
        if bindings:
            for slot_name in persist_slots:
                val = str(bindings.get(slot_name, "")).strip()
                if val:
                    slots[str(slot_name)] = val
        if len(slots) > _MAX_SLOTS:
            keep_keys = list(slots.keys())[-_MAX_SLOTS:]
            slots = {k: slots[k] for k in keep_keys}

        acts = (list(prev.recent_acts) + ([pragmatic_act] if pragmatic_act else []))[-_MAX_ACTS:]
        recent_key = template_key or construction_id
        cxn_history = (list(prev.recent_construction_ids) + ([recent_key] if recent_key else []))[
            -_MAX_CONSTRUCTIONS:
        ]

        scope = Scope(tenant_id=tenant_id, security_level=SecurityLevel.USER)
        prov = Provenance(created_by="dialogue_state_manager")

        ctx_id = self.context_node_id(
            tenant_id, speaker_id, session_id, principal_id=eff_principal_id
        )
        prev_ctx_node = (
            working_ws.graph.get_node(ctx_id)
            if getattr(working_ws, "graph", None) is not None
            else None
        )
        ctx_node = ConceptNode(
            id=ctx_id,
            label=f"{speaker_id}@{session_id}",
            definition="Conversational working context",
            domain="dialogue_context",
            lifecycle=NodeLifecycle.VALIDATED,
            scope=scope,
            provenance=prov,
            tags=["dialogue_context", "conversational_context", f"speaker:{speaker_id}"],
            properties={
                "modality": "conversational_context",
                "epistemic_origin": "conversational_context",
                "tenant_id": tenant_id,
                "principal_id": eff_principal_id,
                "speaker_id": speaker_id,
                "session_id": session_id,
                "language": language,
                "turn_index": next_turn,
                "active_topics": topics,
                "recent_acts": acts,
                "recent_construction_ids": cxn_history,
                "speaker_slots": slots,
                "last_user_utterance": utterance,
                "last_system_response": response,
                "pending_unknown_utterance": utterance if pending_unknown else "",
            },
        )

        digest = hashlib.blake2b(
            f"{tenant_id}\0{eff_principal_id}\0{speaker_id}\0{session_id}\0{next_turn}\0{utterance}".encode(),
            digest_size=8,
        ).hexdigest()
        episode_id = f"ep_conv_{digest}"
        episode_node = EpisodeNode(
            id=episode_id,
            summary=f"[{language}:{pragmatic_act}] {utterance} -> {response}",
            outcome=pragmatic_act or "converse",
            reward=0.25 if pending_unknown else 0.85,
            lifecycle=NodeLifecycle.VALIDATED,
            scope=scope,
            provenance=prov,
            tags=[
                "conversational_episode",
                "conversational_context",
                f"speaker:{speaker_id}",
                f"lang:{language}",
            ],
            properties={
                "modality": "conversational_context",
                "epistemic_origin": "conversational_context",
                "tenant_id": tenant_id,
                "principal_id": eff_principal_id,
                "speaker_id": speaker_id,
                "session_id": session_id,
                "language": language,
                "turn_index": next_turn,
                "pragmatic_act": pragmatic_act,
                "construction_id": construction_id,
                "utterance": utterance,
                "response": response,
                "bindings": dict(bindings or {}),
                "topics": topics,
            },
        )

        ctx_op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=ctx_node.id,
            node_data=ctx_node.model_dump(),
        )
        ep_op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=episode_node.id,
            node_data=episode_node.model_dump(),
        )

        from hbllm.hcir.language.core.turn_context import (
            TurnContext,
            commit_language_operations,
        )

        eff_turn_ctx = turn_context or TurnContext(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            language=language,
        )
        grant = self._grant_for(working_ws)
        try:
            if (
                episodic_ws is not None
                and episodic_ws is not working_ws
                and hasattr(episodic_ws, "commit_operations")
            ):
                res_ctx = commit_language_operations(
                    working_ws,
                    [ctx_op],
                    turn_context=eff_turn_ctx,
                    author="dialogue_state_manager",
                    capability_name="dialogue.context_write",
                    grant=grant,
                    tenant_id=tenant_id,
                )
                if not res_ctx.is_committed:
                    return None
                ep_grant = self._grant_for(episodic_ws)
                try:
                    res_ep = commit_language_operations(
                        episodic_ws,
                        [ep_op],
                        turn_context=eff_turn_ctx,
                        author="dialogue_state_manager",
                        capability_name="dialogue.episode_write",
                        grant=ep_grant,
                        tenant_id=tenant_id,
                    )
                    ep_ok = bool(res_ep.is_committed)
                except (PermissionError, RuntimeError, ValueError, TypeError):
                    ep_ok = False
                if not ep_ok:
                    # Compensate working context back so split-tier partial failure leaves 0 residue
                    comp_op = (
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=ctx_id,
                            node_data=prev_ctx_node.model_dump(),
                        )
                        if prev_ctx_node is not None
                        else TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=ctx_id)
                    )
                    try:
                        commit_language_operations(
                            working_ws,
                            [comp_op],
                            turn_context=eff_turn_ctx,
                            author="dialogue_state_manager_comp",
                            capability_name="dialogue.context_write",
                            grant=grant,
                            tenant_id=tenant_id,
                        )
                    except (PermissionError, RuntimeError, ValueError, TypeError) as comp_exc:
                        logger.warning("Dialogue context compensation failed: %s", comp_exc)
                    return None
                return episode_id

            res = commit_language_operations(
                working_ws,
                [ctx_op, ep_op],
                turn_context=eff_turn_ctx,
                author="dialogue_state_manager",
                capability_name="dialogue.state_write",
                grant=grant,
                tenant_id=tenant_id,
            )
            return episode_id if res.is_committed else None
        except (PermissionError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Dialogue state commit deferred/rejected: %s", exc)
            return None

    def recall_speaker_episodes(
        self,
        tenant_id: str = "default",
        speaker_id: str = "user",
        *,
        limit: int = 5,
        query_tokens: Sequence[str] = (),
        principal_id: str = "",
        turn_context: Any | None = None,
    ) -> list[EpisodeNode]:
        """Retrieve prior conversational episodes strictly scoped to ``(tenant_id, principal_id, speaker_id)``."""
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            principal_id = turn_context.effective_principal_id()
        speaker_tag = f"speaker:{speaker_id}"
        norm_q = {t.strip().lower() for t in query_tokens if t and t.strip()}
        candidates: dict[str, tuple[int, int, EpisodeNode]] = {}

        for g in self._candidate_graphs():
            for node in g.nodes_by_type(HCIRNodeType.EPISODE):
                if not isinstance(node, EpisodeNode):
                    continue
                if getattr(node, "lifecycle", None) in (
                    NodeLifecycle.FORGOTTEN,
                    NodeLifecycle.ARCHIVED,
                ):
                    continue
                node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default")
                if node_tenant != tenant_id:
                    continue
                if "conversational_episode" not in node.tags or speaker_tag not in node.tags:
                    continue
                props = node.properties or {}
                if str(props.get("principal_id", "")) != (principal_id or ""):
                    continue
                turn_idx = int(props.get("turn_index", 0) or 0)
                if norm_q:
                    hay = f"{node.summary} {props.get('utterance', '')}".lower()
                    overlap = sum(1 for tok in norm_q if tok in hay)
                else:
                    overlap = 0
                prev = candidates.get(node.id)
                if prev is None or (overlap, turn_idx) > (prev[0], prev[1]):
                    candidates[node.id] = (overlap, turn_idx, node)

        ranked = sorted(candidates.values(), key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in ranked[: max(1, limit)]]
