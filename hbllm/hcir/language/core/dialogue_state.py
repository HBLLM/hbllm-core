"""Transactional Versioned Multi-Turn Dialogue & Task Lifecycle State (C1 / LICC-018).

Word-blind & domain-agnostic state tracking:
- Stores per-(tenant_id, principal_id, speaker_id, session_id) conversational state
  as a versioned working-tier ``ConceptNode(domain="dialogue_context")`` with
  CAS/locking serialization.
- Tracks immutable turn events, active topics, constraints, preferences (with conflict
  resolution), pending clarifications, discourse relations, task state, commitments,
  explicit corrections, and retractions across all turn types.
- Separates ephemeral session-only state from opt-in durable long-term memory
  (``EpisodeNode`` tagged ``modality="conversational_context"``).
- Provides semantic + provenance + ACL relevance ranking and bounded context packing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, ConceptNode, EpisodeNode, HCIRNodeType, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel

logger = logging.getLogger(__name__)

_MAX_TOPICS = 32
_MAX_ACTS = 32
_MAX_CONSTRUCTIONS = 16
_MAX_SLOTS = 32
_MAX_STATE_ITEMS = 64
_MAX_TURN_EVENTS = 128

_RETRACT_RE = re.compile(
    r"^(?:forget|retract|cancel|undo|drop|never\s+mind(?:\s+about)?)\b[\s:,-]*(.*)$",
    re.IGNORECASE,
)
_CORRECTION_RE = re.compile(
    r"^(?:correction|actually|instead|sorry,?\s+actually)\b[\s:,-]+(.*)$",
    re.IGNORECASE,
)
_PREF_IS_RE = re.compile(
    r"\b(?:my\s+preference\s+(?:for\s+)?([a-z0-9_ -]{1,32}?)\s+is\s+|i\s+prefer\s+([a-z0-9_ -]{1,40}?)\s+(?:over|instead\s+of)\s+([a-z0-9_ -]{1,40})|i\s+prefer\s+([^.!?\n]{1,48}))",
    re.IGNORECASE,
)
_CONSTRAINT_KV_RE = re.compile(
    r"\b(?:constraint|budget|deadline|format|output_format|style|priority|language|limit)\s*(?:is|:|=)\s*([^,;.\n]+)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9_\u0D80-\u0DFF\u0B80-\u0BFF]+")


class DialogueVersionConflictError(RuntimeError):
    """Raised when a CAS write expects a stale dialogue context version."""


@dataclass(frozen=True)
class DialogueTurnEvent:
    """Immutable log entry representing a processed conversational/task turn."""

    turn_index: int
    context_version: int
    episode_id: str | None
    tenant_id: str
    principal_id: str
    speaker_id: str
    session_id: str
    language: str
    turn_type: str
    transition_status: str  # "completed" | "failed" | "partial" | "aborted"
    memory_commit_status: str  # "committed" | "deferred" | "failed" | "skipped"
    utterance: str
    response: str
    pragmatic_act: str = ""
    topics: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    constraints_added: tuple[str, ...] = ()
    constraints_retracted: tuple[str, ...] = ()
    preference_updates: tuple[str, ...] = ()
    clarification_id: str = ""
    clarification_resolved_id: str = ""
    discourse_relation: dict[str, Any] = field(default_factory=dict)
    task_update: dict[str, Any] = field(default_factory=dict)
    commitment: str = ""
    correction: dict[str, Any] = field(default_factory=dict)
    retraction_targets: tuple[str, ...] = ()
    persist_long_term: bool = True
    timestamp: float = 0.0


@dataclass(frozen=True)
class TurnRecordReceipt:
    """Explicit outcome separating transition execution from durable memory persistence."""

    episode_id: str | None
    context_version: int
    turn_index: int
    transition_status: str
    memory_commit_status: str
    durable_persisted: bool
    session_persisted: bool
    conflict_detected: bool = False
    error_detail: str = ""


@dataclass(frozen=True)
class PackedDialogueContext:
    """Bounded context pack with provenance citations for reasoning & realization."""

    context: DialogueContextSnapshot
    relevant_episodes: tuple[dict[str, Any], ...]
    active_summary: dict[str, Any]
    token_budget: int
    estimated_tokens: int
    truncated_count: int = 0


@dataclass(frozen=True)
class DialogueContextSnapshot:
    """Immutable view of current conversational & task state for a speaker/session."""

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
    # Versioned Package C state extensions (LICC-018)
    principal_id: str = ""
    context_version: int = 0
    active_constraints: dict[str, Any] = field(default_factory=dict)
    user_preferences: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_clarifications: tuple[dict[str, Any], ...] = ()
    discourse_relations: tuple[dict[str, Any], ...] = ()
    task_state: dict[str, Any] = field(default_factory=dict)
    commitments: tuple[dict[str, Any], ...] = ()
    corrections: tuple[dict[str, Any], ...] = ()
    retractions: tuple[str, ...] = ()
    turn_events: tuple[DialogueTurnEvent, ...] = ()
    last_transition_status: str = "completed"
    last_memory_commit_status: str = "committed"
    session_only_turns: int = 0
    long_term_turns: int = 0


def _serialize_turn_event(ev: DialogueTurnEvent) -> dict[str, Any]:
    return {
        "turn_index": ev.turn_index,
        "context_version": ev.context_version,
        "episode_id": ev.episode_id,
        "tenant_id": ev.tenant_id,
        "principal_id": ev.principal_id,
        "speaker_id": ev.speaker_id,
        "session_id": ev.session_id,
        "language": ev.language,
        "turn_type": ev.turn_type,
        "transition_status": ev.transition_status,
        "memory_commit_status": ev.memory_commit_status,
        "utterance": ev.utterance,
        "response": ev.response,
        "pragmatic_act": ev.pragmatic_act,
        "topics": list(ev.topics),
        "entities": list(ev.entities),
        "constraints_added": list(ev.constraints_added),
        "constraints_retracted": list(ev.constraints_retracted),
        "preference_updates": list(ev.preference_updates),
        "clarification_id": ev.clarification_id,
        "clarification_resolved_id": ev.clarification_resolved_id,
        "discourse_relation": dict(ev.discourse_relation),
        "task_update": dict(ev.task_update),
        "commitment": ev.commitment,
        "correction": dict(ev.correction),
        "retraction_targets": list(ev.retraction_targets),
        "persist_long_term": ev.persist_long_term,
        "timestamp": ev.timestamp,
    }


def _deserialize_turn_event(raw: dict[str, Any]) -> DialogueTurnEvent:
    return DialogueTurnEvent(
        turn_index=int(raw.get("turn_index", 0) or 0),
        context_version=int(raw.get("context_version", 0) or 0),
        episode_id=raw.get("episode_id"),
        tenant_id=str(raw.get("tenant_id", "default")),
        principal_id=str(raw.get("principal_id", "")),
        speaker_id=str(raw.get("speaker_id", "user")),
        session_id=str(raw.get("session_id", "default")),
        language=str(raw.get("language", "en")),
        turn_type=str(raw.get("turn_type", "converse")),
        transition_status=str(raw.get("transition_status", "completed")),
        memory_commit_status=str(raw.get("memory_commit_status", "committed")),
        utterance=str(raw.get("utterance", "")),
        response=str(raw.get("response", "")),
        pragmatic_act=str(raw.get("pragmatic_act", "")),
        topics=tuple(str(x) for x in (raw.get("topics") or ())),
        entities=tuple(str(x) for x in (raw.get("entities") or ())),
        constraints_added=tuple(str(x) for x in (raw.get("constraints_added") or ())),
        constraints_retracted=tuple(str(x) for x in (raw.get("constraints_retracted") or ())),
        preference_updates=tuple(str(x) for x in (raw.get("preference_updates") or ())),
        clarification_id=str(raw.get("clarification_id", "")),
        clarification_resolved_id=str(raw.get("clarification_resolved_id", "")),
        discourse_relation=dict(raw.get("discourse_relation") or {}),
        task_update=dict(raw.get("task_update") or {}),
        commitment=str(raw.get("commitment", "")),
        correction=dict(raw.get("correction") or {}),
        retraction_targets=tuple(str(x) for x in (raw.get("retraction_targets") or ())),
        persist_long_term=bool(raw.get("persist_long_term", True)),
        timestamp=float(raw.get("timestamp", 0.0) or 0.0),
    )


def _norm_tokens(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text or "") if len(t) > 1}


def _norm_stems(tokens: Sequence[str]) -> set[str]:
    stems: set[str] = set()
    for tok in tokens:
        low = tok.strip().lower()
        if not low:
            continue
        stems.add(low)
        if len(low) > 4 and low.endswith("ing"):
            stems.add(low[:-3])
        elif len(low) > 3 and low.endswith("ed"):
            stems.add(low[:-2])
        elif len(low) > 3 and low.endswith("s"):
            stems.add(low[:-1])
    return stems


class DialogueStateManager:
    """Reads and transactionally updates versioned conversational state & episodes."""

    def __init__(
        self,
        *,
        graph: CognitiveGraph,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        ontology_store: Any | None = None,
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace
        self._ontology_store = ontology_store
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}
        self._session_episodes: dict[str, list[EpisodeNode]] = {}
        self._session_snapshots: dict[str, DialogueContextSnapshot] = {}
        self._last_receipts: dict[str, TurnRecordReceipt] = {}

    def sync_tiered_workspace(self, tiered_workspace: Any | None) -> None:
        """Attach or refresh the parent TieredWorkspace when wired post-init."""
        if tiered_workspace is not None:
            self._tiered_workspace = tiered_workspace

    def attach_ontology_store(self, ontology_store: Any | None) -> None:
        """Attach optional LexicalOntologyStore for semantic expansion in recall."""
        if ontology_store is not None:
            self._ontology_store = ontology_store

    def _lock_for(self, ctx_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._locks.get(ctx_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[ctx_id] = lock
            return lock

    @staticmethod
    def context_node_id(
        tenant_id: str,
        speaker_id: str,
        session_id: str = "default",
        *,
        principal_id: str = "",
    ) -> str:
        """Collision-free canonical ID isolating (tenant, principal, speaker, session)."""
        canonical = json.dumps(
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

    def last_receipt(
        self,
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        *,
        principal_id: str = "",
        turn_context: Any | None = None,
    ) -> TurnRecordReceipt | None:
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            session_id = turn_context.session_id or session_id
            principal_id = turn_context.effective_principal_id()
        ctx_id = self.context_node_id(tenant_id, speaker_id, session_id, principal_id=principal_id)
        return self._last_receipts.get(ctx_id)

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
        mem_snap = self._session_snapshots.get(ctx_id)
        if mem_snap is not None:
            graph_newer = False
            for g in self._candidate_graphs():
                node = g.get_node(ctx_id)
                if node is not None:
                    node_ver = int(
                        (getattr(node, "properties", None) or {}).get("context_version", 0) or 0
                    )
                    if node_ver > mem_snap.context_version:
                        graph_newer = True
                    break
            if not graph_newer:
                return mem_snap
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
            raw_constraints = props.get("active_constraints")
            constraints = (
                {str(k): v for k, v in raw_constraints.items()}
                if isinstance(raw_constraints, dict)
                else {}
            )
            raw_prefs = props.get("user_preferences")
            prefs = (
                {str(k): dict(v) for k, v in raw_prefs.items() if isinstance(v, dict)}
                if isinstance(raw_prefs, dict)
                else {}
            )
            raw_events = props.get("turn_events") or ()
            events = tuple(_deserialize_turn_event(ev) for ev in raw_events if isinstance(ev, dict))
            persisted = DialogueContextSnapshot(
                tenant_id=tenant_id,
                speaker_id=speaker_id,
                session_id=session_id,
                principal_id=principal_id or "",
                context_version=int(props.get("context_version", props.get("turn_index", 0)) or 0),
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
                active_constraints=constraints,
                user_preferences=prefs,
                pending_clarifications=tuple(
                    dict(x)
                    for x in (props.get("pending_clarifications") or ())
                    if isinstance(x, dict)
                ),
                discourse_relations=tuple(
                    dict(x) for x in (props.get("discourse_relations") or ()) if isinstance(x, dict)
                ),
                task_state=dict(props.get("task_state") or {}),
                commitments=tuple(
                    dict(x) for x in (props.get("commitments") or ()) if isinstance(x, dict)
                ),
                corrections=tuple(
                    dict(x) for x in (props.get("corrections") or ()) if isinstance(x, dict)
                ),
                retractions=tuple(str(x) for x in (props.get("retractions") or ())),
                turn_events=events,
                last_transition_status=str(props.get("last_transition_status", "completed")),
                last_memory_commit_status=str(props.get("last_memory_commit_status", "committed")),
                session_only_turns=int(props.get("session_only_turns", 0) or 0),
                long_term_turns=int(props.get("long_term_turns", 0) or 0),
            )
            mem_snap = self._session_snapshots.get(ctx_id)
            if mem_snap is not None and mem_snap.context_version > persisted.context_version:
                return mem_snap
            return persisted
        mem_snap = self._session_snapshots.get(ctx_id)
        if mem_snap is not None:
            return mem_snap
        return DialogueContextSnapshot(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            principal_id=principal_id or "",
        )

    def _mark_superseded_episodes(
        self,
        *,
        tenant_id: str,
        speaker_id: str,
        session_id: str,
        principal_id: str,
        retract_terms: Sequence[str],
        retract_ids: Sequence[str],
        episodic_ws: Any | None,
        eff_turn_ctx: Any,
    ) -> list[str]:
        """Retract matching session or persistent episodes without breaking history audit."""
        retracted_ids: list[str] = []
        term_set = {t.strip().lower() for t in retract_terms if t and t.strip()}
        id_set = {eid.strip() for eid in retract_ids if eid and eid.strip()}
        if not term_set and not id_set:
            return retracted_ids

        speaker_tag = f"speaker:{speaker_id}"
        ctx_id = self.context_node_id(tenant_id, speaker_id, session_id, principal_id=principal_id)

        # Mark in-memory session episodes
        sess_eps = self._session_episodes.get(ctx_id, [])
        for idx, ep in enumerate(sess_eps):
            props = dict(ep.properties or {})
            hay = f"{ep.id} {ep.summary} {props.get('utterance', '')}".lower()
            matched = ep.id in id_set or any(
                t in hay or t in {k.lower() for k in (props.get("constraints_added") or ())}
                for t in term_set
            )
            if matched and not props.get("retracted", False):
                props["retracted"] = True
                sess_eps[idx] = ep.model_copy(
                    update={"lifecycle": NodeLifecycle.ARCHIVED, "properties": props}
                )
                retracted_ids.append(ep.id)

        if episodic_ws is None or not hasattr(episodic_ws, "commit_operations"):
            return retracted_ids

        from hbllm.hcir.language.core.turn_context import commit_language_operations

        ops: list[TransactionOperation] = []
        ep_graph = getattr(episodic_ws, "graph", None)
        if ep_graph is None:
            return retracted_ids
        for node in ep_graph.nodes_by_type(HCIRNodeType.EPISODE):
            if not isinstance(node, EpisodeNode):
                continue
            if getattr(getattr(node, "scope", None), "tenant_id", "default") != tenant_id:
                continue
            if "conversational_episode" not in node.tags or speaker_tag not in node.tags:
                continue
            props = dict(node.properties or {})
            if str(props.get("principal_id", "")) != (principal_id or ""):
                continue
            if props.get("retracted", False):
                continue
            hay = f"{node.id} {node.summary} {props.get('utterance', '')}".lower()
            matched = node.id in id_set or any(
                t in hay or t in {k.lower() for k in (props.get("constraints_added") or ())}
                for t in term_set
            )
            if matched:
                props["retracted"] = True
                retracted_ids.append(node.id)
                updated = node.model_copy(
                    update={"lifecycle": NodeLifecycle.ARCHIVED, "properties": props}
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=updated.id,
                        node_data=updated.model_dump(),
                    )
                )

        if ops:
            try:
                commit_language_operations(
                    episodic_ws,
                    ops,
                    turn_context=eff_turn_ctx,
                    author="dialogue_state_manager_retract",
                    capability_name="dialogue.episode_write",
                    grant=self._grant_for(episodic_ws),
                    tenant_id=tenant_id,
                )
            except (PermissionError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Episode retraction commit failed: %s", exc)
        return retracted_ids

    def record_turn_event(
        self,
        *,
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        language: str = "en",
        turn_type: str = "converse",
        transition_status: str = "completed",
        pragmatic_act: str = "",
        construction_id: str = "",
        template_key: str = "",
        utterance: str = "",
        response: str = "",
        bindings: dict[str, str] | None = None,
        persist_slots: Sequence[str] = (),
        topic_hint: str = "",
        entities: Sequence[str] = (),
        pending_unknown: bool = False,
        constraints_add: dict[str, Any] | None = None,
        constraints_retract: Sequence[str] = (),
        preferences: dict[str, Any] | None = None,
        preference_conflict_policy: str = "latest_wins",
        clarification_request: dict[str, Any] | None = None,
        resolve_clarification_id: str = "",
        discourse_relation: dict[str, Any] | None = None,
        task_update: dict[str, Any] | None = None,
        commitment: dict[str, Any] | None = None,
        correction: dict[str, Any] | None = None,
        retraction_targets: Sequence[str] = (),
        retract_episode_ids: Sequence[str] = (),
        persist_long_term: bool = True,
        session_only: bool = False,
        read_only_working_graph: bool = False,
        expected_version: int | None = None,
        timestamp: float = 0.0,
        turn_context: Any | None = None,
    ) -> TurnRecordReceipt:
        """Atomically record a versioned turn event with CAS, separation, and status receipt."""
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            session_id = turn_context.session_id or session_id
            eff_principal_id = turn_context.effective_principal_id()
        else:
            eff_principal_id = ""

        ctx_id = self.context_node_id(
            tenant_id, speaker_id, session_id, principal_id=eff_principal_id
        )
        lock = self._lock_for(ctx_id)
        with lock:
            prev = self.get_context(
                tenant_id=tenant_id,
                speaker_id=speaker_id,
                session_id=session_id,
                principal_id=eff_principal_id,
                turn_context=turn_context,
            )
            if transition_status == "aborted":
                receipt = TurnRecordReceipt(
                    episode_id=None,
                    context_version=prev.context_version,
                    turn_index=prev.turn_index,
                    transition_status="aborted",
                    memory_commit_status="skipped",
                    durable_persisted=False,
                    session_persisted=False,
                    error_detail="aborted_zero_write",
                )
                self._last_receipts[ctx_id] = receipt
                return receipt
            if expected_version is not None and prev.context_version != expected_version:
                conflict_receipt = TurnRecordReceipt(
                    episode_id=None,
                    context_version=prev.context_version,
                    turn_index=prev.turn_index,
                    transition_status=transition_status,
                    memory_commit_status="failed",
                    durable_persisted=False,
                    session_persisted=False,
                    conflict_detected=True,
                    error_detail=(
                        f"expected_version={expected_version} != current={prev.context_version}"
                    ),
                )
                self._last_receipts[ctx_id] = conflict_receipt
                raise DialogueVersionConflictError(conflict_receipt.error_detail)

            working_ws, episodic_ws = self._commit_target()
            next_turn = prev.turn_index + 1
            next_version = prev.context_version + 1
            eff_long_term = bool(persist_long_term and not session_only)

            # Merge topics
            topics = list(prev.active_topics)
            clean_topic = topic_hint.strip()
            if clean_topic:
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
            for ent in entities:
                e_str = str(ent).strip()
                if e_str:
                    if e_str in topics:
                        topics.remove(e_str)
                    topics.append(e_str)
            topics = topics[-_MAX_TOPICS:]

            # Merge speaker-persistent slots
            slots = dict(prev.speaker_slots)
            if bindings:
                for slot_name in persist_slots:
                    val = str(bindings.get(slot_name, "")).strip()
                    if val:
                        slots[str(slot_name)] = val
            if len(slots) > _MAX_SLOTS:
                slots = {k: slots[k] for k in list(slots.keys())[-_MAX_SLOTS:]}

            # Constraints update + retraction
            active_constraints = dict(prev.active_constraints)
            retractions_list = list(prev.retractions)
            added_c_keys: list[str] = []
            retracted_c_keys: list[str] = []
            for r_key in constraints_retract:
                rk = str(r_key).strip()
                if rk:
                    active_constraints.pop(rk, None)
                    retracted_c_keys.append(rk)
                    if rk not in retractions_list:
                        retractions_list.append(rk)
            for rt in retraction_targets:
                rt_str = str(rt).strip()
                if rt_str:
                    if rt_str in active_constraints:
                        active_constraints.pop(rt_str, None)
                        retracted_c_keys.append(rt_str)
                    # Also match case-insensitively on keys/values
                    matched_ckeys = [
                        ck
                        for ck, cv in active_constraints.items()
                        if rt_str.lower() in ck.lower() or rt_str.lower() in str(cv).lower()
                    ]
                    for ck in matched_ckeys:
                        active_constraints.pop(ck, None)
                        retracted_c_keys.append(ck)
                    if rt_str not in retractions_list:
                        retractions_list.append(rt_str)
            if constraints_add:
                for ck, cv in constraints_add.items():
                    k_clean = str(ck).strip()
                    if k_clean:
                        active_constraints[k_clean] = cv
                        added_c_keys.append(k_clean)
            if len(active_constraints) > _MAX_STATE_ITEMS:
                active_constraints = {
                    k: active_constraints[k]
                    for k in list(active_constraints.keys())[-_MAX_STATE_ITEMS:]
                }

            # Preferences + explicit conflict handling
            user_prefs = {k: dict(v) for k, v in prev.user_preferences.items()}
            pref_updated_keys: list[str] = []
            clarifications = [dict(c) for c in prev.pending_clarifications]
            if preferences:
                for p_key, p_val in preferences.items():
                    pk = str(p_key).strip()
                    if not pk:
                        continue
                    prev_entry = user_prefs.get(pk)
                    if prev_entry is not None and prev_entry.get("value") != p_val:
                        history = list(prev_entry.get("conflict_history") or [])
                        history.append(
                            {
                                "previous": prev_entry.get("value"),
                                "incoming": p_val,
                                "turn_index": next_turn,
                                "policy": preference_conflict_policy,
                            }
                        )
                        if preference_conflict_policy == "preserve_existing":
                            prev_entry["conflict_history"] = history[-16:]
                            prev_entry["status"] = "conflicted"
                            continue
                        if preference_conflict_policy == "require_clarification":
                            clarifications.append(
                                {
                                    "clarification_id": f"clar_pref_{pk}_{next_turn}",
                                    "prompt": f"Conflicting preference for '{pk}': '{prev_entry.get('value')}' vs '{p_val}'",
                                    "candidates": [str(prev_entry.get("value")), str(p_val)],
                                    "preference_key": pk,
                                    "turn_index": next_turn,
                                    "status": "pending",
                                }
                            )
                            prev_entry["conflict_history"] = history[-16:]
                            prev_entry["status"] = "conflicted"
                            continue
                        user_prefs[pk] = {
                            "value": p_val,
                            "turn_index": next_turn,
                            "status": "active",
                            "conflict_history": history[-16:],
                        }
                    else:
                        user_prefs[pk] = {
                            "value": p_val,
                            "turn_index": next_turn,
                            "status": "active",
                            "conflict_history": list(
                                (prev_entry or {}).get("conflict_history") or []
                            )[-16:],
                        }
                    pref_updated_keys.append(pk)

            for rt in retraction_targets:
                rt_str = str(rt).strip().lower()
                if rt_str:
                    for pk in list(user_prefs.keys()):
                        if (
                            rt_str == pk.lower()
                            or rt_str in str(user_prefs[pk].get("value", "")).lower()
                        ):
                            user_prefs[pk]["status"] = "retracted"

            # Clarifications
            clar_id = ""
            if clarification_request:
                clar_id = str(
                    clarification_request.get("clarification_id")
                    or f"clar_{next_turn}_{uuid.uuid4().hex[:6]}"
                )
                entry = dict(clarification_request)
                entry["clarification_id"] = clar_id
                entry.setdefault("turn_index", next_turn)
                entry.setdefault("status", "pending")
                clarifications.append(entry)

            resolved_clar = resolve_clarification_id
            if not resolved_clar and clarifications and transition_status == "completed":
                utt_low = utterance.strip().lower()
                for c_item in reversed(clarifications):
                    if c_item.get("status") != "pending":
                        continue
                    if int(c_item.get("turn_index", 0) or 0) >= next_turn:
                        continue
                    cands = [str(x).lower() for x in (c_item.get("candidates") or ())]
                    pref_k = str(c_item.get("preference_key", "")).lower()
                    if any(cand and cand in utt_low for cand in cands) or (
                        pref_k and pref_k in (preferences or {})
                    ):
                        c_item["status"] = "resolved"
                        c_item["resolved_turn"] = next_turn
                        c_item["resolution"] = utterance.strip()
                        resolved_clar = str(c_item.get("clarification_id", ""))
                        break
            elif resolved_clar:
                for c_item in clarifications:
                    if str(c_item.get("clarification_id", "")) == resolved_clar:
                        c_item["status"] = "resolved"
                        c_item["resolved_turn"] = next_turn
                        c_item["resolution"] = utterance.strip()
            clarifications = clarifications[-_MAX_STATE_ITEMS:]

            # Discourse relations
            d_rels = [dict(r) for r in prev.discourse_relations]
            eff_drel = dict(discourse_relation or {})
            if not eff_drel and resolved_clar:
                eff_drel = {
                    "relation": "clarifies",
                    "clarification_id": resolved_clar,
                    "turn_index": next_turn,
                    "utterance": utterance.strip(),
                }
            if eff_drel:
                eff_drel.setdefault("turn_index", next_turn)
                d_rels.append(eff_drel)
            d_rels = d_rels[-_MAX_STATE_ITEMS:]

            # Task state & commitments
            t_state = dict(prev.task_state)
            if task_update:
                t_state.update(task_update)
                t_state["updated_turn"] = next_turn
                t_state.setdefault("status", transition_status)
            elif turn_type == "command":
                steps = list(t_state.get("steps") or [])
                steps.append(
                    {
                        "turn_index": next_turn,
                        "utterance": utterance.strip(),
                        "status": transition_status,
                    }
                )
                t_state["active_goal"] = utterance.strip()
                t_state["status"] = (
                    "in_progress" if transition_status == "completed" else transition_status
                )
                t_state["steps"] = steps[-32:]
                t_state["updated_turn"] = next_turn

            commitments = [dict(c) for c in prev.commitments]
            eff_comm_text = ""
            if commitment:
                comm_entry = dict(commitment)
                comm_entry.setdefault("turn_index", next_turn)
                comm_entry.setdefault("status", "active")
                comm_entry.setdefault("commitment_id", f"comm_{next_turn}")
                eff_comm_text = str(
                    comm_entry.get("statement", comm_entry.get("commitment_id", ""))
                )
                commitments.append(comm_entry)
            for rt in retraction_targets:
                rt_low = str(rt).strip().lower()
                if rt_low:
                    for c_item in commitments:
                        if rt_low in str(c_item.get("statement", "")).lower():
                            c_item["status"] = "retracted"
            commitments = commitments[-_MAX_STATE_ITEMS:]

            # Explicit corrections
            corrections = [dict(c) for c in prev.corrections]
            if correction:
                corr_entry = dict(correction)
                corr_entry.setdefault("turn_index", next_turn)
                corrections.append(corr_entry)
                tgt_k = str(corr_entry.get("target_key", "")).strip()
                if tgt_k and "corrected_value" in corr_entry:
                    if tgt_k in active_constraints:
                        active_constraints[tgt_k] = corr_entry["corrected_value"]
                    if tgt_k in user_prefs:
                        user_prefs[tgt_k]["value"] = corr_entry["corrected_value"]
                        user_prefs[tgt_k]["turn_index"] = next_turn
                    if tgt_k in slots:
                        slots[tgt_k] = str(corr_entry["corrected_value"])
            corrections = corrections[-_MAX_STATE_ITEMS:]
            retractions_list = retractions_list[-_MAX_STATE_ITEMS:]

            acts = (list(prev.recent_acts) + ([pragmatic_act] if pragmatic_act else []))[
                -_MAX_ACTS:
            ]
            recent_key = template_key or construction_id
            cxn_history = (
                list(prev.recent_construction_ids) + ([recent_key] if recent_key else [])
            )[-_MAX_CONSTRUCTIONS:]

            digest = hashlib.blake2b(
                f"{tenant_id}\0{eff_principal_id}\0{speaker_id}\0{session_id}\0{next_turn}\0{next_version}\0{utterance}".encode(),
                digest_size=8,
            ).hexdigest()
            episode_id = f"ep_conv_{digest}"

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

            # Mark any matching retracted episodes first
            if retraction_targets or retract_episode_ids:
                self._mark_superseded_episodes(
                    tenant_id=tenant_id,
                    speaker_id=speaker_id,
                    session_id=session_id,
                    principal_id=eff_principal_id,
                    retract_terms=retraction_targets,
                    retract_ids=retract_episode_ids,
                    episodic_ws=episodic_ws if eff_long_term else None,
                    eff_turn_ctx=eff_turn_ctx,
                )

            scope = Scope(tenant_id=tenant_id, security_level=SecurityLevel.USER)
            prov = Provenance(created_by="dialogue_state_manager")
            semantic_terms = sorted(
                _norm_stems(
                    list(_norm_tokens(utterance))
                    + topics
                    + [str(e) for e in entities]
                    + added_c_keys
                    + pref_updated_keys
                )
            )
            episode_props: dict[str, Any] = {
                "modality": "conversational_context",
                "epistemic_origin": "conversational_context",
                "tenant_id": tenant_id,
                "principal_id": eff_principal_id,
                "speaker_id": speaker_id,
                "session_id": session_id,
                "language": language,
                "turn_index": next_turn,
                "context_version": next_version,
                "turn_type": turn_type,
                "transition_status": transition_status,
                "pragmatic_act": pragmatic_act,
                "construction_id": construction_id,
                "utterance": utterance,
                "response": response,
                "bindings": dict(bindings or {}),
                "topics": topics,
                "entities": [str(e) for e in entities],
                "semantic_terms": semantic_terms,
                "constraints_added": added_c_keys,
                "long_term_opt_in": eff_long_term,
                "session_only": not eff_long_term,
                "retracted": False,
            }
            episode_node = EpisodeNode(
                id=episode_id,
                summary=f"[{language}:{turn_type}:{pragmatic_act or transition_status}] {utterance} -> {response}",
                outcome=pragmatic_act or turn_type or "converse",
                reward=0.25 if pending_unknown or transition_status != "completed" else 0.85,
                lifecycle=NodeLifecycle.VALIDATED,
                scope=scope,
                provenance=prov,
                tags=[
                    "conversational_episode",
                    "conversational_context",
                    f"speaker:{speaker_id}",
                    f"lang:{language}",
                    f"turn_type:{turn_type}",
                    "long_term_opt_in" if eff_long_term else "session_only",
                ],
                properties=episode_props,
            )

            # Determine tentative memory status before attempting commits
            mem_status = "deferred"
            durable_ok = False
            session_ok = False
            err_detail = ""

            provisional_ev = DialogueTurnEvent(
                turn_index=next_turn,
                context_version=next_version,
                episode_id=episode_id,
                tenant_id=tenant_id,
                principal_id=eff_principal_id,
                speaker_id=speaker_id,
                session_id=session_id,
                language=language,
                turn_type=turn_type,
                transition_status=transition_status,
                memory_commit_status="pending",
                utterance=utterance,
                response=response,
                pragmatic_act=pragmatic_act,
                topics=tuple(topics),
                entities=tuple(str(e) for e in entities),
                constraints_added=tuple(added_c_keys),
                constraints_retracted=tuple(retracted_c_keys),
                preference_updates=tuple(pref_updated_keys),
                clarification_id=clar_id,
                clarification_resolved_id=resolved_clar,
                discourse_relation=eff_drel,
                task_update=dict(task_update or {}),
                commitment=eff_comm_text,
                correction=dict(correction or {}),
                retraction_targets=tuple(str(r) for r in retraction_targets),
                persist_long_term=eff_long_term,
                timestamp=timestamp,
            )

            if working_ws is None or not hasattr(working_ws, "commit_operations"):
                self._session_episodes.setdefault(ctx_id, []).append(episode_node)
                session_ok = True
                mem_status = "deferred" if eff_long_term else "skipped"
                receipt = TurnRecordReceipt(
                    episode_id=episode_id,
                    context_version=prev.context_version,
                    turn_index=prev.turn_index,
                    transition_status=transition_status,
                    memory_commit_status=mem_status,
                    durable_persisted=False,
                    session_persisted=session_ok,
                    error_detail="no_writable_working_workspace",
                )
                self._last_receipts[ctx_id] = receipt
                return receipt

            events_list = list(prev.turn_events) + [provisional_ev]
            events_list = events_list[-_MAX_TURN_EVENTS:]
            if read_only_working_graph:
                self._session_episodes.setdefault(ctx_id, []).append(episode_node)
                self._session_snapshots[ctx_id] = DialogueContextSnapshot(
                    tenant_id=tenant_id,
                    speaker_id=speaker_id,
                    session_id=session_id,
                    principal_id=eff_principal_id,
                    context_version=next_version,
                    turn_index=next_turn,
                    active_topics=tuple(topics),
                    recent_acts=tuple(acts),
                    recent_construction_ids=tuple(cxn_history),
                    speaker_slots=slots,
                    last_user_utterance=utterance,
                    last_system_response=response,
                    pending_unknown_utterance=utterance if pending_unknown else "",
                    active_constraints=active_constraints,
                    user_preferences=user_prefs,
                    pending_clarifications=tuple(clarifications),
                    discourse_relations=tuple(d_rels),
                    task_state=t_state,
                    commitments=tuple(commitments),
                    corrections=tuple(corrections),
                    retractions=tuple(retractions_list),
                    turn_events=tuple(events_list),
                    last_transition_status=transition_status,
                    last_memory_commit_status="skipped",
                    session_only_turns=prev.session_only_turns + 1,
                    long_term_turns=prev.long_term_turns,
                )
                receipt = TurnRecordReceipt(
                    episode_id=episode_id,
                    context_version=next_version,
                    turn_index=next_turn,
                    transition_status=transition_status,
                    memory_commit_status="skipped",
                    durable_persisted=False,
                    session_persisted=True,
                )
                self._last_receipts[ctx_id] = receipt
                return receipt

            prev_ctx_node = (
                working_ws.graph.get_node(ctx_id)
                if getattr(working_ws, "graph", None) is not None
                else None
            )

            events_list_tail = events_list[-8:]
            serialized_events = [_serialize_turn_event(ev) for ev in events_list_tail]
            next_snapshot = DialogueContextSnapshot(
                tenant_id=tenant_id,
                speaker_id=speaker_id,
                session_id=session_id,
                principal_id=eff_principal_id,
                context_version=next_version,
                turn_index=next_turn,
                active_topics=tuple(topics),
                recent_acts=tuple(acts),
                recent_construction_ids=tuple(cxn_history),
                speaker_slots=slots,
                last_user_utterance=utterance,
                last_system_response=response,
                pending_unknown_utterance=utterance if pending_unknown else "",
                active_constraints=active_constraints,
                user_preferences=user_prefs,
                pending_clarifications=tuple(clarifications),
                discourse_relations=tuple(d_rels),
                task_state=t_state,
                commitments=tuple(commitments),
                corrections=tuple(corrections),
                retractions=tuple(retractions_list),
                turn_events=tuple(events_list),
                last_transition_status=transition_status,
                last_memory_commit_status="committed" if eff_long_term else "skipped",
                session_only_turns=prev.session_only_turns + (0 if eff_long_term else 1),
                long_term_turns=prev.long_term_turns + (1 if eff_long_term else 0),
            )

            ctx_node = ConceptNode(
                id=ctx_id,
                label=f"{speaker_id}@{session_id}",
                definition="Versioned conversational & task working context",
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
                    "context_version": next_version,
                    "turn_index": next_turn,
                    "active_topics": topics,
                    "recent_acts": acts,
                    "recent_construction_ids": cxn_history,
                    "speaker_slots": slots,
                    "last_user_utterance": utterance,
                    "last_system_response": response,
                    "pending_unknown_utterance": utterance if pending_unknown else "",
                    "active_constraints": active_constraints,
                    "user_preferences": user_prefs,
                    "pending_clarifications": clarifications,
                    "discourse_relations": d_rels,
                    "task_state": t_state,
                    "commitments": commitments,
                    "corrections": corrections,
                    "retractions": retractions_list,
                    "turn_events": serialized_events,
                    "last_transition_status": transition_status,
                    "last_memory_commit_status": "committed" if eff_long_term else "skipped",
                    "session_only_turns": prev.session_only_turns + (0 if eff_long_term else 1),
                    "long_term_turns": prev.long_term_turns + (1 if eff_long_term else 0),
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

            grant = self._grant_for(working_ws)
            try:
                if not eff_long_term:
                    # Ephemeral session only: commit updated working context + store session episode in memory
                    res_ctx = commit_language_operations(
                        working_ws,
                        [ctx_op],
                        turn_context=eff_turn_ctx,
                        author="dialogue_state_manager",
                        capability_name="dialogue.context_write",
                        grant=grant,
                        tenant_id=tenant_id,
                    )
                    session_ok = bool(res_ctx.is_committed)
                    if session_ok:
                        self._session_episodes.setdefault(ctx_id, []).append(episode_node)
                        self._session_snapshots[ctx_id] = next_snapshot
                    receipt = TurnRecordReceipt(
                        episode_id=episode_id if session_ok else None,
                        context_version=next_version if session_ok else prev.context_version,
                        turn_index=next_turn if session_ok else prev.turn_index,
                        transition_status=transition_status,
                        memory_commit_status="skipped" if session_ok else "failed",
                        durable_persisted=False,
                        session_persisted=session_ok,
                        error_detail="" if session_ok else "session_context_commit_rejected",
                    )
                    self._last_receipts[ctx_id] = receipt
                    return receipt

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
                        receipt = TurnRecordReceipt(
                            episode_id=None,
                            context_version=prev.context_version,
                            turn_index=prev.turn_index,
                            transition_status=transition_status,
                            memory_commit_status="failed",
                            durable_persisted=False,
                            session_persisted=False,
                            error_detail="working_context_commit_rejected",
                        )
                        self._last_receipts[ctx_id] = receipt
                        return receipt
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
                    except (PermissionError, RuntimeError, ValueError, TypeError) as ep_exc:
                        ep_ok = False
                        err_detail = str(ep_exc)
                    if not ep_ok:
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
                        receipt = TurnRecordReceipt(
                            episode_id=None,
                            context_version=prev.context_version,
                            turn_index=prev.turn_index,
                            transition_status=transition_status,
                            memory_commit_status="failed",
                            durable_persisted=False,
                            session_persisted=False,
                            error_detail=err_detail or "episodic_commit_rejected",
                        )
                        self._last_receipts[ctx_id] = receipt
                        return receipt

                    durable_ok = True
                    session_ok = True
                    mem_status = "committed"
                    self._session_snapshots[ctx_id] = next_snapshot
                    receipt = TurnRecordReceipt(
                        episode_id=episode_id,
                        context_version=next_version,
                        turn_index=next_turn,
                        transition_status=transition_status,
                        memory_commit_status=mem_status,
                        durable_persisted=durable_ok,
                        session_persisted=session_ok,
                    )
                    self._last_receipts[ctx_id] = receipt
                    return receipt

                res = commit_language_operations(
                    working_ws,
                    [ctx_op, ep_op],
                    turn_context=eff_turn_ctx,
                    author="dialogue_state_manager",
                    capability_name="dialogue.state_write",
                    grant=grant,
                    tenant_id=tenant_id,
                )
                ok = bool(res.is_committed)
                if ok:
                    self._session_snapshots[ctx_id] = next_snapshot
                receipt = TurnRecordReceipt(
                    episode_id=episode_id if ok else None,
                    context_version=next_version if ok else prev.context_version,
                    turn_index=next_turn if ok else prev.turn_index,
                    transition_status=transition_status,
                    memory_commit_status="committed" if ok else "failed",
                    durable_persisted=ok,
                    session_persisted=ok,
                    error_detail="" if ok else "dialogue_state_commit_rejected",
                )
                self._last_receipts[ctx_id] = receipt
                return receipt
            except (PermissionError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Dialogue state commit deferred/rejected: %s", exc)
                receipt = TurnRecordReceipt(
                    episode_id=None,
                    context_version=prev.context_version,
                    turn_index=prev.turn_index,
                    transition_status=transition_status,
                    memory_commit_status="failed",
                    durable_persisted=False,
                    session_persisted=False,
                    error_detail=str(exc),
                )
                self._last_receipts[ctx_id] = receipt
                return receipt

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
        expected_version: int | None = None,
        persist_long_term: bool = True,
        session_only: bool = False,
        turn_context: Any | None = None,
    ) -> str | None:
        """Backwards-compatible turn recorder returning committed EpisodeNode ID or None."""
        receipt = self.record_turn_event(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            language=language,
            turn_type="converse",
            transition_status="partial" if pending_unknown else "completed",
            pragmatic_act=pragmatic_act,
            construction_id=construction_id,
            template_key=template_key,
            utterance=utterance,
            response=response,
            bindings=bindings,
            persist_slots=persist_slots,
            topic_hint=topic_hint,
            pending_unknown=pending_unknown,
            persist_long_term=persist_long_term,
            session_only=session_only,
            expected_version=expected_version,
            turn_context=turn_context,
        )
        if receipt.durable_persisted or (session_only and receipt.session_persisted):
            return receipt.episode_id
        return None

    @staticmethod
    def extract_turn_signals(
        turn_result: Any,
        *,
        prev_context: DialogueContextSnapshot | None = None,
    ) -> dict[str, Any]:
        """Extract typed topics, constraints, preferences, clarifications, and corrections."""
        raw_input = str(getattr(turn_result, "raw_input", "") or "").strip()
        resp_text = str(getattr(turn_result, "response_text", "") or "").strip()
        frame = getattr(turn_result, "semantic_frame", None)
        grounded = getattr(turn_result, "grounded_frame", None)
        err_type = getattr(turn_result, "error_type", None)
        err_val = getattr(err_type, "value", str(err_type or "")).lower() if err_type else ""
        is_success = bool(getattr(turn_result, "is_success", False))
        t_status_attr = str(getattr(turn_result, "turn_status", "") or "").lower()

        ftype_val = (
            str(getattr(getattr(frame, "frame_type", None), "value", "unknown")).lower()
            if frame is not None
            else "unknown"
        )
        if t_status_attr == "aborted":
            transition_status = "aborted"
        elif is_success:
            transition_status = "completed"
        elif err_val in ("partial_parse", "unsupported_construction") and resp_text:
            transition_status = "partial"
        else:
            transition_status = "failed"

        entities: list[str] = []
        topics: list[str] = []
        if grounded is not None:
            for eid in (getattr(grounded, "grounded_entities", None) or {}).values():
                if eid:
                    entities.append(str(eid))
        if frame is not None:
            pred = str(getattr(frame, "predicate", "") or "").strip()
            if pred and pred not in ("unknown", "error"):
                topics.append(pred)
            for role_ref in (getattr(frame, "roles", None) or {}).values():
                cname = str(getattr(role_ref, "concept_name", "") or "").strip()
                if cname and cname.lower() not in ("it", "this", "that", "they", "them"):
                    topics.append(cname)

        constraints_add: dict[str, Any] = {}
        retraction_targets: list[str] = []
        preferences: dict[str, Any] = {}
        correction: dict[str, Any] | None = None
        clarification_req: dict[str, Any] | None = None
        task_update: dict[str, Any] | None = None

        # Clarifications on ambiguous reference
        if "ambiguous" in err_val:
            cands: list[str] = []
            cand_map = getattr(grounded, "candidate_entities", None) if grounded else None
            if isinstance(cand_map, dict):
                for ids in cand_map.values():
                    for cid in ids:
                        cands.append(str(cid))
            clarification_req = {
                "prompt": resp_text or raw_input,
                "candidates": cands,
                "original_utterance": raw_input,
                "frame_type": ftype_val,
            }
            ftype_val = "clarification"

        # Structured retractions
        m_ret = _RETRACT_RE.match(raw_input)
        if m_ret:
            target = m_ret.group(1).strip().rstrip(".")
            if target:
                retraction_targets.append(target)

        # Structured corrections
        m_corr = _CORRECTION_RE.match(raw_input)
        if m_corr:
            body = m_corr.group(1).strip()
            last_topic = (
                prev_context.active_topics[-1]
                if prev_context and prev_context.active_topics
                else ""
            )
            correction = {
                "target_key": last_topic or "statement",
                "corrected_value": body,
                "reason": "explicit_user_correction",
            }

        # Preferences
        for pm in _PREF_IS_RE.finditer(raw_input):
            if pm.group(1):
                # "my preference for <key> is ..."
                pkey = pm.group(1).strip().lower().replace(" ", "_")
                rest = raw_input[pm.end() :].strip().rstrip(".")
                if pkey and rest:
                    preferences[pkey] = rest
            elif pm.group(2) and pm.group(3):
                preferences["preferred_option"] = pm.group(2).strip().rstrip(".")
            elif pm.group(4):
                preferences["preferred_option"] = pm.group(4).strip().rstrip(".")

        # Constraints ("budget: 100", "format: json", "deadline: Friday", etc.)
        for cm in _CONSTRAINT_KV_RE.finditer(raw_input):
            ckey = cm.group(0).split(":", 1)[0].split("=", 1)[0].split(" is ", 1)[0].strip().lower()
            cval = cm.group(1).strip().rstrip(".")
            if ckey and cval:
                constraints_add[ckey] = cval

        if ftype_val == "command":
            task_update = {
                "active_goal": raw_input,
                "status": "in_progress" if is_success else transition_status,
            }

        return {
            "turn_type": ftype_val,
            "transition_status": transition_status,
            "utterance": raw_input,
            "response": resp_text,
            "topics": topics,
            "entities": entities,
            "constraints_add": constraints_add,
            "retraction_targets": retraction_targets,
            "preferences": preferences,
            "correction": correction,
            "clarification_request": clarification_req,
            "task_update": task_update,
        }

    def record_language_turn(
        self,
        turn_result: Any,
        *,
        turn_context: Any | None = None,
        persist_long_term: bool = True,
        session_only: bool = False,
        preference_conflict_policy: str = "latest_wins",
        expected_version: int | None = None,
        persist_slots: Sequence[str] = (),
        topic_hint: str = "",
        timestamp: float = 0.0,
    ) -> TurnRecordReceipt:
        """Unify any LanguageTurnResult (assertion, query, command, social, error) into state."""
        tenant_id = getattr(turn_context, "tenant_id", None) or "default"
        speaker_id = getattr(turn_context, "speaker_id", None) or "user"
        session_id = getattr(turn_context, "session_id", None) or "default"
        language = getattr(turn_context, "language", None) or getattr(turn_result, "language", "en")
        principal_id = turn_context.effective_principal_id() if turn_context is not None else ""
        prev = self.get_context(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            principal_id=principal_id,
            turn_context=turn_context,
        )
        signals = self.extract_turn_signals(turn_result, prev_context=prev)
        mir = getattr(turn_result, "meaning_ir", None)
        mir_root = getattr(mir, "root", None) if mir is not None else None
        mir_root_name = type(mir_root).__name__ if mir_root is not None else ""
        mir_act = (
            str(getattr(getattr(mir, "illocutionary_act", None), "value", "")).lower()
            if mir is not None
            else ""
        )
        has_readonly_constraint = any(
            getattr(c, "negated_side_effect", False)
            or getattr(c, "constraint_type", "") in ("without_mutation", "read_only")
            for c in (getattr(mir_root, "constraints", ()) or ())
        )
        ep_prov = str(
            getattr(getattr(turn_result, "epistemic_state", None), "provenance", "") or ""
        ).lower()
        is_read_only_turn = (
            signals["turn_type"] == "query"
            or mir_root_name in ("ComparisonSpec", "QuestionSpec")
            or mir_act in ("query", "compare")
            or has_readonly_constraint
            or "read_only" in ep_prov
        )
        receipt = self.record_turn_event(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            language=str(language),
            turn_type=signals["turn_type"],
            transition_status=signals["transition_status"],
            pragmatic_act=signals["turn_type"],
            utterance=signals["utterance"],
            response=signals["response"],
            persist_slots=persist_slots,
            topic_hint=topic_hint or (signals["topics"][0] if signals["topics"] else ""),
            entities=signals["entities"],
            pending_unknown=signals["transition_status"] in ("partial", "failed"),
            constraints_add=signals["constraints_add"],
            preferences=signals["preferences"],
            preference_conflict_policy=preference_conflict_policy,
            clarification_request=signals["clarification_request"],
            task_update=signals["task_update"],
            correction=signals["correction"],
            retraction_targets=signals["retraction_targets"],
            persist_long_term=persist_long_term,
            session_only=session_only,
            read_only_working_graph=is_read_only_turn,
            expected_version=expected_version,
            timestamp=timestamp,
            turn_context=turn_context,
        )
        # Propagate honest status fields onto turn_result when writable
        if hasattr(turn_result, "transition_status"):
            turn_result.transition_status = receipt.transition_status
        if hasattr(turn_result, "memory_commit_status"):
            turn_result.memory_commit_status = receipt.memory_commit_status
        if hasattr(turn_result, "context_version"):
            turn_result.context_version = receipt.context_version
        return receipt

    def delete_session_memory(
        self,
        *,
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        principal_id: str = "",
        turn_context: Any | None = None,
    ) -> int:
        """Delete/archive session episodes cleanly inside strict principal ACL."""
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            session_id = turn_context.session_id or session_id
            principal_id = turn_context.effective_principal_id()
        ctx_id = self.context_node_id(tenant_id, speaker_id, session_id, principal_id=principal_id)
        with self._lock_for(ctx_id):
            removed = len(self._session_episodes.pop(ctx_id, []))
            self._session_snapshots.pop(ctx_id, None)
            working_ws, episodic_ws = self._commit_target()
            from hbllm.hcir.language.core.turn_context import (
                TurnContext,
                commit_language_operations,
            )

            eff_ctx = turn_context or TurnContext(
                tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
            )
            for ws in {working_ws, episodic_ws}:
                if ws is None or not hasattr(ws, "commit_operations"):
                    continue
                g = getattr(ws, "graph", None)
                if g is None:
                    continue
                ops: list[TransactionOperation] = []
                for node in g.nodes_by_type(HCIRNodeType.EPISODE):
                    if not isinstance(node, EpisodeNode):
                        continue
                    if getattr(getattr(node, "scope", None), "tenant_id", "default") != tenant_id:
                        continue
                    props = dict(node.properties or {})
                    if (
                        str(props.get("principal_id", "")) == (principal_id or "")
                        and str(props.get("speaker_id", "")) == speaker_id
                        and str(props.get("session_id", "")) == session_id
                        and node.lifecycle != NodeLifecycle.FORGOTTEN
                    ):
                        props["retracted"] = True
                        updated = node.model_copy(
                            update={"lifecycle": NodeLifecycle.FORGOTTEN, "properties": props}
                        )
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_NODE,
                                node_id=updated.id,
                                node_data=updated.model_dump(),
                            )
                        )
                if ops:
                    res = commit_language_operations(
                        ws,
                        ops,
                        turn_context=eff_ctx,
                        author="dialogue_state_manager_delete",
                        capability_name="dialogue.episode_write",
                        grant=self._grant_for(ws),
                        tenant_id=tenant_id,
                    )
                    if res.is_committed:
                        removed += len(ops)
            return removed

    def _expand_query_semantics(self, query_tokens: Sequence[str]) -> set[str]:
        terms = _norm_stems(query_tokens)
        if self._ontology_store is None or not terms:
            return terms
        for tok in list(terms):
            for attr in ("get_synonyms", "synonyms_for", "get_hypernyms"):
                fn = getattr(self._ontology_store, attr, None)
                if callable(fn):
                    try:
                        extra = fn(tok) or ()
                        for item in extra:
                            terms.update(_norm_stems([str(item)]))
                    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                        logger.debug("Ontology expansion skipped: %s", exc)
        return terms

    def recall_speaker_episodes(
        self,
        tenant_id: str = "default",
        speaker_id: str = "user",
        *,
        limit: int = 5,
        query_tokens: Sequence[str] = (),
        principal_id: str = "",
        session_id: str | None = None,
        include_long_term: bool = True,
        include_retracted: bool = False,
        query_text: str = "",
        turn_context: Any | None = None,
    ) -> list[EpisodeNode]:
        """Retrieve relevant episodes filtered by ACL & session boundary with semantic ranking."""
        if turn_context is not None:
            tenant_id = turn_context.tenant_id or tenant_id
            speaker_id = turn_context.speaker_id or speaker_id
            principal_id = turn_context.effective_principal_id()
            if session_id is None:
                session_id = turn_context.session_id

        speaker_tag = f"speaker:{speaker_id}"
        combined_q = list(query_tokens) + (list(_WORD_RE.findall(query_text)) if query_text else [])
        expanded_q = self._expand_query_semantics(combined_q)

        # Include in-memory session episodes alongside persistent/working graph episodes
        candidates_raw: list[EpisodeNode] = []
        if session_id is not None:
            ctx_id = self.context_node_id(
                tenant_id, speaker_id, session_id, principal_id=principal_id
            )
            candidates_raw.extend(self._session_episodes.get(ctx_id, ()))
        else:
            for eps in self._session_episodes.values():
                candidates_raw.extend(eps)

        for g in self._candidate_graphs():
            for node in g.nodes_by_type(HCIRNodeType.EPISODE):
                if isinstance(node, EpisodeNode):
                    candidates_raw.append(node)

        candidates: dict[str, tuple[float, int, EpisodeNode]] = {}
        for node in candidates_raw:
            if getattr(node, "lifecycle", None) in (
                NodeLifecycle.FORGOTTEN,
                NodeLifecycle.ARCHIVED,
            ):
                if not include_retracted:
                    continue
            node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default")
            if node_tenant != tenant_id:
                continue
            if "conversational_episode" not in node.tags or speaker_tag not in node.tags:
                continue
            props = node.properties or {}
            if str(props.get("principal_id", "")) != (principal_id or ""):
                continue
            allowed_acl = props.get("acl_principals")
            if isinstance(allowed_acl, (list, tuple, set)) and principal_id not in allowed_acl:
                continue
            if not include_retracted and bool(props.get("retracted", False)):
                continue

            ep_session = str(props.get("session_id", "default"))
            ep_long_term = bool(props.get("long_term_opt_in", "long_term_opt_in" in node.tags))
            if session_id is not None and ep_session != session_id:
                if not (include_long_term and ep_long_term):
                    continue

            turn_idx = int(props.get("turn_index", 0) or 0)
            score = 0.0
            if expanded_q:
                ep_terms = set(str(t).lower() for t in (props.get("semantic_terms") or ()))
                ep_terms.update(
                    _norm_stems(_WORD_RE.findall(f"{node.summary} {props.get('utterance', '')}"))
                )
                ep_topics = {str(t).lower() for t in (props.get("topics") or ())}
                ep_entities = {str(e).lower() for e in (props.get("entities") or ())}
                exact_overlap = len(expanded_q & ep_terms)
                struct_overlap = len(expanded_q & (ep_topics | ep_entities))
                if exact_overlap == 0 and struct_overlap == 0:
                    continue
                score += float(exact_overlap) + 1.5 * float(struct_overlap)

            # Provenance reliability bonus
            t_stat = str(props.get("transition_status", "completed"))
            if t_stat == "completed":
                score += 0.35
            elif t_stat == "partial":
                score += 0.15
            if ep_session == session_id:
                score += 0.25

            prev = candidates.get(node.id)
            if prev is None or (round(score, 6), turn_idx) > (round(prev[0], 6), prev[1]):
                candidates[node.id] = (score, turn_idx, node)

        ranked = sorted(candidates.values(), key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in ranked[: max(1, limit)]]

    def retrieve_relevant_context(
        self,
        *,
        query: str = "",
        query_tokens: Sequence[str] = (),
        tenant_id: str = "default",
        speaker_id: str = "user",
        session_id: str = "default",
        principal_id: str = "",
        turn_context: Any | None = None,
        max_tokens: int = 512,
        max_episodes: int = 8,
        include_long_term: bool = True,
    ) -> PackedDialogueContext:
        """Pack active structured state + provenance-cited relevant episodes within token budget."""
        snap = self.get_context(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            principal_id=principal_id,
            turn_context=turn_context,
        )
        episodes = self.recall_speaker_episodes(
            tenant_id=snap.tenant_id,
            speaker_id=snap.speaker_id,
            principal_id=snap.principal_id,
            session_id=snap.session_id,
            limit=max_episodes * 2,
            query_tokens=query_tokens,
            query_text=query,
            include_long_term=include_long_term,
            turn_context=turn_context,
        )

        active_summary = {
            "context_version": snap.context_version,
            "active_constraints": dict(snap.active_constraints),
            "active_preferences": {
                k: v.get("value")
                for k, v in snap.user_preferences.items()
                if v.get("status") != "retracted"
            },
            "pending_clarifications": [
                c for c in snap.pending_clarifications if c.get("status") == "pending"
            ],
            "task_state": dict(snap.task_state),
            "active_commitments": [
                c for c in snap.commitments if c.get("status", "active") == "active"
            ],
            "recent_corrections": list(snap.corrections[-5:]),
        }
        summary_tokens = max(1, len(json.dumps(active_summary, default=str)) // 4)

        packed_eps: list[dict[str, Any]] = []
        used_tokens = summary_tokens
        truncated = 0
        for ep in episodes[:max_episodes]:
            props = ep.properties or {}
            item = {
                "episode_id": ep.id,
                "turn_index": props.get("turn_index", 0),
                "session_id": props.get("session_id", "default"),
                "turn_type": props.get("turn_type", "converse"),
                "transition_status": props.get("transition_status", "completed"),
                "utterance": str(props.get("utterance", "")),
                "response": str(props.get("response", "")),
                "long_term_opt_in": bool(props.get("long_term_opt_in", True)),
            }
            est = max(1, len(json.dumps(item, default=str)) // 4)
            if used_tokens + est <= max_tokens or not packed_eps:
                packed_eps.append(item)
                used_tokens += est
            else:
                truncated += 1

        truncated += max(0, len(episodes) - max_episodes)
        return PackedDialogueContext(
            context=snap,
            relevant_episodes=tuple(packed_eps),
            active_summary=active_summary,
            token_budget=max_tokens,
            estimated_tokens=used_tokens,
            truncated_count=truncated,
        )
