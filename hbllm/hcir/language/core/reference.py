"""Reference & Discourse Resolver for A16.

Maintains discourse context and resolves anaphoric references (pronouns like "it",
"that", "this") to the most salient, compatible entity in recent conversational history.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hbllm.hcir.language.core.semantic_frame import EntityReference

if TYPE_CHECKING:
    from hbllm.hcir.language.core.turn_context import TurnContext

logger = logging.getLogger(__name__)

_DEFAULT_SCOPE: tuple[str, str, str, str] = ("default", "human", "default", "")

ANAPHORIC_PRONOUNS: frozenset[str] = frozenset(
    {"it", "this", "that", "they", "them", "these", "those", "he", "she", "him", "her"}
)


def is_anaphoric_term(term: str | None) -> bool:
    """Return True if ``term`` is an anaphoric pronoun requiring discourse resolution."""
    if not term:
        return False
    return term.strip().lower() in ANAPHORIC_PRONOUNS


@dataclass
class DiscourseEntity:
    """An entity active in the recent conversational discourse."""

    entity_id: str
    concept_name: str
    properties: dict[str, str] = field(default_factory=dict)
    salience: float = 1.0  # Decays with subsequent turns
    mention_turn: int = 0


class ReferenceResolver:
    """Tracks discourse state and resolves pronouns to recent entities.

    Usage::

        resolver = ReferenceResolver()
        resolver.register_mention(entity_id="e1", concept_name="ball", properties={"color": "red"})

        # Later turn: "Move it"
        ref = EntityReference(specifier="anaphoric", raw_text="it")
        resolved = resolver.resolve_anaphor(ref)
        # -> returns DiscourseEntity with entity_id="e1"
    """

    def __init__(self, max_history: int = 10, decay_rate: float = 0.8) -> None:
        self._scopes: dict[tuple[str, str, str, str], tuple[int, list[DiscourseEntity]]] = {
            _DEFAULT_SCOPE: (0, [])
        }
        self._max_history = max_history
        self._decay_rate = decay_rate

    @staticmethod
    def _resolve_scope(
        turn_context: TurnContext | None = None,
        *,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> tuple[str, str, str, str]:
        if turn_context is not None:
            return turn_context.scope_key()
        return (
            (tenant_id or "default").strip() or "default",
            (speaker_id or "human").strip() or "human",
            (session_id or "default").strip() or "default",
            "",
        )

    def snapshot_scope(
        self,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> tuple[int, list[DiscourseEntity]]:
        """Capture an isolated snapshot of a scope for pure preflight rollback."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        turn_idx, hist = self._scopes.get(scope, (0, []))
        copied = [
            DiscourseEntity(
                entity_id=e.entity_id,
                concept_name=e.concept_name,
                properties=dict(e.properties),
                salience=e.salience,
                mention_turn=e.mention_turn,
            )
            for e in hist
        ]
        return turn_idx, copied

    def restore_scope(
        self,
        snapshot: tuple[int, list[DiscourseEntity]],
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> None:
        """Restore a previously captured scope snapshot after a pure preflight pass."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        turn_idx, hist = snapshot
        self._scopes[scope] = (
            turn_idx,
            [
                DiscourseEntity(
                    entity_id=e.entity_id,
                    concept_name=e.concept_name,
                    properties=dict(e.properties),
                    salience=e.salience,
                    mention_turn=e.mention_turn,
                )
                for e in hist
            ],
        )

    def fork_overlay(
        self,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> ReferenceResolver:
        """Return an isolated private overlay containing only the scoped entity copy."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        snap = self.snapshot_scope(
            turn_context=turn_context,
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
        )
        overlay = ReferenceResolver(max_history=self._max_history, decay_rate=self._decay_rate)
        overlay.restore_scope(
            snap,
            turn_context=turn_context,
            tenant_id=scope[0],
            speaker_id=scope[1],
            session_id=scope[2],
        )
        return overlay

    @property
    def _history(self) -> list[DiscourseEntity]:
        """Default-scope entity history preserved for backwards compatibility."""
        return self._scopes.setdefault(_DEFAULT_SCOPE, (0, []))[1]

    @property
    def _current_turn(self) -> int:
        return self._scopes.setdefault(_DEFAULT_SCOPE, (0, []))[0]

    def next_turn(
        self,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> None:
        """Advance the conversational turn and decay salience of previous mentions within scope."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        turn_idx, hist = self._scopes.get(scope, (0, []))
        turn_idx += 1
        for item in hist:
            item.salience *= self._decay_rate
        # Prune low-salience or old items
        hist = [item for item in hist if item.salience > 0.1][: self._max_history]
        self._scopes[scope] = (turn_idx, hist)

    def register_mention(
        self,
        entity_id: str,
        concept_name: str,
        properties: dict[str, str] | None = None,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> None:
        """Record an entity mention in the current turn with highest salience within scope."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        turn_idx, hist = self._scopes.setdefault(scope, (0, []))
        hist[:] = [item for item in hist if item.entity_id != entity_id]
        discourse_item = DiscourseEntity(
            entity_id=entity_id,
            concept_name=concept_name,
            properties=properties or {},
            salience=1.0,
            mention_turn=turn_idx,
        )
        hist.insert(0, discourse_item)

    def resolve_anaphor(
        self,
        ref: EntityReference,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> DiscourseEntity | None:
        """Resolve a pronoun or anaphoric reference within its isolated scope."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        _, hist = self._scopes.get(scope, (0, []))
        if not hist:
            return None

        # Filter by compatibility if reference has constraints
        for item in hist:
            if ref.concept_name and ref.concept_name != item.concept_name:
                continue
            if ref.properties:
                props_match = all(item.properties.get(k) == v for k, v in ref.properties.items())
                if not props_match:
                    continue
            return item

        # Fallback to most salient entity only for unconstrained general pronouns ("it", "this", "that")
        if not ref.concept_name and not ref.properties:
            return hist[0]
        return None

    def register_topic(
        self,
        concept_name: str,
        entity_id: str | None = None,
        properties: dict[str, str] | None = None,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> None:
        """Record an abstract or conceptual discourse topic strictly within scope."""
        clean = concept_name.strip().lower()
        if not clean or is_anaphoric_term(clean):
            return
        eid = entity_id or f"topic:{clean}"
        self.register_mention(
            entity_id=eid,
            concept_name=clean,
            properties=properties,
            turn_context=turn_context,
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
        )

    def active_topic(
        self,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> DiscourseEntity | None:
        """Return the most salient entity or topic in recent scoped discourse."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        _, hist = self._scopes.get(scope, (0, []))
        return hist[0] if hist else None

    def resolve_concept(
        self,
        term: str,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> str:
        """Resolve an anaphoric term to the active scoped discourse topic concept name."""
        if is_anaphoric_term(term):
            topic = self.active_topic(
                turn_context=turn_context,
                tenant_id=tenant_id,
                speaker_id=speaker_id,
                session_id=session_id,
            )
            if topic and topic.concept_name:
                return topic.concept_name
        return term

    def clear(
        self,
        *,
        turn_context: TurnContext | None = None,
        tenant_id: str | None = None,
        speaker_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Clear discourse history (scoped if any scope arg given, else all scopes)."""
        if turn_context is not None or any(
            x is not None for x in (tenant_id, speaker_id, session_id)
        ):
            scope = self._resolve_scope(
                turn_context,
                tenant_id=tenant_id or "default",
                speaker_id=speaker_id or "human",
                session_id=session_id or "default",
            )
            self._scopes[scope] = (0, [])
        else:
            self._scopes.clear()
            self._scopes[_DEFAULT_SCOPE] = (0, [])
