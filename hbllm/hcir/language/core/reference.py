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


_PLURAL_PRONOUNS: frozenset[str] = frozenset({"they", "them", "these", "those"})
_MALE_PRONOUNS: frozenset[str] = frozenset({"he", "him"})
_FEMALE_PRONOUNS: frozenset[str] = frozenset({"she", "her"})
_NEUTER_PRONOUNS: frozenset[str] = frozenset({"it", "this", "that"})
_ANIMATE_CONCEPTS: frozenset[str] = frozenset(
    {
        "alice",
        "bob",
        "mary",
        "john",
        "person",
        "human",
        "user",
        "operator",
        "wizard",
        "robot",
        "agent",
    }
)
_FEMALE_NAMES: frozenset[str] = frozenset(
    {"alice", "mary", "jane", "sarah", "emma", "anna", "mother", "sister", "woman"}
)
_MALE_NAMES: frozenset[str] = frozenset(
    {"bob", "john", "tom", "david", "mike", "father", "brother", "man"}
)


def _infer_entity_traits(
    concept_name: str,
    properties: dict[str, str],
) -> tuple[str, str, str]:
    clean = (concept_name or "").strip().lower()
    head = clean.split()[-1] if clean else ""
    plural = str(properties.get("plurality", ""))
    if not plural:
        if head.endswith("s") and len(head) > 3 and not head.endswith("ss"):
            plural = "plural"
        else:
            plural = "singular"
    animacy = str(properties.get("animacy", ""))
    gender = str(properties.get("gender", ""))
    if head in _FEMALE_NAMES:
        animacy = animacy or "animate"
        gender = gender or "female"
    elif head in _MALE_NAMES:
        animacy = animacy or "animate"
        gender = gender or "male"
    elif head in _ANIMATE_CONCEPTS:
        animacy = animacy or "animate"
        gender = gender or "neutral"
    else:
        animacy = animacy or "inanimate"
        gender = gender or "neutral"
    return plural, animacy, gender


@dataclass
class DiscourseEntity:
    """An entity active in the recent conversational discourse."""

    entity_id: str
    concept_name: str
    properties: dict[str, str] = field(default_factory=dict)
    salience: float = 1.0  # Decays with subsequent turns
    mention_turn: int = 0
    plurality: str = "singular"
    animacy: str = "inanimate"
    gender: str = "neutral"
    grammatical_role: str = "mention"
    is_event: bool = False
    is_generic: bool = False


@dataclass(frozen=True)
class ReferentHypothesis:
    """Ranked coreference candidate with explicit scoring breakdown."""

    entity: DiscourseEntity
    score: float
    reasons: tuple[str, ...]
    compatible: bool = True


@dataclass(frozen=True)
class AnaphoraResolutionResult:
    """Ranked coreference resolution result surfacing ambiguity margins cleanly."""

    resolved: DiscourseEntity | None
    candidates: tuple[ReferentHypothesis, ...] = ()
    is_ambiguous: bool = False
    margin: float = 1.0
    reason: str = ""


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

    def __init__(self, max_history: int = 64, decay_rate: float = 0.85) -> None:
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
                plurality=e.plurality,
                animacy=e.animacy,
                gender=e.gender,
                grammatical_role=e.grammatical_role,
                is_event=e.is_event,
                is_generic=e.is_generic,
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
                    plurality=e.plurality,
                    animacy=e.animacy,
                    gender=e.gender,
                    grammatical_role=e.grammatical_role,
                    is_event=e.is_event,
                    is_generic=e.is_generic,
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
        # Retain delayed antecedents across 20-50+ turn dialogues up to max_history
        hist = [item for item in hist if item.salience > 1e-6][: self._max_history]
        self._scopes[scope] = (turn_idx, hist)

    def register_mention(
        self,
        entity_id: str,
        concept_name: str,
        properties: dict[str, str] | None = None,
        *,
        plurality: str | None = None,
        animacy: str | None = None,
        gender: str | None = None,
        grammatical_role: str = "mention",
        is_event: bool = False,
        is_generic: bool = False,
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
        clean_props = dict(properties or {})
        inf_pl, inf_an, inf_gen = _infer_entity_traits(concept_name, clean_props)
        discourse_item = DiscourseEntity(
            entity_id=entity_id,
            concept_name=concept_name,
            properties=clean_props,
            salience=1.0,
            mention_turn=turn_idx,
            plurality=plurality or inf_pl,
            animacy=animacy or inf_an,
            gender=gender or inf_gen,
            grammatical_role=grammatical_role,
            is_event=is_event,
            is_generic=is_generic,
        )
        hist.insert(0, discourse_item)

    def resolve_anaphor_ranked(
        self,
        ref: EntityReference,
        *,
        ambiguity_margin: float = 0.08,
        turn_context: TurnContext | None = None,
        tenant_id: str = "default",
        speaker_id: str = "human",
        session_id: str = "default",
    ) -> AnaphoraResolutionResult:
        """Rank compatible discourse antecedents with explicit scores and ambiguity margin."""
        scope = self._resolve_scope(
            turn_context, tenant_id=tenant_id, speaker_id=speaker_id, session_id=session_id
        )
        _, hist = self._scopes.get(scope, (0, []))
        if not hist:
            return AnaphoraResolutionResult(resolved=None, reason="empty_discourse_history")

        pron_tok = (ref.raw_text or ref.concept_name or "").strip().lower()
        wants_plural = pron_tok in _PLURAL_PRONOUNS
        wants_male = pron_tok in _MALE_PRONOUNS
        wants_female = pron_tok in _FEMALE_PRONOUNS
        wants_neuter = pron_tok in _NEUTER_PRONOUNS

        explicit_concept = (
            ref.concept_name.strip().lower()
            if ref.concept_name and not is_anaphoric_term(ref.concept_name)
            else ""
        )

        hypotheses: list[ReferentHypothesis] = []
        for idx, item in enumerate(hist):
            reasons: list[str] = []
            if explicit_concept and explicit_concept != item.concept_name.strip().lower():
                continue
            if ref.properties:
                if not all(item.properties.get(k) == v for k, v in ref.properties.items()):
                    continue
                reasons.append("property_match")

            # Number & gender/animacy hard compatibility
            if wants_male and (item.animacy != "animate" or item.gender == "female"):
                continue
            if wants_female and (item.animacy != "animate" or item.gender == "male"):
                continue
            if wants_plural and item.plurality == "singular":
                continue

            score = min(1.0, max(0.05, float(item.salience)))
            reasons.append(f"salience={item.salience:.2f}")

            if item.grammatical_role in ("theme", "agent", "subject"):
                score += 0.16
                reasons.append(f"role_prominence:{item.grammatical_role}")
            elif item.grammatical_role in ("topic",):
                score += 0.06
                reasons.append("role_topic")

            if wants_male and item.gender == "male":
                score += 0.12
                reasons.append("gender_male")
            elif wants_female and item.gender == "female":
                score += 0.12
                reasons.append("gender_female")
            elif wants_neuter and item.animacy == "inanimate":
                score += 0.08
                reasons.append("inanimate_agreement")

            if not wants_plural and item.plurality == "singular":
                score += 0.05
            elif wants_plural and item.plurality == "plural":
                score += 0.10
                reasons.append("plural_agreement")

            # Deterministic recency order tie-break inside history (smaller idx = more recent)
            score += max(0.0, 0.04 - 0.0005 * idx)
            hypotheses.append(
                ReferentHypothesis(entity=item, score=round(score, 4), reasons=tuple(reasons))
            )

        if not hypotheses:
            return AnaphoraResolutionResult(resolved=None, reason="no_compatible_antecedent")

        hypotheses.sort(key=lambda h: (-h.score, h.entity.entity_id))
        if len(hypotheses) == 1:
            return AnaphoraResolutionResult(
                resolved=hypotheses[0].entity,
                candidates=tuple(hypotheses),
                is_ambiguous=False,
                margin=1.0,
                reason="single_compatible_antecedent",
            )

        top = hypotheses[0]
        second = hypotheses[1]
        margin = round(top.score - second.score, 4)
        # Only raise ambiguity when top 2 compatible candidates share recency/tier closely
        is_ambig = (
            margin < ambiguity_margin and top.entity.mention_turn == second.entity.mention_turn
        )
        return AnaphoraResolutionResult(
            resolved=None if is_ambig else top.entity,
            candidates=tuple(hypotheses),
            is_ambiguous=is_ambig,
            margin=margin,
            reason="close_antecedent_ambiguity" if is_ambig else "ranked_margin_clear",
        )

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
        res = self.resolve_anaphor_ranked(
            ref,
            turn_context=turn_context,
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
        )
        return res.resolved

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
            grammatical_role="topic",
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
