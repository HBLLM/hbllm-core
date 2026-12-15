"""Causal ontology evidence hierarchy, set views, and Spelke physical axioms."""

from __future__ import annotations

import re
from enum import IntEnum, StrEnum
from typing import Any

from hbllm.hcir.world.percept import TerminalSignal


class OntologyEvidenceRank(IntEnum):
    """Hierarchy of empirical evidence strength for ontology induction."""

    UNVERIFIED = 0
    HEURISTIC = 10
    CANDIDATE = 20
    HYDRATION_DEFAULT = 40
    TRAVERSAL = 60
    COLLISION = 80
    INTERACTION = 85
    LETHAL = 95
    TERMINAL_REWARD = 100


_VALID_RANKS = frozenset(int(r) for r in OntologyEvidenceRank)
_NEGATION_TOKENS_RE = re.compile(
    r"(?:^|[_\s:-])(?:no|not|non|unverified|unsuccessful|fail|failed|failure|false|timeout|aborted|invalid|contradict)(?:$|[_\s:-])"
)


def parse_evidence(evidence: Any) -> tuple[int, str]:
    """Parse raw evidence into (rank, descriptive_str) without substring reward escalation."""
    if evidence is None:
        return OntologyEvidenceRank.UNVERIFIED, "unverified"

    if isinstance(evidence, TerminalSignal):
        if evidence == TerminalSignal.SUCCESS:
            return OntologyEvidenceRank.TERMINAL_REWARD, "terminal_reward:success"
        if evidence == TerminalSignal.FAILURE:
            return OntologyEvidenceRank.LETHAL, "terminal_signal:failure"
        return OntologyEvidenceRank.UNVERIFIED, f"terminal_signal:{evidence.value}"

    if isinstance(evidence, OntologyEvidenceRank):
        return int(evidence), f"rank:{int(evidence)}"

    if isinstance(evidence, bool):
        return OntologyEvidenceRank.UNVERIFIED, "unverified"

    if isinstance(evidence, int):
        if evidence in _VALID_RANKS:
            return evidence, f"rank:{evidence}"
        return OntologyEvidenceRank.UNVERIFIED, f"invalid_rank:{evidence}"

    if isinstance(evidence, str):
        ev_clean = evidence.strip()
        if not ev_clean:
            return OntologyEvidenceRank.UNVERIFIED, "unverified"
        ev_lower = ev_clean.lower()

        # Negated / failed / unverified textual labels NEVER escalate to TERMINAL_REWARD or LETHAL
        if _NEGATION_TOKENS_RE.search(ev_lower) or ev_lower in {
            "terminal_failure",
            "no_reward",
            "no reward",
            "unsuccessful",
            "terminal_signal",
        }:
            return OntologyEvidenceRank.UNVERIFIED, ev_clean

        if ev_lower in {
            "terminal_reward",
            "terminal_success",
            "terminal_diff",
            "terminal_reward:success",
            "confirmed",
        }:
            return OntologyEvidenceRank.TERMINAL_REWARD, ev_clean

        if any(tok in ev_lower for tok in ("lethal", "death", "fatal", "hazard")):
            return OntologyEvidenceRank.LETHAL, ev_clean
        if "terminal" in ev_lower or "reward" in ev_lower or "success" in ev_lower:
            return OntologyEvidenceRank.TERMINAL_REWARD, ev_clean
        if any(tok in ev_lower for tok in ("interaction", "contact", "displacement", "push")):
            return OntologyEvidenceRank.INTERACTION, ev_clean
        if any(tok in ev_lower for tok in ("collision", "bump", "wall")):
            return OntologyEvidenceRank.COLLISION, ev_clean
        if any(tok in ev_lower for tok in ("hydration", "prior", "background")):
            return OntologyEvidenceRank.HYDRATION_DEFAULT, ev_clean
        if ev_lower.startswith("topology:"):
            return OntologyEvidenceRank.HYDRATION_DEFAULT, ev_clean
        if any(tok in ev_lower for tok in ("traversal", "step", "walk", "free_space")):
            return OntologyEvidenceRank.TRAVERSAL, ev_clean
        if any(tok in ev_lower for tok in ("candidate", "hypothesis", "grounded_dialogue")):
            return OntologyEvidenceRank.CANDIDATE, ev_clean
        if "heuristic" in ev_lower:
            return OntologyEvidenceRank.HEURISTIC, ev_clean
        return OntologyEvidenceRank.UNVERIFIED, ev_clean

    if isinstance(evidence, dict):
        polarity = str(evidence.get("polarity", "")).lower()
        if polarity in {"negative", "neg", "false", "failure", "falsified"}:
            return OntologyEvidenceRank.UNVERIFIED, str(evidence.get("provenance", "negative"))
        if evidence.get("terminal") == TerminalSignal.FAILURE:
            return OntologyEvidenceRank.LETHAL, str(
                evidence.get("provenance", "terminal_signal:failure")
            )
        if (
            evidence.get("has_terminal_reward") is True
            or evidence.get("terminal") == TerminalSignal.SUCCESS
        ):
            return OntologyEvidenceRank.TERMINAL_REWARD, str(
                evidence.get("provenance", "terminal_reward")
            )
        if "rank" in evidence:
            raw_rank = evidence["rank"]
            if (
                isinstance(raw_rank, bool)
                or not isinstance(raw_rank, int)
                or raw_rank not in _VALID_RANKS
            ):
                return OntologyEvidenceRank.UNVERIFIED, f"invalid_rank:{raw_rank!r}"
            return raw_rank, str(evidence.get("provenance", f"rank:{raw_rank}"))
        for key in ("provenance", "evidence"):
            if key in evidence:
                return parse_evidence(evidence[key])
        return OntologyEvidenceRank.UNVERIFIED, "unverified"

    return OntologyEvidenceRank.UNVERIFIED, str(evidence)


class GovernedSetView(set):
    """Set view that validates governance callbacks BEFORE mutating state across all set ops."""

    def __init__(
        self,
        items: Any,
        on_add: Any | None = None,
        on_discard: Any | None = None,
        on_clear: Any | None = None,
    ) -> None:
        super().__init__(items)
        self._on_add = on_add
        self._on_discard = on_discard
        self._on_clear = on_clear

    def add(self, item: Any) -> None:
        if item in self:
            return
        if self._on_add is not None:
            self._on_add(item)
        super().add(item)

    def discard(self, item: Any) -> None:
        if item not in self:
            return
        if self._on_discard is not None:
            self._on_discard(item)
        super().discard(item)

    def remove(self, item: Any) -> None:
        if item not in self:
            raise KeyError(item)
        if self._on_discard is not None:
            self._on_discard(item)
        super().remove(item)

    def pop(self) -> Any:
        if not self:
            raise KeyError("pop from an empty set")
        item = next(iter(self))
        if self._on_discard is not None:
            self._on_discard(item)
        super().remove(item)
        return item

    def clear(self) -> None:
        if not self:
            return
        if self._on_clear is not None:
            self._on_clear()
        elif self._on_discard is not None:
            snapshot = list(self)
            for item in snapshot:
                self._on_discard(item)
        super().clear()

    def update(self, *others: Any) -> None:
        to_add: list[Any] = []
        seen: set[Any] = set()
        for other in others:
            for item in other:
                if item not in self and item not in seen:
                    seen.add(item)
                    to_add.append(item)
        if not to_add:
            return
        if self._on_add is not None:
            for item in to_add:
                self._on_add(item)
        super().update(to_add)

    def difference_update(self, *others: Any) -> None:
        to_remove: list[Any] = []
        target: set[Any] = set()
        for other in others:
            target.update(other)
        for item in self:
            if item in target:
                to_remove.append(item)
        if not to_remove:
            return
        if self._on_discard is not None:
            for item in to_remove:
                self._on_discard(item)
        super().difference_update(to_remove)

    def intersection_update(self, *others: Any) -> None:
        if not others:
            return
        keep = set(self)
        for other in others:
            keep.intersection_update(other)
        to_remove = [item for item in self if item not in keep]
        if not to_remove:
            return
        if self._on_discard is not None:
            for item in to_remove:
                self._on_discard(item)
        super().difference_update(to_remove)

    def symmetric_difference_update(self, other: Any) -> None:
        other_set = set(other)
        to_remove = [item for item in self if item in other_set]
        to_add = [item for item in other_set if item not in self]
        if self._on_discard is not None:
            for item in to_remove:
                self._on_discard(item)
        if self._on_add is not None:
            for item in to_add:
                self._on_add(item)
        super().symmetric_difference_update(other_set)

    def __ior__(self, other: Any) -> GovernedSetView:  # type: ignore[override,misc]
        self.update(other)
        return self

    def __isub__(self, other: Any) -> GovernedSetView:  # type: ignore[override,misc]
        self.difference_update(other)
        return self

    def __iand__(self, other: Any) -> GovernedSetView:  # type: ignore[override,misc]
        self.intersection_update(other)
        return self

    def __ixor__(self, other: Any) -> GovernedSetView:  # type: ignore[override,misc]
        self.symmetric_difference_update(other)
        return self


class SpelkePhysicalAxiom(StrEnum):
    """Elizabeth Spelke's infant/primate Core Knowledge physical principles."""

    FREE_SPACE = "free_space"
    COHESION = "cohesion"
    SOLIDITY_CONTINUITY = "solidity_continuity"
    CONTACT_CAUSALITY = "contact_causality"
    DIRECTIONAL_INERTIA = "directional_inertia"


__all__ = [
    "GovernedSetView",
    "OntologyEvidenceRank",
    "SpelkePhysicalAxiom",
    "parse_evidence",
]
