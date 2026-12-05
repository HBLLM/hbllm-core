"""Symbolic Causal Unlock Discovery & Backward-Chaining Precondition Priorities.

Records observed state-transition contingencies (`trigger_feat -> removes_feature / unlocks_feature`)
into `TransitionKnowledgeBase` as homoiconic `LearnedRuleNode`s and resolves active
dependency preconditions via backward chaining without any ontology literals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


def _entity_feature_cells(entities: Sequence[Mapping[str, Any]]) -> dict[int, set[tuple[int, int]]]:
    by_feat: dict[int, set[tuple[int, int]]] = {}
    for ent in entities:
        ef = int(ent.get("feat", -1))
        if ef < 0:
            continue
        raw = ent.get("cells") or (ent.get("pos", ()),)
        slot = by_feat.setdefault(ef, set())
        for pt in raw:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                slot.add((int(pt[0]), int(pt[1])))
    return by_feat


def detect_and_record_causal_unlocks(
    *,
    p_entities: Sequence[Mapping[str, Any]],
    c_entities: Sequence[Mapping[str, Any]],
    c_er: Any,
    c_ec: Any,
    moved_grid: bool,
    step_idx: int,
    recent_trigger: tuple[int, int] | None,
    step_blocked_targets: set[tuple[tuple[int, int], int]],
    transition_kb: TransitionKnowledgeBase,
) -> tuple[tuple[int, int] | None, bool]:
    """Detect distal removals or delayed passability unlocks and record `CausalEffectRule`s.

    Returns `(updated_recent_trigger, unlocked_detected)`.
    """
    if not (isinstance(c_er, int) and isinstance(c_ec, int)):
        return recent_trigger, False

    p_by_feat = _entity_feature_cells(p_entities)
    c_by_feat = _entity_feature_cells(c_entities)
    dst = (int(c_er), int(c_ec))
    unlocked = False

    consumed_here = [
        ef for ef, cells in p_by_feat.items() if dst in cells and dst not in c_by_feat.get(ef, ())
    ]
    blocked_feats = {feat for _, feat in step_blocked_targets}

    if moved_grid:
        for ef in consumed_here:
            prior_belief = transition_kb.get_belief(ef, scope="feature")
            was_blocked = ef in blocked_feats or (
                prior_belief is not None
                and prior_belief.counts.get(TransitionOutcome.BLOCKED.value, 0.0) >= 0.5
            )
            if (
                was_blocked
                and recent_trigger is not None
                and recent_trigger[0] != ef
                and (step_idx - recent_trigger[1]) <= 32
            ):
                transition_kb.record_causal_rule(
                    trigger_key=int(recent_trigger[0]),
                    effect_signature=f"unlocks_feature:{ef}",
                    evidence="delayed_unlock_traversal",
                    confidence=0.85,
                )
                unlocked = True
            recent_trigger = (int(ef), int(step_idx))

        # Simultaneous distal removal on non-ego entities (e.g. switch activating a remote gate).
        for trig_feat in consumed_here:
            for other_feat, p_cells in p_by_feat.items():
                if other_feat == trig_feat:
                    continue
                c_cells = c_by_feat.get(other_feat, set())
                vanished = p_cells - c_cells - {dst}
                if vanished:
                    transition_kb.record_causal_rule(
                        trigger_key=int(trig_feat),
                        effect_signature=f"removes_feature:{other_feat}",
                        evidence="distal_state_mutation",
                        confidence=0.90,
                    )
                    unlocked = True

    return recent_trigger, unlocked


def resolve_causal_precondition_boosts(
    *,
    entities: Sequence[Mapping[str, Any]],
    transition_kb: TransitionKnowledgeBase,
    step_blocked_targets: set[tuple[tuple[int, int], int]],
    goal_features: set[int],
) -> dict[int, int]:
    """Return priority ranks (`< 10` = boosted) for preconditions enabling blocked/Goal chains."""
    rules = transition_kb.query_causal_rules()
    if not rules:
        return {}

    present_feats = {int(e.get("feat", -1)) for e in entities if int(e.get("feat", -1)) >= 0}
    reachable_feats = {
        int(e.get("feat", -1))
        for e in entities
        if e.get("reachable") and int(e.get("feat", -1)) >= 0
    }
    separated_feats = {
        int(e.get("feat", -1))
        for e in entities
        if not e.get("reachable") and int(e.get("feat", -1)) >= 0
    }
    blocked_feats = {int(feat) for _, feat in step_blocked_targets}

    # Build target -> precondition triggers map from learned CausalEffectRules
    unlocked_by: dict[int, set[int]] = {}
    for rule in rules:
        sig = rule.effect_signature
        if ":" not in sig:
            continue
        kind, rhs = sig.split(":", 1)
        if kind not in ("unlocks_feature", "removes_feature") or not rhs.lstrip("-").isdigit():
            continue
        if isinstance(rule.trigger_key, int) and not isinstance(rule.trigger_key, bool):
            trig = int(rule.trigger_key)
        elif isinstance(rule.trigger_key, str) and rule.trigger_key.lstrip("-").isdigit():
            trig = int(rule.trigger_key)
        else:
            continue
        tgt = int(rhs)
        if trig != tgt:
            unlocked_by.setdefault(tgt, set()).add(trig)

    boosts: dict[int, int] = {}
    frontier: list[int] = [f for f in present_feats if f in blocked_feats or f in goal_features]
    if not frontier and separated_feats:
        frontier = [f for f in present_feats if f in reachable_feats]
    seen: set[int] = set()
    depth = 0
    while frontier and depth < 6:
        nxt_frontier: list[int] = []
        for tgt in frontier:
            for trig in unlocked_by.get(tgt, ()):
                if trig in present_feats and trig in reachable_feats:
                    boosts[trig] = min(boosts.get(trig, 10), 1 + depth)
                    if trig not in seen:
                        seen.add(trig)
                        nxt_frontier.append(trig)
        frontier = nxt_frontier
        depth += 1

    # Also boost an unlocked blocked/separating target itself once its trigger is cleared
    for tgt, trigs in unlocked_by.items():
        if tgt in present_feats and tgt in reachable_feats:
            if not any(tr in present_feats for tr in trigs):
                boosts[tgt] = min(boosts.get(tgt, 10), 2)

    return boosts


__all__ = [
    "detect_and_record_causal_unlocks",
    "resolve_causal_precondition_boosts",
]
