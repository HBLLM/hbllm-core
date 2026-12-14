"""Symbolic Causal Unlock Discovery & Backward-Chaining Precondition Priorities.

Records observed state-transition contingencies (`trigger_feat -> removes_feature / unlocks_feature`)
into `TransitionKnowledgeBase` as homoiconic `LearnedRuleNode`s and resolves active
dependency preconditions via backward chaining without any ontology literals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


def _safe_feat_id(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, str) and val.lstrip("-").isdigit():
        parsed = int(val)
        return parsed if parsed >= 0 else None
    return None


def _entity_feature_cells(entities: Sequence[Mapping[str, Any]]) -> dict[int, set[tuple[int, int]]]:
    by_feat: dict[int, set[tuple[int, int]]] = {}
    for ent in entities:
        ef = _safe_feat_id(ent.get("feat"))
        if ef is None:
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

    Distinguishes actual cell-count reduction from pure translation so moving
    unrelated entities are not falsely recorded as removed.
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
    stepped_on_here = [ef for ef, cells in p_by_feat.items() if dst in cells]
    trigger_candidates = list(dict.fromkeys([*consumed_here, *stepped_on_here]))
    blocked_feats = {feat for _, feat in step_blocked_targets}

    if moved_grid:
        for ef in consumed_here:
            prior_belief = transition_kb.get_belief(ef, scope="feature")
            was_blocked = ef in blocked_feats or (
                prior_belief is not None
                and prior_belief.counts.get(TransitionOutcome.BLOCKED.value, 0.0) >= 0.5
            )
            age = (step_idx - recent_trigger[1]) if recent_trigger is not None else -1
            if (
                was_blocked
                and recent_trigger is not None
                and recent_trigger[0] != ef
                and 0 <= age <= 32
            ):
                transition_kb.record_causal_rule(
                    trigger_key=int(recent_trigger[0]),
                    effect_signature=f"unlocks_feature:{ef}",
                    evidence="delayed_unlock_traversal",
                    confidence=0.85,
                )
                unlocked = True
            recent_trigger = (int(ef), int(step_idx))

        # Simultaneous distal removal on non-ego entities (requires actual cell count reduction!)
        for trig_feat in trigger_candidates:
            for other_feat, p_cells in p_by_feat.items():
                if other_feat == trig_feat:
                    continue
                c_cells = c_by_feat.get(other_feat, set())
                vanished = p_cells - c_cells - {dst}
                if vanished and len(c_cells) < len(p_cells):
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
    min_confidence: float = 0.5,
) -> dict[int, int]:
    """Return priority ranks (`< 10` = boosted) for preconditions enabling blocked/goal chains."""
    rules = transition_kb.query_causal_rules()
    if not rules:
        return {}

    present_feats = {fid for e in entities if (fid := _safe_feat_id(e.get("feat"))) is not None}
    reachable_feats = {
        fid
        for e in entities
        if e.get("reachable") and (fid := _safe_feat_id(e.get("feat"))) is not None
    }
    separated_feats = {
        fid
        for e in entities
        if not e.get("reachable") and (fid := _safe_feat_id(e.get("feat"))) is not None
    }
    blocked_feats = {
        fid for _, raw_f in step_blocked_targets if (fid := _safe_feat_id(raw_f)) is not None
    }

    unlocked_by: dict[int, set[int]] = {}
    for rule in rules:
        if float(getattr(rule, "confidence", 0.0)) < min_confidence:
            continue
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
        if trig != tgt and trig >= 0:
            unlocked_by.setdefault(tgt, set()).add(trig)

    target_roots: list[int] = [
        f for f in present_feats if f in blocked_feats or f in goal_features or f in separated_feats
    ]
    if not target_roots and separated_feats:
        target_roots = [f for f in present_feats if f in reachable_feats]

    max_depth_for_reachable: dict[int, int] = {}
    frontier: list[int] = list(dict.fromkeys(target_roots))
    seen: set[int] = set(frontier)
    depth = 0
    while frontier and depth < 6:
        nxt_frontier: list[int] = []
        for tgt in frontier:
            for trig in unlocked_by.get(tgt, ()):
                if trig not in present_feats:
                    continue
                if trig in reachable_feats:
                    max_depth_for_reachable[trig] = max(max_depth_for_reachable.get(trig, 0), depth)
                if trig not in seen:
                    seen.add(trig)
                    nxt_frontier.append(trig)
        frontier = nxt_frontier
        depth += 1

    boosts: dict[int, int] = {}
    if max_depth_for_reachable:
        deepest = max(max_depth_for_reachable.values())
        for trig, d in max_depth_for_reachable.items():
            # Deeper prerequisites are acquired first => smaller rank number (higher priority)
            boosts[trig] = max(1, min(9, 1 + (deepest - d)))

    # Boost unlocked target only if it was itself a blocked/goal/separated target whose trigger cleared
    for tgt in target_roots:
        if tgt in present_feats and tgt in reachable_feats and tgt in unlocked_by:
            if not any(tr in present_feats for tr in unlocked_by[tgt]):
                boosts[tgt] = min(boosts.get(tgt, 10), 2)

    return boosts


__all__ = [
    "detect_and_record_causal_unlocks",
    "resolve_causal_precondition_boosts",
]
