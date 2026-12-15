"""Domain-Agnostic Lifted Relational Operator Induction (#1).

Extracts relative stencil offsets and value-cycle laws over structured variable
identifiers (e.g. ``v_2_3`` -> ``(2, 3)`` or ``slot_4`` -> ``(4,)``) within a
shared ``control_group``, so observing 2-3 actuators immediately generalizes
the forward model to unseen actuators in the same functional family.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

_TRAILING_IDX_RE = re.compile(r"(\d+(?:_\d+)*)$")
_MAX_GROUPS = 64


def parse_var_index(key: str) -> tuple[int, ...] | None:
    """Extract trailing integer coordinate tuple from structured variable keys."""
    m = _TRAILING_IDX_RE.search(key)
    if not m:
        return None
    parts = m.group(1).split("_")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


class RelationalOperatorInducer:
    """Lifts grounded discrete transitions into reusable relative relational laws."""

    def __init__(self) -> None:
        self._sample_counts: dict[tuple[str | int, str], int] = {}
        self._stencil_counts: dict[tuple[str | int, str], dict[tuple[int, ...], int]] = {}
        self._applicable_counts: dict[tuple[str | int, str], dict[tuple[int, ...], int]] = {}
        self._value_cycle: dict[
            tuple[str | int, str], dict[tuple[int, ...], dict[int, Counter[int]]]
        ] = {}
        self._global_value_map: dict[tuple[str | int, str], dict[int, Counter[int]]] = {}
        self._no_effect_counts: dict[tuple[str | int, str], int] = {}
        self._seen_trials: dict[tuple[str | int, str], set[str]] = {}

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Clear relational operator schemas on context change or full reset."""
        if not retain_knowledge or not is_same_context:
            self._sample_counts.clear()
            self._stencil_counts.clear()
            self._applicable_counts.clear()
            self._value_cycle.clear()
            self._global_value_map.clear()
            self._no_effect_counts.clear()
            self._seen_trials.clear()

    def observe_transition(
        self,
        *,
        prev_vars: Mapping[str, int],
        action_id: str | int,
        control_group: str | None,
        var_anchor: str | None,
        curr_vars: Mapping[str, int],
        trial_id: str | None = None,
    ) -> bool:
        """Observe one transition over ``state_vars`` including null/contradictory trials."""
        if not prev_vars or not curr_vars or not control_group:
            return False
        changed_keys = [
            k for k in prev_vars if k in curr_vars and int(prev_vars[k]) != int(curr_vars[k])
        ]
        if len(changed_keys) > 24:
            return False

        anchor_idx = parse_var_index(var_anchor) if var_anchor else None
        if anchor_idx is None:
            if not changed_keys:
                return False
            parsed_changed = [idx for k in changed_keys if (idx := parse_var_index(k)) is not None]
            if not parsed_changed:
                return False
            dims = len(parsed_changed[0])
            if not all(len(c) == dims for c in parsed_changed):
                return False
            anchor_idx = tuple(
                sorted(c[d] for c in parsed_changed)[len(parsed_changed) // 2] for d in range(dims)
            )

        grp_key = (action_id, str(control_group))
        cleaned_trial = trial_id.strip() if isinstance(trial_id, str) and trial_id.strip() else None
        if cleaned_trial is not None:
            seen_set = self._seen_trials.get(grp_key)
            if seen_set is not None and cleaned_trial in seen_set:
                return False

        if grp_key not in self._sample_counts and len(self._sample_counts) >= _MAX_GROUPS:
            old_k = next(iter(self._sample_counts))
            self._sample_counts.pop(old_k, None)
            self._stencil_counts.pop(old_k, None)
            self._applicable_counts.pop(old_k, None)
            self._value_cycle.pop(old_k, None)
            self._global_value_map.pop(old_k, None)
            self._no_effect_counts.pop(old_k, None)
            self._seen_trials.pop(old_k, None)

        if cleaned_trial is not None:
            self._seen_trials.setdefault(grp_key, set()).add(cleaned_trial)

        dims = len(anchor_idx)
        updated = False
        sc = self._stencil_counts.setdefault(grp_key, {})
        ac = self._applicable_counts.setdefault(grp_key, {})
        vc = self._value_cycle.setdefault(grp_key, {})
        gvm = self._global_value_map.setdefault(grp_key, {})

        self._sample_counts[grp_key] = self._sample_counts.get(grp_key, 0) + 1
        if not changed_keys:
            self._no_effect_counts[grp_key] = self._no_effect_counts.get(grp_key, 0) + 1

        changed_offsets: set[tuple[int, ...]] = set()
        for k in changed_keys:
            k_idx = parse_var_index(k)
            if k_idx is None or len(k_idx) != dims:
                continue
            off = tuple(c - a for c, a in zip(k_idx, anchor_idx, strict=True))
            sc[off] = sc.get(off, 0) + 1
            changed_offsets.add(off)
            updated = True

        for k in prev_vars:
            if k not in curr_vars:
                continue
            k_idx = parse_var_index(k)
            if k_idx is None or len(k_idx) != dims:
                continue
            off = tuple(c - a for c, a in zip(k_idx, anchor_idx, strict=True))
            ac[off] = ac.get(off, 0) + 1
            old_v = int(prev_vars[k])
            new_v = int(curr_vars[k])
            vc.setdefault(off, {}).setdefault(old_v, Counter())[new_v] += 1
            if off in changed_offsets or off in sc:
                gvm.setdefault(old_v, Counter())[new_v] += 1
        return updated

    def get_operator_confidence(
        self,
        action_id: str | int,
        control_group: str,
        offset: tuple[int, ...],
    ) -> float:
        """Return empirical effect ratio ``changes / applicable_observations`` for an offset."""
        grp_key = (action_id, str(control_group))
        cnt = self._stencil_counts.get(grp_key, {}).get(offset, 0)
        denom = max(cnt, self._applicable_counts.get(grp_key, {}).get(offset, 0))
        return float(cnt) / float(denom) if denom > 0 else 0.0

    def predict_operator_for_anchor(
        self,
        *,
        action_id: str | int,
        control_group: str | None,
        var_anchor: str | None,
        state_var_keys: Iterable[str],
    ) -> dict[str, dict[int, int]] | None:
        """Synthesize grounded ``{var_key: {old: new}}`` transitions when empirical confidence >= 0.65."""
        if not control_group or not var_anchor:
            return None
        grp_key = (action_id, str(control_group))
        samples = self._sample_counts.get(grp_key, 0)
        sc = self._stencil_counts.get(grp_key, {})
        anchor_idx = parse_var_index(var_anchor)
        if anchor_idx is None:
            return None
        zero_off = tuple(0 for _ in anchor_idx)
        is_pure_local_self_toggle = len(sc) == 1 and zero_off in sc
        if samples < (1 if is_pure_local_self_toggle else 2):
            return None

        dims = len(anchor_idx)
        index_to_key: dict[tuple[int, ...], str] = {}
        for k in state_var_keys:
            idx = parse_var_index(k)
            if idx is not None and len(idx) == dims:
                index_to_key[idx] = k

        ac = self._applicable_counts.get(grp_key, {})
        vc = self._value_cycle.get(grp_key, {})
        gvm = self._global_value_map.get(grp_key, {})

        def _confident_target(cnts: Counter[int], ov: int) -> int | None:
            total = sum(cnts.values())
            if total <= 0:
                return None
            top_val, top_cnt = cnts.most_common(1)[0]
            if top_val == ov or (float(top_cnt) / float(total)) < 0.65:
                return None
            return top_val

        g_flat: dict[int, int] = {}
        for ov, cnts in gvm.items():
            picked = _confident_target(cnts, ov)
            if picked is not None:
                g_flat[ov] = picked

        synthesized: dict[str, dict[int, int]] = {}
        for off, cnt in sc.items():
            denom = max(cnt, ac.get(off, samples))
            if len(off) != dims or (float(cnt) / float(max(1, denom))) < 0.65:
                continue
            target_idx = tuple(a + o for a, o in zip(anchor_idx, off, strict=True))
            target_key = index_to_key.get(target_idx)
            if target_key is None:
                continue
            off_map = dict(g_flat)
            for ov, cnts in vc.get(off, {}).items():
                total = sum(cnts.values())
                if total <= 0:
                    continue
                top_val, top_cnt = cnts.most_common(1)[0]
                if top_val == ov or (float(top_cnt) / float(total)) < 0.65:
                    off_map.pop(ov, None)
                else:
                    off_map[ov] = top_val
            if off_map:
                synthesized[target_key] = off_map
        return synthesized or None

    def extract_action_meta(
        self,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        metadata: Mapping[str, Any] | None,
        param_key_fn: Any,
    ) -> tuple[str | None, str | None]:
        """Extract generic ``(control_group, var_anchor)`` from ``binding_attributes``."""
        if not params or not isinstance(metadata, Mapping):
            return None, None
        b_attrs = metadata.get("binding_attributes")
        if not isinstance(b_attrs, Mapping):
            return None, None
        pk = param_key_fn(params)
        raw = b_attrs.get(f"{action_id}:{pk}") or b_attrs.get(pk)
        if not isinstance(raw, Mapping):
            return None, None
        grp = str(raw["control_group"]) if raw.get("control_group") is not None else None
        anc = str(raw["var_anchor"]) if raw.get("var_anchor") is not None else None
        return grp, anc
