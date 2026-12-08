"""Domain-Agnostic Causal Affordance, Exogenous Drift & Goal-Induction Model.

Separates action-invariant exogenous drift channels (timers, battery/energy budgets)
from controllable state transitions, tracks group-level empirical controllability
to override untrusted read-only priors, learns context-conditioned action
preconditions, and induces terminal target predicates from unguided successes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeGuard

from hbllm.hcir.planning.universal_types import GoalSpec

_COORD_EXACT_KEYS = frozenset({"ego_r", "ego_c", "x", "y", "state_hex", "smallest_anchor"})
_COORD_PREFIXES = ("pos_", "ent_", "agent_")
_LOCAL_SENSOR_PREFIXES = ("nbr_", "nbr2_")
_COORD_SUFFIXES = ("_x", "_y", "_r", "_c")
_CONTEXT_PREFIXES = ("nbr_", "active_", "mode_", "near_", "contact_", "holding_")
_CONTEXT_EXACT = frozenset({"avatar_patch_sig"})


def _is_coord_or_meta_key(key: str) -> bool:
    return (
        key in _COORD_EXACT_KEYS
        or key.startswith(_COORD_PREFIXES)
        or key.startswith(_LOCAL_SENSOR_PREFIXES)
        or key.endswith(_COORD_SUFFIXES)
    )


def _is_numeric_non_bool(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


class CausalAffordanceModel:
    """Online causal filter over exogenous channels, control groups, contexts, & wins."""

    def __init__(self) -> None:
        # key -> (last_sign, streak, distinct_actions_set)
        self._drift_stats: dict[str, list[Any]] = {}
        self._resource_peaks: dict[str, float] = {}
        self._last_resource_ratio: dict[str, float] = {}
        self._drift_sign: dict[str, int] = {}
        self.exogenous_keys: set[str] = set()
        # depleting channel key -> set of (action_id, local_context) that increased it
        self.replenish_operators: dict[
            str, set[tuple[str | int, tuple[tuple[str, Any], ...] | None]]
        ] = {}
        self.replenish_features: dict[str, set[int]] = {}
        self.replenish_positions: dict[str, set[tuple[int, int]]] = {}

        # (action_id, control_group) -> [attempts, mutations, consecutive_noops]
        self._group_stats: dict[tuple[str | int, str], list[int]] = {}
        # (action_id, local_context) -> [attempts, mutations]
        self._context_stats: dict[tuple[str | int, tuple[tuple[str, Any], ...]], list[int]] = {}
        self._actions_with_noops: set[str | int] = set()
        self.precondition_features: dict[str | int, set[int]] = {}
        self.active_precondition_contexts: dict[str | int, set[tuple[tuple[str, Any], ...]]] = {}
        # Induced terminal predicate counts across episodes: (key, target_val) -> freq
        self._win_predicate_counts: dict[tuple[str, int | bool], int] = {}
        self._induced_target_facts: dict[str, int | bool] = {}

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset transient per-episode drift/group state while preserving transferable knowledge."""
        self._drift_stats.clear()
        self._resource_peaks.clear()
        self._last_resource_ratio.clear()
        self._group_stats.clear()
        if not retain_knowledge or not is_same_context:
            self._drift_sign.clear()
            self.exogenous_keys.clear()
            self.replenish_operators.clear()
            self.replenish_features.clear()
            self.replenish_positions.clear()
            self._context_stats.clear()
            self._actions_with_noops.clear()
            self.precondition_features.clear()
            self.active_precondition_contexts.clear()
            self._win_predicate_counts.clear()
            self._induced_target_facts.clear()

    def is_exogenous_key(self, key: str) -> bool:
        """Return True when ``key`` has been identified as an action-invariant drift channel."""
        return key in self.exogenous_keys

    def extract_local_context(self, facts: Mapping[str, Any]) -> tuple[tuple[str, Any], ...] | None:
        """Extract bounded immutable signature of local context keys."""
        items: list[tuple[str, Any]] = []
        for k in sorted(facts.keys()):
            if k in _CONTEXT_EXACT or k.startswith(_CONTEXT_PREFIXES):
                v = facts[k]
                if isinstance(v, (bool, int, float, str)):
                    items.append((k, v))
                    if len(items) >= 8:
                        break
        return tuple(items) if items else None

    def observe_fact_drift(
        self,
        *,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        curr_facts: Mapping[str, Any],
        param_key: str = "",
        prev_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Update per-key monotonic drift and replenish operator detection."""
        del prev_metadata
        prev_ctx = self.extract_local_context(prev_facts)
        action_tok = (action_id, param_key)
        for key, prev_v in prev_facts.items():
            if _is_coord_or_meta_key(key) or not _is_numeric_non_bool(prev_v):
                continue
            curr_v = curr_facts.get(key)
            if not _is_numeric_non_bool(curr_v):
                continue
            pf, cf = float(prev_v), float(curr_v)
            peak = max(self._resource_peaks.get(key, pf), pf, cf)
            self._resource_peaks[key] = peak
            if peak > 0.0:
                self._last_resource_ratio[key] = cf / peak
            dv = cf - pf
            if abs(dv) <= 1e-9:
                self._drift_stats.pop(key, None)
                continue
            sign = 1 if dv > 0.0 else -1

            if key in self.exogenous_keys and self._drift_sign.get(key, 0) < 0 and sign > 0:
                self.replenish_operators.setdefault(key, set()).add((action_id, prev_ctx))
                er, ec = prev_facts.get("ego_r"), prev_facts.get("ego_c")
                if isinstance(er, int) and isinstance(ec, int):
                    self.replenish_positions.setdefault(key, set()).add((er, ec))
                for nk, nv in prev_facts.items():
                    if nk.startswith("nbr_") and isinstance(nv, int) and nv > 0:
                        self.replenish_features.setdefault(key, set()).add(nv)
                continue

            entry = self._drift_stats.get(key)
            if entry is None:
                self._drift_stats[key] = [sign, 1, {action_tok}, abs(dv)]
            else:
                last_sign, streak, acts, _ = entry
                if sign == last_sign:
                    streak += 1
                    acts.add(action_tok)
                    entry[1] = streak
                    entry[3] = max(float(entry[3]), abs(dv))
                    if streak >= 3 and len(acts) >= 2:
                        self.exogenous_keys.add(key)
                        self._drift_sign[key] = sign
                else:
                    self._drift_stats[key] = [sign, 1, {action_tok}, abs(dv)]

    def effective_controllable_deltas(self, deltas: Mapping[str, Any]) -> dict[str, Any]:
        """Filter out exogenous drift channels and secondary ``state_hex`` when real changes exist."""
        if not deltas:
            return {}
        non_exo = {k: v for k, v in deltas.items() if k not in self.exogenous_keys}
        if not non_exo:
            return {}
        real_keys = {k: v for k, v in non_exo.items() if k != "state_hex"}
        if real_keys:
            return real_keys
        # Only state_hex changed (if no exogenous keys caused it, preserve state_hex)
        if any(k in self.exogenous_keys for k in deltas):
            return {}
        return non_exo

    def replenish_bonus(self, action_id: str | int, curr_facts: Mapping[str, Any]) -> float:
        """Boost known resource-replenishing operators when any depleting channel is < 35% peak."""
        if not self.replenish_operators:
            return 0.0
        ctx = self.extract_local_context(curr_facts)
        for key, ops in self.replenish_operators.items():
            peak = self._resource_peaks.get(key, 0.0)
            cur_v = curr_facts.get(key)
            if peak <= 0.0 or not _is_numeric_non_bool(cur_v):
                continue
            ratio = float(cur_v) / peak
            if ratio < 0.35 and (
                (action_id, ctx) in ops or any(op_aid == action_id for op_aid, _ in ops)
            ):
                return 0.45
        return 0.0

    def should_seek_replenish(
        self, curr_facts: Mapping[str, Any]
    ) -> tuple[bool, set[int], set[tuple[int, int]]]:
        """Return ``(needed, feats, positions)`` when a depleting resource drops below 40%."""
        feats: set[int] = set()
        positions: set[tuple[int, int]] = set()
        for key in self.exogenous_keys:
            if self._drift_sign.get(key, 0) >= 0:
                continue
            peak = self._resource_peaks.get(key, 0.0)
            cur_v = curr_facts.get(key)
            if peak <= 0.0 or not _is_numeric_non_bool(cur_v):
                continue
            if (float(cur_v) / peak) < 0.40:
                feats.update(self.replenish_features.get(key, ()))
                positions.update(self.replenish_positions.get(key, ()))
        if feats or positions:
            return True, feats, positions
        return False, set(), set()

    def observe_control_group(
        self,
        action_id: str | int,
        control_group: str | None,
        *,
        mutated: bool,
    ) -> None:
        """Record causal controllability outcome for an abstract binding group."""
        if not control_group:
            return
        key = (action_id, str(control_group))
        st = self._group_stats.setdefault(key, [0, 0, 0])
        st[0] += 1
        if mutated:
            st[1] += 1
            st[2] = 0
        else:
            st[2] += 1

    def score_control_group(
        self,
        action_id: str | int,
        control_group: str | None,
        affordance_prior: float,
    ) -> tuple[float, float, bool]:
        """Return ``(group_bonus, trusted_prior, suppress_first_try)`` with empirical override."""
        clamped_prior = max(-1.0, min(1.0, float(affordance_prior)))
        if not control_group:
            return 0.0, clamped_prior, False
        st = self._group_stats.get((action_id, str(control_group)))
        if st is None or st[0] == 0:
            return 0.0, clamped_prior, False
        attempts, mutations, _ = st
        if attempts >= 2 and mutations == 0:
            return -1.80, 0.0, True
        if mutations >= 1:
            mut_rate = float(mutations) / float(attempts)
            return 0.45 * mut_rate, clamped_prior, False
        return 0.0, clamped_prior, False

    def observe_context_outcome(
        self,
        action_id: str | int,
        prev_facts: Mapping[str, Any],
        *,
        mutated: bool,
    ) -> None:
        """Record action controllability conditioned on local context preconditions."""
        if not mutated:
            self._actions_with_noops.add(action_id)
        ctx = self.extract_local_context(prev_facts)
        if ctx is None:
            return
        st = self._context_stats.setdefault((action_id, ctx), [0, 0])
        st[0] += 1
        if mutated:
            st[1] += 1
            if action_id in self._actions_with_noops:
                self.active_precondition_contexts.setdefault(action_id, set()).add(ctx)
                for nk, nv in prev_facts.items():
                    if nk.startswith("nbr_") and isinstance(nv, int) and nv > 0:
                        self.precondition_features.setdefault(action_id, set()).add(nv)

    def get_precondition_ready_action(
        self,
        avail_set: set[str | int],
        curr_facts: Mapping[str, Any],
        tried_edges: Mapping[tuple[str | int, str], Any],
    ) -> str | int | None:
        """Return an untried context-conditioned action whose learned precondition holds."""
        ctx = self.extract_local_context(curr_facts)
        if ctx is None:
            return None
        for aid in sorted(self.active_precondition_contexts, key=str):
            if aid not in avail_set or (aid, "") in tried_edges:
                continue
            if ctx in self.active_precondition_contexts[aid]:
                return aid
        return None

    def get_precondition_target_features(self, avail_set: set[str | int]) -> set[int]:
        """Return union of neighbor features known to enable available conditioned actions."""
        out: set[int] = set()
        for aid in avail_set:
            out.update(self.precondition_features.get(aid, ()))
        return out

    def context_precondition_adjustment(
        self,
        action_id: str | int,
        curr_facts: Mapping[str, Any],
        global_attempts: int,
        global_mutations: int,
    ) -> tuple[float, bool]:
        """Return ``(bonus, waive_inert_penalty)`` when local context changes action precondition."""
        ctx = self.extract_local_context(curr_facts)
        if ctx is None:
            return 0.0, False
        st = self._context_stats.get((action_id, ctx))
        if st is None:
            if global_attempts >= 1 and global_mutations == 0:
                return 0.30, True
            return 0.0, False
        attempts, mutations = st
        if mutations >= 1 and attempts > 0:
            return 0.35 * (float(mutations) / float(attempts)), True
        if attempts >= 1 and mutations == 0:
            return -0.15, False
        return 0.0, False

    def observe_terminal_success(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
    ) -> None:
        """Induce lifted terminal target predicates from unguided winning transitions."""
        for key, curr_v in curr_facts.items():
            if _is_coord_or_meta_key(key) or key in self.exogenous_keys:
                continue
            prev_v = prev_facts.get(key)
            if prev_v is None:
                continue
            if isinstance(prev_v, bool) and isinstance(curr_v, bool) and not prev_v and curr_v:
                pk = (key, True)
                self._win_predicate_counts[pk] = self._win_predicate_counts.get(pk, 0) + 1
            elif _is_numeric_non_bool(prev_v) and _is_numeric_non_bool(curr_v):
                if float(prev_v) > 0.0 and float(curr_v) == 0.0:
                    pk_num = (key, 0)
                    self._win_predicate_counts[pk_num] = (
                        self._win_predicate_counts.get(pk_num, 0) + 1
                    )
        top = sorted(
            self._win_predicate_counts.items(),
            key=lambda item: (-item[1], item[0][0]),
        )[:4]
        self._induced_target_facts = {k: v for (k, v), _ in top}

    def synthesize_induced_goal(
        self, curr_facts: Mapping[str, Any]
    ) -> tuple[GoalSpec | None, float | None]:
        """Return an active ``GoalSpec`` and scalar distance from learned terminal predicates."""
        if not self._induced_target_facts:
            return None, None
        active_targets: dict[str, Any] = {}
        dist = 0.0
        for key, target_v in self._induced_target_facts.items():
            if key not in curr_facts:
                continue
            curr_v = curr_facts[key]
            if isinstance(target_v, bool):
                active_targets[key] = target_v
                if bool(curr_v) != target_v:
                    dist += 1.0
            elif _is_numeric_non_bool(curr_v) and _is_numeric_non_bool(target_v):
                active_targets[key] = target_v
                dist += abs(float(curr_v) - float(target_v))
        if not active_targets or dist <= 1e-6:
            return None, None
        return GoalSpec(goal_id="induced_terminal_goal", target_facts=active_targets), float(dist)
