"""Domain-Blind Turn-Based Lifted Kinematics & Adversarial Tree Search.

Learns movement mechanics, blocking constraints, capture vs. quiet conditions,
critical-unit exposure invariants, and empirical unit valuations directly from
experience on arbitrary 2-team discrete grid environments (positive tokens vs.
negative tokens), then plans via iterative-deepening Negamax Alpha-Beta with
quiescence capture search and heuristic move ordering.

Strictly domain-agnostic: contains zero hardcoded game names or piece rules.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import hbllm_simulation_engine as _sim_engine_rs

    _RUST_SEARCH_FN = getattr(_sim_engine_rs, "search_turn_based_grid", None)
    _RUST_SEARCHER_CLS = getattr(_sim_engine_rs, "NativeAdversarialSearcher", None)
except Exception:  # pragma: no cover - native crate optional
    _RUST_SEARCH_FN = None
    _RUST_SEARCHER_CLS = None


@dataclass
class MovePatternStats:
    """Empirical statistics for one lifted `(oriented_base_dir, max_steps, is_capture)` mode."""

    attempts: int = 0
    accepts: int = 0
    rejects: int = 0
    blocked_accepts: int = 0
    blocked_rejects: int = 0
    clear_accepts: int = 0
    clear_rejects: int = 0
    accepted_steps: set[int] = field(default_factory=set)
    rejected_steps: set[int] = field(default_factory=set)
    accepted_ranks: set[int] = field(default_factory=set)
    rejected_ranks: set[int] = field(default_factory=set)

    @property
    def requires_clear_path(self) -> bool:
        if self.blocked_accepts > 0:
            return False
        if self.blocked_rejects > 0 and self.clear_accepts > 0:
            return True
        return self.clear_accepts >= 1 and self.blocked_accepts == 0

    @property
    def max_observed_steps(self) -> int:
        return max(self.accepted_steps) if self.accepted_steps else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "accepts": self.accepts,
            "rejects": self.rejects,
            "blocked_accepts": self.blocked_accepts,
            "blocked_rejects": self.blocked_rejects,
            "clear_accepts": self.clear_accepts,
            "clear_rejects": self.clear_rejects,
            "accepted_steps": sorted(self.accepted_steps),
            "rejected_steps": sorted(self.rejected_steps),
            "accepted_ranks": sorted(self.accepted_ranks),
            "rejected_ranks": sorted(self.rejected_ranks),
        }

    def merge_from_dict(self, data: Mapping[str, Any]) -> None:
        self.attempts = max(self.attempts, int(data.get("attempts", 0)))
        self.accepts = max(self.accepts, int(data.get("accepts", 0)))
        self.rejects = max(self.rejects, int(data.get("rejects", 0)))
        self.blocked_accepts = max(self.blocked_accepts, int(data.get("blocked_accepts", 0)))
        self.blocked_rejects = max(self.blocked_rejects, int(data.get("blocked_rejects", 0)))
        self.clear_accepts = max(self.clear_accepts, int(data.get("clear_accepts", 0)))
        self.clear_rejects = max(self.clear_rejects, int(data.get("clear_rejects", 0)))
        self.accepted_steps.update(int(x) for x in (data.get("accepted_steps") or ()))
        self.rejected_steps.update(int(x) for x in (data.get("rejected_steps") or ()))
        self.accepted_ranks.update(int(x) for x in (data.get("accepted_ranks") or ()))
        self.rejected_ranks.update(int(x) for x in (data.get("rejected_ranks") or ()))


@dataclass
class UnitClassModel:
    """Learned lifted kinematic model for one opaque entity class ID."""

    class_id: int
    quiet_modes: dict[tuple[int, int], MovePatternStats] = field(default_factory=dict)
    capture_modes: dict[tuple[int, int], MovePatternStats] = field(default_factory=dict)
    # Exact rejected signatures `(fwd_dr, dc, is_capture, blocked, own_rank)`
    rejected_exact: set[tuple[int, int, bool, bool, int]] = field(default_factory=set)
    # Symmetries directly confirmed per mode ("quiet" vs "capture")
    confirmed_quiet_axes: set[str] = field(default_factory=set)
    confirmed_capture_axes: set[str] = field(default_factory=set)
    refuted_dirs: set[tuple[int, int, bool]] = field(default_factory=set)
    promoted_into_counts: dict[int, int] = field(default_factory=dict)
    observed_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "quiet_modes": [[d[0], d[1], st.to_dict()] for d, st in self.quiet_modes.items()],
            "capture_modes": [[d[0], d[1], st.to_dict()] for d, st in self.capture_modes.items()],
            "rejected_exact": [
                [int(a), int(b), bool(c), bool(d), int(e)]
                for (a, b, c, d, e) in sorted(self.rejected_exact)
            ],
            "confirmed_quiet_axes": sorted(self.confirmed_quiet_axes),
            "confirmed_capture_axes": sorted(self.confirmed_capture_axes),
            "refuted_dirs": [[int(a), int(b), bool(c)] for (a, b, c) in sorted(self.refuted_dirs)],
            "promoted_into_counts": {str(k): int(v) for k, v in self.promoted_into_counts.items()},
            "observed_total": self.observed_total,
        }

    def merge_from_dict(self, data: Mapping[str, Any]) -> None:
        self.observed_total = max(self.observed_total, int(data.get("observed_total", 0)))
        for key, table in (
            ("quiet_modes", self.quiet_modes),
            ("capture_modes", self.capture_modes),
        ):
            for row in data.get(key) or ():
                if len(row) == 3 and isinstance(row[2], Mapping):
                    d_key = (int(row[0]), int(row[1]))
                    st = table.get(d_key)
                    if st is None:
                        st = MovePatternStats()
                        table[d_key] = st
                    st.merge_from_dict(row[2])
        for row in data.get("rejected_exact") or ():
            if len(row) == 5:
                self.rejected_exact.add(
                    (int(row[0]), int(row[1]), bool(row[2]), bool(row[3]), int(row[4]))
                )
        self.confirmed_quiet_axes.update(str(a) for a in (data.get("confirmed_quiet_axes") or ()))
        self.confirmed_capture_axes.update(
            str(a) for a in (data.get("confirmed_capture_axes") or ())
        )
        for row in data.get("refuted_dirs") or ():
            if len(row) == 3:
                self.refuted_dirs.add((int(row[0]), int(row[1]), bool(row[2])))
        for k_str, v in (data.get("promoted_into_counts") or {}).items():
            k = int(k_str)
            self.promoted_into_counts[k] = max(self.promoted_into_counts.get(k, 0), int(v))


def _grid_bytes(grid: np.ndarray) -> bytes:
    return np.ascontiguousarray(grid, dtype=np.int16).tobytes()


def _path_has_blocker(grid: np.ndarray, fr: int, fc: int, tr: int, tc: int) -> bool:
    dr = tr - fr
    dc = tc - fc
    g = math.gcd(abs(dr), abs(dc))
    if g <= 1:
        return False
    sr = dr // g
    sc = dc // g
    r, c = fr + sr, fc + sc
    for _ in range(1, g):
        if int(grid[r, c]) != 0:
            return True
        r += sr
        c += sc
    return False


def _dir_family(u_dr: int, u_dc: int) -> str:
    adr, adc = abs(u_dr), abs(u_dc)
    if (adr == 1 and adc == 0) or (adr == 0 and adc == 1):
        return "axial"
    if adr == 1 and adc == 1:
        return "diag"
    if (adr == 2 and adc == 1) or (adr == 1 and adc == 2):
        return "jump_2_1"
    return "other"


class TurnBasedKinematicModel:
    """Experience-first lifted rule & value learner for 2-team grid games."""

    def __init__(self) -> None:
        self.ego_team: int = 1
        self.team_forward_sign: dict[int, int] = {1: -1, -1: 1}
        self.calibrated_forward: bool = False
        self.classes: dict[int, UnitClassModel] = {}
        self.critical_scores: dict[int, float] = {}
        self.non_critical_classes: set[int] = set()
        self.class_values: dict[int, float] = {}
        self.class_win_corr: dict[int, list[float]] = {}  # [sum_delta_win, count]
        self.class_mobility_samples: dict[int, list[int]] = {}
        self.total_accepted_moves: int = 0
        self.total_rejected_moves: int = 0
        # Multi-unit compound shifts observed on origin row `(own_rank, dr, dc)` -> secondary `(off_c, dst_c)`
        self.compound_shifts: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        self.max_class_count: dict[int, int] = {}
        self._episode_capture_deltas: dict[int, int] = {}

    def _update_max_counts(self, grid: np.ndarray) -> None:
        if grid.ndim != 2:
            return
        vals, cnts = np.unique(grid[grid != 0], return_counts=True)
        for v, cnt in zip(vals.tolist(), cnts.tolist(), strict=True):
            cid = abs(int(v))
            prev_max = self.max_class_count.get(cid, 0)
            if int(cnt) > prev_max:
                self.max_class_count[cid] = int(cnt)

    def reset_episode_counters(self) -> None:
        self._episode_capture_deltas.clear()

    def to_dict(self) -> dict[str, Any]:
        """Serialize learned kinematics, critical classes, and values into JSON-safe primitives."""
        return {
            "ego_team": self.ego_team,
            "team_forward_sign": {str(k): int(v) for k, v in self.team_forward_sign.items()},
            "calibrated_forward": self.calibrated_forward,
            "critical_scores": {str(k): float(v) for k, v in self.critical_scores.items()},
            "non_critical_classes": sorted(self.non_critical_classes),
            "class_values": {str(k): float(v) for k, v in self.class_values.items()},
            "class_win_corr": {
                str(k): [float(v[0]), float(v[1])] for k, v in self.class_win_corr.items()
            },
            "total_accepted_moves": self.total_accepted_moves,
            "total_rejected_moves": self.total_rejected_moves,
            "compound_shifts": [
                [int(a), int(b), int(c), int(d), int(v[0]), int(v[1])]
                for (a, b, c, d), v in sorted(self.compound_shifts.items())
            ],
            "max_class_count": {str(k): int(v) for k, v in self.max_class_count.items()},
            "classes": {str(cid): cm.to_dict() for cid, cm in sorted(self.classes.items())},
        }

    def merge_from_dict(self, data: Mapping[str, Any]) -> None:
        """Hydrate and merge serialized kinematics monotonically from HCIR belief memory."""
        if not data:
            return
        in_acc = int(data.get("total_accepted_moves", 0))
        if data.get("calibrated_forward") and (
            not self.calibrated_forward or in_acc >= self.total_accepted_moves
        ):
            self.calibrated_forward = True
            tfs = data.get("team_forward_sign") or {}
            if "1" in tfs and "-1" in tfs:
                self.team_forward_sign = {1: int(tfs["1"]), -1: int(tfs["-1"])}
        if in_acc >= self.total_accepted_moves and "ego_team" in data:
            self.ego_team = int(data["ego_team"])
        self.total_accepted_moves = max(self.total_accepted_moves, in_acc)
        self.total_rejected_moves = max(
            self.total_rejected_moves, int(data.get("total_rejected_moves", 0))
        )
        for nc in data.get("non_critical_classes") or ():
            c_int = int(nc)
            self.non_critical_classes.add(c_int)
            self.critical_scores.pop(c_int, None)
        for k_str, sc in (data.get("critical_scores") or {}).items():
            cid = int(k_str)
            if cid not in self.non_critical_classes:
                self.critical_scores[cid] = max(self.critical_scores.get(cid, 0.0), float(sc))
        for k_str, val in (data.get("class_values") or {}).items():
            cid = int(k_str)
            self.class_values.setdefault(cid, float(val))
        for k_str, pair in (data.get("class_win_corr") or {}).items():
            cid = int(k_str)
            if len(pair) == 2:
                cur = self.class_win_corr.get(cid)
                if cur is None or float(pair[1]) > cur[1]:
                    self.class_win_corr[cid] = [float(pair[0]), float(pair[1])]
        for row in data.get("compound_shifts") or ():
            if len(row) == 6:
                self.compound_shifts[(int(row[0]), int(row[1]), int(row[2]), int(row[3]))] = (
                    int(row[4]),
                    int(row[5]),
                )
        for k_str, cnt in (data.get("max_class_count") or {}).items():
            cid = int(k_str)
            self.max_class_count[cid] = max(self.max_class_count.get(cid, 0), int(cnt))
        for k_str, cm_dict in (data.get("classes") or {}).items():
            if isinstance(cm_dict, Mapping):
                cid = int(k_str)
                self._model_for(cid).merge_from_dict(cm_dict)

    def calibrate_orientation(self, grid: np.ndarray) -> None:
        self._update_max_counts(grid)
        if self.calibrated_forward or grid.ndim != 2:
            return
        pos_r = np.argwhere(grid > 0)
        neg_r = np.argwhere(grid < 0)
        if pos_r.size == 0 or neg_r.size == 0:
            return
        pos_mean = float(pos_r[:, 0].mean())
        neg_mean = float(neg_r[:, 0].mean())
        if abs(pos_mean - neg_mean) >= 0.5:
            # Side located at larger row moves toward smaller row (-1) to advance
            self.team_forward_sign[1] = -1 if pos_mean > neg_mean else 1
            self.team_forward_sign[-1] = -self.team_forward_sign[1]
            self.calibrated_forward = True

    def _model_for(self, cid: int) -> UnitClassModel:
        m = self.classes.get(cid)
        if m is None:
            m = UnitClassModel(class_id=cid)
            self.classes[cid] = m
        return m

    def _own_rank(self, r: int, team: int, height: int) -> int:
        fs = self.team_forward_sign.get(team, -1)
        return (height - 1 - r) if fs < 0 else r

    def observe_trial(
        self,
        *,
        prev_grid: np.ndarray,
        action_params: Mapping[str, Any],
        curr_grid: np.ndarray,
        rejected: bool,
        mid_grid: np.ndarray | None = None,
        terminal_outcome: str | None = None,
    ) -> None:
        """Learn lifted kinematics and empirical unit values from one environment step."""
        self.calibrate_orientation(prev_grid)
        fr = int(action_params.get("fr", -1))
        fc = int(action_params.get("fc", -1))
        tr = int(action_params.get("tr", -1))
        tc = int(action_params.get("tc", -1))
        H, W = prev_grid.shape
        if not (0 <= fr < H and 0 <= fc < W and 0 <= tr < H and 0 <= tc < W):
            return
        src_tok = int(prev_grid[fr, fc])
        if src_tok == 0:
            self.total_rejected_moves += 1
            return
        team = 1 if src_tok > 0 else -1
        if not rejected:
            self.ego_team = team
        cid = abs(src_tok)
        dst_tok = int(prev_grid[tr, tc])
        same_team_dst = dst_tok != 0 and (1 if dst_tok > 0 else -1) == team
        post_ego = mid_grid if mid_grid is not None else curr_grid
        displacement_capture = False
        if not rejected and not same_team_dst and dst_tok == 0:
            prev_opp = int(np.sum((prev_grid < 0) if team > 0 else (prev_grid > 0)))
            post_opp = int(np.sum((post_ego < 0) if team > 0 else (post_ego > 0)))
            if post_opp < prev_opp:
                displacement_capture = True
        is_capture = (dst_tok != 0 and not same_team_dst) or displacement_capture
        fs = self.team_forward_sign.get(team, -1)
        fwd_dr = (tr - fr) * fs
        dc = tc - fc
        g = max(1, math.gcd(abs(fwd_dr), abs(dc)))
        u_dir = (fwd_dr // g, dc // g)
        blocked = _path_has_blocker(prev_grid, fr, fc, tr, tc)
        own_rank = self._own_rank(fr, team, H)

        m = self._model_for(cid)
        table = m.capture_modes if is_capture else m.quiet_modes
        stats = table.get(u_dir)
        if stats is None:
            stats = MovePatternStats()
            table[u_dir] = stats
        stats.attempts += 1

        if rejected or same_team_dst:
            self.total_rejected_moves += 1
            exact_pattern_known = (
                stats.accepts >= 1
                and g in stats.accepted_steps
                and (g == 1 or own_rank in stats.accepted_ranks)
                and not blocked
                and not same_team_dst
            )
            if exact_pattern_known:
                # Previously accepted exact `(class, dir, step, rank)` rejected -> likely global/critical constraint!
                counts_here: dict[int, int] = {}
                for val_tok in prev_grid[prev_grid != 0].tolist():
                    t_v = 1 if int(val_tok) > 0 else -1
                    if t_v == team:
                        c_v = abs(int(val_tok))
                        counts_here[c_v] = counts_here.get(c_v, 0) + 1
                for k_cid, k_cnt in counts_here.items():
                    if (
                        k_cnt == 1
                        and k_cid not in self.non_critical_classes
                        and self.max_class_count.get(k_cid, 1) == 1
                        and self.is_class_threatened(prev_grid, team, k_cid)
                    ):
                        self.critical_scores[k_cid] = self.critical_scores.get(k_cid, 0.0) + 3.0
            else:
                stats.rejects += 1
                if blocked:
                    stats.blocked_rejects += 1
                else:
                    stats.clear_rejects += 1
                    stats.rejected_steps.add(g)
                    stats.rejected_ranks.add(own_rank)
                    if (
                        g == 1
                        and stats.accepts == 0
                        and stats.clear_rejects >= 2
                        and not self.is_critical_class(cid)
                    ):
                        m.refuted_dirs.add((u_dir[0], u_dir[1], is_capture))
                m.rejected_exact.add((fwd_dr, dc, is_capture, blocked, own_rank))
            return

        # Move was accepted! Check transition delta on mid_grid (or curr_grid if no opponent reply)
        self.total_accepted_moves += 1
        m.observed_total += 1
        if not displacement_capture:
            stats.accepts += 1
            if blocked:
                stats.blocked_accepts += 1
            else:
                stats.clear_accepts += 1
            stats.accepted_steps.add(g)
            stats.accepted_ranks.add(own_rank)
            m.refuted_dirs.discard((u_dir[0], u_dir[1], is_capture))
            m.rejected_exact.discard((fwd_dr, dc, is_capture, blocked, own_rank))

            fam = _dir_family(u_dir[0], u_dir[1])
            if fam in ("axial", "diag", "jump_2_1"):
                if is_capture:
                    m.confirmed_capture_axes.add(fam)
                else:
                    m.confirmed_quiet_axes.add(fam)

        moved_to_tok = int(post_ego[tr, tc])
        if abs(moved_to_tok) != cid and moved_to_tok != 0:
            m.promoted_into_counts[abs(moved_to_tok)] = (
                m.promoted_into_counts.get(abs(moved_to_tok), 0) + 1
            )

        # Record capture contribution & check whether losing all units of a class ended game
        if dst_tok != 0 and is_capture:
            cap_cid = abs(dst_tok)
            self._episode_capture_deltas[cap_cid] = self._episode_capture_deltas.get(cap_cid, 0) + 1
            if terminal_outcome is None and int(np.sum(post_ego == dst_tok)) == 0:
                self.non_critical_classes.add(cap_cid)
                self.critical_scores.pop(cap_cid, None)

        # Detect multi-unit compound shift (e.g., castle)
        if fwd_dr == 0 and abs(dc) == 2 and own_rank == 0:
            diff_pos = np.argwhere(post_ego != prev_grid)
            if len(diff_pos) == 4:
                self.compound_shifts[(cid, own_rank, fwd_dr, dc)] = (
                    (0 if dc < 0 else W - 1),
                    fc + (1 if dc > 0 else -1),
                )

        # If opponent also replied (mid_grid -> curr_grid), learn opponent's unit kinematics too!
        if mid_grid is not None and not np.array_equal(mid_grid, curr_grid):
            self._observe_passive_reply(
                mid_grid, curr_grid, -team, is_ongoing=(terminal_outcome is None)
            )

        if terminal_outcome is not None:
            self._attribute_terminal(curr_grid, terminal_outcome)

    def _observe_passive_reply(
        self, before: np.ndarray, after: np.ndarray, opp_team: int, *, is_ongoing: bool = True
    ) -> None:
        H, W = before.shape
        diff_mask = before != after
        pts = np.argwhere(diff_mask)
        if pts.shape[0] < 2 or pts.shape[0] > 4:
            return
        sources: list[tuple[int, int, int]] = []
        dests: list[tuple[int, int, int, int]] = []
        for pt in pts.tolist():
            r, c = int(pt[0]), int(pt[1])
            vb = int(before[r, c])
            va = int(after[r, c])
            if va == 0 and vb != 0 and (1 if vb > 0 else -1) == opp_team:
                sources.append((r, c, vb))
            elif va != 0 and (1 if va > 0 else -1) == opp_team:
                dests.append((r, c, va, vb))
        if len(sources) != 1 or len(dests) != 1:
            return
        fr, fc, src_tok = sources[0]
        tr, tc, moved_after_tok, prev_dst = dests[0]
        cid = abs(src_tok)
        displacement_capture = False
        if prev_dst == 0:
            prev_opp = int(np.sum((before < 0) if opp_team > 0 else (before > 0)))
            after_opp = int(np.sum((after < 0) if opp_team > 0 else (after > 0)))
            if after_opp < prev_opp:
                displacement_capture = True
        is_capture = (
            prev_dst != 0 and (1 if prev_dst > 0 else -1) != opp_team
        ) or displacement_capture
        fs = self.team_forward_sign.get(opp_team, 1)
        fwd_dr = (tr - fr) * fs
        dc = tc - fc
        g = max(1, math.gcd(abs(fwd_dr), abs(dc)))
        u_dir = (fwd_dr // g, dc // g)
        blocked = _path_has_blocker(before, fr, fc, tr, tc)
        own_rank = self._own_rank(fr, opp_team, H)

        m = self._model_for(cid)
        m.observed_total += 1
        if abs(moved_after_tok) != cid and moved_after_tok != 0:
            m.promoted_into_counts[abs(moved_after_tok)] = (
                m.promoted_into_counts.get(abs(moved_after_tok), 0) + 1
            )
        if displacement_capture:
            return
        table = m.capture_modes if is_capture else m.quiet_modes
        st = table.get(u_dir)
        if st is None:
            st = MovePatternStats()
            table[u_dir] = st
        st.attempts += 1
        st.accepts += 1
        if blocked:
            st.blocked_accepts += 1
        else:
            st.clear_accepts += 1
        st.accepted_steps.add(g)
        st.accepted_ranks.add(own_rank)
        m.refuted_dirs.discard((u_dir[0], u_dir[1], is_capture))
        m.rejected_exact.discard((fwd_dr, dc, is_capture, blocked, own_rank))
        fam = _dir_family(u_dir[0], u_dir[1])
        if fam in ("axial", "diag", "jump_2_1"):
            if is_capture:
                m.confirmed_capture_axes.add(fam)
            else:
                m.confirmed_quiet_axes.add(fam)
        if is_capture:
            cap_cid = abs(prev_dst)
            self._episode_capture_deltas[cap_cid] = self._episode_capture_deltas.get(cap_cid, 0) - 1
            if is_ongoing and int(np.sum(after == prev_dst)) == 0:
                self.non_critical_classes.add(cap_cid)
                self.critical_scores.pop(cap_cid, None)

    def _attribute_terminal(self, grid: np.ndarray, outcome: str) -> None:
        outcome_val = 1.0 if outcome == "win" else (-1.0 if outcome == "loss" else 0.0)
        if outcome_val == 0.0:
            return
        # Update empirical value correlation per class based on material imbalance + outcome
        counts_diff: dict[int, int] = {}
        vals, cnts = np.unique(grid[grid != 0], return_counts=True)
        for v, cnt in zip(vals.tolist(), cnts.tolist(), strict=True):
            t = 1 if v > 0 else -1
            cid = abs(int(v))
            counts_diff[cid] = counts_diff.get(cid, 0) + (
                int(cnt) if t == self.ego_team else -int(cnt)
            )
        for cid, delta in counts_diff.items():
            if delta == 0:
                continue
            corr = self.class_win_corr.setdefault(cid, [0.0, 0.0])
            corr[0] += outcome_val * (1.0 if delta > 0 else -1.0)
            corr[1] += 1.0
        # Also attribute rare singleton classes under threat on defeat as critical
        if outcome == "loss":
            opp = -self.ego_team
            for v, cnt in zip(vals.tolist(), cnts.tolist(), strict=True):
                if (1 if v > 0 else -1) == self.ego_team and int(cnt) == 1:
                    cid = abs(int(v))
                    if cid in self.non_critical_classes or self.max_class_count.get(cid, 1) != 1:
                        continue
                    if self.is_class_threatened(grid, self.ego_team, cid):
                        self.critical_scores[cid] = self.critical_scores.get(cid, 0.0) + 4.0
                    elif self.is_class_threatened(grid, opp, cid):
                        self.critical_scores[cid] = self.critical_scores.get(cid, 0.0) + 1.0

    def is_critical_class(self, cid: int) -> bool:
        return cid not in self.non_critical_classes and self.critical_scores.get(cid, 0.0) >= 2.0

    def estimated_class_value(self, cid: int) -> float:
        if self.is_critical_class(cid):
            return 200.0
        if cid in self.class_values:
            return self.class_values[cid]
        m = self.classes.get(cid)
        if m is None:
            return 1.0
        # General mobility + directional reach prior: count ONLY accepted modes!
        acc_q = [(d, st) for d, st in m.quiet_modes.items() if st.accepts > 0]
        acc_c = [(d, st) for d, st in m.capture_modes.items() if st.accepts > 0]
        q_dirs = len(acc_q) + len(acc_c)
        ax_nonfwd_steps = [
            st.max_observed_steps
            for d, st in (*acc_q, *acc_c)
            if _dir_family(d[0], d[1]) == "axial" and (d != (1, 0) or st.max_observed_steps >= 3)
        ]
        dg_steps = [
            st.max_observed_steps
            for d, st in (*acc_q, *acc_c)
            if _dir_family(d[0], d[1]) == "diag"
            and (
                d[0] < 0
                or st.max_observed_steps >= 2
                or len([x for x, _ in (*acc_q, *acc_c) if _dir_family(x[0], x[1]) == "diag"]) >= 3
            )
        ]
        ax_max = max(ax_nonfwd_steps, default=0)
        dg_max = max(dg_steps, default=0)
        max_step = max(ax_max, dg_max, 1)
        base = 1.0 + 0.025 * min(3, max(0, q_dirs - 1)) + (0.20 if max_step >= 3 else 0.0)
        all_axes = m.confirmed_quiet_axes | m.confirmed_capture_axes
        if ax_max >= 2 and dg_max >= 2 and ("axial" in all_axes and "diag" in all_axes):
            base = max(base, 9.20)
        elif "axial" in all_axes and ax_max >= 2:
            base = max(base, 5.15)
        elif "diag" in all_axes and (dg_max >= 2 or len(dg_steps) >= 3):
            base = max(base, 3.35)
        elif "jump_2_1" in all_axes:
            base = max(base, 3.15)
        corr = self.class_win_corr.get(cid)
        if corr and corr[1] >= 3.0 and (ax_max >= 2 or dg_max >= 2 or "jump_2_1" in all_axes):
            base = max(0.8, base + max(-0.4, min(0.8, 0.5 * (corr[0] / corr[1]))))
        return base

    def _allowed_directions(
        self, m: UnitClassModel, *, is_capture: bool
    ) -> dict[tuple[int, int], tuple[int, bool]]:
        """Return `{u_dir: (max_steps, requires_clear_path)}` generalizing confirmed symmetries."""
        table = m.capture_modes if is_capture else m.quiet_modes
        out: dict[tuple[int, int], tuple[int, bool]] = {}
        fam_max_step: dict[str, int] = {}
        fam_clear: dict[str, bool] = {}
        fam_dirs: dict[str, set[tuple[int, int]]] = {}
        for u_dir, st in table.items():
            if st.accepts == 0:
                continue
            fam = _dir_family(u_dir[0], u_dir[1])
            ms = st.max_observed_steps
            fam_max_step[fam] = max(fam_max_step.get(fam, 1), ms)
            fam_clear[fam] = fam_clear.get(fam, True) and st.requires_clear_path
            fam_dirs.setdefault(fam, set()).add(u_dir)
            multi_or_non_fwd = len(table) >= 2 or u_dir != (1, 0)
            slider_ray = (
                (ms >= 3 or (ms >= 2 and multi_or_non_fwd))
                and fam in ("axial", "diag")
                and st.requires_clear_path
            )
            eff_ms = 7 if slider_ray else ms
            out[u_dir] = (eff_ms, st.requires_clear_path)

        # Generalize symmetry only when multi-direction, sideways/backward, or multi-step ray
        # is observed without refutation (keeps forward-only units like pawns asymmetric).
        axes_here = m.confirmed_capture_axes if is_capture else m.confirmed_quiet_axes
        quiet_axial_dirs = {
            d
            for d, st in m.quiet_modes.items()
            if st.accepts > 0 and _dir_family(d[0], d[1]) == "axial"
        }
        quiet_diag_dirs = {
            d
            for d, st in m.quiet_modes.items()
            if st.accepts > 0 and _dir_family(d[0], d[1]) == "diag"
        }
        quiet_axial_max = max(
            (
                st.max_observed_steps
                for d, st in m.quiet_modes.items()
                if st.accepts > 0 and _dir_family(d[0], d[1]) == "axial"
            ),
            default=0,
        )
        quiet_diag_max = max(
            (
                st.max_observed_steps
                for d, st in m.quiet_modes.items()
                if st.accepts > 0 and _dir_family(d[0], d[1]) == "diag"
            ),
            default=0,
        )
        axial_dirs = fam_dirs.get("axial", set())
        axial_sym = (
            "axial" in axes_here
            and (
                fam_max_step.get("axial", 0) >= 2
                or len(axial_dirs) >= 2
                or any(d != (1, 0) for d in axial_dirs)
            )
        ) or (
            is_capture
            and "axial" in m.confirmed_quiet_axes
            and (
                quiet_axial_max >= 2
                or len(quiet_axial_dirs) >= 2
                or any(d != (1, 0) for d in quiet_axial_dirs)
            )
            and (1, 0, True) not in m.refuted_dirs
        )
        cap_axial_max = max(
            (
                st.max_observed_steps
                for d, st in m.capture_modes.items()
                if st.accepts > 0 and _dir_family(d[0], d[1]) == "axial"
            ),
            default=0,
        )
        if axial_sym:
            max_ax = max(
                fam_max_step.get("axial", 0),
                quiet_axial_max if is_capture else cap_axial_max,
            )
            ax_clear = fam_clear.get("axial", True)
            ms_ax = 7 if (max_ax >= 2 and ax_clear) else 1
            allow_ax_refute = (
                not self.is_critical_class(m.class_id)
                and len(axial_dirs) < 2
                and (not is_capture or len(quiet_axial_dirs) < 2)
            )
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if allow_ax_refute and (d[0], d[1], is_capture) in m.refuted_dirs:
                    continue
                st_d = table.get(d)
                d_ms = (
                    ms_ax
                    if (st_d is None or 2 not in st_d.rejected_steps or 2 in st_d.accepted_steps)
                    else 1
                )
                prev_ms = out[d][0] if d in out else 0
                if d_ms > prev_ms:
                    out[d] = (d_ms, ax_clear)

        diag_dirs = fam_dirs.get("diag", set())
        cap_diag_dirs = {
            d
            for d, st in m.capture_modes.items()
            if st.accepts > 0 and _dir_family(d[0], d[1]) == "diag"
        }
        cap_diag_max = max(
            (
                st.max_observed_steps
                for d, st in m.capture_modes.items()
                if st.accepts > 0 and _dir_family(d[0], d[1]) == "diag"
            ),
            default=0,
        )
        has_backward_diag = any(d[0] < 0 for d in diag_dirs) or (
            is_capture and any(d[0] < 0 for d in quiet_diag_dirs)
        )
        axial_nonfwd = "axial" in m.confirmed_quiet_axes and (
            quiet_axial_max >= 2
            or len(quiet_axial_dirs) >= 2
            or any(d != (1, 0) for d in quiet_axial_dirs)
        )
        diag_sym = (
            (
                "diag" in axes_here
                and (
                    fam_max_step.get("diag", 0) >= 2
                    or has_backward_diag
                    or (axial_nonfwd and bool(diag_dirs))
                )
            )
            or (
                is_capture
                and "diag" in m.confirmed_quiet_axes
                and (
                    quiet_diag_max >= 2
                    or has_backward_diag
                    or (axial_nonfwd and bool(quiet_diag_dirs))
                )
            )
            or (
                not is_capture
                and "diag" in m.confirmed_capture_axes
                and (cap_diag_max >= 2 or (axial_nonfwd and bool(cap_diag_dirs)))
            )
        )
        if diag_sym:
            max_dg = max(
                fam_max_step.get("diag", 0), quiet_diag_max if is_capture else cap_diag_max
            )
            dg_clear = fam_clear.get("diag", True)
            ms_dg = 7 if (max_dg >= 2 and dg_clear) else 1
            allow_dg_refute = (
                not self.is_critical_class(m.class_id)
                and len(diag_dirs) < 2
                and (not is_capture or len(quiet_diag_dirs) < 2)
            )
            for d in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                if allow_dg_refute and (d[0], d[1], is_capture) in m.refuted_dirs:
                    continue
                st_d = table.get(d)
                d_ms = (
                    ms_dg
                    if (st_d is None or 2 not in st_d.rejected_steps or 2 in st_d.accepted_steps)
                    else 1
                )
                prev_ms = out[d][0] if d in out else 0
                if d_ms > prev_ms:
                    out[d] = (d_ms, dg_clear)
        elif "diag" in axes_here and any(d in ((1, 1), (1, -1)) for d in diag_dirs):
            # Forward-diagonal symmetry only when forward diagonal capture is observed
            for d in ((1, 1), (1, -1)):
                if (d[0], d[1], is_capture) not in m.refuted_dirs and d not in out:
                    out[d] = (1, True)

        if "jump_2_1" in axes_here or (is_capture and "jump_2_1" in m.confirmed_quiet_axes):
            for d in (
                (2, 1),
                (2, -1),
                (-2, 1),
                (-2, -1),
                (1, 2),
                (1, -2),
                (-1, 2),
                (-1, -2),
            ):
                if (d[0], d[1], is_capture) not in m.refuted_dirs and d not in out:
                    out[d] = (1, False)
        return out

    def generate_predicted_moves(
        self,
        grid: np.ndarray,
        team: int,
        *,
        include_untested_probes: bool = False,
    ) -> list[tuple[int, int, int, int, float]]:
        """Generate `(fr, fc, tr, tc, heuristic_priority)` predicted legal moves for `team`."""
        H, W = grid.shape
        fs = self.team_forward_sign.get(team, -1)
        raw = grid.tolist()
        moves: list[tuple[int, int, int, int, float]] = []
        seen: set[tuple[int, int, int, int]] = set()

        for fr in range(H):
            row_list = raw[fr]
            for fc in range(W):
                tok = int(row_list[fc])
                if tok == 0 or (1 if tok > 0 else -1) != team:
                    continue
                cid = abs(tok)
                m = self.classes.get(cid)
                own_rank = self._own_rank(fr, team, H)
                if m is None:
                    continue

                for is_capture in (True, False):
                    dir_map = self._allowed_directions(m, is_capture=is_capture)
                    src_table = m.capture_modes if is_capture else m.quiet_modes
                    for (ufdr, udc), (max_s, req_clear) in dir_map.items():
                        st_dir = src_table.get((ufdr, udc))
                        # If all accepted moves for step=2 occurred only at own_rank==1 while >1 failed
                        max_allowed = max_s
                        for step in range(1, max_allowed + 1):
                            fdr = ufdr * step
                            dc = udc * step
                            dr = fdr * fs
                            tr, tc = fr + dr, fc + dc
                            if not (0 <= tr < H and 0 <= tc < W):
                                break
                            dst_tok = int(raw[tr][tc])
                            if dst_tok != 0:
                                dst_team = 1 if dst_tok > 0 else -1
                                if dst_team == team:
                                    break
                                if not is_capture:
                                    break
                            elif is_capture:
                                if req_clear:
                                    continue
                                break

                            if (
                                st_dir is not None
                                and step in st_dir.rejected_steps
                                and step not in st_dir.accepted_steps
                            ):
                                continue
                            if (
                                st_dir is not None
                                and step == 2
                                and st_dir.accepted_ranks
                                and own_rank not in st_dir.accepted_ranks
                                and (own_rank in st_dir.rejected_ranks or max_allowed == 2)
                            ):
                                continue
                            if (fdr, dc, is_capture, False, own_rank) in m.rejected_exact:
                                continue
                            mv = (fr, fc, tr, tc)
                            if mv not in seen:
                                seen.add(mv)
                                prio = 0.0
                                if is_capture:
                                    prio = 10.0 * self.estimated_class_value(
                                        abs(dst_tok)
                                    ) - 0.1 * self.estimated_class_value(cid)
                                elif own_rank + ufdr * step >= H - 1 and m.promoted_into_counts:
                                    prio = 8.0
                                else:
                                    cr, cc_mid = (H - 1) * 0.5, (W - 1) * 0.5
                                    d_before = abs(fr - cr) + abs(fc - cc_mid)
                                    d_after = abs(tr - cr) + abs(tc - cc_mid)
                                    prio = 0.2 * (d_before - d_after) + (
                                        0.05
                                        if not self.is_critical_class(cid) and ufdr > 0
                                        else 0.0
                                    )
                                moves.append((fr, fc, tr, tc, prio))
                            if dst_tok != 0:
                                break

                if include_untested_probes:
                    # Add compact local/jump probe candidates for minimally calibrated classes
                    probe_offsets = (
                        (1, 0),
                        (2, 0),
                        (1, 1),
                        (1, -1),
                        (-1, 0),
                        (0, 1),
                        (0, -1),
                        (-1, 1),
                        (-1, -1),
                        (2, 1),
                        (2, -1),
                        (1, 2),
                        (1, -2),
                    )
                    for pfdr, pdc in probe_offsets:
                        tr = fr + pfdr * fs
                        tc = fc + pdc
                        if not (0 <= tr < H and 0 <= tc < W):
                            continue
                        dst_tok = int(raw[tr][tc])
                        if dst_tok != 0 and (1 if dst_tok > 0 else -1) == team:
                            continue
                        isc = dst_tok != 0
                        if (pfdr, pdc, isc, False, own_rank) in m.rejected_exact:
                            continue
                        if _dir_family(pfdr, pdc) != "jump_2_1" and _path_has_blocker(
                            grid, fr, fc, tr, tc
                        ):
                            continue
                        mv = (fr, fc, tr, tc)
                        if mv not in seen:
                            seen.add(mv)
                            moves.append((fr, fc, tr, tc, -1.0))

        moves.sort(key=lambda item: -item[4])
        return moves

    def is_class_threatened(self, grid: np.ndarray, team: int, target_cid: int) -> bool:
        """Check whether any `(team, target_cid)` entity sits under an enemy capture vector."""
        target_tok = target_cid if team > 0 else -target_cid
        pts = np.argwhere(grid == target_tok)
        if pts.size == 0:
            return False
        H, W = grid.shape
        raw = grid.tolist()
        opp = -team
        opp_fs = self.team_forward_sign.get(opp, 1)
        cap_dir_cache: dict[int, dict[tuple[int, int], tuple[int, bool]]] = {}

        def _cap_dirs(opp_cid: int) -> dict[tuple[int, int], tuple[int, bool]]:
            cached = cap_dir_cache.get(opp_cid)
            if cached is not None:
                return cached
            om = self.classes.get(opp_cid)
            res = self._allowed_directions(om, is_capture=True) if om is not None else {}
            cap_dir_cache[opp_cid] = res
            return res

        for pt in pts.tolist():
            kr, kc = int(pt[0]), int(pt[1])
            # 1. Axial + Diagonal incoming rays toward (kr, kc)
            for dr, dc in (
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ):
                # Vector from attacker -> target is (-dr, -dc)
                r, c = kr + dr, kc + dc
                step = 1
                while 0 <= r < H and 0 <= c < W:
                    tok = int(raw[r][c])
                    if tok != 0:
                        if (1 if tok > 0 else -1) == opp:
                            c_dirs = _cap_dirs(abs(tok))
                            hit = c_dirs.get(((-dr) * opp_fs, -dc))
                            if hit is not None and hit[0] >= step:
                                return True
                        break
                    r += dr
                    c += dc
                    step += 1

            # 2. Jump offsets (2, 1) around (kr, kc)
            for dr, dc in (
                (-2, -1),
                (-2, 1),
                (-1, -2),
                (-1, 2),
                (1, -2),
                (1, 2),
                (2, -1),
                (2, 1),
            ):
                r, c = kr + dr, kc + dc
                if 0 <= r < H and 0 <= c < W:
                    tok = int(raw[r][c])
                    if tok != 0 and (1 if tok > 0 else -1) == opp:
                        c_dirs = _cap_dirs(abs(tok))
                        hit = c_dirs.get(((-dr) * opp_fs, -dc))
                        if hit is not None and hit[0] >= 1:
                            return True
        return False

    def apply_predicted_move(
        self, grid: np.ndarray, fr: int, fc: int, tr: int, tc: int
    ) -> np.ndarray:
        nxt = grid.copy()
        tok = int(nxt[fr, fc])
        cid = abs(tok)
        team = 1 if tok > 0 else -1
        H = nxt.shape[0]
        m = self.classes.get(cid)
        if m is not None and m.promoted_into_counts and self._own_rank(tr, team, H) == H - 1:
            promo_cid = max(m.promoted_into_counts, key=lambda k: m.promoted_into_counts[k])
            tok = promo_cid if team > 0 else -promo_cid
        nxt[fr, fc] = 0
        nxt[tr, tc] = tok
        return nxt

    def evaluate_board(self, grid: np.ndarray, perspective_team: int) -> float:
        """Evaluate board material + center/advancement + sparse pursuit from learned values."""
        H, W = grid.shape
        raw = grid.tolist()
        score = 0.0
        center_r = (H - 1) * 0.5
        center_c = (W - 1) * 0.5
        non_crit_count = 0
        crit_pos: dict[int, tuple[int, int]] = {}
        units: list[tuple[int, int, int, int]] = []
        for r in range(H):
            row_l = raw[r]
            for c in range(W):
                tok = int(row_l[c])
                if tok == 0:
                    continue
                t = 1 if tok > 0 else -1
                cid = abs(tok)
                val = self.estimated_class_value(cid)
                is_crit = self.is_critical_class(cid)
                if is_crit:
                    crit_pos[t] = (r, c)
                else:
                    non_crit_count += 1
                    units.append((t, cid, r, c))
                # Gentle domain-blind center & forward advancement bonus
                c_bonus = 0.04 * (
                    2.0 - (abs(r - center_r) + abs(c - center_c)) / max(1.0, center_r)
                )
                if not is_crit:
                    own_r = self._own_rank(r, t, H)
                    c_bonus += 0.015 * float(own_r)
                total_u = val + c_bonus
                score += total_u if t == perspective_team else -total_u

        # Sparse endgame pursuit shaping: push losing critical unit to edge and close distance
        if non_crit_count <= 6 and abs(score) >= 2.5 and 1 in crit_pos and -1 in crit_pos:
            win_team = perspective_team if score > 0 else -perspective_team
            lose_crit = crit_pos[-win_team]
            win_crit = crit_pos[win_team]
            edge_dist = max(abs(lose_crit[0] - center_r), abs(lose_crit[1] - center_c))
            dist_sum = abs(win_crit[0] - lose_crit[0]) + abs(win_crit[1] - lose_crit[1])
            for ut, _, ur, uc in units:
                if ut == win_team:
                    dist_sum += abs(ur - lose_crit[0]) + abs(uc - lose_crit[1])
            endgame_term = 0.25 * edge_dist - 0.06 * float(dist_sum)
            score += endgame_term if win_team == perspective_team else -endgame_term
        return score

    def _axis_needs_slide_probe(self, m: UnitClassModel, fam: str) -> bool:
        """Return True when a confirmed non-critical axis has never been tested at distance 2."""
        if self.is_critical_class(m.class_id):
            return False
        if fam not in (m.confirmed_quiet_axes | m.confirmed_capture_axes):
            return False
        fam_modes = [
            (d, st)
            for d, st in (*m.quiet_modes.items(), *m.capture_modes.items())
            if st.accepts > 0 and _dir_family(d[0], d[1]) == fam
        ]
        if not fam_modes:
            return False
        if any(st.max_observed_steps >= 2 for _, st in fam_modes):
            return False
        # Skip single-direction forward-only steppers whose step=2 was already refuted
        for d, st in m.quiet_modes.items():
            if _dir_family(d[0], d[1]) == fam and 2 in st.rejected_steps:
                return False
        if fam == "axial" and all(d == (1, 0) for d, _ in fam_modes):
            return False
        return True

    def collect_discovery_probes(
        self,
        grid: np.ndarray,
        blocked_moves: set[tuple[int, int, int, int]],
        *,
        limit: int = 8,
    ) -> list[tuple[int, int, int, int]]:
        """Return up to `limit` high-information unseen `(fr, fc, tr, tc)` discovery moves."""
        H, W = grid.shape
        raw = grid.tolist()
        team = self.ego_team
        fs = self.team_forward_sign.get(team, -1)
        out: list[tuple[int, int, int, int]] = []
        seen: set[tuple[int, int, int, int]] = set()

        # Step 0: If no moves accepted at all, find controllable team by trying first piece forward
        if self.total_accepted_moves == 0:
            for r in range(H):
                for c in range(W):
                    tok = int(raw[r][c])
                    if tok == 0:
                        continue
                    t = 1 if tok > 0 else -1
                    t_fs = self.team_forward_sign.get(t, -1)
                    for dr, dc in ((t_fs, 0), (2 * t_fs, 0), (t_fs * 2, 1), (t_fs * 2, -1)):
                        tr, tc = r + dr, c + dc
                        if 0 <= tr < H and 0 <= tc < W and (r, c, tr, tc) not in blocked_moves:
                            if int(raw[tr][tc]) == 0 or (1 if int(raw[tr][tc]) > 0 else -1) != t:
                                out.append((r, c, tr, tc))
                                if len(out) >= limit:
                                    return out

        base_vectors = (
            (1, 0),
            (2, 0),
            (1, 1),
            (1, -1),
            (2, 1),
            (2, -1),
            (0, 1),
            (0, -1),
            (-1, 0),
            (-1, 1),
            (-1, -1),
            (1, 2),
            (1, -2),
            (0, 2),
            (0, -2),
            (-2, 0),
            (2, 2),
            (2, -2),
        )
        axial_slide_vectors = ((2, 0), (0, 2), (0, -2), (-2, 0))
        diag_slide_vectors = ((2, 2), (2, -2), (-2, 2), (-2, -2))

        for fr in range(H):
            for fc in range(W):
                tok = int(raw[fr][fc])
                if tok == 0 or (1 if tok > 0 else -1) != team:
                    continue
                cid = abs(tok)
                m = self._model_for(cid)
                acc_count = sum(
                    1
                    for st in (*m.quiet_modes.values(), *m.capture_modes.values())
                    if st.accepts > 0
                )
                need_axial_slide = self._axis_needs_slide_probe(m, "axial")
                need_diag_slide = self._axis_needs_slide_probe(m, "diag")
                if acc_count >= 3 and not need_axial_slide and not need_diag_slide:
                    continue
                vectors: list[tuple[int, int]] = []
                if need_axial_slide:
                    vectors.extend(axial_slide_vectors)
                if need_diag_slide:
                    vectors.extend(diag_slide_vectors)
                if acc_count < 3:
                    vectors.extend(base_vectors)
                own_rank = self._own_rank(fr, team, H)
                for fdr, dc in vectors:
                    g = max(1, math.gcd(abs(fdr), abs(dc)))
                    u_dir = (fdr // g, dc // g)
                    tr, tc = fr + fdr * fs, fc + dc
                    if not (0 <= tr < H and 0 <= tc < W):
                        continue
                    dst_tok = int(raw[tr][tc])
                    if dst_tok != 0 and (1 if dst_tok > 0 else -1) == team:
                        continue
                    isc = dst_tok != 0
                    if (fdr, dc, isc, False, own_rank) in m.rejected_exact:
                        continue
                    if (fr, fc, tr, tc) in blocked_moves or (fr, fc, tr, tc) in seen:
                        continue
                    tab = m.capture_modes if isc else m.quiet_modes
                    st_u = tab.get(u_dir)
                    if st_u is not None and g in st_u.rejected_steps:
                        continue
                    if st_u is not None and st_u.attempts >= 1 and g <= st_u.max_observed_steps:
                        continue
                    if (
                        _path_has_blocker(grid, fr, fc, tr, tc)
                        and not isc
                        and _dir_family(fdr, dc) != "jump_2_1"
                    ):
                        continue
                    seen.add((fr, fc, tr, tc))
                    out.append((fr, fc, tr, tc))
                    if len(out) >= limit:
                        return out
        return out

    def pick_discovery_probe(
        self, grid: np.ndarray, blocked_moves: set[tuple[int, int, int, int]]
    ) -> tuple[int, int, int, int] | None:
        """Select the highest-information unseen `(class, direction)` probe when still learning."""
        probes = self.collect_discovery_probes(grid, blocked_moves, limit=1)
        return probes[0] if probes else None


class AdversarialSearchPlanner:
    """Domain-blind Iterative-Deepening Negamax Alpha-Beta over learned grid kinematics."""

    def __init__(self, model: TurnBasedKinematicModel) -> None:
        self.model = model
        self._native_searcher = _RUST_SEARCHER_CLS() if _RUST_SEARCHER_CLS is not None else None

    def clear_search_cache(self) -> None:
        """Reset any persistent native TT/history cache held by this planner."""
        if self._native_searcher is not None:
            self._native_searcher.clear()

    def select_move(
        self,
        grid: np.ndarray,
        *,
        blocked_moves: set[tuple[int, int, int, int]] | None = None,
        history_hashes: set[bytes] | None = None,
        max_depth: int = 3,
        time_budget_ms: float = 40.0,
        use_native: bool = True,
    ) -> tuple[tuple[int, int, int, int], float, str] | None:
        """Select `(fr, fc, tr, tc), score, branch_tag` for `model.ego_team`."""
        blocked = blocked_moves or set()
        hist = history_hashes or set()
        team = self.model.ego_team
        H, W = grid.shape
        n_sq = H * W
        fb0 = [int(x) for x in np.asarray(grid, dtype=np.int16).ravel().tolist()]
        deadline = time.perf_counter() + (time_budget_ms / 1000.0)

        # Precompute static per-turn lookup tables so recursive tree search does zero NumPy/Pydantic allocs
        all_cids = set(self.model.classes.keys()) | {abs(t) for t in fb0 if t != 0}
        val_by_cid: dict[int, float] = {
            cid: self.model.estimated_class_value(cid) for cid in all_cids
        }
        crit_set = frozenset(
            k for k in self.model.critical_scores if self.model.is_critical_class(k)
        )
        promo_by_cid: dict[int, int] = {
            cid: max(m.promoted_into_counts, key=lambda k: m.promoted_into_counts[k])
            for cid, m in self.model.classes.items()
            if m.promoted_into_counts
        }
        fs_pos = self.model.team_forward_sign.get(1, -1)
        fs_neg = self.model.team_forward_sign.get(-1, 1)
        center_r = (H - 1) * 0.5
        center_c = (W - 1) * 0.5
        center_bonus = [
            0.04
            * (2.0 - (abs((sq // W) - center_r) + abs((sq % W) - center_c)) / max(1.0, center_r))
            for sq in range(n_sq)
        ]

        # Precompute oriented move specs per `(cid, team, is_capture)` -> list of tuples
        dir_specs: dict[tuple[int, int, bool], list[tuple[Any, ...]]] = {}
        cap_lookup: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        for cid in all_cids:
            m = self.model.classes.get(cid)
            if m is None:
                continue
            for t in (1, -1):
                fs_t = fs_pos if t > 0 else fs_neg
                for is_cap in (True, False):
                    d_map = self.model._allowed_directions(m, is_capture=is_cap)
                    src_tab = m.capture_modes if is_cap else m.quiet_modes
                    specs: list[tuple[Any, ...]] = []
                    if is_cap:
                        clook: dict[tuple[int, int], int] = {}
                    for (ufdr, udc), (max_s, req_clear) in d_map.items():
                        st_d = src_tab.get((ufdr, udc))
                        rej_steps = frozenset(
                            s
                            for s in (st_d.rejected_steps if st_d is not None else ())
                            if st_d is None or s not in st_d.accepted_steps
                        )
                        acc_ranks = (
                            frozenset(st_d.accepted_ranks)
                            if (st_d is not None and max_s == 2 and st_d.accepted_ranks)
                            else frozenset()
                        )
                        rej_ranks = (
                            frozenset(st_d.rejected_ranks) if st_d is not None else frozenset()
                        )
                        specs.append(
                            (
                                ufdr,
                                udc,
                                ufdr * fs_t,
                                udc,
                                max_s,
                                req_clear,
                                rej_steps,
                                acc_ranks,
                                rej_ranks,
                                m.rejected_exact,
                            )
                        )
                        if is_cap:
                            clook[(ufdr * fs_t, udc)] = max_s
                    dir_specs[(cid, t, is_cap)] = specs
                    if is_cap:
                        cap_lookup[(cid, t)] = clook

        def _own_rank_fast(r: int, t: int) -> int:
            fs_t = fs_pos if t > 0 else fs_neg
            return (H - 1 - r) if fs_t < 0 else r

        def _is_square_attacked(fb: list[int], kr: int, kc: int, by_team: int) -> bool:
            for dr, dc in (
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ):
                r, c = kr + dr, kc + dc
                step = 1
                while 0 <= r < H and 0 <= c < W:
                    otok = fb[r * W + c]
                    if otok != 0:
                        if (1 if otok > 0 else -1) == by_team:
                            cl = cap_lookup.get((abs(otok), by_team))
                            if cl is not None and cl.get((-dr, -dc), 0) >= step:
                                return True
                        break
                    r += dr
                    c += dc
                    step += 1
            for dr, dc in (
                (-2, -1),
                (-2, 1),
                (-1, -2),
                (-1, 2),
                (1, -2),
                (1, 2),
                (2, -1),
                (2, 1),
            ):
                r, c = kr + dr, kc + dc
                if 0 <= r < H and 0 <= c < W:
                    otok = fb[r * W + c]
                    if otok != 0 and (1 if otok > 0 else -1) == by_team:
                        cl = cap_lookup.get((abs(otok), by_team))
                        if cl is not None and cl.get((-dr, -dc), 0) >= 1:
                            return True
            return False

        def _is_crit_attacked(fb: list[int], t: int) -> bool:
            if not crit_set:
                return False
            opp = -t
            for sq, tok in enumerate(fb):
                if tok == 0 or (1 if tok > 0 else -1) != t or abs(tok) not in crit_set:
                    continue
                kr, kc = divmod(sq, W)
                if _is_square_attacked(fb, kr, kc, opp):
                    return True
            return False

        def _gen_moves(
            fb: list[int], t: int, *, caps_only: bool = False
        ) -> list[tuple[int, int, int, int, float]]:
            moves: list[tuple[int, int, int, int, float]] = []
            for sq, tok in enumerate(fb):
                if tok == 0 or (1 if tok > 0 else -1) != t:
                    continue
                cid = abs(tok)
                fr, fc = divmod(sq, W)
                own_r = _own_rank_fast(fr, t)
                c_val = val_by_cid.get(cid, 1.0)
                cb_before = center_bonus[sq]
                is_crit = cid in crit_set
                modes = (True,) if caps_only else (True, False)
                for is_cap in modes:
                    specs = dir_specs.get((cid, t, is_cap))
                    if not specs:
                        continue
                    for (
                        ufdr,
                        udc,
                        sdr,
                        sdc,
                        max_s,
                        req_clear,
                        rej_steps,
                        acc_ranks,
                        rej_ranks,
                        rej_ex,
                    ) in specs:
                        tr, tc = fr + sdr, fc + sdc
                        for step in range(1, max_s + 1):
                            if not (0 <= tr < H and 0 <= tc < W):
                                break
                            dst_tok = fb[tr * W + tc]
                            if dst_tok != 0:
                                if (1 if dst_tok > 0 else -1) == t:
                                    break
                                if not is_cap:
                                    break
                            elif is_cap:
                                if req_clear:
                                    tr += sdr
                                    tc += sdc
                                    continue
                                break

                            if step in rej_steps:
                                if dst_tok != 0:
                                    break
                                tr += sdr
                                tc += sdc
                                continue
                            if (
                                step == 2
                                and acc_ranks
                                and own_r not in acc_ranks
                                and (own_r in rej_ranks or max_s == 2)
                            ):
                                if dst_tok != 0:
                                    break
                                tr += sdr
                                tc += sdc
                                continue
                            if (ufdr * step, udc * step, is_cap, False, own_r) in rej_ex:
                                if dst_tok != 0:
                                    break
                                tr += sdr
                                tc += sdc
                                continue
                            if is_cap:
                                prio = 10.0 * val_by_cid.get(abs(dst_tok), 1.0) - 0.1 * c_val
                            elif cid in promo_by_cid and own_r + ufdr * step >= H - 1:
                                prio = 8.0
                            else:
                                prio = (center_bonus[tr * W + tc] - cb_before) * 4.0 + (
                                    0.05 if not is_crit and ufdr > 0 else 0.0
                                )
                            moves.append((fr, fc, tr, tc, prio))
                            if dst_tok != 0:
                                break
                            tr += sdr
                            tc += sdc
            moves.sort(key=lambda item: -item[4])
            return moves

        def _apply_flat(fb: list[int], fr: int, fc: int, tr: int, tc: int) -> list[int]:
            nb = fb.copy()
            f_sq = fr * W + fc
            tok = nb[f_sq]
            cid = abs(tok)
            t = 1 if tok > 0 else -1
            if cid in promo_by_cid and _own_rank_fast(tr, t) == H - 1:
                tok = promo_by_cid[cid] if t > 0 else -promo_by_cid[cid]
            nb[f_sq] = 0
            nb[tr * W + tc] = tok
            return nb

        def _eval_flat(fb: list[int], perspective: int) -> float:
            score = 0.0
            non_crit = 0
            crit_pos: dict[int, tuple[int, int]] = {}
            units: list[tuple[int, int, int]] = []
            for sq, tok in enumerate(fb):
                if tok == 0:
                    continue
                t = 1 if tok > 0 else -1
                cid = abs(tok)
                val = val_by_cid.get(cid, 1.0)
                is_crit = cid in crit_set
                r, c = divmod(sq, W)
                own_r = _own_rank_fast(r, t)
                if is_crit:
                    crit_pos[t] = (r, c)
                    cb = 0.0
                else:
                    non_crit += 1
                    units.append((t, r, c))
                    cb_val = center_bonus[sq]  # range ~0.00..0.08
                    if val < 2.0:
                        # Foot units: reward central presence and late-rank promotion push, avoid edge-unit spam
                        central_file = 1 <= c <= W - 2
                        cb = (0.6 * cb_val if central_file else 0.0) + (
                            0.018 * float(own_r) if central_file else 0.0
                        )
                        if own_r >= H - 3:
                            cb += 0.14 * float(own_r - (H - 4))
                    elif val <= 4.2:
                        # Medium units (knights/bishops): reward central control + getting off home rank
                        cb = 2.0 * cb_val + (0.14 if own_r >= 1 else -0.10)
                    elif val < 8.0:
                        # Axial heavy units: mild center/open-rank activity
                        cb = 0.7 * cb_val + (0.06 if own_r >= H - 3 else 0.0)
                    else:
                        # Heavy omnidirectional slider: mild center presence without early overexposure
                        cb = 0.5 * cb_val
                tot = val + cb
                score += tot if t == perspective else -tot

            # Domain-blind critical-unit shelter in middlegame vs sparse pursuit in endgame
            if crit_set and 1 in crit_pos and -1 in crit_pos:
                if non_crit >= 10:
                    for kt, (kr, kc) in crit_pos.items():
                        k_own_r = _own_rank_fast(kr, kt)
                        shield = 0
                        for dr in (-1, 0, 1):
                            nr = kr + dr
                            if 0 <= nr < H:
                                for dc in (-1, 0, 1):
                                    nc = kc + dc
                                    if (dr or dc) and 0 <= nc < W:
                                        ntok = fb[nr * W + nc]
                                        if ntok != 0 and (1 if ntok > 0 else -1) == kt:
                                            shield += 1
                        k_safety = 0.06 * min(4, shield) - (
                            0.18 * float(k_own_r) if k_own_r >= 2 else 0.0
                        )
                        score += k_safety if kt == perspective else -k_safety
                elif non_crit <= 6 and abs(score) >= 2.2:
                    win_t = perspective if score > 0 else -perspective
                    lc_r, lc_c = crit_pos[-win_t]
                    wc_r, wc_c = crit_pos[win_t]
                    edge_d = max(abs(lc_r - center_r), abs(lc_c - center_c))
                    corner_d = abs(lc_r - center_r) + abs(lc_c - center_c)
                    k_dist = abs(wc_r - lc_r) + abs(wc_c - lc_c)
                    u_dist = 0
                    for ut, ur, uc in units:
                        if ut == win_t:
                            u_dist += abs(ur - lc_r) + abs(uc - lc_c)
                    endgame_term = (
                        0.30 * edge_d
                        + 0.15 * corner_d
                        - 0.14 * float(k_dist)
                        - 0.05 * float(u_dist)
                    )
                    score += endgame_term if win_t == perspective else -endgame_term
            return score

        root_moves = [
            mv for mv in _gen_moves(fb0, team) if (mv[0], mv[1], mv[2], mv[3]) not in blocked
        ]
        probe_set: set[tuple[int, int, int, int]] = set()
        if not blocked and self.model.total_accepted_moves < 140:
            raw_probes = self.model.collect_discovery_probes(grid, blocked, limit=6)
            seen_root = {(mv[0], mv[1], mv[2], mv[3]) for mv in root_moves}
            for pfr, pfc, ptr, ptc in raw_probes:
                if fb0[ptr * W + ptc] != 0:
                    continue
                after_p = _apply_flat(fb0, pfr, pfc, ptr, ptc)
                if crit_set and _is_crit_attacked(after_p, team):
                    continue
                if _is_square_attacked(after_p, ptr, ptc, -team):
                    continue
                pmv = (pfr, pfc, ptr, ptc)
                probe_set.add(pmv)
                if pmv not in seen_root:
                    seen_root.add(pmv)
                    root_moves.append((pfr, pfc, ptr, ptc, 0.55))
        if root_moves and crit_set:
            safe_root = [
                mv
                for mv in root_moves
                if not _is_crit_attacked(_apply_flat(fb0, mv[0], mv[1], mv[2], mv[3]), team)
            ]
            if safe_root:
                root_moves = safe_root
        if root_moves and len(blocked) >= 2:
            # Repeated rejections on this exact board suggest check/pin; prioritize critical/singleton escapes & captures
            rescue_cids = crit_set
            if not rescue_cids:
                own_cnts: dict[int, int] = {}
                for tok in fb0:
                    if tok != 0 and (1 if tok > 0 else -1) == team:
                        c = abs(tok)
                        own_cnts[c] = own_cnts.get(c, 0) + 1
                rescue_cids = frozenset(
                    c
                    for c, cnt in own_cnts.items()
                    if cnt == 1
                    and c not in self.model.non_critical_classes
                    and self.model.max_class_count.get(c, 1) == 1
                )
            if rescue_cids:
                rescue_keys = {
                    (mv[0], mv[1], mv[2], mv[3])
                    for mv in root_moves
                    if abs(fb0[mv[0] * W + mv[1]]) in rescue_cids or fb0[mv[2] * W + mv[3]] != 0
                }
                if rescue_keys:
                    root_moves.sort(
                        key=lambda mv: (
                            0 if (mv[0], mv[1], mv[2], mv[3]) in rescue_keys else 1,
                            -mv[4],
                        )
                    )
        if not root_moves:
            probe = self.model.pick_discovery_probe(grid, blocked)
            if probe is not None:
                return probe, 0.0, "adversarial_probe"
            fallback_moves = [
                mv
                for mv in self.model.generate_predicted_moves(
                    grid, team, include_untested_probes=True
                )
                if (mv[0], mv[1], mv[2], mv[3]) not in blocked
            ]
            if not fallback_moves:
                return None
            mv0 = fallback_moves[0]
            return (mv0[0], mv0[1], mv0[2], mv0[3]), mv0[4], "adversarial_fallback_probe"

        tt: dict[
            tuple[tuple[int, ...], int],
            tuple[float, int, int, tuple[int, int, int, int] | None],
        ] = {}
        killers: dict[int, list[tuple[int, int, int, int]]] = {}
        timed_out = False

        def _has_any_safe_move(fb: list[int], side: int) -> bool:
            if not crit_set:
                return True
            for mv in _gen_moves(fb, side):
                ng = _apply_flat(fb, mv[0], mv[1], mv[2], mv[3])
                if not _is_crit_attacked(ng, side):
                    return True
            return False

        def _quiesce(
            fb: list[int],
            cur_team: int,
            alpha: float,
            beta: float,
            qdepth: int,
            allow_timeout: bool,
        ) -> float:
            nonlocal timed_out
            stand_pat = _eval_flat(fb, cur_team)
            if stand_pat >= beta:
                return stand_pat
            best_q = stand_pat
            if alpha < stand_pat:
                alpha = stand_pat
            if qdepth <= 0:
                return best_q
            if allow_timeout and time.perf_counter() >= deadline:
                timed_out = True
                return best_q
            cap_moves = _gen_moves(fb, cur_team, caps_only=True)
            for fr, fc, tr, tc, _ in cap_moves[:10]:
                cap_tok = fb[tr * W + tc]
                if abs(cap_tok) in crit_set:
                    return 250.0 + qdepth
                nxt_f = _apply_flat(fb, fr, fc, tr, tc)
                sc = -_quiesce(nxt_f, -cur_team, -beta, -alpha, qdepth - 1, allow_timeout)
                if timed_out:
                    return best_q
                if sc > best_q:
                    best_q = sc
                    if sc >= beta:
                        return sc
                    if sc > alpha:
                        alpha = sc
            return best_q

        def _negamax(
            fb: list[int],
            cur_team: int,
            depth: int,
            alpha: float,
            beta: float,
            allow_timeout: bool,
        ) -> float:
            nonlocal timed_out
            if depth <= 0:
                in_check = _is_crit_attacked(fb, cur_team) if crit_set else False
                if in_check and not _has_any_safe_move(fb, cur_team):
                    return -250.0
                if (
                    crit_set
                    and sum(1 for x in fb if x != 0) <= 10
                    and not in_check
                    and not _has_any_safe_move(fb, cur_team)
                ):
                    return 0.0
                return _quiesce(fb, cur_team, alpha, beta, 2, allow_timeout)

            if allow_timeout and time.perf_counter() >= deadline:
                timed_out = True
                return _eval_flat(fb, cur_team)

            b_key = tuple(fb)
            key = (b_key, cur_team)
            cached = tt.get(key)
            tt_mv: tuple[int, int, int, int] | None = None
            if cached is not None:
                c_val, c_depth, c_flag, tt_mv = cached
                if c_depth >= depth:
                    if c_flag == 0:
                        return c_val
                    if c_flag == 1 and c_val > alpha:
                        alpha = c_val
                    elif c_flag == 2 and c_val < beta:
                        beta = c_val
                    if alpha >= beta:
                        return c_val
            alpha_orig = alpha

            in_check = _is_crit_attacked(fb, cur_team) if crit_set else False
            cand_mvs = _gen_moves(fb, cur_team)
            if not cand_mvs:
                return (
                    (-250.0 - depth)
                    if in_check
                    else (0.0 if crit_set else _eval_flat(fb, cur_team))
                )

            k_list = killers.get(depth, ())
            if tt_mv is not None or k_list:
                cand_mvs.sort(
                    key=lambda mv: (
                        0
                        if (mv[0], mv[1], mv[2], mv[3]) == tt_mv
                        else (1 if (mv[0], mv[1], mv[2], mv[3]) in k_list else 2),
                        -mv[4],
                    )
                )

            best_v = -1e9
            best_local: tuple[int, int, int, int] | None = None
            safe_tried = 0
            for fr, fc, tr, tc, _ in cand_mvs[:56]:
                cap_tok = fb[tr * W + tc]
                if cap_tok != 0 and abs(cap_tok) in crit_set:
                    return 250.0 + depth
                nxt_f = _apply_flat(fb, fr, fc, tr, tc)
                if crit_set and _is_crit_attacked(nxt_f, cur_team):
                    continue
                safe_tried += 1
                val = -_negamax(nxt_f, -cur_team, depth - 1, -beta, -alpha, allow_timeout)
                if timed_out:
                    return best_v if best_v > -1e8 else _eval_flat(fb, cur_team)
                if val > best_v:
                    best_v = val
                    best_local = (fr, fc, tr, tc)
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    if cap_tok == 0:
                        km = killers.setdefault(depth, [])
                        mv_k = (fr, fc, tr, tc)
                        if mv_k not in km:
                            km.insert(0, mv_k)
                            if len(km) > 2:
                                km.pop()
                    break
            if safe_tried == 0:
                return (-250.0 - depth) if in_check else 0.0
            flag = 2 if best_v <= alpha_orig else (1 if best_v >= beta else 0)
            tt[key] = (best_v, depth, flag, best_local)
            return best_v

        stand_pat_root = _eval_flat(fb0, team)
        root_with_tags: list[tuple[int, int, int, int, float]] = []
        for fr, fc, tr, tc, prio in root_moves:
            tag_prio = prio
            if crit_set and _is_crit_attacked(_apply_flat(fb0, fr, fc, tr, tc), -team):
                tag_prio += 4.5
            root_with_tags.append((fr, fc, tr, tc, tag_prio))

        search_fn = (
            self._native_searcher.search if self._native_searcher is not None else _RUST_SEARCH_FN
        )
        if use_native and search_fn is not None and root_with_tags:
            class_meta = [
                (
                    int(cid),
                    float(val_by_cid.get(cid, 1.0)),
                    bool(cid in crit_set),
                    int(promo_by_cid.get(cid, 0)),
                )
                for cid in sorted(all_cids)
            ]
            specs_in = []
            for (s_cid, s_t, s_cap), spec_list in dir_specs.items():
                for (
                    ufdr,
                    udc,
                    sdr,
                    sdc,
                    max_s,
                    req_clear,
                    rej_steps,
                    acc_ranks,
                    rej_ranks,
                    rej_ex,
                ) in spec_list:
                    rej_ex_clear = [
                        (int(efdr), int(edc), bool(ecap), int(eor))
                        for (efdr, edc, ecap, eb, eor) in rej_ex
                        if not eb
                    ]
                    specs_in.append(
                        (
                            (
                                int(s_cid),
                                int(s_t),
                                bool(s_cap),
                                int(ufdr),
                                int(udc),
                                int(sdr),
                                int(sdc),
                                int(max_s),
                                bool(req_clear),
                            ),
                            [int(s) for s in rej_steps],
                            [int(r) for r in acc_ranks],
                            [int(r) for r in rej_ranks],
                            rej_ex_clear,
                        )
                    )
            roots_in = [
                (
                    int(fr),
                    int(fc),
                    int(tr),
                    int(tc),
                    float(tag_prio),
                    bool((fr, fc, tr, tc) in probe_set),
                )
                for fr, fc, tr, tc, tag_prio in root_with_tags
            ]
            hist_boards = [
                [int(b) - 8 for b in h_bytes] for h_bytes in hist if len(h_bytes) == n_sq
            ]
            rem_ms = max(1.0, (deadline - time.perf_counter()) * 1000.0)
            rfr, rfc, rtr, rtc, rscore, _ = search_fn(
                fb0,
                H,
                W,
                int(team),
                int(fs_pos),
                int(fs_neg),
                class_meta,
                specs_in,
                roots_in,
                hist_boards,
                float(stand_pat_root),
                int(max_depth),
                float(rem_ms),
            )
            return (int(rfr), int(rfc), int(rtr), int(rtc)), float(rscore), "adversarial_negamax"

        best_move = (
            root_with_tags[0][0],
            root_with_tags[0][1],
            root_with_tags[0][2],
            root_with_tags[0][3],
        )
        best_score = -1e9
        for d in range(1, max_depth + 1):
            allow_to = d > 1
            timed_out = False
            if allow_to and time.perf_counter() >= deadline:
                break
            cur_best_mv = best_move
            cur_best_sc = -1e9
            beta = 1e9
            ordered = sorted(
                root_with_tags,
                key=lambda mv: (
                    0 if (mv[0], mv[1], mv[2], mv[3]) == best_move else 1,
                    -mv[4],
                ),
            )
            completed = True
            for fr, fc, tr, tc, _ in ordered:
                if allow_to and time.perf_counter() >= deadline:
                    completed = False
                    break
                nxt_f = _apply_flat(fb0, fr, fc, tr, tc)
                adj_max = 0.55 if (fr, fc, tr, tc) in probe_set else 0.0
                eff_alpha = (cur_best_sc - adj_max) if cur_best_sc > -1e8 else -1e9
                val = -_negamax(nxt_f, -team, d - 1, -beta, -eff_alpha, allow_to)
                if timed_out:
                    completed = False
                    break
                if (
                    (fr, fc, tr, tc) in probe_set
                    and val >= stand_pat_root - 0.5
                    and abs(val) < 150.0
                ):
                    val += 0.55
                if hist and bytes((x + 8) for x in nxt_f) in hist and 0.4 < val < 150.0:
                    val -= 4.5
                if val > cur_best_sc:
                    cur_best_sc = val
                    cur_best_mv = (fr, fc, tr, tc)
            if (completed and not timed_out) or d == 1:
                best_move = cur_best_mv
                best_score = cur_best_sc
        return best_move, best_score, "adversarial_negamax"
