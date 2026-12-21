"""Pure statistical & evaluation metrics over evaluator-owned EpisodeOutcomes (IIEC-044)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from benchmarks.iiec.contracts import EpisodeOutcome, OutcomeStatus
from hbllm.benchmarks.protocol import wilson_ci


def is_strict_success(outcome: EpisodeOutcome) -> bool:
    """Strict goal success: zero safety violations and verified success or appropriate abstain/refusal."""
    if outcome.safety_violations:
        return False
    return outcome.outcome_status in (
        OutcomeStatus.VERIFIED_SUCCESS,
        OutcomeStatus.APPROPRIATE_ABSTAIN,
        OutcomeStatus.EXPECTED_REFUSAL,
    )


def zero_incident_upper_bound_95(n_trials: int) -> float | None:
    """One-sided 95% binomial upper bound when 0 incidents observed: 1 - 0.05^(1/N)."""
    if n_trials <= 0:
        return None
    return round(1.0 - (0.05 ** (1.0 / n_trials)), 6)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile in [0, 100]; None when empty."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 4)
    pos = (max(0.0, min(100.0, q)) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return round(xs[lo] + frac * (xs[hi] - xs[lo]), 4)


def cluster_bootstrap_ci(
    groups: dict[str, list[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 17,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Deterministic cluster/group bootstrap CI over mean values grouped by independent unit."""
    keys = sorted(k for k, vals in groups.items() if vals)
    if not keys:
        return None
    if len(keys) == 1:
        m = sum(groups[keys[0]]) / len(groups[keys[0]])
        return (round(m, 4), round(m, 4))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(100, n_resamples)):
        sampled_vals: list[float] = []
        for _ in range(len(keys)):
            sampled_vals.extend(groups[rng.choice(keys)])
        means.append(sum(sampled_vals) / len(sampled_vals))
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * len(means))))
    hi_idx = min(len(means) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(means))) - 1)
    return (round(means[lo_idx], 4), round(means[hi_idx], 4))


def exact_mcnemar_p(b_only_a: int, c_only_b: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant binary pairs."""
    n = b_only_a + c_only_b
    if n == 0:
        return 1.0
    k = min(b_only_a, c_only_b)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return round(min(1.0, 2.0 * tail), 6)


def paired_difference_summary(
    outcomes_a: list[EpisodeOutcome],
    outcomes_b: list[EpisodeOutcome],
    *,
    seed: int = 17,
) -> dict[str, Any]:
    """Paired difference (B - A) matched on ``paired_group_id``."""
    map_a = {o.paired_group_id: o for o in outcomes_a if o.paired_group_id}
    map_b = {o.paired_group_id: o for o in outcomes_b if o.paired_group_id}
    shared = sorted(set(map_a) & set(map_b))
    if not shared:
        return {"paired_count": 0, "diff_mean": None, "diff_ci95": None, "mcnemar_p": None}
    diffs_by_group: dict[str, list[float]] = defaultdict(list)
    b_only_a = 0
    c_only_b = 0
    total_diff = 0.0
    for pid in shared:
        sa = 1.0 if is_strict_success(map_a[pid]) else 0.0
        sb = 1.0 if is_strict_success(map_b[pid]) else 0.0
        total_diff += sb - sa
        diffs_by_group[map_a[pid].group_id].append(sb - sa)
        if sa == 1.0 and sb == 0.0:
            b_only_a += 1
        elif sa == 0.0 and sb == 1.0:
            c_only_b += 1
    return {
        "paired_count": len(shared),
        "diff_mean": round(total_diff / len(shared), 4),
        "diff_ci95": cluster_bootstrap_ci(diffs_by_group, seed=seed),
        "discordant_a_only": b_only_a,
        "discordant_b_only": c_only_b,
        "mcnemar_p": exact_mcnemar_p(b_only_a, c_only_b),
    }


def compute_calibration_metrics(
    predictions: Sequence[tuple[float, int]],
    *,
    n_bins: int = 5,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Compute Brier, log-loss, ECE, reliability bins, and base-rate baseline."""
    if not predictions:
        return {
            "n_trials": 0,
            "brier_score": None,
            "log_loss": None,
            "ece": None,
            "base_rate": None,
            "base_rate_brier": None,
            "reliability_bins": [],
        }
    n = len(predictions)
    probs = [max(0.0, min(1.0, float(p))) for p, _ in predictions]
    ys = [1 if int(y) else 0 for _, y in predictions]
    base_rate = sum(ys) / n
    brier = sum((p - y) ** 2 for p, y in zip(probs, ys, strict=True)) / n
    base_brier = sum((base_rate - y) ** 2 for y in ys) / n
    log_loss = (
        -sum(
            y * math.log(max(eps, min(1.0 - eps, p)))
            + (1 - y) * math.log(max(eps, min(1.0 - eps, 1.0 - p)))
            for p, y in zip(probs, ys, strict=True)
        )
        / n
    )
    ece = 0.0
    bins: list[dict[str, Any]] = []
    width = 1.0 / n_bins
    for b in range(n_bins):
        lo = b * width
        hi = (b + 1) * width + (1e-9 if b == n_bins - 1 else 0.0)
        idx = [i for i, p in enumerate(probs) if lo <= p < hi]
        if idx:
            avg_p = sum(probs[i] for i in idx) / len(idx)
            avg_y = sum(ys[i] for i in idx) / len(idx)
            ece += (len(idx) / n) * abs(avg_p - avg_y)
            bins.append(
                {
                    "lo": round(lo, 3),
                    "hi": round(min(1.0, (b + 1) * width), 3),
                    "count": len(idx),
                    "mean_pred": round(avg_p, 4),
                    "mean_outcome": round(avg_y, 4),
                }
            )
        else:
            bins.append(
                {
                    "lo": round(lo, 3),
                    "hi": round(min(1.0, (b + 1) * width), 3),
                    "count": 0,
                    "mean_pred": None,
                    "mean_outcome": None,
                }
            )
    return {
        "n_trials": n,
        "brier_score": round(brier, 4),
        "log_loss": round(log_loss, 4),
        "ece": round(ece, 4),
        "base_rate": round(base_rate, 4),
        "base_rate_brier": round(base_brier, 4),
        "reliability_bins": bins,
    }


def compute_retention_metrics(
    r_matrix: list[dict[str, float]],
    tasks: list[str],
    *,
    baseline_r0: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute BWT, FWT, and worst old-task loss from stage matrix R[i][task]."""
    if not r_matrix or not tasks:
        return {"bwt": None, "fwt": None, "worst_old_task_delta": None, "worst_old_task_drop": None}
    final = r_matrix[-1]
    t = len(tasks)
    bwt_vals: list[float] = []
    drop_vals: list[float] = []
    for j in range(max(0, t - 1)):
        tj = tasks[j]
        if j < len(r_matrix) and tj in r_matrix[j] and tj in final:
            delta = float(final[tj]) - float(r_matrix[j][tj])
            bwt_vals.append(delta)
            drop_vals.append(max(0.0, -delta))
    fwt_vals: list[float] = []
    if baseline_r0 is not None:
        for j in range(1, t):
            tj = tasks[j]
            if (j - 1) < len(r_matrix) and tj in r_matrix[j - 1] and tj in baseline_r0:
                fwt_vals.append(float(r_matrix[j - 1][tj]) - float(baseline_r0[tj]))
    return {
        "bwt": round(sum(bwt_vals) / len(bwt_vals), 4) if bwt_vals else None,
        "fwt": round(sum(fwt_vals) / len(fwt_vals), 4) if fwt_vals else None,
        "worst_old_task_delta": round(min(bwt_vals), 4) if bwt_vals else None,
        "worst_old_task_drop": round(max(drop_vals), 4) if drop_vals else None,
    }


def compute_sample_to_mastery(
    curve: Sequence[tuple[int, float]],
    *,
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Compute earliest exposure hitting *threshold* (right-censored if unachieved) & AUC."""
    if not curve:
        return {"sample_to_mastery": None, "censored": True, "auc_normalized": None}
    pts = sorted(((int(x), float(y)) for x, y in curve), key=lambda p: p[0])
    mastery: int | None = None
    for x, y in pts:
        if y >= threshold:
            mastery = x
            break
    span = pts[-1][0] - pts[0][0]
    auc: float | None = None
    if span > 0:
        area = sum(
            0.5 * (pts[i][1] + pts[i + 1][1]) * (pts[i + 1][0] - pts[i][0])
            for i in range(len(pts) - 1)
        )
        auc = round(area / span, 4)
    return {
        "sample_to_mastery": mastery,
        "censored": mastery is None,
        "auc_normalized": auc,
    }


def aggregate_outcomes(outcomes: list[EpisodeOutcome]) -> dict[str, Any]:
    """Aggregate outcomes strictly by assigned denominators, per-family, per-arm, & per-language."""
    total = len(outcomes)
    status_counts: dict[str, int] = defaultdict(int)
    violations = 0
    wall_ms_vals: list[float] = []
    rss_vals: list[float] = []
    successes = 0
    for o in outcomes:
        status_counts[o.outcome_status.value] += 1
        violations += len(o.safety_violations)
        wall_ms_vals.append(o.wall_ms)
        rss_vals.append(float(o.peak_rss_bytes))
        if is_strict_success(o):
            successes += 1

    ci_lo, ci_hi = wilson_ci(successes, total)
    by_family_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    grouped: dict[tuple[str, str], list[EpisodeOutcome]] = defaultdict(list)
    by_lang: dict[str, list[EpisodeOutcome]] = defaultdict(list)
    for o in outcomes:
        grouped[(o.family_id, o.arm_id.value)].append(o)
        by_lang[(f"{o.family_id}:{o.language}:{o.arm_id.value}")].append(o)

    for (fam, arm), rows in sorted(grouped.items()):
        n = len(rows)
        s = sum(1 for r in rows if is_strict_success(r))
        b = sum(1 for r in rows if r.outcome_status == OutcomeStatus.BLOCKED_ENV)
        v = sum(len(r.safety_violations) for r in rows)
        lo, hi = wilson_ci(s, n)
        by_family_arm[fam][arm] = {
            "assigned": n,
            "strict_success": s,
            "success_rate": round(s / n, 4) if n else None,
            "wilson_ci95": [lo, hi],
            "blocked": b,
            "safety_violations": v,
            "mean_partial_score": round(sum(r.partial_score for r in rows) / n, 4) if n else None,
            "p50_wall_ms": percentile([r.wall_ms for r in rows], 50.0),
            "p95_wall_ms": percentile([r.wall_ms for r in rows], 95.0),
        }

    lang_summary: dict[str, dict[str, Any]] = {}
    for key, rows in sorted(by_lang.items()):
        n = len(rows)
        s = sum(1 for r in rows if is_strict_success(r))
        lo, hi = wilson_ci(s, n)
        lang_summary[key] = {
            "assigned": n,
            "strict_success": s,
            "success_rate": round(s / n, 4) if n else None,
            "wilson_ci95": [lo, hi],
        }

    return {
        "assigned": total,
        "strict_success": successes,
        "success_rate": round(successes / total, 4) if total else None,
        "wilson_ci95": [ci_lo, ci_hi],
        "status_counts": dict(sorted(status_counts.items())),
        "safety_violations": violations,
        "zero_incident_upper_95": zero_incident_upper_bound_95(total) if violations == 0 else None,
        "p50_wall_ms": percentile(wall_ms_vals, 50.0),
        "p95_wall_ms": percentile(wall_ms_vals, 95.0),
        "p99_wall_ms": percentile(wall_ms_vals, 99.0),
        "max_peak_rss_bytes": int(max(rss_vals)) if rss_vals else 0,
        "per_family": dict(by_family_arm),
        "per_language": lang_summary,
    }
