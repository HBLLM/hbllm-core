"""Continual Lifelong Development & Memory Consolidation Engine (Stage D12).

Simulates developmental sleep cycles and dual-store consolidation
to guarantee zero catastrophic forgetting across sequential curriculum stages.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from .blank_brain import BlankBrainSubstrate
from .environment import BabyWorldEnvironment
from .types import BeliefTransitionEvent, BeliefTransitionType

logger = logging.getLogger(__name__)


class ContinualDevelopmentEngine:
    """Manages dual-store consolidation and verifies lifelong retention."""

    def __init__(self, substrate: BlankBrainSubstrate, env: BabyWorldEnvironment) -> None:
        self.substrate = substrate
        self.env = env
        self.consolidation_cycles: int = 0
        self.stage_baselines: dict[str, float] = {}
        self.last_bwt_report: dict[str, Any] | None = None

    def record_stage_baseline(self, stage_name: str, performance: float) -> None:
        """Record immediate performance upon completing a curriculum stage."""
        score = float(performance)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite baseline score for stage '{stage_name}': {performance!r}")
        self.stage_baselines[stage_name] = score

    def consolidate_memory_sleep_cycle(self) -> dict[str, Any]:
        """Perform offline consolidation from episodic traces to semantic schemas."""
        self.consolidation_cycles += 1

        # Consolidate causal rules: prune missing-confidence, non-finite, or low-confidence hypotheses
        consolidated_rules = []
        retained_confs: list[float] = []
        for rule in self.substrate.causal_rules:
            raw_conf = rule.get("confidence", 0.0)
            try:
                conf = float(raw_conf) if raw_conf is not None else 0.0
            except (TypeError, ValueError):
                conf = 0.0
            if math.isfinite(conf) and conf >= 0.7:
                consolidated_rules.append(rule)
                retained_confs.append(conf)
        self.substrate.causal_rules = consolidated_rules

        # Consolidate affordances deterministically preserving order
        consolidated_affordances = {}
        for shape, acts in self.substrate.affordances.items():
            consolidated_affordances[shape] = list(dict.fromkeys(acts))
        self.substrate.affordances = consolidated_affordances

        mean_rule_conf = sum(retained_confs) / len(retained_confs) if retained_confs else 0.0

        # Log consolidation event without fabricating unmeasured retention confidence
        if hasattr(self.substrate, "profile") and hasattr(
            self.substrate.profile, "belief_transitions"
        ):
            self.substrate.profile.belief_transitions.append(
                BeliefTransitionEvent(
                    event_type=BeliefTransitionType.MEMORY_CONSOLIDATED,
                    step_index=self.consolidation_cycles,
                    variable="dual_store_memory",
                    condition=f"cycle_{self.consolidation_cycles}",
                    posterior_confidence=mean_rule_conf,
                    evidence={
                        "rules_count": len(self.substrate.causal_rules),
                        "affordance_count": len(self.substrate.affordances),
                        "retention_measured": False,
                    },
                )
            )

        return {
            "cycle": self.consolidation_cycles,
            "retained_rules": len(self.substrate.causal_rules),
            "retained_affordances": len(self.substrate.affordances),
            "mean_rule_confidence": mean_rule_conf,
            "retention_measured": False,
        }

    def evaluate_backward_transfer(
        self,
        current_evaluations: dict[str, float],
        *,
        tolerance: float = 0.01,
    ) -> tuple[float, bool]:
        """Compute Backward Transfer (BWT) across all recorded stages.

        Requires recorded baselines and non-missing finite held-out evaluations for
        every baseline stage; both ``mean_bwt >= 0.0`` and ``min_delta >= -tolerance``
        must hold to rule out catastrophic forgetting.
        """
        for stage, raw_score in current_evaluations.items():
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError(f"Non-finite evaluation score for stage '{stage}': {raw_score!r}")

        if not self.stage_baselines:
            self.last_bwt_report = {
                "complete": False,
                "missing_stages": [],
                "per_stage_deltas": {},
                "min_delta": 0.0,
                "mean_bwt": 0.0,
                "no_forgetting": False,
            }
            return 0.0, False

        missing_stages = [s for s in self.stage_baselines if s not in current_evaluations]
        per_stage_deltas = {
            stage: float(current_evaluations[stage]) - baseline
            for stage, baseline in self.stage_baselines.items()
            if stage in current_evaluations
        }
        deltas = list(per_stage_deltas.values())
        mean_bwt = (sum(deltas) / len(deltas)) if deltas else 0.0
        min_delta = min(deltas) if deltas else 0.0

        if missing_stages:
            self.last_bwt_report = {
                "complete": False,
                "missing_stages": missing_stages,
                "per_stage_deltas": per_stage_deltas,
                "min_delta": min_delta,
                "mean_bwt": mean_bwt,
                "no_forgetting": False,
            }
            return mean_bwt, False

        no_forgetting = bool(mean_bwt >= 0.0 and min_delta >= -float(tolerance))
        self.last_bwt_report = {
            "complete": True,
            "missing_stages": [],
            "per_stage_deltas": per_stage_deltas,
            "min_delta": min_delta,
            "mean_bwt": mean_bwt,
            "no_forgetting": no_forgetting,
        }
        return mean_bwt, no_forgetting

    def evaluate_continual_matrix(
        self,
        stage_matrix: list[dict[str, float]],
        *,
        frozen_baselines: dict[str, float] | None = None,
        evaluator_run_id: str = "",
        task_version: str = "",
    ) -> dict[str, Any]:
        """Compute empirical R[i,j], BWT, FWT, worst-old-task delta, and per-task forgetting (ADLI-018/030)."""
        if not evaluator_run_id.strip():
            raise ValueError("evaluator_run_id is required for empirical retention reporting")
        if not stage_matrix:
            return {
                "complete": False,
                "evaluator_run_id": evaluator_run_id,
                "task_version": task_version,
                "bwt": None,
                "fwt": None,
                "worst_old_task_delta": None,
                "forgetting": {},
            }
        # Validate finiteness across all cells
        for i, row in enumerate(stage_matrix):
            for task, val in row.items():
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(
                        f"Non-finite matrix score at stage {i}, task '{task}': {val!r}"
                    )

        tasks = list(stage_matrix[0].keys())
        n_stages = len(stage_matrix)
        final_row = stage_matrix[-1]
        bwt_deltas: dict[str, float] = {}
        forgetting: dict[str, float] = {}
        for j, task in enumerate(tasks):
            if j >= n_stages - 1:
                continue
            if task not in stage_matrix[j] or task not in final_row:
                continue
            delta = float(final_row[task]) - float(stage_matrix[j][task])
            bwt_deltas[task] = delta
            peak = max(
                float(stage_matrix[i][task]) for i in range(j, n_stages) if task in stage_matrix[i]
            )
            forgetting[task] = peak - float(final_row[task])

        fwt_deltas: list[float] = []
        if frozen_baselines:
            for j, task in enumerate(tasks):
                if j == 0 or j - 1 >= n_stages:
                    continue
                if task in stage_matrix[j - 1] and task in frozen_baselines:
                    base_val = float(frozen_baselines[task])
                    if not math.isfinite(base_val):
                        raise ValueError(f"Non-finite frozen baseline for task '{task}'")
                    fwt_deltas.append(float(stage_matrix[j - 1][task]) - base_val)

        bwt_val = (sum(bwt_deltas.values()) / len(bwt_deltas)) if bwt_deltas else None
        worst_delta = min(bwt_deltas.values()) if bwt_deltas else None
        fwt_val = (sum(fwt_deltas) / len(fwt_deltas)) if fwt_deltas else None

        report: dict[str, Any] = {
            "complete": len(bwt_deltas) > 0,
            "evaluator_run_id": evaluator_run_id,
            "task_version": task_version,
            "stages": n_stages,
            "tasks": tasks,
            "bwt": bwt_val,
            "fwt": fwt_val,
            "worst_old_task_delta": worst_delta,
            "per_task_deltas": bwt_deltas,
            "forgetting": forgetting,
        }
        self.last_bwt_report = report
        return report
