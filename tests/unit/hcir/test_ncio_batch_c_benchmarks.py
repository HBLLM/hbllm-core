"""Targeted tests for NCIO Batch C benchmark integrity fixes."""

from __future__ import annotations

from pathlib import Path

from hbllm.benchmarks.protocol import EvaluationProtocol, TaskResult


def test_protocol_cross_seed_denominator_excludes_single_episode_tasks(tmp_path: Path) -> None:
    proto = EvaluationProtocol(reports_dir=tmp_path)
    tasks = [
        TaskResult(
            task_id="t_multi",
            family="fam_a",
            split="dev",
            steps=5,
            success_at_budget=True,
            cross_seed_transfer={"successes": [False, True, True]},
        ),
        TaskResult(
            task_id="t_single",
            family="fam_a",
            split="dev",
            steps=3,
            success_at_budget=True,
            cross_seed_transfer={"successes": [True]},
        ),
    ]
    report = proto.compute_report(split="dev", tasks=tasks, suite_name="unit_test")
    assert report.cross_seed_transfer["n_transfer_episodes"] == 2
    assert report.cross_seed_transfer["transfer_solve_rate"] == 1.0
    assert report.cross_seed_transfer["family_solve_rates"]["fam_a"] == 1.0
