"""Exit Gate D regression test running independent LICC-024 & LICC-025 evaluator."""

from __future__ import annotations

from hbllm.benchmarks.response_generation_eval import run_response_generation_eval


def test_package_d_exit_gate_benchmark() -> None:
    """Exit Gate D evaluator must pass all retrieval calibration and generation checks."""
    report = run_response_generation_eval()
    assert report["all_passed"] is True, report["checks"]
    assert report["passed"] == report["total"]
    assert report["score"] == 1.0
    assert report["retrieval_metrics"]["supported_recall@5"] == 1.0
    assert report["retrieval_metrics"]["distractor_abstention"] == 1.0
    assert report["generation_metrics"]["json_valid"] is True
