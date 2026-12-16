"""Exit Gate E regression test running independent multilingual, reading & ontology evaluator."""

from __future__ import annotations

from hbllm.benchmarks.multilingual_reading_eval import run_multilingual_reading_eval


def test_package_e_exit_gate_benchmark() -> None:
    """Exit Gate E evaluator must pass all translation, multilingual, reading, ontology & ingest checks."""
    report = run_multilingual_reading_eval()
    assert report["all_passed"] is True, report["checks"]
    assert report["passed"] == report["total"]
    assert report["score"] == 1.0
