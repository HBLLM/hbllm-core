"""Work Package C4 Exit Gate tests: longitudinal learning & 50-turn dialogue suite."""

from __future__ import annotations

from pathlib import Path

from hbllm.benchmarks.dialogue_learning_eval import run_dialogue_learning_eval


def test_c4_exit_gate_longitudinal_and_multi_turn_eval(tmp_path: Path) -> None:
    """Exit Gate C: all 50-turn, lexical revision, poison immunity, transfer & trust checks pass."""
    report = run_dialogue_learning_eval(tmp_path)
    assert report["total"] >= 12
    assert report["failures"] == [], report["failures"]
    assert report["overall_accuracy"] == 1.0
    assert report["backward_transfer_retention"] == 1.0
    assert report["sample_efficiency_examples"] <= 3
