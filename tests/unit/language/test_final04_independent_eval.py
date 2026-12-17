"""FINAL-04: Genuine independent release evaluation, negative controls, scaling, and methodology separation."""

from __future__ import annotations

from hbllm.benchmarks.final_release_eval import (
    DEFAULT_FINAL_EVAL_PATH,
    run_final_release_eval,
    write_final_eval_manifest,
)
from hbllm.benchmarks.meaning_ir_eval import DEFAULT_PACKAGE_B_MANIFEST, run_meaning_ir_dev_eval


def test_final04_synthetic_regression_labels_corrected() -> None:
    """Package B suite must explicitly declare its synthetic regression role without false unseen claims."""
    b_rep = run_meaning_ir_dev_eval(DEFAULT_PACKAGE_B_MANIFEST)
    assert b_rep["suite_role"] == "synthetic_regression_and_dev_coverage"
    assert b_rep["is_independent_unseen_eval"] is False
    assert "9d347b6b" in b_rep["baseline_comparison_note"]


def test_final04_genuine_independent_eval_and_mutation_controls() -> None:
    """Run real-API FINAL-04 certification, negative mutation rejection, network canary, and scaling."""
    write_final_eval_manifest(DEFAULT_FINAL_EVAL_PATH)
    rep = run_final_release_eval(
        DEFAULT_FINAL_EVAL_PATH,
        include_historical_baseline=False,
        include_scaling=True,
    )
    assert rep["split"] == "licc_final_release_certification_v1"
    assert rep["external_llm_calls"] == 0
    assert rep["network_canary_triggered"] is False
    assert rep["overall_accuracy"] == 1.0, rep["failures"]
    assert rep["tracks"]["negative_mutation_controls"]["detection_rate"] == 1.0
    assert rep["experimental_languages"] == {
        "de": "experimental_not_promoted",
        "fr": "experimental_not_promoted",
    }
    assert rep["human_panel_status"] == "awaiting_independent_human_raters"
    assert len(rep["e2e_scaling_profile"]["tiers"]) == 3
