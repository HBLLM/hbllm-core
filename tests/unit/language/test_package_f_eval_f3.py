from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hbllm.benchmarks.language_suite_f import (
    CATEGORY_QUOTAS,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SUITE_PATH,
    BlindRaterScore,
    adjudicate_blind_ratings,
    cohens_kappa,
    generate_licc_f_2000_suite,
    paired_bootstrap_ci,
    run_licc_f_eval,
)


def test_licc_f_2000_suite_manifest_and_full_native_eval(tmp_path: Path) -> None:
    """Exit Gate F: Frozen 2,000-case suite passes native-only check with 0 LLM calls & 0 security errors."""
    manifest = generate_licc_f_2000_suite(DEFAULT_SUITE_PATH, DEFAULT_MANIFEST_PATH)
    assert manifest["total_cases"] == 2000
    assert manifest["category_counts"] == dict(sorted(CATEGORY_QUOTAS.items()))
    assert set(manifest["promoted_languages"]) == {"en", "si", "ta"}
    assert "de" in manifest["experimental_languages"]
    assert "fr" in manifest["experimental_languages"]

    report = run_licc_f_eval(DEFAULT_SUITE_PATH, strict_native=True, include_scaling=True)
    assert report["total"] == 2000
    assert report["external_llm_calls"] == 0
    assert report["passed"] == 2000, f"Unexpected failures: {report['failures']}"
    assert report["accuracy"] == 1.0
    assert report["paired_bootstrap_vs_baseline"]["mean_delta"] > 0.5
    assert report["paired_bootstrap_vs_baseline"]["ci_low"] > 0.5
    assert all(v == 0 for v in report["security_gates"].values())
    assert report["scaling_profile"]["all_parity_ok"] is True
    assert report["human_panel_status"] == "awaiting_independent_human_raters"


def test_licc_f_blind_rater_kappa_and_cli_language_eval(tmp_path: Path) -> None:
    """Exit Gate F: Blinded dual-rater kappa adjudication & `hbllm bench language-eval` CLI."""
    kappa = cohens_kappa([5, 4, 5, 3, 4], [5, 4, 5, 3, 4])
    assert kappa == 1.0

    scores = [
        BlindRaterScore("it_1", "r1", 5, 5, 5, 5),
        BlindRaterScore("it_1", "r2", 5, 4, 5, 5),
        BlindRaterScore("it_2", "r1", 4, 4, 2, 4),
        BlindRaterScore("it_2", "r2", 4, 4, 5, 4),  # >=2 disagreement triggers adjudication
    ]
    adj = adjudicate_blind_ratings(scores)
    assert adj["items_scored"] == 2
    assert adj["adjudication_required_ids"] == ["it_2"]
    assert adj["overall_mean"] >= 4.0

    boot = paired_bootstrap_ci([1, 1, 1, 1, 0] * 20, [0, 0, 1, 0, 0] * 20)
    assert boot["mean_delta"] > 0.4

    out_json = tmp_path / "cli_lang_eval.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hbllm",
            "bench",
            "language-eval",
            "--limit",
            "45",
            "--no-scaling",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total"] == 45
    assert payload["external_llm_calls"] == 0
