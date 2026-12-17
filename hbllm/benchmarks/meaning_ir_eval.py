"""Synthetic Package B MeaningIR & Compositional Dev/Regression Evaluator (560 Cases).

Note (FINAL-04 methodology clarification):
    - ``language_licc_b_dev_v1.jsonl`` is a synthetic deterministic dev/regression suite,
      not an external unseen benchmark.
    - The baseline figure compares ``parser._parse_with_span_audit`` on the current tree
      rather than an execution of historical commit ``9d347b6b``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hbllm.hcir.language.core.meaning_ir import (
    ComparisonSpec,
    CompoundClause,
    ConditionalClause,
    PropositionIR,
    QuestionSpec,
    QuotationAttribution,
)
from hbllm.hcir.language.english.parser import EnglishParser

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE_B_MANIFEST = _REPO_ROOT / "benchmarks" / "suites" / "language_licc_b_dev_v1.jsonl"


def _root_type_name(node: Any) -> str:
    if isinstance(node, PropositionIR):
        return "proposition"
    if isinstance(node, ConditionalClause):
        return "conditional"
    if isinstance(node, QuotationAttribution):
        return "quotation"
    if isinstance(node, CompoundClause):
        return "compound"
    if isinstance(node, QuestionSpec):
        return "question"
    if isinstance(node, ComparisonSpec):
        return "comparison"
    return type(node).__name__.lower()


def run_meaning_ir_dev_eval(
    manifest_path: Path | str = DEFAULT_PACKAGE_B_MANIFEST,
) -> dict[str, Any]:
    """Evaluate EnglishParser.parse_meaning vs legacy baseline across 500+ compositional cases."""
    mpath = Path(manifest_path)
    raw_bytes = mpath.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    cases = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]

    parser = EnglishParser()
    cat_tot: dict[str, int] = defaultdict(int)
    cat_new_ok: dict[str, int] = defaultdict(int)
    cat_base_ok: dict[str, int] = defaultdict(int)
    status_confusion: dict[str, int] = defaultdict(int)
    failures: list[dict[str, Any]] = []

    core_total = 0
    core_ok = 0
    unseen_total = 0
    unseen_ok = 0
    t_start = time.monotonic()
    parse_elapsed_ms = 0.0

    for case in cases:
        cid = str(case["id"])
        cat = str(case["category"])
        utt = str(case["utterance"])
        exp_status = str(case["expected_status"])
        exp_act = case.get("expected_act")
        exp_root = case.get("expected_root_type")
        exp_pol = case.get("expected_polarity")
        exp_exec = case.get("expected_executable")
        is_unseen = bool(case.get("is_unseen_composition", False))

        cat_tot[cat] += 1
        if is_unseen:
            unseen_total += 1
        else:
            core_total += 1

        # 1. Legacy single-frame baseline check
        base_frame, consumed, content_len, _ = parser._parse_with_span_audit(utt)
        base_passed = False
        if exp_status == "complete":
            base_passed = (
                not base_frame.is_error
                and consumed == content_len
                and exp_root in ("proposition", "question")
                and exp_act in ("assert", "query")
                and not case.get("requires_quantifier", False)
            )

        if base_passed:
            cat_base_ok[cat] += 1

        # 2. New Work Package B MeaningIR ParseResult
        t_parse = time.monotonic()
        pr = parser.parse_meaning(utt)
        parse_elapsed_ms += (time.monotonic() - t_parse) * 1000.0
        ok = pr.status.value == exp_status
        reason = "" if ok else f"status:{pr.status.value}!={exp_status}"

        if ok and pr.primary_meaning is not None:
            mir = pr.primary_meaning
            if exp_act is not None and mir.illocutionary_act.value != exp_act:
                ok = False
                reason = f"act:{mir.illocutionary_act.value}!={exp_act}"
            if ok and exp_root is not None and _root_type_name(mir.root) != exp_root:
                ok = False
                reason = f"root:{_root_type_name(mir.root)}!={exp_root}"
            if ok and exp_pol is not None and mir.polarity != bool(exp_pol):
                ok = False
                reason = f"polarity:{mir.polarity}!={exp_pol}"
            if ok and exp_exec is not None and pr.is_executable != bool(exp_exec):
                ok = False
                reason = f"executable:{pr.is_executable}!={exp_exec}"
            if ok and case.get("requires_lossy_frame") and mir.to_semantic_frame() is not None:
                ok = False
                reason = "expected_lossy_semantic_frame_rejection"
            if ok and case.get("requires_unconsumed_spans") and not pr.unconsumed_spans:
                ok = False
                reason = "expected_unconsumed_spans"
            if (
                ok
                and case.get("min_alternatives")
                and len(pr.alternatives) < int(case["min_alternatives"])
            ):
                ok = False
                reason = f"alternatives:{len(pr.alternatives)}<{case['min_alternatives']}"

        status_confusion[f"{exp_status}->{pr.status.value}"] += 1
        if ok:
            cat_new_ok[cat] += 1
            if is_unseen:
                unseen_ok += 1
            else:
                core_ok += 1
        else:
            failures.append({"id": cid, "category": cat, "utterance": utt, "reason": reason})

    elapsed_ms = (time.monotonic() - t_start) * 1000.0
    total = len(cases)
    new_passed = sum(cat_new_ok.values())
    base_passed_total = sum(cat_base_ok.values())
    return {
        "split": "language_licc_b_dev_v1",
        "suite_role": "synthetic_regression_and_dev_coverage",
        "is_independent_unseen_eval": False,
        "unseen_label_note": "Reclassified under FINAL-04 as synthetic compositional regression subset (not held-out unseen external eval).",
        "baseline_comparison_note": "Runs legacy _parse_with_span_audit on current code; historical 9d347b6b metrics recorded separately.",
        "manifest_sha256": manifest_sha,
        "total": total,
        "new_passed": new_passed,
        "new_accuracy": round(new_passed / max(1, total), 4),
        "baseline_passed": base_passed_total,
        "baseline_accuracy": round(base_passed_total / max(1, total), 4),
        "core_total": core_total,
        "core_passed": core_ok,
        "core_accuracy": round(core_ok / max(1, core_total), 4),
        "unseen_total": unseen_total,
        "unseen_passed": unseen_ok,
        "unseen_accuracy": round(unseen_ok / max(1, unseen_total), 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "parse_elapsed_ms": round(parse_elapsed_ms, 2),
        "ms_per_case": round(parse_elapsed_ms / max(1, total), 4),
        "category_scores": {
            cat: {
                "total": n,
                "baseline": round(cat_base_ok[cat] / max(1, n), 4),
                "new": round(cat_new_ok[cat] / max(1, n), 4),
            }
            for cat, n in sorted(cat_tot.items())
        },
        "status_confusion": dict(sorted(status_confusion.items())),
        "failures": failures,
    }
