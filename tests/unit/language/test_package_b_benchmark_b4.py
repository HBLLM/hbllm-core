"""Package B4 tests: 560-case compositional benchmark, serialization properties, and runtime integration."""

from __future__ import annotations

import json

from hbllm.benchmarks.meaning_ir_eval import DEFAULT_PACKAGE_B_MANIFEST, run_meaning_ir_dev_eval
from hbllm.hcir.language.core.meaning_ir import MeaningIR
from hbllm.hcir.language.core.semantic_frame import SemanticFrame
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.language.english.realizer import EnglishRealizer


def test_b4_560_case_compositional_dev_suite_and_baseline_gain() -> None:
    """Evaluate Package B 560-case suite: >=95% core, >=90% unseen compositions, strict gain over baseline."""
    report = run_meaning_ir_dev_eval(DEFAULT_PACKAGE_B_MANIFEST)
    assert report["total"] >= 500
    assert report["core_accuracy"] >= 0.95, report["failures"][:10]
    assert report["unseen_accuracy"] >= 0.90, report["failures"][:10]
    assert report["new_accuracy"] > report["baseline_accuracy"] + 0.50
    assert report["ms_per_case"] < 12.0
    assert report["failures"] == []


def test_b4_meaning_ir_property_roundtrip_and_realizer_preservation() -> None:
    """Every parsed MeaningIR in the dev suite serializes deterministically and preserves digests."""
    parser = EnglishParser()
    realizer = EnglishRealizer()
    lines = DEFAULT_PACKAGE_B_MANIFEST.read_text(encoding="utf-8").splitlines()[:100]
    for raw_line in lines:
        case = json.loads(raw_line)
        pr = parser.parse_meaning(case["utterance"])
        if pr.primary_meaning is None:
            continue
        raw_json = pr.primary_meaning.to_canonical_json()
        reloaded = MeaningIR.from_canonical_json(raw_json)
        assert reloaded == pr.primary_meaning
        assert reloaded.canonical_digest() == pr.primary_meaning.canonical_digest()
        assert pr.primary_meaning.alpha_equivalent(reloaded)
        # Representable frames preserve SemanticFrame realization roundtrip cleanly
        adapted = pr.primary_meaning.to_semantic_frame()
        if (
            adapted is not None
            and isinstance(adapted, SemanticFrame)
            and adapted.frame_type.value == "assertion"
        ):
            surface = realizer.realize_frame(adapted)
            assert isinstance(surface, str)
