from __future__ import annotations

import random
import time

import hbllm_concept_extract

from hbllm.hcir.graph import CognitiveGraph, ConstructionNode, HCIRNodeType, NodeLifecycle
from hbllm.hcir.language.core.discourse import DiscourseSegmenter
from hbllm.hcir.language.core.normalizer import BaseOrthographicNormalizer, damerau_levenshtein
from hbllm.hcir.language.core.pragmatic_dialogue import (
    MatchBudget,
    PragmaticDialogueEngine,
    _call_rust_match_bounded,
    _py_match_construction_templates_bounded,
)
from hbllm.hcir.types import Provenance, Scope, SecurityLevel


def test_licc030_adversarial_ambiguous_templates_and_duplicate_slots_parity() -> None:
    """LICC-030: Adversarial near-miss optional templates stay O(P*T^2) & duplicate slots reject."""
    adv_tpl = "{s0?} {s1?} {s2?} {s3?} {s4?} {s5?} {s6?} anchor_end"
    long_utt = " ".join(f"tok{i}" for i in range(24))
    templates = [("adv", adv_tpl, [], 0.9)]

    t0 = time.perf_counter()
    rust_res, rust_stats = _call_rust_match_bounded(long_utt, templates, 0.55)
    rust_ms = (time.perf_counter() - t0) * 1000.0
    py_res, py_stats = _py_match_construction_templates_bounded(long_utt, templates, 0.55)

    assert rust_res == py_res == []
    assert not rust_stats.budget_exceeded and not py_stats.budget_exceeded
    assert rust_stats.steps_used == py_stats.steps_used < 3_000
    assert rust_ms < 250.0

    # Duplicate slot names must be rejected deterministically in both Rust and Python
    dup_tpls = [("dup", "open {x} and {x}", [], 0.9)]
    r_dup, r_dup_st = _call_rust_match_bounded("open door and window", dup_tpls, 0.55)
    p_dup, p_dup_st = _py_match_construction_templates_bounded(
        "open door and window", dup_tpls, 0.55
    )
    assert r_dup == p_dup == []
    assert r_dup_st.rejected_duplicate_slot_templates == 1
    assert p_dup_st.rejected_duplicate_slot_templates == 1


def test_licc030_input_token_template_step_budgets_and_no_retry() -> None:
    """LICC-030: Byte, token, template-count, and step budgets abort deterministically without retry."""
    huge_unicode = ("ආයුබෝවන් " * 3_000).strip()  # > 32KB UTF-8
    tpls = [("c1", "hello {name}", ["hello"], 0.9)]

    r_res, r_st = _call_rust_match_bounded(huge_unicode, tpls, 0.55)
    p_res, p_st = _py_match_construction_templates_bounded(huge_unicode, tpls, 0.55)
    assert r_res == p_res == []
    assert r_st.budget_exceeded and p_st.budget_exceeded
    assert r_st.reason.startswith("input_bytes_exceeded:")
    assert p_st.reason.startswith("input_bytes_exceeded:")

    # Token count budget (> max_tokens)
    tight_budget = MatchBudget(max_tokens=8, max_templates=5, max_steps=64)
    many_toks = " ".join(f"w{i}" for i in range(20))
    r_tok, r_tok_st = _call_rust_match_bounded(many_toks, tpls, 0.55, tight_budget)
    p_tok, p_tok_st = _py_match_construction_templates_bounded(many_toks, tpls, 0.55, tight_budget)
    assert r_tok == p_tok == []
    assert r_tok_st.truncated_tokens and p_tok_st.truncated_tokens

    # Wide template list budget
    wide_tpls = [(f"c_{i}", f"k_{i} {{val}}", [], 0.7) for i in range(25)]
    r_w, r_w_st = _call_rust_match_bounded("k_1 target", wide_tpls, 0.55, tight_budget)
    p_w, p_w_st = _py_match_construction_templates_bounded(
        "k_1 target", wide_tpls, 0.55, tight_budget
    )
    assert r_w == p_w
    assert r_w_st.templates_evaluated == p_w_st.templates_evaluated == 5
    assert r_w_st.truncated_templates == p_w_st.truncated_templates == 20


def test_licc030_differential_fuzz_rust_vs_python_parity() -> None:
    """LICC-030: Randomized differential property tests across Unicode, slots, triggers & tie-breaks."""
    rng = random.Random(20261217)
    vocab = ["alpha", "beta", "gamma", "කළු", "நீலம்", "delta", "epsilon", "theta"]
    for _ in range(80):
        utt = " ".join(rng.choices(vocab, k=rng.randint(1, 10)))
        tpls: list[tuple[str, str, list[str], float]] = []
        for idx in range(rng.randint(1, 12)):
            mode = rng.choice(["exact", "slot", "opt", "trig", "dup"])
            w1, w2 = rng.sample(vocab, 2)
            if mode == "exact":
                syn = f"{w1} {w2}"
            elif mode == "slot":
                syn = f"{w1} {{a}}"
            elif mode == "opt":
                syn = f"{w1} {{a?}} {w2}"
            elif mode == "dup":
                syn = f"{w1} {{a}} {{a}}"
            else:
                syn = ""
            trigs = [" ".join(rng.choices(vocab, k=rng.randint(1, 3))) for _ in range(2)]
            tpls.append((f"cxn_{idx:02d}", syn, trigs, round(rng.uniform(0.1, 1.0), 3)))

        r_out, r_st = _call_rust_match_bounded(utt, tpls, 0.55)
        p_out, p_st = _py_match_construction_templates_bounded(utt, tpls, 0.55)
        assert len(r_out) == len(p_out)
        for (rcid, rsc, rex, rbd), (pcid, psc, pex, pbd) in zip(r_out, p_out):
            assert rcid == pcid
            assert rex == pex
            assert abs(rsc - psc) < 1e-9
            assert rbd == pbd
        assert r_st.rejected_duplicate_slot_templates == p_st.rejected_duplicate_slot_templates
        assert r_st.templates_evaluated == p_st.templates_evaluated

    assert hasattr(hbllm_concept_extract, "match_construction_templates_bounded")


def test_licc030_revision_index_cache_and_discourse_normalizer_bounds() -> None:
    """LICC-030: Scoped revision cache avoids repeated full scans; discourse/normalizer bounded."""
    graph = CognitiveGraph()
    for i in range(12):
        graph.add_node(
            ConstructionNode(
                id=f"cxn_{i}",
                intent_type="converse",
                language="en",
                syntactic_template=f"greet_{i} {{name}}",
                trigger_tokens=[f"greet_{i}"],
                semantic_mapping={"pragmatic_act": f"act_{i}", "response_templates": ["hi {name}"]},
                lifecycle=NodeLifecycle.ACTIVE,
                scope=Scope(tenant_id="t1", security_level=SecurityLevel.SYSTEM),
                provenance=Provenance(created_by="core_seed"),
            )
        )
    eng = PragmaticDialogueEngine(graph=graph)
    first = eng._collect_converse_constructions(language="en", tenant_id="t1")
    second = eng._collect_converse_constructions(language="en", tenant_id="t1")
    assert len(first) == 12 and len(second) == 12
    assert ("en", "t1") in eng._cxn_index_cache

    # Mutating graph bumps _revision and invalidates cache cleanly
    graph.add_node(
        ConstructionNode(
            id="cxn_extra",
            intent_type="converse",
            language="en",
            syntactic_template="greet_extra {name}",
            trigger_tokens=["greet_extra"],
            semantic_mapping={"pragmatic_act": "act_extra", "response_templates": ["yo {name}"]},
            lifecycle=NodeLifecycle.ACTIVE,
            scope=Scope(tenant_id="t1", security_level=SecurityLevel.SYSTEM),
            provenance=Provenance(created_by="core_seed"),
        )
    )
    third = eng._collect_converse_constructions(language="en", tenant_id="t1")
    assert len(third) == 13
    assert any(n.node_type == HCIRNodeType.CONSTRUCTION and n.id == "cxn_extra" for n in third)

    # Oversized discourse text and edit-distance strings finish fast and stay bounded
    huge_prose = "Alpha causes beta. " * 20_000
    segs = DiscourseSegmenter.segment(huge_prose)
    assert 1 <= len(segs) <= DiscourseSegmenter.MAX_SEGMENTS

    long_a = "x" * 2048
    long_b = "x" * 2047 + "y"
    assert damerau_levenshtein(long_a, long_b, max_dist=2) == 3

    norm = BaseOrthographicNormalizer()
    norm._index.add_word("a" * 200, 0)
    assert len(norm._index.exact) == 0
