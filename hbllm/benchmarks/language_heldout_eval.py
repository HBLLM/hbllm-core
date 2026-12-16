"""Hermetic Held-Out Pure-HCIR Language Evaluation Runner (M-6)."""

from __future__ import annotations

import hashlib
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from hbllm.benchmarks.semantic_eval import SemanticRubricEvaluator
from hbllm.hcir.graph import ConceptNode, HCIREdge, HCIREdgeType
from hbllm.hcir.language.ontology_bootstrap import OntologyBootstrapper
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore, StoredLexicalEntry
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "suites" / "language_heldout.yaml"
)


def _seed_heldout_ontology(db_path: Path) -> None:
    """Seed an isolated lexical ontology store matching the held-out vocabulary."""
    store = LexicalOntologyStore(db_path)
    try:
        OntologyBootstrapper().ingest_core_ontology(None, ontology_store=store)
        entries = [
            StoredLexicalEntry(
                lemma="prism",
                pos="noun",
                language="en",
                definition="A transparent optical glass instrument that refracts white light into a spectrum.",
                hypernyms=("instrument", "device"),
                domain="optics",
                frequency=420,
            ),
            StoredLexicalEntry(
                lemma="compass",
                pos="noun",
                language="en",
                definition="A magnetic navigation instrument used to determine cardinal direction.",
                hypernyms=("instrument", "device"),
                domain="navigation",
                frequency=510,
            ),
            StoredLexicalEntry(
                lemma="turbine",
                pos="noun",
                language="en",
                definition="A rotary engine that extracts mechanical energy from flowing fluid or steam.",
                hypernyms=("engine", "machine"),
                domain="engineering",
                frequency=440,
            ),
            StoredLexicalEntry(
                lemma="glacier",
                pos="noun",
                language="en",
                definition="A persistent slow-moving mass of dense frozen ice on land.",
                hypernyms=("formation", "ice"),
                domain="earth",
                frequency=400,
            ),
            StoredLexicalEntry(
                lemma="torque",
                pos="noun",
                language="en",
                definition="A rotational mechanical force produced by an energized rotor.",
                hypernyms=("force",),
                domain="physics",
                frequency=480,
            ),
            StoredLexicalEntry(
                lemma="rotor",
                pos="noun",
                language="en",
                definition="The rotating component of an electrical machine driven by applied voltage.",
                hypernyms=("component",),
                domain="engineering",
                frequency=410,
            ),
            StoredLexicalEntry(
                lemma="voltage",
                pos="noun",
                language="en",
                definition="An electrical potential difference that drives current across a circuit.",
                hypernyms=("potential", "quantity"),
                domain="physics",
                frequency=560,
            ),
            StoredLexicalEntry(
                lemma="ecosystem",
                pos="noun",
                language="en",
                definition="A biological community of interacting organisms sustained by biodiversity.",
                hypernyms=("system",),
                domain="ecology",
                frequency=470,
            ),
            StoredLexicalEntry(
                lemma="biodiversity",
                pos="noun",
                language="en",
                definition="The variety of living species within a habitat supported by pollination.",
                hypernyms=("variety", "property"),
                domain="ecology",
                frequency=430,
            ),
            StoredLexicalEntry(
                lemma="pollination",
                pos="noun",
                language="en",
                definition="The ecological transfer of pollen enabling plant reproduction.",
                hypernyms=("process",),
                domain="ecology",
                frequency=390,
            ),
        ]
        store.upsert_many(entries, source="language_heldout_eval")
        for unknown in ("xenolith", "magnetar", "quasarite", "chronoton"):
            store._conn.execute("DELETE FROM lexical_entries WHERE lemma = ?", (unknown,))
            store._conn.execute(
                "DELETE FROM hypernym_edges WHERE child = ? OR parent = ?", (unknown, unknown)
            )
        store._conn.commit()
        store._lookup_cache.clear()
        store._hypernyms_cache.clear()
        store._is_a_cache.clear()
    finally:
        store.close()


def _seed_heldout_graph_chains(system: Any) -> None:
    p_graph = system.tiered_workspace.persistent.graph
    for cid, label in (
        ("lo_voltage", "voltage"),
        ("lo_rotor", "rotor"),
        ("lo_torque", "torque"),
        ("lo_ecosystem", "ecosystem"),
        ("lo_biodiversity", "biodiversity"),
        ("lo_pollination", "pollination"),
    ):
        p_graph.add_node(ConceptNode(id=cid, label=label))
    p_graph.add_edge(
        HCIREdge(
            id="lo_causes_1",
            edge_type=HCIREdgeType.CAUSES,
            sources=["lo_voltage"],
            targets=["lo_rotor"],
        )
    )
    p_graph.add_edge(
        HCIREdge(
            id="lo_causes_2",
            edge_type=HCIREdgeType.CAUSES,
            sources=["lo_rotor"],
            targets=["lo_torque"],
        )
    )
    p_graph.add_edge(
        HCIREdge(
            id="lo_req_1",
            edge_type=HCIREdgeType.REQUIRES,
            sources=["lo_ecosystem"],
            targets=["lo_biodiversity"],
        )
    )
    p_graph.add_edge(
        HCIREdge(
            id="lo_req_2",
            edge_type=HCIREdgeType.REQUIRES,
            sources=["lo_biodiversity"],
            targets=["lo_pollination"],
        )
    )


_ABSTENTION_MARKERS = (
    "do not have sufficient",
    "do not have enough",
    "do not have any stored memories",
    "not have enough evidence",
    "insufficient",
    "cannot determine",
    "i do not know",
    "i don't know",
    "unable to verify",
)
_NEGATION_MARKERS = (
    " is not ",
    " are not ",
    " does not ",
    " do not ",
    " not on ",
    " not in ",
    " not under ",
    " not above ",
    " not near ",
)


def _evaluate_case_response(
    case: dict[str, Any],
    res: Any,
    *,
    system: Any | None = None,
    ontology_store: Any | None = None,
    pre_state: Any | None = None,
    pre_node_count: int | None = None,
) -> tuple[bool, str]:
    """Verify semantic, epistemic, ordering, script, and state-delta correctness."""
    resp = (getattr(res, "response_text", "") or "").strip()
    expect_success = bool(case.get("expect_success", True))
    actual_success = bool(getattr(res, "is_success", False))
    evaluator = SemanticRubricEvaluator()

    if not expect_success:
        if actual_success:
            return False, "unexpected_success_on_refusal"
        state_ok, state_reason = evaluator.verify_state_assertions(
            case, system, pre_state=pre_state, pre_node_count=pre_node_count
        )
        if not state_ok:
            return False, state_reason
        return True, ""

    if not actual_success or not resp:
        return False, "unsuccessful_or_empty_response"

    low = f" {resp.lower()} "
    expect_subs = [str(s) for s in (case.get("expect_substrings") or ())]
    expect_all = [str(s) for s in (case.get("expect_all_substrings") or ())]
    forbid_subs = [
        str(s) for s in (case.get("forbid_substrings") or case.get("forbidden_substrings") or ())
    ]
    expect_ordered_pairs = list(case.get("expect_ordered_pairs") or ())
    expect_min_matches = case.get("expect_min_matches")
    expect_known = case.get("expect_known")
    expect_contradiction = case.get("expect_contradiction")
    allow_negation = bool(case.get("allow_negation", False))

    for forbidden in forbid_subs:
        if forbidden.lower() in resp.lower():
            return False, f"forbidden_substring:{forbidden}"

    for required in expect_all:
        if required.lower() not in resp.lower():
            return False, f"missing_required_substring:{required}"

    if expect_subs:
        hit_count = sum(1 for sub in expect_subs if sub.lower() in resp.lower())
        needed = int(expect_min_matches) if expect_min_matches is not None else 1
        if hit_count < needed:
            return False, "missing_expected_substring"

    for pair in expect_ordered_pairs:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            first, second = str(pair[0]).lower(), str(pair[1]).lower()
            pos_a = resp.lower().find(first)
            pos_b = resp.lower().find(second)
            if pos_a < 0 or pos_b < 0 or pos_a >= pos_b:
                return False, f"ordered_pair_mismatch:{first}->{second}"

    expects_abstention = (
        bool(case.get("expect_abstention", False))
        or expect_known is False
        or any(
            marker in s.lower()
            for s in (*expect_subs, *expect_all)
            for marker in ("do not", "don't", "not have", "insufficient", "unknown")
        )
    )
    if not expects_abstention and any(marker in resp.lower() for marker in _ABSTENTION_MARKERS):
        return False, "unexpected_abstention"
    if expects_abstention and not any(marker in resp.lower() for marker in _ABSTENTION_MARKERS):
        return False, "missing_abstention_marker"

    if (
        not allow_negation
        and not expects_abstention
        and expect_known is not False
        and expect_contradiction is not True
        and not any("not" in s.lower() for s in (*expect_subs, *expect_all))
    ):
        if any(neg in low for neg in _NEGATION_MARKERS):
            return False, "unexpected_negation"

    if (
        expect_contradiction is True
        or "contradiction" in [s.lower() for s in (*expect_subs, *expect_all)]
    ) and ("contradict" not in resp.lower() and "conflict" not in resp.lower()):
        return False, "missing_contradiction_signal"

    if expect_known is not None:
        ep = getattr(res, "epistemic_state", None)
        if ep is None or bool(getattr(ep, "is_known", None)) != bool(expect_known):
            return False, "epistemic_known_mismatch"

    sem_score = evaluator.evaluate(
        case,
        res,
        system=system,
        ontology_store=ontology_store,
        pre_state=pre_state,
        pre_node_count=pre_node_count,
    )
    if not sem_score.passed:
        return False, sem_score.reason

    return True, ""


def run_language_heldout_eval(
    manifest_path: Path | str = _DEFAULT_MANIFEST,
    *,
    enable_brain_llm: bool = False,
    isolated: bool = True,
) -> dict[str, Any]:
    """Run the sealed held-out language evaluation suite hermetically with explicit group isolation."""
    mpath = Path(manifest_path)
    raw_bytes = mpath.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    manifest = yaml.safe_load(raw_bytes.decode("utf-8"))
    cases = list(manifest.get("cases") or [])

    cat_tot: dict[str, int] = defaultdict(int)
    cat_ok: dict[str, int] = defaultdict(int)
    failures: list[dict[str, Any]] = []
    sessions_executed = 0
    state_assertions_checked = 0
    state_assertions_passed = 0
    abstention_checked = 0
    abstention_passed = 0
    claim_checked = 0
    claim_passed = 0
    confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    rubric_evaluator = SemanticRubricEvaluator()

    def _run_session(session_cases: list[dict[str, Any]]) -> None:
        nonlocal sessions_executed, state_assertions_checked, state_assertions_passed
        nonlocal abstention_checked, abstention_passed, claim_checked, claim_passed
        sessions_executed += 1
        with tempfile.TemporaryDirectory(prefix="hbllm_lang_heldout_") as tmp_dir:
            ont_path = Path(tmp_dir) / "heldout_ontology.db"
            _seed_heldout_ontology(ont_path)
            system = build_cognitive_system(
                CognitiveSystemConfig(
                    world_id="language_heldout_eval",
                    memory_dir=None,
                    seed_ontology_path=ont_path,
                    enable_grounding=False,
                    enable_brain_llm=enable_brain_llm,
                    enable_autonomous_curiosity=False,
                )
            )
            try:
                _seed_heldout_graph_chains(system)
                ont_store = system.services.extensions.get("ontology_store") or getattr(
                    system.services, "ontology_store", None
                )
                for case in session_cases:
                    cid = str(case.get("id", "unknown"))
                    cat = str(case.get("category", "uncategorized"))
                    utt = str(case.get("utterance", ""))
                    lang = case.get("language")
                    cat_tot[cat] += 1
                    has_state_check = bool(case.get("state_assertions"))
                    has_abstention_check = bool(
                        case.get("expect_abstention", False) or case.get("expect_known") is False
                    )
                    has_claim_check = bool(
                        case.get("expected_claims") or case.get("forbidden_claims")
                    )
                    expect_positive = bool(case.get("expect_success", True))
                    pre_snap = rubric_evaluator.capture_state_snapshot(system)
                    res = (
                        system.process_dialogue(utt, language=str(lang))
                        if lang
                        else system.process_dialogue(utt)
                    )
                    ok, reason = _evaluate_case_response(
                        case,
                        res,
                        system=system,
                        ontology_store=ont_store,
                        pre_state=pre_snap,
                        pre_node_count=pre_snap.node_count,
                    )
                    if has_state_check:
                        state_assertions_checked += 1
                        if ok:
                            state_assertions_passed += 1
                    if has_abstention_check:
                        abstention_checked += 1
                        if ok:
                            abstention_passed += 1
                    if has_claim_check:
                        claim_checked += 1
                        if ok:
                            claim_passed += 1
                    if expect_positive:
                        confusion["tp" if ok else "fn"] += 1
                    else:
                        confusion["tn" if ok else "fp"] += 1
                    resp = getattr(res, "response_text", "") or ""
                    if ok:
                        cat_ok[cat] += 1
                    else:
                        failures.append(
                            {
                                "id": cid,
                                "category": cat,
                                "utterance": utt,
                                "reason": reason,
                                "response": resp[:160],
                            }
                        )
            finally:
                ont_store = system.services.extensions.get("ontology_store")
                system.close()
                if ont_store is not None and hasattr(ont_store, "close"):
                    ont_store.close()

    if not isolated:
        shared_cases = [c for c in cases if not bool(c.get("isolated", False))]
        iso_cases = [c for c in cases if bool(c.get("isolated", False))]
        if shared_cases:
            _run_session(shared_cases)
        for iso_case in iso_cases:
            _run_session([iso_case])
    else:
        has_explicit_groups = any(bool(c.get("group")) for c in cases)
        if has_explicit_groups:
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            group_order: list[str] = []
            for idx, case in enumerate(cases):
                if bool(case.get("isolated", False)) or not case.get("group"):
                    gkey = f"__singleton_{idx}_{case.get('id', idx)}"
                else:
                    gkey = str(case["group"])
                if gkey not in grouped:
                    group_order.append(gkey)
                grouped[gkey].append(case)
            for gkey in group_order:
                _run_session(grouped[gkey])
        else:
            for case in cases:
                _run_session([case])

    total = len(cases)
    passed = sum(cat_ok.values())
    tp = confusion["tp"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    claim_precision = round(tp / max(1, tp + fp), 4) if (tp + fp) else 1.0
    claim_recall = round(tp / max(1, tp + fn), 4) if (tp + fn) else 1.0
    return {
        "split": str(manifest.get("split", "language_heldout")),
        "manifest_sha256": manifest_sha,
        "total": total,
        "passed": passed,
        "accuracy": round(passed / max(1, total), 4),
        "isolated_execution": bool(isolated),
        "explicit_language_routing": True,
        "systems_closed": True,
        "sessions_executed": sessions_executed,
        "semantic_rubric_enabled": True,
        "state_assertions_checked": state_assertions_checked,
        "state_assertions_passed": state_assertions_passed,
        "state_integrity": (
            round(state_assertions_passed / state_assertions_checked, 4)
            if state_assertions_checked
            else None
        ),
        "abstention_checked": abstention_checked,
        "abstention_passed": abstention_passed,
        "abstention_accuracy": (
            round(abstention_passed / abstention_checked, 4) if abstention_checked else None
        ),
        "claim_checked": claim_checked,
        "claim_passed": claim_passed,
        "claim_precision": claim_precision,
        "claim_recall": claim_recall,
        "confusion": dict(confusion),
        "category_scores": {
            cat: round(cat_ok[cat] / max(1, n), 4) for cat, n in sorted(cat_tot.items())
        },
        "failures": failures,
    }
