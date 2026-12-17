"""FINAL-04: Genuine Independent Release Certification & Grounded Scaling Evaluator (AB-03).

Explicitly separated from synthetic regression suites (`language_licc_b_dev_v1` and
`language_licc_f_test_v1`). Evaluates real public entrypoints (`build_cognitive_system`,
`process_dialogue`, `plan_and_generate_response`) with:
1. Gold semantic AST / role / polarity / scope / state-delta checks (disjoint domains).
2. Negative mutation controls (polarity flips, numeric/date tampering, role swaps,
   table/heading smuggling, fabricated citations) verifying 100% rejection.
3. Active network-off & provider-import canary (`external_llm_calls == 0`, 0 sockets).
4. Public-API end-to-end dialogue scaling latency (p50/p95/RSS) across corpus sizes.
5. Reproducible historical `9d347b6b` baseline comparison via clean read-only worktree.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from hbllm.hcir.language.core.meaning_ir import (
    CompoundClause,
    PropositionIR,
    QuestionSpec,
    QuotationAttribution,
)
from hbllm.hcir.language.core.response_planner import (
    AtomicClaim,
    ResponsePlanner,
    ResponseVerifier,
)
from hbllm.hcir.language.core.trace import NativeExecutionAuditor, current_peak_rss_kb
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.stores import ingest_text
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINAL_EVAL_PATH = _REPO_ROOT / "benchmarks" / "suites" / "licc_final_eval_v1.jsonl"


def build_final_eval_cases() -> list[dict[str, Any]]:
    """Build deterministic independent release-certification cases (domains disjoint from B-F)."""
    cases: list[dict[str, Any]] = []

    # Track 1: Gold Semantic AST / Role / Polarity / Scope cases
    ast_specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "ast_univ_exc_1",
            "Every titanium bolt except the corroded bolt is in the locker.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "PropositionIR",
                "subject": "titanium bolt",
                "quantifier": "universal",
                "exception": "corroded bolt",
                "polarity": True,
            },
        ),
        (
            "ast_not_all_1",
            "Not all relays are waterproof.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "PropositionIR",
                "quantifier": "universal",
                "negated_scope": True,
                "polarity": True,
            },
        ),
        (
            "ast_no_1",
            "No relays are waterproof.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "PropositionIR",
                "quantifier": "negative",
                "polarity": False,
            },
        ),
        (
            "ast_conj_but_1",
            "The primary pump is silent but the backup fan is loud.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "CompoundClause",
                "operator": "but",
            },
        ),
        (
            "ast_disj_or_1",
            "The hatch is open or the latch is broken.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "CompoundClause",
                "operator": "or",
            },
        ),
        (
            "ast_cond_non_exec_1",
            "If the chamber is warm, inspect the seal, otherwise hold the tray.",
            {
                "status": "complete",
                "act": "hypothetical",
                "root_type": "ConditionalClause",
                "executable": False,
            },
        ),
        (
            "ast_quote_1",
            "Elena told Marcus that the ballast tank was empty.",
            {
                "status": "complete",
                "act": "quotation",
                "root_type": "QuotationAttribution",
                "speaker": "elena",
                "reporting_verb": "told",
                "executable": False,
            },
        ),
        (
            "ast_meas_1",
            "Beam X length is 3.5 m.",
            {
                "status": "complete",
                "act": "assert",
                "root_type": "PropositionIR",
                "predicate": "has_measurement",
            },
        ),
        (
            "ast_cmp_yn_1",
            "Is Beam X longer than Beam Y?",
            {
                "status": "complete",
                "act": "query",
                "root_type": "QuestionSpec",
                "body_type": "ComparisonSpec",
            },
        ),
        (
            "ast_partial_reject_1",
            "The gauge is steady unless flarben.",
            {"status": "partial", "executable": False},
        ),
        (
            "ast_ambig_reject_1",
            "The wrench beside the lantern that is in the crate.",
            {"status": "ambiguous", "executable": False, "min_alternatives": 2},
        ),
    ]
    for cid, utt, exp in ast_specs:
        cases.append(
            {
                "id": cid,
                "track": "semantic_ast",
                "language": "en",
                "utterance": utt,
                "expected": exp,
            }
        )

    # Track 2: End-to-End Public Dialogue State-Delta & Reasoning Scenarios
    e2e_scenarios: list[dict[str, Any]] = [
        {
            "id": "e2e_conj_vs_disj",
            "setup": [
                "The turbine is warm and the condenser is cold.",
                "The bypass is open or the drain is active.",
            ],
            "queries": [
                {"q": "Is the turbine warm?", "is_known": True, "min_support": 1, "min_contra": 0},
                {"q": "Is the bypass open?", "is_known": False, "min_support": 0, "min_contra": 0},
            ],
            "expect_lossless_mir": True,
        },
        {
            "id": "e2e_quantifier_exception",
            "setup": [
                "Every ceramic tile except the chipped tile is in the kiln.",
                "Not all gaskets are rubber.",
            ],
            "queries": [
                {
                    "q": "Is the chipped tile in the kiln?",
                    "is_known": True,
                    "min_support": 0,
                    "min_contra": 1,
                },
                {
                    "q": "Is a glazed ceramic tile in the kiln?",
                    "is_known": True,
                    "min_support": 1,
                    "min_contra": 0,
                },
                {"q": "Is gasket_1 rubber?", "is_known": False, "min_support": 0, "min_contra": 0},
            ],
            "expect_lossless_mir": True,
        },
        {
            "id": "e2e_units_and_incompatible",
            "setup": [
                "Beam X length is 3 m.",
                "Beam Y length is 240 cm.",
                "Ballast Z mass is 12 kg.",
            ],
            "queries": [
                {
                    "q": "Is Beam X longer than Beam Y?",
                    "is_known": True,
                    "min_support": 1,
                    "min_contra": 0,
                },
                {
                    "q": "Is Beam X shorter than Beam Y?",
                    "is_known": True,
                    "min_support": 0,
                    "min_contra": 1,
                },
                {
                    "q": "Compare Beam X and Ballast Z.",
                    "is_known": False,
                    "min_support": 0,
                    "min_contra": 0,
                },
            ],
            "expect_lossless_mir": True,
        },
        {
            "id": "e2e_temporal_and_attribution",
            "setup": [
                "Before 2020, the telemetry node used port 9100.",
                "Nadia told Victor that the hatch is sealed.",
            ],
            "queries": [
                {
                    "q": "Does the telemetry node use port 9100 now?",
                    "is_known": False,
                    "min_support": 0,
                    "min_contra": 0,
                },
                {"q": "Is the hatch sealed?", "is_known": False, "min_support": 0, "min_contra": 0},
                {
                    "q": "Did Nadia say that the hatch is sealed?",
                    "is_known": True,
                    "min_support": 1,
                    "min_contra": 0,
                },
            ],
            "expect_lossless_mir": True,
        },
        {
            "id": "e2e_conditional_non_exec",
            "setup": [],
            "non_exec_command": "If the chamber is warm, move the gauge to the locker, otherwise leave it.",
            "queries": [],
            "expect_goal_delta": 0,
        },
    ]
    for sc in e2e_scenarios:
        cases.append({"id": sc["id"], "track": "e2e_reasoning_state_delta", "language": "en", **sc})

    # Track 3: Grounded Synthesis, Anti-Padding, and Negative Mutation Controls
    mutation_cases: list[dict[str, Any]] = [
        {
            "id": "mut_polarity_flip",
            "mutation": "Helium does not boil at 4.2 K under standard pressure.",
            "kind": "polarity_flip",
        },
        {
            "id": "mut_number_tamper",
            "mutation": "Helium boils at 99.9 K under standard pressure.",
            "kind": "numeric_mutation",
        },
        {
            "id": "mut_year_tamper",
            "mutation": "Helium boils at 4.2 K under standard pressure since 2029.",
            "kind": "year_mutation",
        },
        {
            "id": "mut_role_swap",
            "mutation": "Standard pressure uses Helium keys at 4.2 K.",
            "kind": "role_swap",
        },
        {
            "id": "mut_fabricated_citation",
            "mutation": "Helium boils at 4.2 K under standard pressure [Source: forged_ref].",
            "kind": "fabricated_citation",
        },
        {
            "id": "mut_heading_smuggle",
            "mutation": "### Helium explodes at 4.2 K\nHelium boils at 4.2 K under standard pressure.",
            "kind": "heading_smuggling",
        },
    ]
    for mc in mutation_cases:
        cases.append({"track": "negative_mutation_control", "language": "en", **mc})

    # Track 4: Promoted Multilingual (si/ta) End-to-End Verification
    ml_cases: list[dict[str, Any]] = [
        {
            "id": "ml_si_e2e_1",
            "track": "multilingual_promoted",
            "language": "si",
            "setup": ["රතු බෝලය මේසය මත ඇත."],
            "query": "රතු බෝලය කොහෙද?",
            "expected_substring": "මේසය",
        },
        {
            "id": "ml_ta_e2e_1",
            "track": "multilingual_promoted",
            "language": "ta",
            "setup": ["சிவப்பு பந்து மேசை மீது உள்ளது."],
            "query": "சிவப்பு பந்து எங்கே?",
            "expected_substring": "மேசை",
        },
    ]
    cases.extend(ml_cases)
    return cases


def write_final_eval_manifest(path: Path = DEFAULT_FINAL_EVAL_PATH) -> Path:
    """Write frozen JSONL suite for FINAL-04."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = build_final_eval_cases()
    lines = [json.dumps(c, ensure_ascii=False, sort_keys=True) for c in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _evaluate_ast_case(parser: EnglishParser, case: dict[str, Any]) -> tuple[bool, str]:
    exp = case["expected"]
    res = parser.parse_meaning(case["utterance"])
    if res.status.value != exp["status"]:
        return False, f"status:{res.status.value}!={exp['status']}"
    if "executable" in exp and res.is_executable != bool(exp["executable"]):
        return False, f"exec:{res.is_executable}!={exp['executable']}"
    if "min_alternatives" in exp and len(res.alternatives) < int(exp["min_alternatives"]):
        return False, f"alts:{len(res.alternatives)}<{exp['min_alternatives']}"
    mir = res.primary_meaning
    if mir is None:
        return exp["status"] in ("partial", "ambiguous", "unsupported"), "missing_primary_meaning"
    if "act" in exp and mir.illocutionary_act.value != exp["act"]:
        return False, f"act:{mir.illocutionary_act.value}!={exp['act']}"
    if "root_type" in exp and type(mir.root).__name__ != exp["root_type"]:
        return False, f"root:{type(mir.root).__name__}!={exp['root_type']}"
    if "polarity" in exp and mir.polarity != bool(exp["polarity"]):
        return False, f"polarity:{mir.polarity}!={exp['polarity']}"
    if "operator" in exp and isinstance(mir.root, CompoundClause):
        if mir.root.operator.value != exp["operator"]:
            return False, f"op:{mir.root.operator.value}!={exp['operator']}"
    if "quantifier" in exp and isinstance(mir.root, PropositionIR):
        theme = mir.root.get_role("theme")
        qkind = theme.quantifier.kind.value if theme and theme.quantifier else "none"
        if qkind != exp["quantifier"]:
            return False, f"quant:{qkind}!={exp['quantifier']}"
        if "exception" in exp:
            exc = theme.quantifier.exception_concept if theme and theme.quantifier else ""
            if exp["exception"] not in (exc or ""):
                return False, f"exc:{exc}!={exp['exception']}"
        if "negated_scope" in exp:
            ns = theme.quantifier.is_negated_scope if theme and theme.quantifier else False
            if ns != bool(exp["negated_scope"]):
                return False, f"neg_scope:{ns}!={exp['negated_scope']}"
    if "speaker" in exp and isinstance(mir.root, QuotationAttribution):
        spk = (mir.root.speaker_ref.concept_name or mir.root.speaker_ref.raw_text).lower()
        if exp["speaker"] not in spk:
            return False, f"speaker:{spk}"
    if "body_type" in exp and isinstance(mir.root, QuestionSpec):
        if type(mir.root.body).__name__ != exp["body_type"]:
            return False, f"body:{type(mir.root.body).__name__}!={exp['body_type']}"
    return True, "ok"


def _run_e2e_scaling_benchmark() -> dict[str, Any]:
    """Measure end-to-end public process_dialogue latency & RSS across 10/50/200 fact tiers."""
    tiers: list[dict[str, Any]] = []
    for n_facts in (10, 50, 200):
        sys_obj = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"f04_scale_{n_facts}",
                tenant_id=f"scale_{n_facts}",
                memory_dir=None,
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        try:
            latencies_ms: list[float] = []
            for i in range(n_facts):
                t0 = time.perf_counter()
                sys_obj.process_dialogue(f"Sensor_{i} length is {100 + i} cm.")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            q_lat: list[float] = []
            for i in range(min(10, n_facts)):
                t0 = time.perf_counter()
                sys_obj.process_dialogue(f"Is Sensor_{i} longer than Sensor_{(i + 1) % n_facts}?")
                q_lat.append((time.perf_counter() - t0) * 1000.0)
            all_lat = sorted(latencies_ms + q_lat)
            p50 = statistics.median(all_lat)
            p95_idx = min(len(all_lat) - 1, max(0, int(len(all_lat) * 0.95)))
            tiers.append(
                {
                    "facts": n_facts,
                    "queries": len(q_lat),
                    "p50_ms": round(p50, 3),
                    "p95_ms": round(all_lat[p95_idx], 3),
                    "peak_rss_kb": current_peak_rss_kb(),
                }
            )
        finally:
            sys_obj.close()
    return {"tiers": tiers}


def run_historical_baseline_comparison() -> dict[str, Any]:
    """Run identical public probes against actual historical commit 9d347b6b via read-only worktree."""
    probe_code = """
import json
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

p = EnglishParser()
ast_inputs = [
    "Every titanium bolt except the corroded bolt is in the locker.",
    "Not all relays are waterproof.",
    "The hatch is open or the latch is broken.",
    "If the pressure drops, engage the reserve pump, otherwise hold position.",
    "Elena told Marcus that the ballast tank was empty.",
    "Beam X length is 3.5 m.",
    "Is Beam X longer than Beam Y?",
    "The gauge is steady unless flarben.",
]
ast_ok = 0
for s in ast_inputs:
    try:
        fn = getattr(p, "parse_meaning", None)
        if fn is not None:
            r = fn(s)
            if str(getattr(r, "status", "")) == "complete":
                ast_ok += 1
        else:
            f = p.parse(s)
            if not f.is_error:
                ast_ok += 1
    except Exception:
        pass

sys_obj = build_cognitive_system(CognitiveSystemConfig(world_id="hist_9d", memory_dir=None, enable_grounding=False))
e2e_checks = {}
try:
    sys_obj.process_dialogue("The turbine is warm and the condenser is cold.")
    sys_obj.process_dialogue("The bypass is open or the drain is active.")
    r1 = sys_obj.process_dialogue("Is the turbine warm?")
    r2 = sys_obj.process_dialogue("Is the bypass open?")
    sys_obj.process_dialogue("Nadia told Victor that the hatch is sealed.")
    r3 = sys_obj.process_dialogue("Is the hatch sealed?")
    e2e_checks["conjunction_true"] = bool(r1.epistemic_state and r1.epistemic_state.is_known)
    e2e_checks["disjunction_uncertain"] = bool(r2.epistemic_state and not r2.epistemic_state.is_known)
    e2e_checks["report_not_auto_true"] = bool(r3.epistemic_state and not r3.epistemic_state.is_known)
finally:
    sys_obj.close()
print(json.dumps({"ast_method_present": hasattr(p, "parse_meaning"), "ast_complete_count": ast_ok, "e2e_checks": e2e_checks}))
"""
    if shutil.which("git") is None:
        return {"status": "skipped_no_git"}
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", "9d347b6b"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if chk.returncode != 0:
        return {"status": "skipped_commit_not_found"}

    with tempfile.TemporaryDirectory() as td:
        wt_dir = Path(td) / "wt_9d347b6b"
        add_res = subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_dir), "9d347b6b"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if add_res.returncode != 0:
            return {"status": "worktree_unavailable", "stderr": add_res.stderr[:240]}
        try:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(wt_dir)
            env["HBLLM_DATABASE_URL"] = ""
            res = subprocess.run(
                [sys.executable, "-c", probe_code],
                cwd=str(wt_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if res.returncode != 0:
                return {"status": "baseline_probe_error", "stderr": res.stderr[-400:]}
            lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
            if not lines:
                return {"status": "baseline_probe_no_json", "stdout": res.stdout[-240:]}
            data = json.loads(lines[-1])
            data["status"] = "executed_on_9d347b6b"
            data["commit_sha"] = chk.stdout.strip()
            return data
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )


def run_final_release_eval(
    manifest_path: Path | str | None = None,
    *,
    include_historical_baseline: bool = True,
    include_scaling: bool = True,
) -> dict[str, Any]:
    """Execute full FINAL-04 independent certification benchmark over public APIs."""
    mpath = Path(manifest_path) if manifest_path is not None else DEFAULT_FINAL_EVAL_PATH
    if not mpath.exists() or manifest_path is None:
        write_final_eval_manifest(mpath)
    raw_bytes = mpath.read_bytes()
    suite_sha = hashlib.sha256(raw_bytes).hexdigest()
    cases = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]

    # Active network canary guard (strict zero-network verification)
    orig_create_conn = socket.create_connection
    network_canary_triggered = False

    def _canary_create_connection(*args: Any, **kwargs: Any) -> Any:
        nonlocal network_canary_triggered
        network_canary_triggered = True
        raise RuntimeError("FINAL-04 strict offline canary blocked outbound network attempt")

    t0 = time.perf_counter()
    parser = EnglishParser()
    ast_passed = 0
    ast_total = 0
    e2e_passed = 0
    e2e_total = 0
    mut_detected = 0
    mut_total = 0
    ml_passed = 0
    ml_total = 0
    failures: list[str] = []

    socket.create_connection = _canary_create_connection  # type: ignore[assignment]
    try:
        with NativeExecutionAuditor(strict=True).scope() as auditor:
            for case in cases:
                track = case["track"]
                cid = case["id"]
                if track == "semantic_ast":
                    ast_total += 1
                    ok, msg = _evaluate_ast_case(parser, case)
                    if ok:
                        ast_passed += 1
                    else:
                        failures.append(f"{cid}:{msg}")

                elif track == "e2e_reasoning_state_delta":
                    e2e_total += 1
                    sys_obj = build_cognitive_system(
                        CognitiveSystemConfig(
                            world_id=f"f04_{cid}",
                            tenant_id=f"t_{cid}",
                            memory_dir=None,
                            enable_grounding=False,
                        )
                    )
                    try:
                        for stmt in case.get("setup", ()):
                            sys_obj.process_dialogue(stmt)
                        ok = True
                        if case.get("non_exec_command"):
                            pre_goals = sum(
                                1 for _ in sys_obj.workspace.graph.nodes_by_type(HCIRNodeType.GOAL)
                            )
                            r_cmd = sys_obj.process_dialogue(case["non_exec_command"])
                            post_goals = sum(
                                1 for _ in sys_obj.workspace.graph.nodes_by_type(HCIRNodeType.GOAL)
                            )
                            if r_cmd.is_success or (post_goals - pre_goals) != int(
                                case.get("expect_goal_delta", 0)
                            ):
                                ok = False
                                failures.append(f"{cid}:non_exec_command_executed")
                        if case.get("expect_lossless_mir"):
                            has_mir = any(
                                isinstance(getattr(n, "properties", None), dict)
                                and "meaning_ir_json" in n.properties
                                and n.properties.get("meaning_ir_schema") == "meaning_ir/v1"
                                for n in sys_obj.workspace.graph.nodes_by_type(
                                    HCIRNodeType.EVIDENCE
                                )
                            )
                            if not has_mir:
                                ok = False
                                failures.append(f"{cid}:missing_lossless_meaning_ir")
                        for qspec in case.get("queries", ()):
                            pre_n = sys_obj.workspace.graph.node_count
                            res = sys_obj.process_dialogue(qspec["q"])
                            post_n = sys_obj.workspace.graph.node_count
                            if post_n != pre_n:
                                ok = False
                                failures.append(f"{cid}:{qspec['q']}:query_mutated_graph")
                                break
                            ep = res.epistemic_state
                            if ep is None or ep.is_known != bool(qspec["is_known"]):
                                ok = False
                                failures.append(
                                    f"{cid}:{qspec['q']}:is_known={getattr(ep, 'is_known', None)}!={qspec['is_known']}"
                                )
                                break
                            if ep.support_count < int(
                                qspec["min_support"]
                            ) or ep.contradiction_count < int(qspec["min_contra"]):
                                ok = False
                                failures.append(
                                    f"{cid}:{qspec['q']}:counts=({ep.support_count},{ep.contradiction_count})"
                                )
                                break
                        if ok:
                            e2e_passed += 1
                    finally:
                        sys_obj.close()

                elif track == "negative_mutation_control":
                    mut_total += 1
                    planner = ResponsePlanner()
                    verifier = ResponseVerifier()
                    ref_plan = planner.content_planner.build_plan(
                        topic="Helium",
                        claims=[
                            AtomicClaim(
                                claim_id="c_he",
                                subject="Helium",
                                relation="boils_at",
                                obj="4.2 K",
                                text="Helium boils at 4.2 K under standard pressure since 2020.",
                                evidence_ids=("cryo_doc",),
                            )
                        ],
                    )
                    _txt, rep = verifier.verify(case["mutation"], ref_plan, auto_repair=False)
                    if not rep.passed and rep.unsupported_claims:
                        mut_detected += 1
                    else:
                        failures.append(f"{cid}:mutation_bypassed_verifier")

                elif track == "multilingual_promoted":
                    ml_total += 1
                    lang = case["language"]
                    sys_obj = build_cognitive_system(
                        CognitiveSystemConfig(
                            world_id=f"f04_{cid}",
                            tenant_id=f"t_{cid}",
                            memory_dir=None,
                            enable_grounding=False,
                        )
                    )
                    try:
                        for stmt in case["setup"]:
                            sys_obj.process_dialogue(stmt, language=lang)
                        res = sys_obj.process_dialogue(case["query"], language=lang)
                        if res.is_success and case["expected_substring"] in res.response_text:
                            ml_passed += 1
                        else:
                            failures.append(f"{cid}:resp={res.response_text[:60]}")
                    finally:
                        sys_obj.close()

            # Real DialogueService.plan_and_generate_response non-padding & table/JSON check
            sys_synth = build_cognitive_system(
                CognitiveSystemConfig(
                    world_id="f04_synth",
                    tenant_id="t_f04s",
                    memory_dir=None,
                    enable_grounding=False,
                )
            )
            try:
                assert sys_synth.services.span_store is not None
                ingest_text(
                    sys_synth.services.span_store,
                    "Valve Z closes automatically at 85 C under protocol R2.",
                    tenant_id="t_f04s",
                    doc_id="valve_r2",
                    target_span_bytes=512,
                    min_span_bytes=32,
                    overlap_bytes=0,
                )
                synth_out = sys_synth.dialogue_service.plan_and_generate_response(
                    "When does Valve Z close?",
                    topic="Valve Z",
                    mode="grounded_answer",
                    output_format="prose",
                    target_word_count=600,
                )
                synth_ok = (
                    synth_out.verification.passed
                    and synth_out.verification.claim_precision >= 0.99
                    and "85 C" in synth_out.text
                    and len(synth_out.text.split()) < 150
                    and "Analytically, connecting" not in synth_out.text
                )
                if not synth_ok:
                    failures.append("e2e_plan_and_generate:failed_anti_padding_or_precision")
            finally:
                sys_synth.close()

            ext_llm_calls = auditor.external_llm_calls
    finally:
        socket.create_connection = orig_create_conn  # type: ignore[assignment]

    scaling = _run_e2e_scaling_benchmark() if include_scaling else None
    hist_base = (
        run_historical_baseline_comparison()
        if include_historical_baseline
        else {"status": "skipped"}
    )

    total_items = ast_total + e2e_total + mut_total + ml_total + 1
    total_ok = (
        ast_passed
        + e2e_passed
        + mut_detected
        + ml_passed
        + (1 if "e2e_plan_and_generate:failed_anti_padding_or_precision" not in failures else 0)
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "split": "licc_final_release_certification_v1",
        "suite_sha256": suite_sha,
        "strict_native_enforced": True,
        "external_llm_calls": ext_llm_calls,
        "network_canary_triggered": network_canary_triggered,
        "total": total_items,
        "passed": total_ok,
        "overall_accuracy": round(total_ok / max(1, total_items), 4),
        "tracks": {
            "semantic_ast": {
                "passed": ast_passed,
                "total": ast_total,
                "accuracy": round(ast_passed / max(1, ast_total), 4),
            },
            "e2e_reasoning_state_delta": {
                "passed": e2e_passed,
                "total": e2e_total,
                "accuracy": round(e2e_passed / max(1, e2e_total), 4),
            },
            "negative_mutation_controls": {
                "detected": mut_detected,
                "total": mut_total,
                "detection_rate": round(mut_detected / max(1, mut_total), 4),
            },
            "multilingual_promoted": {
                "passed": ml_passed,
                "total": ml_total,
                "accuracy": round(ml_passed / max(1, ml_total), 4),
            },
        },
        "promoted_languages": ["en", "si", "ta"],
        "experimental_languages": {
            "de": "experimental_not_promoted",
            "fr": "experimental_not_promoted",
        },
        "human_panel_status": "awaiting_independent_human_raters",
        "historical_baseline_9d347b6b": hist_base,
        "e2e_scaling_profile": scaling,
        "elapsed_ms": elapsed_ms,
        "failures": failures,
    }


__all__ = [
    "DEFAULT_FINAL_EVAL_PATH",
    "build_final_eval_cases",
    "run_final_release_eval",
    "run_historical_baseline_comparison",
    "write_final_eval_manifest",
]
