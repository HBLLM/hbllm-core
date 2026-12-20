"""Parameterized Integrity Regression Suite (NCIO-7 — reclassified).

NOTE: This suite is a deterministic, SHA-256 deduplicated parameterized integrity
regression suite across 10 synthetic families. It does NOT certify independent
general intelligence; see ``benchmarks/ncio_sealed/`` for the separately authored
sealed intelligence evaluation probes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIREdgeType
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.nodes import BeliefNode, FactNode
from hbllm.hcir.optimizer import DeadInstructionEliminationPass, QueryMergingPass
from hbllm.hcir.planning.hierarchical import _derive_plan_confidence
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningBudget,
    ReasoningProblem,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.causal import CausalOperator
from hbllm.hcir.reasoning.operators.deduction import DeductionOperator
from hbllm.hcir.reasoning.operators.induction import InductionOperator
from hbllm.hcir.types import Scope, UncertaintyVector
from hbllm.hcir.world.world_belief import WorldBeliefGraph
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis

FAMILIES: tuple[str, ...] = (
    "deduction_zero_conf",
    "deduction_word_boundary",
    "induction_calibration",
    "causal_and_hyperedge",
    "tenant_isolation_view",
    "belief_calibration_order",
    "nan_calibrator_resilience",
    "plan_confidence_geometry",
    "optimizer_branch_reloc",
    "hash_direction_integrity",
)

DEV_COUNT = 500
IND_COUNT = 2000


def _wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _case_fingerprint(case: dict[str, Any]) -> str:
    payload = json.dumps(
        {"family": case["family"], "params": case["params"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_case(split: str, family: str, idx: int, rng: random.Random) -> dict[str, Any]:
    prefix = "dev" if split == "dev" else "ind"
    ent = f"{prefix}_e_{idx}_{rng.randint(1000, 9999)}"
    if family == "deduction_zero_conf":
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "entity": ent,
                "predicate": f"has_prop_{idx % 17}",
                "zero_conf": 0.0,
                "rule_conf": round(rng.uniform(0.6, 0.95), 4),
            },
        }
    if family == "deduction_word_boundary":
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "entity": ent,
                "trap_statement": f"{ent} ball wall falls small stall tall",
            },
        }
    if family == "induction_calibration":
        low_c = round(rng.uniform(0.02, 0.12), 4)
        n_obs = rng.randint(3, 6)
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "category": f"{prefix}_cat_{idx}",
                "attribute": f"attr_{idx % 13}",
                "n_obs": n_obs,
                "obs_conf": low_c,
            },
        }
    if family == "causal_and_hyperedge":
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "cause_a": f"{ent}_a",
                "cause_b": f"{ent}_b",
                "effect": f"{ent}_eff",
                "weight": round(rng.uniform(0.6, 0.95), 4),
            },
        }
    if family == "tenant_isolation_view":
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "tenant_own": f"{prefix}_t_own_{idx}",
                "tenant_other": f"{prefix}_t_other_{idx}",
                "node_own": f"{ent}_own",
                "node_other": f"{ent}_other",
            },
        }
    if family == "belief_calibration_order":
        c1 = round(rng.uniform(0.15, 0.35), 4)
        c2 = round(rng.uniform(0.20, 0.40), 4)
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "entity": ent,
                "prop": f"state_{idx % 11}",
                "val_a": f"va_{idx}",
                "val_b": f"vb_{idx}",
                "conf_a": c1,
                "conf_b": c2,
            },
        }
    if family == "nan_calibrator_resilience":
        mode = idx % 3
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "mode": ["nan", "inf", "neg_inf"][mode],
                "model": f"m_{split}_{idx}",
                "probe_seq": idx,
            },
        }
    if family == "plan_confidence_geometry":
        obs_hi = rng.randint(25, 120)
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {
                "base": round(rng.uniform(0.65, 0.90), 4),
                "obs_lo": 0,
                "obs_hi": obs_hi,
                "clearance": round(rng.uniform(0.1, 1.0), 4),
            },
        }
    if family == "optimizer_branch_reloc":
        n_dups = rng.randint(1, 4)
        return {
            "id": f"{split}:{family}:{idx}",
            "split": split,
            "family": family,
            "params": {"n_dups": n_dups, "pattern_k": f"pk_{idx}"},
        }
    # hash_direction_integrity
    return {
        "id": f"{split}:{family}:{idx}",
        "split": split,
        "family": family,
        "params": {
            "src_a": f"{ent}_s1",
            "src_b": f"{ent}_s2",
            "dst": f"{ent}_d",
            "prop_val": f"pv_{idx}",
        },
    }


def generate_corpus(out_dir: Path, *, seed: int = 20261220) -> dict[str, Any]:
    """Generate frozen disjoint 500-dev + 2,000-independent JSONL corpora with manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_rng = random.Random(seed)
    ind_rng = random.Random(seed + 99991)
    seen_fps: set[str] = set()

    def _build_split(split: str, total: int, rng: random.Random) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        per_fam = total // len(FAMILIES)
        for fam in FAMILIES:
            for i in range(per_fam):
                case = _make_case(split, fam, i, rng)
                fp = _case_fingerprint(case)
                while fp in seen_fps:
                    case = _make_case(split, fam, i + 100_000 + rng.randint(1, 999_999), rng)
                    fp = _case_fingerprint(case)
                seen_fps.add(fp)
                case["sha256"] = fp
                rows.append(case)
        return rows

    dev_rows = _build_split("dev", DEV_COUNT, dev_rng)
    ind_rows = _build_split("independent", IND_COUNT, ind_rng)
    dev_fps = {r["sha256"] for r in dev_rows}
    ind_fps = {r["sha256"] for r in ind_rows}
    assert dev_fps.isdisjoint(ind_fps), "Dev and independent splits must be strictly disjoint"

    dev_path = out_dir / "dev_500.jsonl"
    ind_path = out_dir / "independent_2000.jsonl"
    dev_bytes = ("\n".join(json.dumps(r, sort_keys=True) for r in dev_rows) + "\n").encode("utf-8")
    ind_bytes = ("\n".join(json.dumps(r, sort_keys=True) for r in ind_rows) + "\n").encode("utf-8")
    dev_path.write_bytes(dev_bytes)
    ind_path.write_bytes(ind_bytes)

    manifest = {
        "schema_version": "ncio_corpus_v1",
        "seed": seed,
        "dev_count": len(dev_rows),
        "independent_count": len(ind_rows),
        "disjoint_verified": True,
        "families": list(FAMILIES),
        "dev_sha256": hashlib.sha256(dev_bytes).hexdigest(),
        "independent_sha256": hashlib.sha256(ind_bytes).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _eval_case(case: dict[str, Any], cal: EvidenceCalibrator) -> tuple[bool, float]:
    fam = case["family"]
    p = case["params"]
    t0 = time.perf_counter()
    ok = False

    if fam == "deduction_zero_conf":
        g = CognitiveGraph()
        g.add_node(
            FactNode(
                id="f0",
                claim=f"{p['entity']} {p['predicate']}",
                confidence=0.0,
                scope=Scope(tenant_id="t"),
            )
        )
        g.add_node(
            BeliefNode(
                id="r0",
                claim=f"if {p['entity']} {p['predicate']} then inferred_ok",
                uncertainty=UncertaintyVector(confidence=p["rule_conf"]),
                scope=Scope(tenant_id="t"),
            )
        )
        view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id="t"))
        prob = ReasoningProblem(
            problem_id=case["id"], problem_type=ProblemType.CUSTOM, description=p["entity"]
        )
        ctx = CognitiveContext(
            graph_view=view,
            problem=prob,
            budget=ReasoningBudget(compute_ms=100, max_operators=4),
            scope=Scope(tenant_id="t"),
        )
        res = DeductionOperator().execute(prob, ctx)
        ok = (
            res.status == ResultStatus.NO_RESULT
            or int(res.conclusions.get("derived_count", 0)) == 0
            or res.confidence <= 1e-6
        )

    elif fam == "deduction_word_boundary":
        g = CognitiveGraph()
        g.add_node(
            FactNode(
                id="f0",
                claim=p["trap_statement"],
                confidence=0.9,
                scope=Scope(tenant_id="t"),
            )
        )
        view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id="t"))
        prob = ReasoningProblem(
            problem_id=case["id"], problem_type=ProblemType.CUSTOM, description=p["entity"]
        )
        ctx = CognitiveContext(
            graph_view=view,
            problem=prob,
            budget=ReasoningBudget(compute_ms=100, max_operators=4),
            scope=Scope(tenant_id="t"),
        )
        res = DeductionOperator().execute(prob, ctx)
        ok = math.isfinite(res.confidence) and len(res.conflicts) == 0

    elif fam == "induction_calibration":
        g = CognitiveGraph()
        for k in range(p["n_obs"]):
            g.add_node(
                BeliefNode(
                    id=f"b_{k}",
                    claim=f"{p['category']}_{k} is {p['attribute']}",
                    uncertainty=UncertaintyVector(confidence=p["obs_conf"]),
                    scope=Scope(tenant_id="t"),
                )
            )
        view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id="t"))
        prob = ReasoningProblem(
            problem_id=case["id"], problem_type=ProblemType.CUSTOM, description=p["attribute"]
        )
        ctx = CognitiveContext(
            graph_view=view,
            problem=prob,
            budget=ReasoningBudget(compute_ms=100, max_operators=4),
            scope=Scope(tenant_id="t"),
        )
        res = InductionOperator().execute(prob, ctx)
        ok = (
            res.status == ResultStatus.NO_RESULT
            or int(res.conclusions.get("patterns_found", 0)) == 0
            or res.confidence <= max(0.25, p["obs_conf"] + 0.1)
        )

    elif fam == "causal_and_hyperedge":
        g = CognitiveGraph()
        for nid in (p["cause_a"], p["cause_b"], p["effect"]):
            g.add_node(FactNode(id=nid, claim=nid, scope=Scope(tenant_id="t")))
        g.add_edge(
            HCIREdge(
                id="e_and",
                edge_type=HCIREdgeType.CAUSES,
                sources=[p["cause_a"], p["cause_b"]],
                targets=[p["effect"]],
                weight=p["weight"],
                properties={"combinator": "AND"},
            )
        )
        view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id="t"))
        prob = ReasoningProblem(
            problem_id=case["id"],
            problem_type=ProblemType.EXPLANATION,
            description=p["effect"],
            focus_node_ids=(p["cause_a"],),
        )
        ctx = CognitiveContext(
            graph_view=view,
            problem=prob,
            budget=ReasoningBudget(compute_ms=100, max_operators=4),
            scope=Scope(tenant_id="t"),
        )
        res = CausalOperator().execute(prob, ctx)
        # Missing cause_b must prevent proposing cause_a alone as sufficient.
        ok = len(res.proposed_transitions) == 0

    elif fam == "tenant_isolation_view":
        g = CognitiveGraph()
        g.add_node(
            BeliefNode(id=p["node_own"], claim="own", scope=Scope(tenant_id=p["tenant_own"]))
        )
        g.add_node(
            BeliefNode(id=p["node_other"], claim="other", scope=Scope(tenant_id=p["tenant_other"]))
        )
        view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id=p["tenant_own"]))
        ok = view.get_node(p["node_own"]) is not None and view.get_node(p["node_other"]) is None

    elif fam == "belief_calibration_order":
        wb1 = WorldBeliefGraph()
        wb2 = WorldBeliefGraph()
        ha = InterpretedBeliefHypothesis(
            subject=p["entity"],
            predicate=p["prop"],
            value=p["val_a"],
            confidence=p["conf_a"],
            evidence_source="s1",
            observation_id="o1",
        )
        hb = InterpretedBeliefHypothesis(
            subject=p["entity"],
            predicate=p["prop"],
            value=p["val_b"],
            confidence=p["conf_b"],
            evidence_source="s1",
            observation_id="o2",
        )
        wb1.ingest_hypotheses([ha, hb])
        wb2.ingest_hypotheses([hb, ha])
        b1 = wb1.get_belief(f"b_{p['entity']}_{p['prop']}")
        b2 = wb2.get_belief(f"b_{p['entity']}_{p['prop']}")
        ok = (
            b1 is not None
            and b2 is not None
            and "__unknown__" in b1.distribution
            and set(b1.distribution.keys()) == set(b2.distribution.keys())
            and all(abs(b1.distribution[k] - b2.distribution[k]) < 1e-9 for k in b1.distribution)
        )

    elif fam == "nan_calibrator_resilience":
        val = {"nan": float("nan"), "inf": float("inf"), "neg_inf": float("-inf")}[p["mode"]]
        out = cal.calibrate(val, model_name=p["model"])
        ok = out == 0.5 and math.isfinite(out)

    elif fam == "plan_confidence_geometry":
        hi_c = _derive_plan_confidence(
            base=p["base"],
            waypoints=((0.0, 0.0), (1.0, 0.0)),
            obstacle_count=p["obs_lo"],
            clearance=p["clearance"],
        )
        lo_c = _derive_plan_confidence(
            base=p["base"],
            waypoints=((0.0, 0.0), (1.0, 0.0)),
            obstacle_count=p["obs_hi"],
            clearance=p["clearance"],
        )
        ok = 0.05 <= lo_c < hi_c <= 0.98

    elif fam == "optimizer_branch_reloc":
        ins: list[Instruction] = [Instruction(opcode=Opcode.ASSERT, params={})]
        for _ in range(p["n_dups"] + 1):
            ins.append(Instruction(opcode=Opcode.QUERY, params={"pattern": {"k": p["pattern_k"]}}))
        target_old = len(ins) + 1
        ins.append(
            Instruction(
                opcode=Opcode.BRANCH, params={"condition": "always", "target_pc": target_old}
            )
        )
        ins.append(Instruction(opcode=Opcode.RETURN, params={"yield": []}))
        s = InstructionStream(author="ncio", instructions=ins)
        opt = QueryMergingPass().run(DeadInstructionEliminationPass().run(s))
        br = next(i for i in opt.instructions if i.opcode == Opcode.BRANCH)
        ret_idx = next(i for i, x in enumerate(opt.instructions) if x.opcode == Opcode.RETURN)
        ok = br.params["target_pc"] == ret_idx

    elif fam == "hash_direction_integrity":
        from hbllm.hcir.native_adapter import NativeGraphAdapter

        def _h(srcs: list[str], pv: str, *, force_py: bool) -> str:
            ad = NativeGraphAdapter()
            if force_py:
                ad._native = None
            for nid in (p["src_a"], p["src_b"], p["dst"]):
                ad.add_node(nid, "entity", "active", {})
            ad.add_edge("e1", "causes", srcs, [p["dst"]], weight=1.0, properties={"m": pv})
            return ad.canonical_hash()

        h_rust = _h([p["src_a"], p["src_b"]], p["prop_val"], force_py=False)
        h_py = _h([p["src_a"], p["src_b"]], p["prop_val"], force_py=True)
        h_rev = _h([p["src_b"], p["src_a"]], p["prop_val"], force_py=False)
        h_prop = _h([p["src_a"], p["src_b"]], p["prop_val"] + "_x", force_py=False)
        ok = h_rust == h_py and h_rust != h_rev and h_rust != h_prop

    return ok, (time.perf_counter() - t0) * 1000.0


def run_split(split_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cal = EvidenceCalibrator()
    fam_ok: dict[str, int] = defaultdict(int)
    fam_tot: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    failures: list[str] = []

    for case in rows:
        ok, dt_ms = _eval_case(case, cal)
        fam = case["family"]
        fam_tot[fam] += 1
        if ok:
            fam_ok[fam] += 1
        else:
            failures.append(case["id"])
        latencies.append(dt_ms)

    total = len(rows)
    passed = sum(fam_ok.values())
    lat_sorted = sorted(latencies)
    p50 = round(statistics.median(lat_sorted), 4) if lat_sorted else 0.0
    p95 = (
        round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 4)
        if lat_sorted
        else 0.0
    )

    return {
        "split_file": str(split_path),
        "n_cases": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / max(1, total), 4),
        "wilson_95_ci": list(_wilson_ci(passed, total)),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "by_family": {
            f: {
                "passed": fam_ok[f],
                "total": fam_tot[f],
                "rate": round(fam_ok[f] / max(1, fam_tot[f]), 4),
            }
            for f in sorted(fam_tot)
        },
        "sample_failures": failures[:20],
    }


def main() -> int:
    corpus_dir = Path("benchmarks/ncio")
    manifest = generate_corpus(corpus_dir)
    dev_res = run_split(corpus_dir / "dev_500.jsonl")
    ind_res = run_split(corpus_dir / "independent_2000.jsonl")
    summary = {"manifest": manifest, "dev": dev_res, "independent": ind_res}
    out_file = corpus_dir / "results.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if (dev_res["failed"] == 0 and ind_res["failed"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
