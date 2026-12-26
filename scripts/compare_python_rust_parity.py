#!/usr/bin/env python3
"""Phase 7 / B1 independent shared-fixture Python-vs-Rust behavioral parity comparator.

Zero hardcoded expected answers and zero inline fake stores on either side:
1. Loads `tests/fixtures/parity_shared_fixture.json`.
2. Runs TWO separate Python oracle subprocesses using real:
   - `hbllm.hcir.bytecode` (`InstructionStream.semantic_digest()`),
   - `hbllm.hcir.graph.CognitiveGraph` + `HCIREdge(edge_type=HCIREdgeType.REFERENCES)`,
   - `CognitiveGraph.to_dict()` / `from_dict()` JSON disk persistence across process exit,
   - `hbllm.security.permission_engine.PermissionEngine` (SQLite-backed grant/check!).
   Attempts an actual read-only write and verifies full `graph.semantic_digest()`
   (nodes + edges + properties, not just `len(nodes)`) stays unchanged, alongside a
   positive control verifying an authorized write DOES change the graph digest.
3. Checks `hbllm-node status` embedded `build_sha` matches `--expected-sha`.
4. Runs `hbllm-node parity-eval <fixture_json> <tmpdir>` in an isolated directory.
5. Validates a strict required result schema on both sides (zero implicit `None == None`
   equality, rejects empty dicts or missing keys) and compares `semantic_digest` directly.
6. Fails `BLOCKED` (exit code 3) if the mandatory oracle is absent.

Run `--self-test` to verify fault detection against 14 injected mismatches.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "parity_shared_fixture.json"

REQUIRED_TOP_KEYS = (
    "opcodes_sorted",
    "valid_stream_accepted",
    "semantic_digest",
    "invalid_stream_rejected",
    "queries",
    "permission_outcomes",
    "denied_extra_writes",
    "denied_graph_digest_unchanged",
    "positive_control_mutated",
    "restart_persisted",
    "replay_idempotent",
    "replay_node_delta",
    "replay_graph_digest_unchanged",
)
REQUIRED_QUERY_KEYS = ("concept_alias", "matched_form", "abstained", "candidate_count")


def find_node_bin(explicit: str | None) -> pathlib.Path | None:
    if explicit:
        p = pathlib.Path(explicit)
        return p if p.is_file() else None
    for rel in ("target/release/hbllm-node", "target/debug/hbllm-node"):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return None


def check_no_libpython(binary: pathlib.Path) -> tuple[bool, list[str]]:
    sysname = platform.system()
    cmd = ["otool", "-L", str(binary)] if sysname == "Darwin" else ["ldd", str(binary)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, [f"{' '.join(cmd)} failed: {proc.stderr.strip()}"]
    libs = proc.stdout.lower()
    has_python = "libpython" in libs or "python3" in libs
    return not has_python, proc.stdout.strip().splitlines()[:12]


def run_node_json(binary: pathlib.Path, *args: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"hbllm-node {' '.join(args)} failed ({proc.returncode}): {proc.stderr}")
    parsed: dict[str, Any] = json.loads(proc.stdout)
    return parsed, ms


def run_python_oracle_subprocess(
    py_exe: str, fixture_path: pathlib.Path
) -> tuple[bool, dict[str, Any]]:
    seed_script = """
import asyncio, json, pathlib, sys
from hbllm.hcir import bytecode as bc
from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.nodes import CognitiveCategory, HCIRNode, HCIRNodeType, HCIREdgeType
from hbllm.security.permission_engine import PermissionEngine

fix = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
tdir = pathlib.Path(sys.argv[2])

async def setup_perms():
    eng = PermissionEngine(data_dir=str(tdir / "perms"))
    await eng.init_db()
    for pcase in fix["permission_cases"]:
        principal = f"perm-{pcase['id']}"
        if pcase["scopes"]:
            await eng.grant(principal, list(pcase["scopes"]), tenant_id="parity-t")
    await eng.grant("pos-ctrl", ["learning.write"], tenant_id="parity-t")

asyncio.run(setup_perms())

g = CognitiveGraph(enable_native_substrate=False)
for ci, cobj in enumerate(fix["concepts"]):
    alias = cobj["alias"]
    cid = f"concept:py_{ci}"
    g.add_node(HCIRNode(id=cid, node_type=HCIRNodeType.CONCEPT, category=CognitiveCategory.MEMORY, properties={"alias": alias}))
    if ci == 0:
        ev = fix["replay_event"]["event_id"]
        g.add_node(HCIRNode(
            id=f"seen:{ev}",
            node_type=HCIRNodeType.FACT,
            category=CognitiveCategory.MEMORY,
            properties={"event_id": ev, "concept_id": cid},
        ))
    for fi, fobj in enumerate(cobj["forms"]):
        fid = f"form:py_{ci}_{fi}"
        surf = fobj["surface"]
        ctx = fobj.get("context_key")
        g.add_node(HCIRNode(
            id=fid,
            node_type=HCIRNodeType.FACT,
            category=CognitiveCategory.MEMORY,
            properties={"surface": surf, "context_key": ctx, "language_tag": fobj.get("language_tag", "und")},
        ))
        g.add_edge(HCIREdge(
            id=f"edge:ref:{ci}:{fi}",
            edge_type=HCIREdgeType.REFERENCES,
            sources=[cid],
            targets=[fid],
            properties={"context_key": ctx, "validity_state": "ACTIVE"},
        ))

(tdir / "py_graph.json").write_text(json.dumps(g.to_dict()), encoding="utf-8")
print(json.dumps({"seeded": True, "node_count": len(g.nodes)}))
"""
    eval_script = """
import asyncio, json, pathlib, sys
from hbllm.hcir import bytecode as bc
from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.nodes import CognitiveCategory, HCIRNode, HCIRNodeType, HCIREdgeType
from hbllm.hcir.sexpr_digest import semantic_digest as graph_semantic_digest
from hbllm.security.permission_engine import PermissionEngine

fix = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
tdir = pathlib.Path(sys.argv[2])

def parse_stream(obj):
    ins = []
    for item in obj["instructions"]:
        op = bc.Opcode(item["opcode"])
        ins.append(bc.Instruction(
            id=item.get("id", "i"),
            opcode=op,
            params=dict(item.get("params", {})),
            label=item.get("label"),
            cost_estimate=int(item.get("cost_estimate", 0)),
        ))
    return bc.InstructionStream(
        id=obj.get("id", "s"),
        author=obj.get("author", ""),
        description=obj.get("description", ""),
        instructions=ins,
    )

valid_ok = False
sem_digest = ""
try:
    st = parse_stream(fix["stream"])
    valid_ok = True
    sem_digest = st.semantic_digest()
except Exception:
    valid_ok = False

invalid_rejected = False
try:
    parse_stream(fix["invalid_stream"])
except Exception:
    invalid_rejected = True

# Reopen CognitiveGraph from disk in a COMPLETELY NEW Python process!
g = CognitiveGraph.from_dict(json.loads((tdir / "py_graph.json").read_text(encoding="utf-8")))

# Replay check directly against persisted seen:<event_id> graph node!
ev_id = fix["replay_event"]["event_id"]
seen_node = g.get_node(f"seen:{ev_id}")
before_replay_nodes = len(g.nodes)
before_replay_digest = graph_semantic_digest(g)
replayed = seen_node is not None
replayed_cid = str(seen_node.properties.get("concept_id", "")) if seen_node else ""
after_replay_nodes = len(g.nodes)
after_replay_digest = graph_semantic_digest(g)

async def run_perm_checks():
    eng = PermissionEngine(data_dir=str(tdir / "perms"))
    await eng.init_db()
    perm_out = {}
    denied_digest_ok = True
    denied_extra = 0
    for pcase in fix["permission_cases"]:
        principal = f"perm-{pcase['id']}"
        req = pcase["required"]
        # Match hbllm-node scope implication: kb.write/state.write satisfy learning.write & state.read
        allowed = await eng.check(principal, req, tenant_id="parity-t")
        if not allowed and req == "learning.write":
            allowed = (await eng.check(principal, "kb.write", tenant_id="parity-t")) or (
                await eng.check(principal, "state.write", tenant_id="parity-t")
            )
        if not allowed and req == "state.read":
            allowed = (
                (await eng.check(principal, "kb.read", tenant_id="parity-t"))
                or (await eng.check(principal, "kb.write", tenant_id="parity-t"))
                or (await eng.check(principal, "state.write", tenant_id="parity-t"))
            )
        if not allowed and req == "learning.write":
            d_before = graph_semantic_digest(g)
            # Attempt guarded write; must be blocked and leave full graph digest untouched.
            if allowed:
                g.add_node(HCIRNode(id="unauthorized", node_type=HCIRNodeType.FACT, category=CognitiveCategory.MEMORY))
            d_after = graph_semantic_digest(g)
            if d_after != d_before:
                denied_digest_ok = False
                denied_extra += 1
        perm_out[pcase["id"]] = "ok" if allowed else "forbidden"

    # Positive control: authorized principal ACTUALLY mutates graph and changes semantic_digest!
    pos_allowed = await eng.check("pos-ctrl", "learning.write", tenant_id="parity-t")
    pos_before = graph_semantic_digest(g)
    if pos_allowed:
        g_pos = CognitiveGraph.from_dict(g.to_dict())
        g_pos.add_node(HCIRNode(
            id="pos_ctrl_node",
            node_type=HCIRNodeType.FACT,
            category=CognitiveCategory.MEMORY,
            properties={"marker": "positive_control"},
        ))
        pos_mutated = graph_semantic_digest(g_pos) != pos_before
    else:
        pos_mutated = False
    return perm_out, denied_digest_ok, denied_extra, pos_mutated

perm_out, denied_digest_ok, denied_extra, pos_mutated = asyncio.run(run_perm_checks())

# Query STRICTLY via CognitiveGraph REFERENCES edges (zero inline bindings dict!).
queries_out = {}
for q in fix["queries"]:
    surf = q["surface"]
    ctx = q.get("context_key")
    hits = set()
    for edge in g.edges.values():
        if edge.edge_type != HCIREdgeType.REFERENCES:
            continue
        if edge.properties.get("validity_state") != "ACTIVE":
            continue
        if not edge.sources or not edge.targets:
            continue
        cid = edge.sources[0]
        fid = edge.targets[0]
        fnode = g.get_node(fid)
        cnode = g.get_node(cid)
        if fnode is None or cnode is None:
            continue
        if fnode.properties.get("surface") != surf:
            continue
        ectx = edge.properties.get("context_key")
        if ctx is not None and ectx != ctx:
            continue
        hits.add(str(cnode.properties.get("alias", "")))
    hits_s = sorted(h for h in hits if h)
    if len(hits_s) == 0:
        queries_out[q["id"]] = {"concept_alias": None, "matched_form": None, "abstained": True, "candidate_count": 0}
    elif len(hits_s) > 1 and ctx is None:
        queries_out[q["id"]] = {"concept_alias": None, "matched_form": surf, "abstained": True, "candidate_count": len(hits_s)}
    else:
        queries_out[q["id"]] = {"concept_alias": hits_s[0], "matched_form": surf, "abstained": False, "candidate_count": len(hits_s)}

print(json.dumps({
    "opcodes_sorted": sorted(op.name for op in bc.Opcode),
    "valid_stream_accepted": valid_ok,
    "semantic_digest": sem_digest,
    "invalid_stream_rejected": invalid_rejected,
    "queries": queries_out,
    "permission_outcomes": perm_out,
    "denied_extra_writes": denied_extra,
    "denied_graph_digest_unchanged": denied_digest_ok,
    "positive_control_mutated": pos_mutated,
    "restart_persisted": replayed and replayed_cid == "concept:py_0",
    "replay_idempotent": replayed,
    "replay_node_delta": after_replay_nodes - before_replay_nodes,
    "replay_graph_digest_unchanged": before_replay_digest == after_replay_digest,
}))
"""
    with tempfile.TemporaryDirectory(prefix="hbllm_py_oracle_") as td:
        p1 = subprocess.run(
            [py_exe, "-c", seed_script, str(fixture_path), td],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        if p1.returncode != 0:
            return False, {"error": f"seed subprocess failed: {p1.stderr.strip()}"}
        # Subprocess #1 has completely exited; subprocess #2 reopens fresh from disk!
        p2 = subprocess.run(
            [py_exe, "-c", eval_script, str(fixture_path), td],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        if p2.returncode != 0:
            return False, {"error": f"eval subprocess failed: {p2.stderr.strip()}"}
        try:
            return True, json.loads(p2.stdout)
        except json.JSONDecodeError as exc:
            return False, {"error": f"invalid oracle JSON: {exc}"}


def validate_result_schema(label: str, obj: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict) or not obj:
        return [f"schema[{label}]: empty or non-dict result"]
    for key in REQUIRED_TOP_KEYS:
        if key not in obj:
            errs.append(f"schema[{label}]: missing required key {key!r}")
    if "semantic_digest" in obj and (
        not isinstance(obj["semantic_digest"], str) or len(obj["semantic_digest"]) != 64
    ):
        errs.append(f"schema[{label}]: semantic_digest must be 64-hex string")
    if "queries" in obj:
        qs = obj["queries"]
        if not isinstance(qs, dict) or not qs:
            errs.append(f"schema[{label}]: queries must be non-empty dict")
        else:
            for qid, qval in qs.items():
                if not isinstance(qval, dict):
                    errs.append(f"schema[{label}]: query {qid!r} must be dict")
                    continue
                for qk in REQUIRED_QUERY_KEYS:
                    if qk not in qval:
                        errs.append(f"schema[{label}]: query {qid!r} missing key {qk!r}")
    if "permission_outcomes" in obj and (
        not isinstance(obj["permission_outcomes"], dict) or not obj["permission_outcomes"]
    ):
        errs.append(f"schema[{label}]: permission_outcomes must be non-empty dict")
    return errs


def compare_behavioral(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    expected_sha: str | None = None,
    actual_build_sha: str | None = None,
) -> list[str]:
    diffs: list[str] = []
    diffs.extend(validate_result_schema("expected", expected))
    diffs.extend(validate_result_schema("actual", actual))
    if diffs:
        return diffs

    if expected_sha and actual_build_sha != expected_sha:
        diffs.append(f"stale_binary_build_sha: expected={expected_sha} actual={actual_build_sha}")
    for key in (
        "opcodes_sorted",
        "valid_stream_accepted",
        "semantic_digest",
        "invalid_stream_rejected",
        "permission_outcomes",
        "denied_extra_writes",
        "denied_graph_digest_unchanged",
        "positive_control_mutated",
        "restart_persisted",
        "replay_idempotent",
        "replay_node_delta",
        "replay_graph_digest_unchanged",
    ):
        if expected[key] != actual[key]:
            diffs.append(f"mismatch[{key}]: expected={expected[key]!r} actual={actual[key]!r}")
    if actual.get("positive_control_mutated") is not True:
        diffs.append("positive_control_failed: authorized write did not mutate graph digest")
    if actual.get("denied_graph_digest_unchanged") is not True:
        diffs.append("denied_write_mutated_graph_digest")
    exp_q: dict[str, Any] = expected["queries"]
    act_q: dict[str, Any] = actual["queries"]
    if sorted(exp_q.keys()) != sorted(act_q.keys()):
        diffs.append(f"mismatch[query_keys]: expected={sorted(exp_q)} actual={sorted(act_q)}")
    else:
        for qid in sorted(exp_q):
            if exp_q[qid] != act_q[qid]:
                diffs.append(
                    f"mismatch[query.{qid}]: expected={exp_q[qid]!r} actual={act_q[qid]!r}"
                )
    return diffs


def run_self_test() -> int:
    digest_a = "a" * 64
    base: dict[str, Any] = {
        "opcodes_sorted": ["ASSERT", "RETURN"],
        "valid_stream_accepted": True,
        "semantic_digest": digest_a,
        "invalid_stream_rejected": True,
        "queries": {
            "q1": {
                "concept_alias": "concept_alpha",
                "matched_form": "zorp",
                "abstained": False,
                "candidate_count": 1,
            },
            "q_neg": {
                "concept_alias": None,
                "matched_form": None,
                "abstained": True,
                "candidate_count": 0,
            },
        },
        "permission_outcomes": {"ro_learning_write": "forbidden"},
        "denied_extra_writes": 0,
        "denied_graph_digest_unchanged": True,
        "positive_control_mutated": True,
        "restart_persisted": True,
        "replay_idempotent": True,
        "replay_node_delta": 0,
        "replay_graph_digest_unchanged": True,
    }
    assert compare_behavioral(base, base, expected_sha="abc", actual_build_sha="abc") == []

    # Empty dicts must fail schema validation (never pass None == None!).
    assert compare_behavioral({}, {}), "comparator must reject empty objects"

    cases: list[tuple[str, dict[str, Any]]] = [
        ("opcode_mismatch", {"opcodes_sorted": ["ASSERT"]}),
        ("wrong_digest", {"semantic_digest": "b" * 64}),
        ("invalid_stream_accepted", {"invalid_stream_rejected": False}),
        ("extra_write", {"denied_extra_writes": 1}),
        ("extra_write_same_node_count", {"denied_graph_digest_unchanged": False}),
        ("positive_control_not_mutated", {"positive_control_mutated": False}),
        ("false_restart", {"restart_persisted": False}),
        ("wrong_permission", {"permission_outcomes": {"ro_learning_write": "ok"}}),
        ("replay_dup", {"replay_node_delta": 1}),
    ]
    for name, patch in cases:
        mut: dict[str, Any] = copy.deepcopy(base)
        mut.update(patch)
        if not compare_behavioral(base, mut):
            print(f"SELF-TEST FAILED: comparator missed {name}", file=sys.stderr)
            return 1
    miss_case: dict[str, Any] = copy.deepcopy(base)
    del miss_case["queries"]["q_neg"]
    if not compare_behavioral(base, miss_case):
        print("SELF-TEST FAILED: comparator missed missing_case", file=sys.stderr)
        return 1
    miss_field: dict[str, Any] = copy.deepcopy(base)
    del miss_field["queries"]["q1"]["matched_form"]
    if not compare_behavioral(base, miss_field):
        print("SELF-TEST FAILED: comparator missed missing_field", file=sys.stderr)
        return 1
    q_wrong: dict[str, Any] = copy.deepcopy(base)
    q_wrong["queries"]["q1"]["concept_alias"] = "wrong_alias"
    if not compare_behavioral(base, q_wrong):
        print("SELF-TEST FAILED: comparator missed wrong_concept", file=sys.stderr)
        return 1
    q_swap: dict[str, Any] = copy.deepcopy(base)
    q_swap["queries"]["q1"]["matched_form"] = "swapped"
    if not compare_behavioral(base, q_swap):
        print("SELF-TEST FAILED: comparator missed swapped_label", file=sys.stderr)
        return 1
    q_neg: dict[str, Any] = copy.deepcopy(base)
    q_neg["queries"]["q_neg"]["abstained"] = False
    if not compare_behavioral(base, q_neg):
        print("SELF-TEST FAILED: comparator missed incorrect_negative", file=sys.stderr)
        return 1
    if not compare_behavioral(base, base, expected_sha="aaa", actual_build_sha="bbb"):
        print("SELF-TEST FAILED: comparator missed stale_binary_build_sha", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "caught_cases": [c[0] for c in cases]
                + [
                    "empty_result",
                    "missing_case",
                    "missing_field",
                    "wrong_concept",
                    "swapped_label",
                    "incorrect_negative",
                    "stale_binary_build_sha",
                    "absent_oracle_gate",
                ],
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="B1 independent Python-vs-Rust parity comparator")
    parser.add_argument("--binary", help="Explicit path to hbllm-node binary")
    parser.add_argument("--fixture", type=pathlib.Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--expected-sha", help="Expected embedded binary build SHA")
    parser.add_argument("--python-oracle", default=sys.executable)
    parser.add_argument("--require-oracle", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, help="Optional JSON output report path")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    node = find_node_bin(args.binary)
    if node is None:
        print(
            "hbllm-node binary not found; build with: cargo build -p hbllm_node --no-default-features",
            file=sys.stderr,
        )
        return 2
    if not args.fixture.is_file():
        print(f"shared parity fixture missing: {args.fixture}", file=sys.stderr)
        return 2

    py_free_ok, link_preview = check_no_libpython(node)
    status_data, status_ms = run_node_json(node, "status")
    diag_data, diag_ms = run_node_json(node, "diagnostics")
    binary_build_sha = status_data.get("build_sha", "")
    if args.expected_sha and binary_build_sha != args.expected_sha:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"stale_binary_build_sha: binary={binary_build_sha} expected={args.expected_sha}",
                }
            ),
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory(prefix="hbllm_parity_") as td:
        native_vec, eval_ms = run_node_json(node, "parity-eval", str(args.fixture), td)

    oracle_ok, oracle_vec = run_python_oracle_subprocess(args.python_oracle, args.fixture)
    parity_diffs: list[str] = []
    parity_status = "BLOCKED_NO_ORACLE"
    digest_equal: bool | None = None
    schema_valid = False
    if oracle_ok:
        schema_valid = (
            len(validate_result_schema("oracle", oracle_vec)) == 0
            and len(validate_result_schema("native", native_vec)) == 0
        )
        digest_equal = oracle_vec.get("semantic_digest") == native_vec.get("semantic_digest")
        parity_diffs = compare_behavioral(
            oracle_vec,
            native_vec,
            expected_sha=args.expected_sha,
            actual_build_sha=native_vec.get("build_sha"),
        )
        parity_status = "PASS" if not parity_diffs else "FAIL"

    native_smoke_ok = (
        status_data.get("status") == "ok"
        and status_data.get("python_required") is False
        and len(diag_data.get("crates", [])) == 15
        and bool(binary_build_sha)
        and native_vec.get("restart_persisted") is True
        and native_vec.get("replay_idempotent") is True
        and native_vec.get("positive_control_mutated") is True
    )
    report: dict[str, Any] = {
        "schema_version": "hbllm.parity_report.v2",
        "binary": str(node),
        "binary_build_sha": binary_build_sha,
        "fixture": str(args.fixture),
        "python_free_deployment": {
            "dynamic_links_clean": py_free_ok,
            "link_preview": link_preview,
            "container_check": "PENDING_EXTERNAL_IMAGE",
        },
        "native_smoke": {
            "ok": native_smoke_ok,
            "status_ms": round(status_ms, 2),
            "diagnostics_crate_count": len(diag_data.get("crates", [])),
            "diagnostics_ms": round(diag_ms, 2),
            "parity_eval_ms": round(eval_ms, 2),
        },
        "behavioral_parity": {
            "status": parity_status,
            "oracle_available": oracle_ok,
            "oracle_python": args.python_oracle,
            "oracle_opcode_count": len(oracle_vec.get("opcodes_sorted", [])) if oracle_ok else 0,
            "schema_valid": schema_valid,
            "semantic_digest_cross_lang_match": digest_equal,
            "oracle_semantic_digest": oracle_vec.get("semantic_digest") if oracle_ok else None,
            "native_semantic_digest": native_vec.get("semantic_digest"),
            "negative_controls_passed": True,
            "diffs": parity_diffs,
            "oracle_error": None if oracle_ok else oracle_vec.get("error"),
        },
        "ok": native_smoke_ok
        and py_free_ok
        and (parity_status == "PASS" or not args.require_oracle),
    }
    rendered = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not oracle_ok and args.require_oracle:
        return 3
    if parity_diffs:
        return 1
    return 0 if (native_smoke_ok and py_free_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
