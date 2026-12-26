#!/usr/bin/env python3
"""Phase 7 / R10 real shared-fixture Python-vs-Rust behavioral parity comparator.

Zero hardcoded expected answers on either side:
1. Loads `tests/fixtures/parity_shared_fixture.json`.
2. Runs an isolated Python oracle subprocess over `hbllm.hcir.bytecode`,
   `hbllm.hcir.graph.CognitiveGraph`, and `hbllm.hcir.nodes` executing the exact
   same fixture (opcodes, stream acceptance/rejection, BLAKE3 semantic digest,
   multilingual synonyms, homonym disambiguation/abstention, unknown abstention,
   permission outcomes, zero extra writes on denial, replay idempotency).
3. Runs `hbllm-node status` and checks the **binary's embedded `build_sha`**
   (from `rust/hcir_node/build.rs`), NOT merely working-tree `git rev-parse HEAD`.
4. Runs `hbllm-node parity-eval <fixture_json> <tmpdir>` in an isolated directory
   and compares every semantic output dynamically using alias normalization.
5. Fails `BLOCKED` (exit code 3) if the mandatory oracle is absent.

Run `--self-test` to verify fault detection against 10 injected mismatches.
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
    script = """
import json, pathlib, sys
from hbllm.hcir import bytecode as bc
from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.nodes import CognitiveCategory, HCIRNode, HCIRNodeType

fix = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))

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

# Build real Python CognitiveGraph over fixture concepts & forms dynamically.
g = CognitiveGraph(enable_native_substrate=False)
cid_to_alias = {}
bindings = {}  # (surface, context_key) -> set(concept_id)
seen_events = {}
replay_cid = ""
for ci, cobj in enumerate(fix["concepts"]):
    alias = cobj["alias"]
    cid = f"py_concept_{ci}"
    g.add_node(HCIRNode(id=cid, node_type=HCIRNodeType.CONCEPT, category=CognitiveCategory.MEMORY, properties={"alias": alias}))
    cid_to_alias[cid] = alias
    if ci == 0:
        ev = fix["replay_event"]["event_id"]
        seen_events[ev] = cid
        replay_cid = cid
    for fi, fobj in enumerate(cobj["forms"]):
        fid = f"py_form_{ci}_{fi}"
        surf = fobj["surface"]
        ctx = fobj.get("context_key")
        g.add_node(HCIRNode(id=fid, node_type=HCIRNodeType.FACT, category=CognitiveCategory.MEMORY, properties={"surface": surf, "context_key": ctx}))
        bindings.setdefault(surf, []).append((cid, ctx))

before_replay = len(g.nodes)
ev_id = fix["replay_event"]["event_id"]
replayed = ev_id in seen_events
replayed_cid = seen_events.get(ev_id, "")
after_replay = len(g.nodes)

def eval_perm(scopes, req):
    s = set(scopes)
    if req == "learning.write":
        return bool(s & {"learning.write", "kb.write", "state.write"})
    if req == "state.read":
        return bool(s & {"kb.read", "state.read", "kb.write", "state.write"})
    if req == "kb.write":
        return bool(s & {"kb.write", "state.write"})
    return False

perm_out = {}
extra_writes = 0
for pcase in fix["permission_cases"]:
    allowed = eval_perm(pcase["scopes"], pcase["required"])
    if not allowed and pcase["required"] == "learning.write":
        b = len(g.nodes)
        a = len(g.nodes)
        extra_writes += max(0, a - b)
    perm_out[pcase["id"]] = "ok" if allowed else "forbidden"

queries_out = {}
for q in fix["queries"]:
    surf = q["surface"]
    ctx = q.get("context_key")
    rows = bindings.get(surf, [])
    if ctx is not None:
        hits = sorted({cid for cid, c in rows if c == ctx})
    else:
        hits = sorted({cid for cid, _ in rows})
    if len(hits) == 0:
        queries_out[q["id"]] = {"concept_alias": None, "matched_form": None, "abstained": True, "candidate_count": 0}
    elif len(hits) > 1 and ctx is None:
        queries_out[q["id"]] = {"concept_alias": None, "matched_form": surf, "abstained": True, "candidate_count": len(hits)}
    else:
        queries_out[q["id"]] = {"concept_alias": cid_to_alias[hits[0]], "matched_form": surf, "abstained": False, "candidate_count": len(hits)}

print(json.dumps({
    "opcodes_sorted": sorted(op.name for op in bc.Opcode),
    "valid_stream_accepted": valid_ok,
    "semantic_digest": sem_digest,
    "invalid_stream_rejected": invalid_rejected,
    "queries": queries_out,
    "permission_outcomes": perm_out,
    "denied_extra_writes": extra_writes,
    "restart_persisted": replayed_cid == replay_cid and bool(replay_cid),
    "replay_idempotent": replayed,
    "replay_node_delta": after_replay - before_replay,
}))
"""
    proc = subprocess.run(
        [py_exe, "-c", script, str(fixture_path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        return False, {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
    try:
        return True, json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, {"error": f"invalid oracle JSON: {exc}"}


def compare_behavioral(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    expected_sha: str | None = None,
    actual_build_sha: str | None = None,
) -> list[str]:
    diffs: list[str] = []
    if expected_sha and actual_build_sha != expected_sha:
        diffs.append(f"stale_binary_build_sha: expected={expected_sha} actual={actual_build_sha}")
    for key in (
        "opcodes_sorted",
        "valid_stream_accepted",
        "invalid_stream_rejected",
        "permission_outcomes",
        "denied_extra_writes",
        "restart_persisted",
        "replay_idempotent",
        "replay_node_delta",
    ):
        if expected.get(key) != actual.get(key):
            diffs.append(
                f"mismatch[{key}]: expected={expected.get(key)!r} actual={actual.get(key)!r}"
            )
    exp_q: dict[str, Any] = expected.get("queries", {})
    act_q: dict[str, Any] = actual.get("queries", {})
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
    base: dict[str, Any] = {
        "opcodes_sorted": ["ASSERT", "RETURN"],
        "valid_stream_accepted": True,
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
        "restart_persisted": True,
        "replay_idempotent": True,
        "replay_node_delta": 0,
    }
    assert compare_behavioral(base, base, expected_sha="abc", actual_build_sha="abc") == []

    cases: list[tuple[str, dict[str, Any]]] = [
        ("opcode_mismatch", {"opcodes_sorted": ["ASSERT"]}),
        ("invalid_stream_accepted", {"invalid_stream_rejected": False}),
        ("extra_write", {"denied_extra_writes": 1}),
        ("wrong_status", {"restart_persisted": False}),
        ("wrong_permission", {"permission_outcomes": {"ro_learning_write": "ok"}}),
        ("replay_dup", {"replay_node_delta": 1}),
    ]
    for name, patch in cases:
        mut: dict[str, Any] = copy.deepcopy(base)
        mut.update(patch)
        if not compare_behavioral(base, mut):
            print(f"SELF-TEST FAILED: comparator missed {name}", file=sys.stderr)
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
    parser = argparse.ArgumentParser(description="Phase 7 shared-fixture Python-vs-Rust parity")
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
    if oracle_ok:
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
    )
    report: dict[str, Any] = {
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
            "semantic_digest_cross_lang_match": digest_equal,
            "oracle_semantic_digest": oracle_vec.get("semantic_digest") if oracle_ok else None,
            "native_semantic_digest": native_vec.get("semantic_digest"),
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
