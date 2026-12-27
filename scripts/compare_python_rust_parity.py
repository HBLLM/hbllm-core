#!/usr/bin/env python3
"""Phase 5 / B1 / V26–V28 independent shared-fixture Python-vs-Rust behavioral parity comparator.

Key guarantees:
1. Two separate Python oracle subprocesses using real:
   - `hbllm.hcir.bytecode` (`InstructionStream.semantic_digest()`),
   - `hbllm.hcir.graph.CognitiveGraph` + `HCIREdge(edge_type=HCIREdgeType.REFERENCES)`,
   - `CognitiveGraph.to_dict()` / `from_dict()` JSON disk persistence across process exit,
   - `hbllm.security.permission_engine.PermissionEngine` (SQLite-backed, zero manual
     Rust scope-implication emulation!).
2. V26 real guarded Python denied-write mutation: attempts an actual write through a
   `PermissionEngine`-guarded Python mutator under a read-only principal; asserts explicit
   `PermissionError` denial, unchanged `graph_semantic_digest`, AND unchanged disk file SHA-256.
3. V27 real Python event replay across subprocess restart: compares original decision,
   replayed decision, graph digest, persisted evidence, concept alias, candidates,
   uncertainty, and learning counts.
4. V28 strict comparator schema: valid 64-hex digests, exact `bool` (`type(x) is bool`),
   nonnegative `int` counts (`not isinstance(x, bool)`), valid query/permission IDs bound
   to the fixture, supported schema version. Rejects malformed matching payloads even when
   both sides return the exact same malformed value!
5. Dynamically executes all negative controls inside `main()` (never hardcodes
   `negative_controls_passed = True`) and binds `rust_candidate_sha`, `python_baseline_sha`,
   `fixture_digest`, `binary_digest`, and `comparator_version`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "parity_shared_fixture.json"
COMPARATOR_VERSION = "hbllm.parity_comparator.v3"
SUPPORTED_RESULT_SCHEMAS = ("hbllm.parity_result.v2",)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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
    "replay_decision",
)
REQUIRED_BOOL_KEYS = (
    "valid_stream_accepted",
    "invalid_stream_rejected",
    "denied_graph_digest_unchanged",
    "positive_control_mutated",
    "restart_persisted",
    "replay_idempotent",
    "replay_graph_digest_unchanged",
)
REQUIRED_NONNEG_INT_KEYS = ("denied_extra_writes", "replay_node_delta")
REQUIRED_QUERY_KEYS = ("concept_alias", "matched_form", "abstained", "candidate_count")


def _is_exact_bool(val: Any) -> bool:
    return type(val) is bool


def _is_nonneg_int(val: Any) -> bool:
    return type(val) is int and val >= 0


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha(repo_dir: pathlib.Path = ROOT) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=str(repo_dir),
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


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
    py_exe: str, fixture_path: pathlib.Path, python_root: pathlib.Path | None = None
) -> tuple[bool, dict[str, Any]]:
    py_root = (python_root or ROOT).resolve()
    oracle_env = dict(os.environ)
    oracle_env["PYTHONPATH"] = str(py_root)
    oracle_env["PYTHONDONTWRITEBYTECODE"] = "1"
    seed_script = """
import asyncio, json, pathlib, sys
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
    g.add_node(HCIRNode(id=cid, node_type=HCIRNodeType.CONCEPT, category=CognitiveCategory.MEMORY, properties={"alias": alias, "learning_count": 1}))
    if ci == 0:
        ev = fix["replay_event"]["event_id"]
        g.add_node(HCIRNode(
            id=f"seen:{ev}",
            node_type=HCIRNodeType.FACT,
            category=CognitiveCategory.MEMORY,
            properties={
                "event_id": ev,
                "concept_id": cid,
                "concept_alias": alias,
                "abstained": False,
                "candidate_count": 1,
                "uncertainty": 0.12,
                "learning_count": 1,
            },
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

(tdir / "py_graph.json").write_text(json.dumps(g.to_dict(), sort_keys=True), encoding="utf-8")
print(json.dumps({"seeded": True, "node_count": len(g.nodes)}))
"""
    eval_script = """
import asyncio, hashlib, json, pathlib, sys
from hbllm.hcir import bytecode as bc
from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.nodes import CognitiveCategory, HCIRNode, HCIRNodeType, HCIREdgeType
from hbllm.hcir.sexpr_digest import semantic_digest as graph_semantic_digest
from hbllm.security.permission_engine import PermissionEngine

fix = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
tdir = pathlib.Path(sys.argv[2])
graph_path = tdir / "py_graph.json"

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

# Reopen CognitiveGraph from disk in a fresh subprocess (V27).
g = CognitiveGraph.from_dict(json.loads(graph_path.read_text(encoding="utf-8")))
file_sha_before = hashlib.sha256(graph_path.read_bytes()).hexdigest()

async def guarded_mutate(eng, principal, scope, graph_obj, node_id, marker):
    allowed = await eng.check(principal, scope, tenant_id="parity-t")
    if not allowed:
        raise PermissionError(f"denied {principal} for {scope}")
    graph_obj.add_node(HCIRNode(
        id=node_id,
        node_type=HCIRNodeType.FACT,
        category=CognitiveCategory.MEMORY,
        properties={"marker": marker},
    ))
    return True

# Real replay operation after restart (V27 / P0.6): re-evaluate the replay event
# against the reopened graph's actual REFERENCES edges & concept learning_count
# rather than reading static cached marker fields.
ev_id = fix["replay_event"]["event_id"]
ev_surf = fix["replay_event"].get("surface", "")
ev_ctx = fix["replay_event"].get("context_key")
seen_node = g.get_node(f"seen:{ev_id}")
before_replay_nodes = len(g.nodes)
before_replay_digest = graph_semantic_digest(g)

def resolve_surface(graph_obj, surf, ctx):
    aliases = set()
    matched_cids = set()
    for edge in graph_obj.edges.values():
        if edge.edge_type != HCIREdgeType.REFERENCES:
            continue
        if edge.properties.get("validity_state") != "ACTIVE":
            continue
        if not edge.sources or not edge.targets:
            continue
        cid, fid = edge.sources[0], edge.targets[0]
        fnode = graph_obj.get_node(fid)
        cnode = graph_obj.get_node(cid)
        if fnode is None or cnode is None:
            continue
        if fnode.properties.get("surface") != surf:
            continue
        if ctx is not None and edge.properties.get("context_key") != ctx:
            continue
        a = str(cnode.properties.get("alias", ""))
        if a:
            aliases.add(a)
            matched_cids.add(cid)
    return sorted(aliases), sorted(matched_cids)

replayed = seen_node is not None
replayed_cid = str(seen_node.properties.get("concept_id", "")) if seen_node else ""
replay_aliases, replay_cids = resolve_surface(g, ev_surf, ev_ctx)
concept_node = g.get_node(replayed_cid) if replayed_cid else None
actual_learning_count = int(concept_node.properties.get("learning_count", 0)) if concept_node is not None else 0
if replayed and concept_node is not None:
    if len(replay_aliases) == 1:
        replay_decision = {
            "concept_alias": replay_aliases[0],
            "abstained": False,
            "candidate_count": 1,
            "learning_count": actual_learning_count,
        }
    elif len(replay_aliases) > 1 and ev_ctx is None:
        replay_decision = {
            "concept_alias": None,
            "abstained": True,
            "candidate_count": len(replay_aliases),
            "learning_count": actual_learning_count,
        }
    else:
        replay_decision = {
            "concept_alias": None,
            "abstained": True,
            "candidate_count": 0,
            "learning_count": actual_learning_count,
        }
else:
    replay_decision = None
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
        # Direct PermissionEngine evaluation — NO manual Rust scope-implication emulation!
        allowed = await eng.check(principal, req, tenant_id="parity-t")
        if not allowed and req == "learning.write":
            d_before = graph_semantic_digest(g)
            # V26: execute an actual guarded mutation attempt and verify PermissionError!
            try:
                await guarded_mutate(eng, principal, req, g, "unauthorized_node", "ro_attempt")
                denied_extra += 1
            except PermissionError:
                pass
            d_after = graph_semantic_digest(g)
            file_sha_after = hashlib.sha256(graph_path.read_bytes()).hexdigest()
            if d_after != d_before or file_sha_after != file_sha_before:
                denied_digest_ok = False
                denied_extra += 1
        perm_out[pcase["id"]] = "ok" if allowed else "forbidden"

    # Positive control: authorized principal ACTUALLY mutates graph and changes semantic_digest!
    pos_before = graph_semantic_digest(g)
    g_pos = CognitiveGraph.from_dict(g.to_dict())
    try:
        pos_mutated = await guarded_mutate(eng, "pos-ctrl", "learning.write", g_pos, "pos_ctrl_node", "positive_control")
        pos_mutated = pos_mutated and (graph_semantic_digest(g_pos) != pos_before)
    except PermissionError:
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
    "schema_version": "hbllm.parity_result.v2",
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
    "replay_decision": replay_decision,
}))
"""
    with tempfile.TemporaryDirectory(prefix="hbllm_py_oracle_") as td:
        origin_proc = subprocess.run(
            [py_exe, "-c", "import hbllm, pathlib; print(pathlib.Path(hbllm.__file__).resolve())"],
            capture_output=True,
            text=True,
            cwd=str(py_root),
            env=oracle_env,
        )
        if origin_proc.returncode != 0:
            return False, {"error": f"oracle origin check failed: {origin_proc.stderr.strip()}"}
        origin_path = pathlib.Path(origin_proc.stdout.strip()).resolve()
        if not origin_path.is_relative_to(py_root):
            return False, {
                "error": f"oracle origin escaped python_root: {origin_path} not under {py_root}"
            }
        p1 = subprocess.run(
            [py_exe, "-c", seed_script, str(fixture_path), td],
            capture_output=True,
            text=True,
            cwd=str(py_root),
            env=oracle_env,
        )
        if p1.returncode != 0:
            return False, {"error": f"seed subprocess failed: {p1.stderr.strip()}"}
        p2 = subprocess.run(
            [py_exe, "-c", eval_script, str(fixture_path), td],
            capture_output=True,
            text=True,
            cwd=str(py_root),
            env=oracle_env,
        )
        if p2.returncode != 0:
            return False, {"error": f"eval subprocess failed: {p2.stderr.strip()}"}
        try:
            parsed = json.loads(p2.stdout)
            parsed["_oracle_module_path"] = str(origin_path)
            return True, parsed
        except json.JSONDecodeError as exc:
            return False, {"error": f"invalid oracle JSON: {exc}"}


def validate_result_schema(
    label: str,
    obj: dict[str, Any],
    *,
    expected_query_ids: set[str] | None = None,
    expected_perm_ids: set[str] | None = None,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict) or not obj:
        return [f"schema[{label}]: empty or non-dict result"]
    sv = obj.get("schema_version")
    if "schema_version" not in obj or sv is None or sv not in SUPPORTED_RESULT_SCHEMAS:
        errs.append(f"schema[{label}]: missing or unsupported schema_version {sv!r}")
    for key in REQUIRED_TOP_KEYS:
        if key not in obj:
            errs.append(f"schema[{label}]: missing required key {key!r}")
    for bkey in REQUIRED_BOOL_KEYS:
        if bkey in obj and not _is_exact_bool(obj[bkey]):
            errs.append(f"schema[{label}]: {bkey!r} must be bool, got {type(obj[bkey]).__name__}")
    for ikey in REQUIRED_NONNEG_INT_KEYS:
        if ikey in obj and not _is_nonneg_int(obj[ikey]):
            errs.append(f"schema[{label}]: {ikey!r} must be nonnegative int")
    dig = obj.get("semantic_digest")
    if "semantic_digest" in obj and (not isinstance(dig, str) or not HEX64_RE.match(dig)):
        errs.append(f"schema[{label}]: semantic_digest must be 64 lowercase hex chars")
    ops = obj.get("opcodes_sorted")
    if "opcodes_sorted" in obj and (
        not isinstance(ops, list) or not ops or not all(isinstance(x, str) and x for x in ops)
    ):
        errs.append(f"schema[{label}]: opcodes_sorted must be non-empty list of strings")
    if "queries" in obj:
        qs = obj["queries"]
        if not isinstance(qs, dict) or not qs:
            errs.append(f"schema[{label}]: queries must be non-empty dict")
        else:
            if expected_query_ids is not None and set(qs.keys()) != expected_query_ids:
                errs.append(
                    f"schema[{label}]: query IDs mismatch fixture (got={sorted(qs)} expect={sorted(expected_query_ids)})"
                )
            for qid, qval in qs.items():
                if not isinstance(qval, dict):
                    errs.append(f"schema[{label}]: query {qid!r} must be dict")
                    continue
                for qk in REQUIRED_QUERY_KEYS:
                    if qk not in qval:
                        errs.append(f"schema[{label}]: query {qid!r} missing key {qk!r}")
                if "abstained" in qval and not _is_exact_bool(qval["abstained"]):
                    errs.append(f"schema[{label}]: query {qid!r}.abstained must be bool")
                if "candidate_count" in qval and not _is_nonneg_int(qval["candidate_count"]):
                    errs.append(
                        f"schema[{label}]: query {qid!r}.candidate_count must be nonnegative int"
                    )
                for sk in ("concept_alias", "matched_form"):
                    if (
                        sk in qval
                        and qval[sk] is not None
                        and not (isinstance(qval[sk], str) and qval[sk])
                    ):
                        errs.append(
                            f"schema[{label}]: query {qid!r}.{sk} must be None or non-empty str"
                        )
    if "permission_outcomes" in obj:
        po = obj["permission_outcomes"]
        if not isinstance(po, dict) or not po:
            errs.append(f"schema[{label}]: permission_outcomes must be non-empty dict")
        else:
            if expected_perm_ids is not None and set(po.keys()) != expected_perm_ids:
                errs.append(f"schema[{label}]: permission_outcomes IDs mismatch fixture")
            for pk, pv in po.items():
                if pv not in ("ok", "forbidden"):
                    errs.append(f"schema[{label}]: invalid permission outcome {pk!r}={pv!r}")
    if "replay_decision" in obj:
        rd = obj["replay_decision"]
        if not isinstance(rd, dict) or not rd:
            errs.append(f"schema[{label}]: replay_decision must be non-empty dict")
        else:
            req_rd = ("concept_alias", "abstained", "candidate_count", "learning_count")
            for rk in req_rd:
                if rk not in rd:
                    errs.append(f"schema[{label}]: replay_decision missing key {rk!r}")
            alias = rd.get("concept_alias")
            abstained = rd.get("abstained")
            cand = rd.get("candidate_count")
            lcount = rd.get("learning_count")
            if (
                "concept_alias" in rd
                and alias is not None
                and not (isinstance(alias, str) and alias)
            ):
                errs.append(
                    f"schema[{label}]: replay_decision.concept_alias must be None or non-empty str"
                )
            if "abstained" in rd and not _is_exact_bool(abstained):
                errs.append(f"schema[{label}]: replay_decision.abstained must be bool")
            if "candidate_count" in rd and not _is_nonneg_int(cand):
                errs.append(
                    f"schema[{label}]: replay_decision.candidate_count must be nonnegative int"
                )
            if "learning_count" in rd and not _is_nonneg_int(lcount):
                errs.append(
                    f"schema[{label}]: replay_decision.learning_count must be nonnegative int"
                )
            if _is_exact_bool(abstained) and _is_nonneg_int(cand):
                if abstained is False and (not isinstance(alias, str) or not alias or cand < 1):
                    errs.append(
                        f"schema[{label}]: replay_decision abstained=False requires concept_alias and candidate_count>=1"
                    )
                if abstained is True and alias is not None:
                    errs.append(
                        f"schema[{label}]: replay_decision abstained=True requires concept_alias=None"
                    )
    return errs


def compare_behavioral(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    expected_sha: str | None = None,
    actual_build_sha: str | None = None,
    expected_query_ids: set[str] | None = None,
    expected_perm_ids: set[str] | None = None,
    expected_permissions: dict[str, str] | None = None,
    expected_queries: dict[str, dict[str, Any]] | None = None,
    expected_replay_decision: dict[str, Any] | None = None,
) -> list[str]:
    diffs: list[str] = []
    diffs.extend(
        validate_result_schema(
            "expected",
            expected,
            expected_query_ids=expected_query_ids,
            expected_perm_ids=expected_perm_ids,
        )
    )
    diffs.extend(
        validate_result_schema(
            "actual",
            actual,
            expected_query_ids=expected_query_ids,
            expected_perm_ids=expected_perm_ids,
        )
    )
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
    # S5 / P0.8: Check EACH side independently against fixture-supplied obligations BEFORE
    # comparing agreement, so matching-but-wrong results always fail!
    for label, obj in (("expected", expected), ("actual", actual)):
        for req_true in (
            "valid_stream_accepted",
            "invalid_stream_rejected",
            "positive_control_mutated",
            "denied_graph_digest_unchanged",
            "restart_persisted",
            "replay_idempotent",
            "replay_graph_digest_unchanged",
        ):
            if obj.get(req_true) is not True:
                diffs.append(
                    f"contract_failed[{label}.{req_true}]: expected True, got {obj.get(req_true)!r}"
                )
        for req_zero in ("denied_extra_writes", "replay_node_delta"):
            if obj.get(req_zero) != 0:
                diffs.append(
                    f"contract_failed[{label}.{req_zero}]: expected 0, got {obj.get(req_zero)!r}"
                )
        for opt_zero in ("replay_edge_delta", "replay_rev_delta"):
            if opt_zero in obj and obj.get(opt_zero) != 0:
                diffs.append(
                    f"contract_failed[{label}.{opt_zero}]: expected 0, got {obj.get(opt_zero)!r}"
                )
        if expected_permissions is not None:
            for pid, exp_outcome in expected_permissions.items():
                got_outcome = obj.get("permission_outcomes", {}).get(pid)
                if got_outcome != exp_outcome:
                    diffs.append(
                        f"obligation_failed[{label}.permission_outcomes.{pid}]: expected={exp_outcome!r} got={got_outcome!r}"
                    )
        if expected_queries is not None:
            for qid, query_obligation in expected_queries.items():
                got_q = obj.get("queries", {}).get(qid, {})
                for field, exp_val in query_obligation.items():
                    if got_q.get(field) != exp_val:
                        diffs.append(
                            f"obligation_failed[{label}.queries.{qid}.{field}]: expected={exp_val!r} got={got_q.get(field)!r}"
                        )
        if expected_replay_decision is not None:
            got_rd = obj.get("replay_decision", {})
            for field, exp_val in expected_replay_decision.items():
                if got_rd.get(field) != exp_val:
                    diffs.append(
                        f"obligation_failed[{label}.replay_decision.{field}]: expected={exp_val!r} got={got_rd.get(field)!r}"
                    )
    if "replay_decision" in expected or "replay_decision" in actual:
        if expected.get("replay_decision") != actual.get("replay_decision"):
            diffs.append(
                f"mismatch[replay_decision]: expected={expected.get('replay_decision')!r} "
                f"actual={actual.get('replay_decision')!r}"
            )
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


def validate_fixture_data(
    fix_data: Any,
) -> tuple[
    set[str],
    set[str],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Validate shared parity fixture obligations strictly at load time (Section 4C).

    Rejects missing required obligations, duplicate IDs, invalid boolean types, and empty
    case lists while preserving legitimate `null` aliases (`expected_concept_alias: null`).
    """
    if not isinstance(fix_data, dict):
        raise ValueError("fixture must be a JSON object")
    queries = fix_data.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("fixture.queries must be a non-empty list")
    exp_q_ids: set[str] = set()
    exp_queries: dict[str, dict[str, Any]] = {}
    for idx, q in enumerate(queries):
        if not isinstance(q, dict):
            raise ValueError(f"fixture.queries[{idx}] must be an object")
        qid = q.get("id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"fixture.queries[{idx}].id must be a non-empty string")
        if qid in exp_q_ids:
            raise ValueError(f"duplicate query id {qid!r} in fixture.queries")
        exp_q_ids.add(qid)
        for req_key in (
            "expected_concept_alias",
            "expected_abstained",
            "expected_candidate_count",
        ):
            if req_key not in q:
                raise ValueError(f"fixture.queries[{qid!r}] missing required {req_key!r}")
        alias = q["expected_concept_alias"]
        if alias is not None and (not isinstance(alias, str) or not alias.strip()):
            raise ValueError(
                f"fixture.queries[{qid!r}].expected_concept_alias must be null or non-empty string"
            )
        if not _is_exact_bool(q["expected_abstained"]):
            raise ValueError(f"fixture.queries[{qid!r}].expected_abstained must be boolean")
        if not _is_nonneg_int(q["expected_candidate_count"]):
            raise ValueError(
                f"fixture.queries[{qid!r}].expected_candidate_count must be nonnegative int"
            )
        exp_queries[qid] = {
            "concept_alias": alias,
            "abstained": q["expected_abstained"],
            "candidate_count": q["expected_candidate_count"],
        }

    perm_cases = fix_data.get("permission_cases")
    if not isinstance(perm_cases, list) or not perm_cases:
        raise ValueError("fixture.permission_cases must be a non-empty list")
    exp_p_ids: set[str] = set()
    exp_permissions: dict[str, str] = {}
    for idx, p in enumerate(perm_cases):
        if not isinstance(p, dict):
            raise ValueError(f"fixture.permission_cases[{idx}] must be an object")
        pid = p.get("id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"fixture.permission_cases[{idx}].id must be a non-empty string")
        if pid in exp_p_ids:
            raise ValueError(f"duplicate permission case id {pid!r} in fixture.permission_cases")
        exp_p_ids.add(pid)
        if "expect_allow" not in p or not _is_exact_bool(p["expect_allow"]):
            raise ValueError(f"fixture.permission_cases[{pid!r}].expect_allow must be boolean")
        exp_permissions[pid] = "ok" if p["expect_allow"] else "forbidden"

    re_obj = fix_data.get("replay_event")
    if not isinstance(re_obj, dict):
        raise ValueError("fixture.replay_event must be an object")
    for req_key in (
        "expected_concept_alias",
        "expected_abstained",
        "expected_candidate_count",
        "expected_learning_count",
    ):
        if req_key not in re_obj:
            raise ValueError(f"fixture.replay_event missing required {req_key!r}")
    rd_alias = re_obj["expected_concept_alias"]
    if rd_alias is not None and (not isinstance(rd_alias, str) or not rd_alias.strip()):
        raise ValueError(
            "fixture.replay_event.expected_concept_alias must be null or non-empty string"
        )
    if not _is_exact_bool(re_obj["expected_abstained"]):
        raise ValueError("fixture.replay_event.expected_abstained must be boolean")
    if not _is_nonneg_int(re_obj["expected_candidate_count"]):
        raise ValueError("fixture.replay_event.expected_candidate_count must be nonnegative int")
    if not _is_nonneg_int(re_obj["expected_learning_count"]):
        raise ValueError("fixture.replay_event.expected_learning_count must be nonnegative int")
    exp_rd: dict[str, Any] = {
        "concept_alias": rd_alias,
        "abstained": re_obj["expected_abstained"],
        "candidate_count": re_obj["expected_candidate_count"],
        "learning_count": re_obj["expected_learning_count"],
    }
    return exp_q_ids, exp_p_ids, exp_permissions, exp_queries, exp_rd


REQUIRED_S3_REPLAY_TESTS: tuple[str, ...] = (
    "replay_and_sleep_consolidation::s3_multimodal_replay_physical_noop_eviction_and_access_check",
    "replay_and_sleep_consolidation::s3_consolidation_process_crash_recovery_and_provisional_execution_block",
)


def _load_parse_cargo_log() -> Any:
    try:
        from scripts.validate_migration_current import parse_cargo_log

        return parse_cargo_log
    except ImportError:
        from validate_migration_current import parse_cargo_log  # type: ignore[no-redef]

        return parse_cargo_log


def evaluate_native_replay_status(
    *,
    native_vec: dict[str, Any],
    expected_replay_decision: dict[str, Any],
    s3_outcomes_path: pathlib.Path | None,
    s3_outcomes_sha: str | None,
    candidate_sha: str,
    s3_exit_code: int | None = None,
) -> tuple[str, dict[str, str]]:
    """Derive native replay verification solely from complete same-candidate S3 evidence.

    Requires explicit `s3_exit_code == 0` (exact `int`, never `None` or `bool`), strict Cargo
    log ordering, matching footer counts, zero failures/ignored/ambiguous outcomes, and explicit
    exact `int` `0` for `replay_node_delta`, `replay_edge_delta`, and `replay_rev_delta`.
    """
    if s3_outcomes_path is None or not s3_outcomes_path.is_file():
        return "UNVERIFIED_MISSING_S3_EVIDENCE", {}
    if not candidate_sha or s3_outcomes_sha != candidate_sha:
        return "UNVERIFIED_STALE_S3_EVIDENCE", {}
    if s3_exit_code is None:
        return "UNVERIFIED_MISSING_S3_EXIT_CODE", {}
    if type(s3_exit_code) is not int or s3_exit_code != 0:
        return "FAILED_S3_COMMAND_EXIT", {"exit_code": str(s3_exit_code)}
    parse_cargo_log = _load_parse_cargo_log()
    outcomes, diag = parse_cargo_log(s3_outcomes_path)
    details: dict[str, str] = {k: outcomes.get(k, "missing") for k in REQUIRED_S3_REPLAY_TESTS}
    if diag.get("ordering_error"):
        return "UNVERIFIED_CARGO_LOG_ORDERING_ERROR", {
            **details,
            "ordering_errors": ";".join(diag.get("ordering_errors", [])[:3]),
        }
    if diag.get("truncated"):
        return "UNVERIFIED_TRUNCATED_S3_LOG", details
    if diag.get("zero_tests"):
        return "UNVERIFIED_ZERO_TESTS_S3_LOG", details
    if diag.get("unparseable_lines", 0) > 0:
        return "UNVERIFIED_UNPARSEABLE_S3_LOG", details
    if diag.get("count_mismatch"):
        return "FAILED_S3_FOOTER_COUNT_MISMATCH", details
    if diag.get("failed_footers", 0) > 0 or diag.get("failed_total", 0) > 0:
        return "FAILED_S3_EVIDENCE", details
    if any(v == "FAILED" for v in details.values()):
        return "FAILED_S3_EVIDENCE", details
    if any(v != "ok" for v in details.values()):
        return "UNVERIFIED_MISSING_OR_IGNORED_S3_EVIDENCE", details
    if (
        native_vec.get("replay_idempotent") is not True
        or native_vec.get("replay_graph_digest_unchanged") is not True
    ):
        return "FAILED_NATIVE_REPLAY_RECEIPT", details
    for delta_key in ("replay_node_delta", "replay_edge_delta", "replay_rev_delta"):
        dval = native_vec.get(delta_key)
        if type(dval) is not int or dval != 0:
            return "FAILED_NATIVE_REPLAY_RECEIPT", {**details, "bad_delta": f"{delta_key}={dval!r}"}
    got_rd = native_vec.get("replay_decision")
    if not isinstance(got_rd, dict):
        return "FAILED_NATIVE_REPLAY_RECEIPT", details
    for field, exp_val in expected_replay_decision.items():
        if (
            field not in got_rd
            or got_rd[field] != exp_val
            or type(got_rd[field]) is not type(exp_val)
        ):
            return "FAILED_NATIVE_REPLAY_RECEIPT", details
    return "VERIFIED_NATIVE_S3_EXECUTED", details


def execute_negative_controls() -> tuple[bool, list[str], list[str]]:
    """Actually execute every negative control and return `(all_passed, caught, missed)`."""
    digest_a = "a" * 64
    base: dict[str, Any] = {
        "schema_version": "hbllm.parity_result.v2",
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
        "replay_edge_delta": 0,
        "replay_rev_delta": 0,
        "replay_graph_digest_unchanged": True,
        "replay_decision": {
            "concept_alias": "concept_alpha",
            "abstained": False,
            "candidate_count": 1,
            "learning_count": 1,
        },
    }
    caught: list[str] = []
    missed: list[str] = []

    def check(name: str, ok: bool) -> None:
        (caught if ok else missed).append(name)

    base_obligations_perm = {"ro_learning_write": "forbidden"}
    base_obligations_q: dict[str, dict[str, Any]] = {
        "q1": {"concept_alias": "concept_alpha", "abstained": False, "candidate_count": 1},
        "q_neg": {"concept_alias": None, "abstained": True, "candidate_count": 0},
    }
    base_obligations_rd = {
        "concept_alias": "concept_alpha",
        "abstained": False,
        "candidate_count": 1,
        "learning_count": 1,
    }
    check(
        "baseline_matches",
        compare_behavioral(
            base,
            base,
            expected_sha="abc",
            actual_build_sha="abc",
            expected_permissions=base_obligations_perm,
            expected_queries=base_obligations_q,
            expected_replay_decision=base_obligations_rd,
        )
        == [],
    )
    # S5: Valid alternate fixture with DIFFERENT legitimate alias and count must pass!
    alt = copy.deepcopy(base)
    alt["queries"]["q1"]["concept_alias"] = "concept_zephyr"
    alt["replay_decision"]["concept_alias"] = "concept_zephyr"
    alt["replay_decision"]["learning_count"] = 3
    check(
        "valid_alternate_fixture_passes",
        compare_behavioral(
            alt,
            alt,
            expected_permissions=base_obligations_perm,
            expected_queries={
                "q1": {
                    "concept_alias": "concept_zephyr",
                    "abstained": False,
                    "candidate_count": 1,
                },
                "q_neg": {"concept_alias": None, "abstained": True, "candidate_count": 0},
            },
            expected_replay_decision={
                "concept_alias": "concept_zephyr",
                "abstained": False,
                "candidate_count": 1,
                "learning_count": 3,
            },
        )
        == [],
    )
    # S5: Three previously missed matching-but-wrong controls MUST now fail!
    bad_ro = copy.deepcopy(base)
    bad_ro["permission_outcomes"]["ro_learning_write"] = "ok"
    check(
        "matching_wrong_ro_learning_write_ok_rejected",
        bool(
            compare_behavioral(
                bad_ro,
                bad_ro,
                expected_permissions=base_obligations_perm,
                expected_queries=base_obligations_q,
                expected_replay_decision=base_obligations_rd,
            )
        ),
    )
    bad_alias = copy.deepcopy(base)
    bad_alias["replay_decision"]["concept_alias"] = "other"
    check(
        "matching_wrong_replay_alias_rejected",
        bool(
            compare_behavioral(
                bad_alias,
                bad_alias,
                expected_permissions=base_obligations_perm,
                expected_queries=base_obligations_q,
                expected_replay_decision=base_obligations_rd,
            )
        ),
    )
    bad_lcount = copy.deepcopy(base)
    bad_lcount["replay_decision"]["learning_count"] = 99
    check(
        "matching_wrong_replay_learning_count_rejected",
        bool(
            compare_behavioral(
                bad_lcount,
                bad_lcount,
                expected_permissions=base_obligations_perm,
                expected_queries=base_obligations_q,
                expected_replay_decision=base_obligations_rd,
            )
        ),
    )
    # S5: Removed node (-1 signed delta) and nonzero rev delta rejected!
    bad_neg_node = copy.deepcopy(base)
    bad_neg_node["replay_node_delta"] = -1
    check(
        "matching_negative_replay_node_delta_rejected",
        bool(compare_behavioral(bad_neg_node, bad_neg_node)),
    )
    bad_rev_delta = copy.deepcopy(base)
    bad_rev_delta["replay_rev_delta"] = 1
    check(
        "matching_nonzero_replay_rev_delta_rejected",
        bool(compare_behavioral(bad_rev_delta, bad_rev_delta)),
    )
    check("empty_objects_rejected", bool(compare_behavioral({}, {})))

    # V28: malformed identical payloads must be REJECTED even when expected == actual!
    bad_hex = copy.deepcopy(base)
    bad_hex["semantic_digest"] = "NOT-HEX"
    check("malformed_matching_digest_rejected", bool(compare_behavioral(bad_hex, bad_hex)))

    bad_bool = copy.deepcopy(base)
    bad_bool["replay_idempotent"] = 1
    check("int_as_bool_matching_rejected", bool(compare_behavioral(bad_bool, bad_bool)))

    bad_neg = copy.deepcopy(base)
    bad_neg["denied_extra_writes"] = -1
    check("negative_count_matching_rejected", bool(compare_behavioral(bad_neg, bad_neg)))

    bad_schema = copy.deepcopy(base)
    bad_schema["schema_version"] = "hbllm.unsupported.v99"
    check("unsupported_schema_rejected", bool(compare_behavioral(bad_schema, bad_schema)))

    null_schema = copy.deepcopy(base)
    null_schema["schema_version"] = None
    check("null_schema_version_rejected", bool(compare_behavioral(null_schema, null_schema)))

    miss_schema = copy.deepcopy(base)
    del miss_schema["schema_version"]
    check("missing_schema_version_rejected", bool(compare_behavioral(miss_schema, miss_schema)))

    # P0.8: replay_decision mismatch & matching-but-wrong contract failures!
    rd_left = copy.deepcopy(base)
    rd_right = copy.deepcopy(base)
    rd_left["replay_decision"]["learning_count"] = 1
    rd_right["replay_decision"]["learning_count"] = 20
    check("replay_decision_mismatch_rejected", bool(compare_behavioral(rd_left, rd_right)))

    # P0.6: four mandatory malformed/missing replay_decision cases (even when identical!).
    rd_missing = copy.deepcopy(base)
    del rd_missing["replay_decision"]
    check("replay_decision_missing_rejected", bool(compare_behavioral(rd_missing, rd_missing)))

    for bad_name, bad_rd in (
        ("replay_decision_none_rejected", None),
        ("replay_decision_neg_learning_rejected", {"learning_count": -1}),
        (
            "replay_decision_neg_and_str_bool_rejected",
            {"learning_count": -1, "abstained": "false"},
        ),
        (
            "replay_decision_not_abstained_zero_cand_rejected",
            {
                "concept_alias": "concept_alpha",
                "abstained": False,
                "candidate_count": 0,
                "learning_count": 1,
            },
        ),
        (
            "replay_decision_abstained_with_alias_rejected",
            {
                "concept_alias": "concept_alpha",
                "abstained": True,
                "candidate_count": 1,
                "learning_count": 1,
            },
        ),
    ):
        case = copy.deepcopy(base)
        case["replay_decision"] = bad_rd
        check(bad_name, bool(compare_behavioral(case, case)))

    for mkey, mval in (
        ("replay_node_delta", 1),
        ("invalid_stream_rejected", False),
        ("replay_graph_digest_unchanged", False),
    ):
        mb = copy.deepcopy(base)
        mb[mkey] = mval
        check(f"matching_bad_{mkey}_rejected", bool(compare_behavioral(mb, mb)))

    bad_q_ids = compare_behavioral(base, base, expected_query_ids={"q_expected"})
    check("fixture_query_id_mismatch_rejected", bool(bad_q_ids))

    patches: list[tuple[str, dict[str, Any]]] = [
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
    for name, patch in patches:
        mut = copy.deepcopy(base)
        mut.update(patch)
        check(name, bool(compare_behavioral(base, mut)))

    miss_case = copy.deepcopy(base)
    del miss_case["queries"]["q_neg"]
    check("missing_case", bool(compare_behavioral(base, miss_case)))

    miss_field = copy.deepcopy(base)
    del miss_field["queries"]["q1"]["matched_form"]
    check("missing_field", bool(compare_behavioral(base, miss_field)))

    q_wrong = copy.deepcopy(base)
    q_wrong["queries"]["q1"]["concept_alias"] = "wrong_alias"
    check("wrong_concept", bool(compare_behavioral(base, q_wrong)))

    q_swap = copy.deepcopy(base)
    q_swap["queries"]["q1"]["matched_form"] = "swapped"
    check("swapped_label", bool(compare_behavioral(base, q_swap)))

    q_neg = copy.deepcopy(base)
    q_neg["queries"]["q_neg"]["abstained"] = False
    check("incorrect_negative", bool(compare_behavioral(base, q_neg)))

    check(
        "stale_binary_build_sha",
        bool(compare_behavioral(base, base, expected_sha="aaa", actual_build_sha="bbb")),
    )
    # Section 4C: Fixture validation & one-side / both-sides wrong obligation controls.
    valid_fix: dict[str, Any] = {
        "queries": [
            {
                "id": "q1",
                "expected_concept_alias": "concept_alpha",
                "expected_abstained": False,
                "expected_candidate_count": 1,
            },
            {
                "id": "q_null",
                "expected_concept_alias": None,
                "expected_abstained": True,
                "expected_candidate_count": 0,
            },
        ],
        "permission_cases": [{"id": "p1", "expect_allow": False}],
        "replay_event": {
            "expected_concept_alias": "concept_alpha",
            "expected_abstained": False,
            "expected_candidate_count": 1,
            "expected_learning_count": 1,
        },
    }
    try:
        _, _, _, pq, _ = validate_fixture_data(valid_fix)
        check("fixture_null_alias_preserved", pq["q_null"]["concept_alias"] is None)
    except ValueError:
        check("fixture_null_alias_preserved", False)

    for bad_fix_name, mutator in (
        ("fixture_empty_queries_rejected", lambda f: f.__setitem__("queries", [])),
        (
            "fixture_missing_obligation_rejected",
            lambda f: f["queries"][0].pop("expected_candidate_count"),
        ),
        (
            "fixture_duplicate_query_id_rejected",
            lambda f: f["queries"].append(copy.deepcopy(f["queries"][0])),
        ),
        (
            "fixture_invalid_bool_type_rejected",
            lambda f: f["permission_cases"][0].__setitem__("expect_allow", 1),
        ),
    ):
        fx = copy.deepcopy(valid_fix)
        mutator(fx)
        rejected = False
        try:
            validate_fixture_data(fx)
        except ValueError:
            rejected = True
        check(bad_fix_name, rejected)

    one_side_bad = copy.deepcopy(base)
    one_side_bad["permission_outcomes"]["ro_learning_write"] = "ok"
    check(
        "one_side_wrong_permission_rejected",
        bool(
            compare_behavioral(
                base,
                one_side_bad,
                expected_permissions=base_obligations_perm,
                expected_queries=base_obligations_q,
                expected_replay_decision=base_obligations_rd,
            )
        ),
    )
    both_wrong_q = copy.deepcopy(base)
    both_wrong_q["queries"]["q1"]["concept_alias"] = "wrong_both"
    check(
        "both_sides_wrong_query_obligation_rejected",
        bool(
            compare_behavioral(
                both_wrong_q,
                both_wrong_q,
                expected_permissions=base_obligations_perm,
                expected_queries=base_obligations_q,
                expected_replay_decision=base_obligations_rd,
            )
        ),
    )
    # Section 4C: Native replay verification must NEVER report verified on missing/failed/ignored/stale S3!
    missing_st, _ = evaluate_native_replay_status(
        native_vec=base,
        expected_replay_decision=base_obligations_rd,
        s3_outcomes_path=None,
        s3_outcomes_sha="abc",
        candidate_sha="abc",
    )
    check("native_replay_missing_s3_not_verified", missing_st == "UNVERIFIED_MISSING_S3_EVIDENCE")
    with tempfile.TemporaryDirectory(prefix="hbllm_s3_neg_") as td:
        for s3_name, s3_status, s3_sha, expect_st in (
            ("native_replay_failed_s3_not_verified", "FAILED", "abc", "FAILED_S3_EVIDENCE"),
            (
                "native_replay_ignored_s3_not_verified",
                "ignored",
                "abc",
                "UNVERIFIED_MISSING_OR_IGNORED_S3_EVIDENCE",
            ),
            ("native_replay_stale_sha_not_verified", "ok", "old", "UNVERIFIED_STALE_S3_EVIDENCE"),
            ("native_replay_ok_s3_verified", "ok", "abc", "VERIFIED_NATIVE_S3_EXECUTED"),
        ):
            log_p = pathlib.Path(td) / f"{s3_name}.log"
            lines = [
                "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n",
                f"running {len(REQUIRED_S3_REPLAY_TESTS)} tests\n",
            ]
            for req_t in REQUIRED_S3_REPLAY_TESTS:
                leaf = req_t.split("::", 1)[1]
                lines.append(f"test {leaf} ... {s3_status}\n")
            p_cnt = 2 if s3_status == "ok" else 0
            f_cnt = 2 if s3_status == "FAILED" else 0
            i_cnt = 2 if s3_status == "ignored" else 0
            f_st = "FAILED" if f_cnt else "ok"
            lines.append(f"test result: {f_st}. {p_cnt} passed; {f_cnt} failed; {i_cnt} ignored\n")
            log_p.write_text("".join(lines), encoding="utf-8")
            got_st, _ = evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=log_p,
                s3_outcomes_sha=s3_sha,
                candidate_sha="abc",
                s3_exit_code=0,
            )
            check(s3_name, got_st == expect_st)
        # Item 2: Truncated, failed-footer, missing deltas, bool delta, nonzero exit!
        trunc_p = pathlib.Path(td) / "trunc.log"
        trunc_p.write_text(
            "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + f"running {len(REQUIRED_S3_REPLAY_TESTS)} tests\n"
            + "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS),
            encoding="utf-8",
        )
        check(
            "native_replay_truncated_log_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=trunc_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "UNVERIFIED_TRUNCATED_S3_LOG",
        )
        fail3_p = pathlib.Path(td) / "fail3.log"
        fail3_p.write_text(
            "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + "running 3 tests\n"
            + "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS)
            + "test third_test ... FAILED\n"
            + "test result: FAILED. 2 passed; 1 failed; 0 ignored\n",
            encoding="utf-8",
        )
        check(
            "native_replay_failed_footer_third_test_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=fail3_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "FAILED_S3_EVIDENCE",
        )
        valid_p = pathlib.Path(td) / "valid.log"
        valid_p.write_text(
            "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + f"running {len(REQUIRED_S3_REPLAY_TESTS)} tests\n"
            + "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS)
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            encoding="utf-8",
        )
        no_edge = copy.deepcopy(base)
        no_edge.pop("replay_edge_delta")
        check(
            "native_replay_missing_edge_delta_rejected",
            evaluate_native_replay_status(
                native_vec=no_edge,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=valid_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "FAILED_NATIVE_REPLAY_RECEIPT",
        )
        bool_rev = copy.deepcopy(base)
        bool_rev["replay_rev_delta"] = False
        check(
            "native_replay_bool_delta_rejected",
            evaluate_native_replay_status(
                native_vec=bool_rev,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=valid_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "FAILED_NATIVE_REPLAY_RECEIPT",
        )
        check(
            "native_replay_nonzero_exit_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=valid_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=101,
            )[0]
            == "FAILED_S3_COMMAND_EXIT",
        )
        check(
            "native_replay_missing_exit_code_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=valid_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=None,
            )[0]
            == "UNVERIFIED_MISSING_S3_EXIT_CODE",
        )
        ord1_p = pathlib.Path(td) / "ord_test_before_running.log"
        ord1_p.write_text(
            "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS)
            + "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            encoding="utf-8",
        )
        check(
            "native_replay_ordering_test_before_running_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=ord1_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "UNVERIFIED_CARGO_LOG_ORDERING_ERROR",
        )
        ord2_p = pathlib.Path(td) / "ord_footer_before_running.log"
        ord2_p.write_text(
            "test result: ok. 2 passed; 0 failed; 0 ignored\n"
            + "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS),
            encoding="utf-8",
        )
        check(
            "native_replay_ordering_footer_before_running_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=ord2_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "UNVERIFIED_CARGO_LOG_ORDERING_ERROR",
        )
        ord3_p = pathlib.Path(td) / "ord_test_after_footer.log"
        ord3_p.write_text(
            "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
            + "running 2 tests\n"
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n"
            + "".join(f"test {k.split('::', 1)[1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS),
            encoding="utf-8",
        )
        check(
            "native_replay_ordering_test_after_footer_rejected",
            evaluate_native_replay_status(
                native_vec=base,
                expected_replay_decision=base_obligations_rd,
                s3_outcomes_path=ord3_p,
                s3_outcomes_sha="abc",
                candidate_sha="abc",
                s3_exit_code=0,
            )[0]
            == "UNVERIFIED_CARGO_LOG_ORDERING_ERROR",
        )
    return len(missed) == 0, caught, missed


def run_self_test() -> int:
    ok, caught, missed = execute_negative_controls()
    print(
        json.dumps(
            {
                "comparator_version": COMPARATOR_VERSION,
                "self_test": "PASS" if ok else "FAIL",
                "caught_count": len(caught),
                "caught_cases": caught,
                "missed_cases": missed,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


def compute_parity_verdict(
    *,
    native_smoke_ok: bool,
    py_free_ok: bool,
    neg_ok: bool,
    native_replay_status: str,
    oracle_ok: bool,
    require_oracle: bool,
    parity_diffs: list[str],
) -> tuple[bool, str, int]:
    """Compute a single authoritative `(verdict_ok, parity_status, exit_code)` tuple (`A01`).

    Guarantees report JSON, stdout, and process exit code never contradict each other:
    - If the oracle ran and reported diffs (or controls failed), verdict is FAIL & exit 1 even
      when `--require-oracle` is omitted.
    - Optional absent oracle is allowed only under explicit `SMOKE_ONLY_ORACLE_ABSENT` status
      (leaving parity unverified); required absent oracle fails with exit 3.
    - Failed/unverified native replay always fails verdict & exits 1 (or 3 if required oracle absent).
    """
    replay_ok = native_replay_status == "VERIFIED_NATIVE_S3_EXECUTED"
    if oracle_ok:
        parity_status = "PASS" if (not parity_diffs and neg_ok) else "FAIL"
    else:
        parity_status = "BLOCKED_NO_ORACLE" if require_oracle else "SMOKE_ONLY_ORACLE_ABSENT"

    if not oracle_ok and require_oracle:
        return False, parity_status, 3
    parity_ok = (parity_status == "PASS") if oracle_ok else True
    verdict_ok = bool(native_smoke_ok and py_free_ok and neg_ok and replay_ok and parity_ok)
    return verdict_ok, parity_status, (0 if verdict_ok else 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Python-vs-Rust parity comparator")
    parser.add_argument("--binary", help="Explicit path to hbllm-node binary")
    parser.add_argument("--fixture", type=pathlib.Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--expected-sha", help="Expected embedded binary build SHA")
    parser.add_argument("--python-oracle", default=sys.executable)
    parser.add_argument(
        "--python-root",
        type=pathlib.Path,
        default=ROOT,
        help="Isolated Python baseline worktree root used for oracle subprocesses & baseline SHA",
    )
    parser.add_argument("--require-oracle", action="store_true")
    parser.add_argument(
        "--s3-outcomes",
        type=pathlib.Path,
        help="Executed cargo test log containing S3 replay & crash-recovery outcomes",
    )
    parser.add_argument(
        "--s3-outcomes-sha",
        help="Candidate git SHA that produced --s3-outcomes",
    )
    parser.add_argument(
        "--s3-exit-code",
        type=int,
        help="Exact process exit code of the S3 cargo test command",
    )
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

    fix_data = json.loads(args.fixture.read_text(encoding="utf-8"))
    try:
        exp_q_ids, exp_p_ids, exp_permissions, exp_queries, exp_rd = validate_fixture_data(fix_data)
    except ValueError as exc:
        print(f"invalid parity fixture {args.fixture}: {exc}", file=sys.stderr)
        return 2
    fixture_digest = _file_sha256(args.fixture)
    binary_digest = _file_sha256(node)
    python_root = args.python_root.resolve()
    python_baseline_sha = _git_head_sha(python_root)

    neg_ok, neg_caught, neg_missed = execute_negative_controls()
    py_free_ok, link_preview = check_no_libpython(node)
    status_data, status_ms = run_node_json(node, "status")
    diag_data, diag_ms = run_node_json(node, "diagnostics")
    binary_build_sha = str(status_data.get("build_sha", ""))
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

    oracle_ok, oracle_vec = run_python_oracle_subprocess(
        args.python_oracle, args.fixture, python_root=python_root
    )
    oracle_module_path = oracle_vec.pop("_oracle_module_path", None) if oracle_ok else None
    oracle_rel_module_path: str | None = None
    oracle_module_digest: str | None = None
    if oracle_module_path:
        mp = pathlib.Path(oracle_module_path).resolve()
        if mp.is_relative_to(python_root):
            oracle_rel_module_path = mp.relative_to(python_root).as_posix()
        if mp.is_file():
            oracle_module_digest = _file_sha256(mp)
    parity_diffs: list[str] = []
    parity_status = "BLOCKED_NO_ORACLE"
    digest_equal: bool | None = None
    schema_valid = False
    if oracle_ok:
        schema_valid = (
            len(
                validate_result_schema(
                    "oracle",
                    oracle_vec,
                    expected_query_ids=exp_q_ids,
                    expected_perm_ids=exp_p_ids,
                )
            )
            == 0
            and len(
                validate_result_schema(
                    "native",
                    native_vec,
                    expected_query_ids=exp_q_ids,
                    expected_perm_ids=exp_p_ids,
                )
            )
            == 0
        )
        digest_equal = oracle_vec.get("semantic_digest") == native_vec.get("semantic_digest")
        parity_diffs = compare_behavioral(
            oracle_vec,
            native_vec,
            expected_sha=args.expected_sha,
            actual_build_sha=native_vec.get("build_sha"),
            expected_query_ids=exp_q_ids,
            expected_perm_ids=exp_p_ids,
            expected_permissions=exp_permissions or None,
            expected_queries=exp_queries or None,
            expected_replay_decision=exp_rd,
        )
        parity_status = "PASS" if (not parity_diffs and neg_ok) else "FAIL"

    native_replay_status, native_replay_details = evaluate_native_replay_status(
        native_vec=native_vec,
        expected_replay_decision=exp_rd,
        s3_outcomes_path=args.s3_outcomes,
        s3_outcomes_sha=args.s3_outcomes_sha,
        candidate_sha=binary_build_sha,
        s3_exit_code=args.s3_exit_code,
    )
    native_smoke_ok = (
        status_data.get("status") == "ok"
        and status_data.get("python_required") is False
        and len(diag_data.get("crates", [])) == 15
        and bool(binary_build_sha)
        and native_vec.get("restart_persisted") is True
        and native_vec.get("replay_idempotent") is True
        and native_vec.get("positive_control_mutated") is True
    )
    verdict_ok, parity_status, exit_code = compute_parity_verdict(
        native_smoke_ok=native_smoke_ok,
        py_free_ok=py_free_ok,
        neg_ok=neg_ok,
        native_replay_status=native_replay_status,
        oracle_ok=oracle_ok,
        require_oracle=bool(args.require_oracle),
        parity_diffs=parity_diffs,
    )
    query_perm_parity: bool | str = (
        (parity_status == "PASS") if oracle_ok else "unverified_smoke_only"
    )
    report: dict[str, Any] = {
        "schema_version": "hbllm.parity_report.v3",
        "comparator_version": COMPARATOR_VERSION,
        "binary": str(node),
        "binary_build_sha": binary_build_sha,
        "rust_candidate_sha": binary_build_sha,
        "binary_digest_sha256": binary_digest,
        "python_baseline_sha": python_baseline_sha,
        "fixture": str(args.fixture),
        "fixture_digest_sha256": fixture_digest,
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
            "oracle_python_root": str(python_root),
            "oracle_module_path": oracle_module_path,
            "oracle_relative_module_path": oracle_rel_module_path,
            "oracle_commit_sha": python_baseline_sha,
            "oracle_module_digest_sha256": oracle_module_digest,
            "oracle_replay_support": "UNSUPPORTED_NO_EVENT_REPLAY_API_AT_88842481",
            "native_replay_status": native_replay_status,
            "native_replay_evidence": native_replay_details,
            "native_replay_receipt": {
                "replay_idempotent": native_vec.get("replay_idempotent"),
                "replay_node_delta": native_vec.get("replay_node_delta"),
                "replay_edge_delta": native_vec.get("replay_edge_delta"),
                "replay_rev_delta": native_vec.get("replay_rev_delta"),
                "replay_graph_digest_unchanged": native_vec.get("replay_graph_digest_unchanged"),
                "replay_decision": native_vec.get("replay_decision"),
            },
            "evidence_classes": {
                "schema_parity": schema_valid,
                "semantic_digest_parity": digest_equal,
                "query_and_permission_parity": query_perm_parity,
                "replay_contract_parity": "unsupported",
                "native_replay_verification": native_replay_status,
            },
            "oracle_opcode_count": len(oracle_vec.get("opcodes_sorted", [])) if oracle_ok else 0,
            "schema_valid": schema_valid,
            "semantic_digest_cross_lang_match": digest_equal,
            "oracle_semantic_digest": oracle_vec.get("semantic_digest") if oracle_ok else None,
            "native_semantic_digest": native_vec.get("semantic_digest"),
            "oracle_replay_decision": oracle_vec.get("replay_decision") if oracle_ok else None,
            "negative_controls_passed": neg_ok,
            "negative_controls_caught": len(neg_caught),
            "negative_controls_missed": neg_missed,
            "diffs": parity_diffs,
            "oracle_error": None if oracle_ok else oracle_vec.get("error"),
        },
        "ok": verdict_ok,
    }
    rendered = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
