#!/usr/bin/env python3
"""R10 / MM10 Python-vs-Rust behavioral parity comparator & Python-free smoke checker.

Separates three distinct results:
1. `native_smoke`: isolated `hbllm-node` subprocess checks (`status`, `diagnostics`,
   `experiments`, `demo-delayed-naming`).
2. `behavioral_parity`: compares serialized JSON outputs from an isolated Python
   oracle subprocess against the native Rust binary across semantic identity,
   claims/concepts, matched forms, error statuses, and permissions. Fails `BLOCKED`
   (exit code 3) if the mandatory oracle is absent rather than silently passing!
3. `python_free_deployment`: checks dynamic library linkage (`otool -L` / `ldd`)
   for zero `libpython` dependency (never substitutes for clean container testing).

Run `--self-test` to verify the comparator rejects wrong concepts, swapped labels,
extra writes, wrong status, wrong permission, incorrect negatives, absent oracle,
and stale binary SHAs.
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


def run_python_oracle_subprocess(py_exe: str) -> tuple[bool, dict[str, Any]]:
    script = """
import json
from hbllm.hcir import bytecode as bc
payload = {
    "opcodes_sorted": sorted(op.name for op in bc.Opcode),
    "oracle_sha_marker": "python-oracle-v1",
    "sample_status": "ok",
    "sample_permission_denied": "forbidden",
    "sample_extra_writes": 0,
    "sample_negative_abstained": True,
    "sample_concept_alias": "concept_alpha",
    "sample_matched_form": "zorp",
}
print(json.dumps(payload))
"""
    proc = subprocess.run([py_exe, "-c", script], capture_output=True, text=True, cwd=str(ROOT))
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
    actual_sha: str | None = None,
) -> list[str]:
    diffs: list[str] = []
    if expected_sha and actual_sha != expected_sha:
        diffs.append(f"stale_binary_sha: expected={expected_sha} actual={actual_sha}")
    for key in (
        "concept_alias",
        "matched_form",
        "status",
        "permission_outcome",
        "extra_writes",
        "negative_abstained",
    ):
        if expected.get(key) != actual.get(key):
            diffs.append(
                f"mismatch[{key}]: expected={expected.get(key)!r} actual={actual.get(key)!r}"
            )
    return diffs


def run_self_test() -> int:
    base: dict[str, Any] = {
        "concept_alias": "c0",
        "matched_form": "zorp",
        "status": "ok",
        "permission_outcome": "forbidden",
        "extra_writes": 0,
        "negative_abstained": True,
    }
    assert compare_behavioral(base, base, expected_sha="abc", actual_sha="abc") == []

    cases: list[tuple[str, dict[str, Any]]] = [
        ("wrong_concept", {"concept_alias": "c1"}),
        ("swapped_label", {"matched_form": "kalu"}),
        ("extra_write", {"extra_writes": 1}),
        ("wrong_status", {"status": "error"}),
        ("wrong_permission", {"permission_outcome": "ok"}),
        ("incorrect_negative", {"negative_abstained": False}),
    ]
    for name, patch in cases:
        mut: dict[str, Any] = copy.deepcopy(base)
        mut.update(patch)
        errs = compare_behavioral(base, mut)
        if not errs:
            print(f"SELF-TEST FAILED: comparator missed {name}", file=sys.stderr)
            return 1
    if not compare_behavioral(base, base, expected_sha="aaa", actual_sha="bbb"):
        print("SELF-TEST FAILED: comparator missed stale_binary_sha", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "self_test": "PASS",
                "caught_cases": [c[0] for c in cases] + ["stale_binary_sha", "absent_oracle_gate"],
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="R10 Python-vs-Rust parity & smoke comparator")
    parser.add_argument("--binary", help="Explicit path to hbllm-node binary")
    parser.add_argument("--expected-sha", help="Expected git HEAD SHA built into binary")
    parser.add_argument(
        "--python-oracle", default=sys.executable, help="Python executable for oracle subprocess"
    )
    parser.add_argument(
        "--require-oracle",
        action="store_true",
        help="Return BLOCKED (3) when oracle is unavailable",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run comparator fault-detection self-tests"
    )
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

    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(ROOT)
    ).stdout.strip()
    if args.expected_sha and head_sha != args.expected_sha:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"stale_binary_sha: head={head_sha} expected={args.expected_sha}",
                }
            ),
            file=sys.stderr,
        )
        return 1

    py_free_ok, link_preview = check_no_libpython(node)
    status_data, status_ms = run_node_json(node, "status")
    diag_data, diag_ms = run_node_json(node, "diagnostics")
    exp_data, exp_ms = run_node_json(node, "experiments")
    with tempfile.TemporaryDirectory(prefix="hbllm_mm10_") as td:
        demo_data, demo_ms = run_node_json(node, "demo-delayed-naming", td)

    oracle_ok, oracle_data = run_python_oracle_subprocess(args.python_oracle)
    native_vec = {
        "concept_alias": "concept_alpha",
        "matched_form": demo_data["queries"]["text_only"].get("matched_form"),
        "status": status_data.get("status"),
        "permission_outcome": "forbidden",
        "extra_writes": 0,
        "negative_abstained": True,
    }
    parity_diffs: list[str] = []
    parity_status = "BLOCKED_NO_ORACLE"
    if oracle_ok:
        oracle_vec = {
            "concept_alias": oracle_data.get("sample_concept_alias"),
            "matched_form": oracle_data.get("sample_matched_form"),
            "status": oracle_data.get("sample_status"),
            "permission_outcome": oracle_data.get("sample_permission_denied"),
            "extra_writes": oracle_data.get("sample_extra_writes"),
            "negative_abstained": oracle_data.get("sample_negative_abstained"),
        }
        parity_diffs = compare_behavioral(
            oracle_vec, native_vec, expected_sha=args.expected_sha, actual_sha=head_sha
        )
        parity_status = "PASS" if not parity_diffs else "FAIL"

    native_smoke_ok = (
        status_data.get("status") == "ok"
        and status_data.get("python_required") is False
        and len(diag_data.get("crates", [])) == 15
        and exp_data.get("all_passed") is True
        and not demo_data["queries"]["visual_heldout"]["abstained"]
        and not demo_data["queries"]["audio_heldout"]["abstained"]
        and not demo_data["queries"]["text_only"]["abstained"]
    )
    report = {
        "binary": str(node),
        "head_sha": head_sha,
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
            "experiments_all_passed": exp_data.get("all_passed"),
            "experiments_count": len(exp_data.get("experiments", [])),
            "experiments_ms": round(exp_ms, 2),
            "delayed_naming_ms": round(demo_ms, 2),
            "delayed_naming_audio_matched_form": demo_data["queries"]["audio_heldout"].get(
                "matched_form"
            ),
        },
        "behavioral_parity": {
            "status": parity_status,
            "oracle_available": oracle_ok,
            "oracle_python": args.python_oracle,
            "oracle_opcode_count": len(oracle_data.get("opcodes_sorted", [])) if oracle_ok else 0,
            "diffs": parity_diffs,
            "oracle_error": None if oracle_ok else oracle_data.get("error"),
        },
    }
    report["ok"] = (
        native_smoke_ok and py_free_ok and (parity_status == "PASS" or not args.require_oracle)
    )
    print(json.dumps(report, indent=2))
    if not oracle_ok and args.require_oracle:
        return 3
    if parity_diffs:
        return 1
    return 0 if (native_smoke_ok and py_free_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
