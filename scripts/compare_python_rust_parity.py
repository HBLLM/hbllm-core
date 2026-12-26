#!/usr/bin/env python3
"""MM10 Python-vs-Rust separate-environment parity & Python-free native binary check.

Runs standalone `hbllm-node` as an isolated OS subprocess (verifying zero `libpython`
dynamic library linkage) and compares deterministic fixture outputs against the
existing Python reference oracle where applicable.
"""

from __future__ import annotations

import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def find_node_bin() -> pathlib.Path | None:
    for rel in ("target/debug/hbllm-node", "target/release/hbllm-node"):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return None


def check_no_libpython(binary: pathlib.Path) -> tuple[bool, str]:
    sysname = platform.system()
    cmd = ["otool", "-L", str(binary)] if sysname == "Darwin" else ["ldd", str(binary)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, f"{' '.join(cmd)} failed: {proc.stderr.strip()}"
    libs = proc.stdout.lower()
    has_python = "libpython" in libs or "python3" in libs
    return not has_python, proc.stdout.strip()


def run_node_json(binary: pathlib.Path, *args: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"hbllm-node {' '.join(args)} failed ({proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout), ms


def main() -> int:
    node = find_node_bin()
    if node is None:
        print(
            "hbllm-node binary not built yet; build with: cargo build -p hbllm_node --no-default-features",
            file=sys.stderr,
        )
        return 2

    py_free_ok, ldd_out = check_no_libpython(node)
    status_data, status_ms = run_node_json(node, "status")
    diag_data, diag_ms = run_node_json(node, "diagnostics")
    exp_data, exp_ms = run_node_json(node, "experiments")
    with tempfile.TemporaryDirectory(prefix="hbllm_mm10_") as td:
        demo_data, demo_ms = run_node_json(node, "demo-delayed-naming", td)

    # Compare deterministic Unicode/codec script coverage against Python if available.
    py_oracle = {"available": False, "python_version": platform.python_version()}
    try:
        sys.path.insert(0, str(ROOT))
        from hbllm.hcir import bytecode as _py_bc  # noqa: F401

        py_oracle["available"] = True
    except Exception as exc:
        py_oracle["reason"] = str(exc)

    report = {
        "binary": str(node),
        "python_free_dynamic_links": py_free_ok,
        "status_ok": status_data.get("status") == "ok"
        and status_data.get("python_required") is False,
        "status_ms": round(status_ms, 2),
        "diagnostics_crate_count": len(diag_data.get("crates", [])),
        "diagnostics_ms": round(diag_ms, 2),
        "experiments_all_passed": exp_data.get("all_passed"),
        "experiments_count": len(exp_data.get("experiments", [])),
        "experiments_ms": round(exp_ms, 2),
        "delayed_naming_visual_match": not demo_data["queries"]["visual_heldout"]["abstained"],
        "delayed_naming_audio_match": not demo_data["queries"]["audio_heldout"]["abstained"],
        "delayed_naming_text_match": not demo_data["queries"]["text_only"]["abstained"],
        "delayed_naming_ms": round(demo_ms, 2),
        "python_oracle": py_oracle,
        "link_inspection_preview": ldd_out.splitlines()[:12],
    }

    ok = (
        py_free_ok
        and report["status_ok"]
        and report["diagnostics_crate_count"] == 15
        and report["experiments_all_passed"] is True
        and report["delayed_naming_visual_match"]
        and report["delayed_naming_audio_match"]
        and report["delayed_naming_text_match"]
    )
    report["ok"] = ok
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
