#!/usr/bin/env python3
"""Deterministic generator for candidate `migration-current` reports (`Section 4B`).

Writes regenerated additive closure tables and `summary.json` into a disposable `--out-dir`
without ever mutating the immutable `HBLLM_Rust_Migration/audit/*.tsv` baseline or patching
checked-in historical SHAs. Recomputes retirement sign-offs strictly from individual rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIT = ROOT / "HBLLM_Rust_Migration" / "audit"
CURRENT = ROOT / "reports" / "migration-current"
GENERATOR_VERSION = "hbllm.migration_report_generator.v1"

TABLE_FILES = (
    "entrypoint_closure_211.tsv",
    "capability_closure_84.tsv",
    "state_authority_current_16.tsv",
    "finding_register_current_99.tsv",
    "inventory_current_2028.tsv",
    "test_port_current_3600.tsv",
    "discovery_summary_51680.tsv",
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_tsv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _count_dispositions(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        disp = (
            row.get("current_disposition") or row.get("current_rust_disposition") or "UNSPECIFIED"
        )
        counts[disp] = counts.get(disp, 0) + 1
    return counts


def _cmd_line(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=15)
        return (
            proc.stdout.strip().splitlines()[0]
            if proc.returncode == 0 and proc.stdout.strip()
            else "unavailable"
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def generate_candidate_reports(
    *,
    out_dir: pathlib.Path,
    source_dir: pathlib.Path = CURRENT,
    test_outcomes: pathlib.Path | None = None,
    parity_report: pathlib.Path | None = None,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_digests: dict[str, str] = {}
    for p in sorted(AUDIT.glob("*.tsv")):
        input_digests[f"audit/{p.name}"] = _sha256_file(p)

    tables: dict[str, list[dict[str, str]]] = {}
    for name in TABLE_FILES:
        src = source_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing source migration table: {src}")
        dst = out_dir / name
        shutil.copyfile(src, dst)
        input_digests[f"source/{name}"] = _sha256_file(src)
        tables[name] = _load_tsv(dst)

    head_sha = _cmd_line(["git", "rev-parse", "HEAD"])
    ret_rows = [
        r
        for r in tables["entrypoint_closure_211.tsv"]
        if r.get("current_disposition") == "RETIRED_NON_CORE_410"
    ]
    ret_signed = sum(1 for r in ret_rows if r.get("owner_approval") == "SIGNED_APPROVED")
    disc_total = sum(int(r.get("record_count", "0")) for r in tables["discovery_summary_51680.tsv"])
    disc_by_src = {
        r["source_name"]: int(r["record_count"])
        for r in tables["discovery_summary_51680.tsv"]
        if "source_name" in r
    }
    if not disc_by_src:
        disc_by_src = {
            pathlib.Path(r.get("source_file", "")).stem: int(r.get("record_count", "0"))
            for r in tables["discovery_summary_51680.tsv"]
        }

    blocking_reasons: list[str] = []
    if ret_signed != len(ret_rows):
        blocking_reasons.append(f"unsigned_retirements:{ret_signed}/{len(ret_rows)}")
    if test_outcomes is None or not test_outcomes.is_file():
        blocking_reasons.append("missing_test_outcomes")
        test_identities: dict[str, object] = {"present": False}
    else:
        test_identities = {
            "present": True,
            "file": str(test_outcomes),
            "sha256": _sha256_file(test_outcomes),
        }
    if parity_report is None or not parity_report.is_file():
        blocking_reasons.append("missing_parity_report")
        parity_info: dict[str, object] = {"present": False}
    else:
        parity_info = {
            "present": True,
            "file": str(parity_report),
            "sha256": _sha256_file(parity_report),
        }

    summary: dict[str, object] = {
        "generator_version": GENERATOR_VERSION,
        "head_before_reports": head_sha,
        "source_sha": head_sha,
        "m6_python_removal": "NOT_IMPLEMENTED",
        "release_status": "BLOCKED" if blocking_reasons else "CANDIDATE_READY_FOR_VALIDATION",
        "blocking_reasons": blocking_reasons,
        "retirement_total_count": len(ret_rows),
        "retirement_approved_count": ret_signed,
        "retirement_approvals_signed": (len(ret_rows) == 103 and ret_signed == 103),
        "entrypoint_211": _count_dispositions(tables["entrypoint_closure_211.tsv"]),
        "capability_84": _count_dispositions(tables["capability_closure_84.tsv"]),
        "finding_register_99": _count_dispositions(tables["finding_register_current_99.tsv"]),
        "state_authority_16": len(tables["state_authority_current_16.tsv"]),
        "inventory_2028": _count_dispositions(tables["inventory_current_2028.tsv"]),
        "test_port_3600": _count_dispositions(tables["test_port_current_3600.tsv"]),
        "discovery_51680_total": disc_total,
        "discovery_by_source": disc_by_src,
        "input_digests": input_digests,
        "test_identities": test_identities,
        "parity_artifact": parity_info,
        "toolchain": {
            "rustc": _cmd_line(["rustc", "--version"]),
            "cargo": _cmd_line(["cargo", "--version"]),
            "python": sys.version.split()[0],
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate candidate migration-current reports")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--source-dir", type=pathlib.Path, default=CURRENT)
    parser.add_argument("--test-outcomes", type=pathlib.Path)
    parser.add_argument("--parity-report", type=pathlib.Path)
    args = parser.parse_args()
    summary = generate_candidate_reports(
        out_dir=args.out_dir,
        source_dir=args.source_dir,
        test_outcomes=args.test_outcomes,
        parity_report=args.parity_report,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
