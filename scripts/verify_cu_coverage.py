#!/usr/bin/env python3
"""Deterministic verifier for HBLLM Cognitive Unification (CU) audit ledgers.

Checks structural integrity, exact git tree / blob-SHA synchronization, finding
register completeness (CU-001..029, MM-001..048, AGKI-R19..R26), and matrix
primary-key uniqueness. Use ``--strict-release`` for C9 release gating.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIT_DIR = _REPO_ROOT / "reports" / "audit"
_LEDGER_REL = "reports/audit/CU_FILE_COVERAGE_LEDGER.csv"

VALID_REVIEW_STATUSES = frozenset(
    {
        "INVENTORIED",
        "REVIEWED",
        "FINDING_OPEN",
        "IN_REMEDIATION",
        "VERIFIED",
        "OBSOLETE_WITH_EVIDENCE",
        "BLOCKED_ENV",
        "NOT_APPLICABLE_WITH_REASON",
    }
)

VALID_SEVERITIES = frozenset({"P0", "P1", "P2"})

VALID_DISPOSITIONS = frozenset(
    {
        "FINDING_OPEN",
        "IN_REMEDIATION",
        "PARTIAL",
        "RE_AUDIT",
        "VERIFIED",
        "VERIFIED_EXISTING",
        "FIXED_VERIFIED",
        "DEFERRED_CRASP",
        "DISABLED_GUARDED",
        "OBSOLETE_WITH_EVIDENCE",
        "BLOCKED_ENV",
    }
)

RESOLVED_DISPOSITIONS = frozenset(
    {
        "VERIFIED",
        "VERIFIED_EXISTING",
        "FIXED_VERIFIED",
        "DISABLED_GUARDED",
        "OBSOLETE_WITH_EVIDENCE",
    }
)

EXPECTED_CU_IDS = tuple(f"CU-{i:03d}" for i in range(1, 30))
EXPECTED_MM_IDS = tuple(f"MM-{i:03d}" for i in range(1, 49))
EXPECTED_AGKI_IDS = (
    "AGKI-R19",
    "AGKI-R20A",
    "AGKI-R20B",
    "AGKI-R21",
    "AGKI-R22",
    "AGKI-R23",
    "AGKI-R24",
    "AGKI-R25",
    "AGKI-R26",
)
EXPECTED_CU_R_IDS = tuple(f"CU-R{i:02d}" for i in range(1, 14))
UNRESOLVED_MATRIX_STATUSES = frozenset({"", "INVENTORIED", "FINDING_OPEN", "IN_REMEDIATION"})


def _git_ls_tree_head(repo_root: Path) -> dict[str, str]:
    """Return ``{path: blob_sha}`` for every blob entry in ``HEAD``."""
    out = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", "HEAD"],
        cwd=repo_root,
    )
    entries: dict[str, str] = {}
    for raw in out.split(b"\x00"):
        if not raw:
            continue
        meta, path_b = raw.split(b"\t", 1)
        _mode, obj_type, sha = meta.decode("ascii").split(" ", 2)
        if obj_type == "blob":
            entries[path_b.decode("utf-8")] = sha
    return entries


def _git_ls_files(repo_root: Path) -> set[str]:
    """Return the exact tracked file set from the git index."""
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root)
    return {p.decode("utf-8") for p in out.split(b"\x00") if p}


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [{k: (v or "") for k, v in row.items()} for row in reader]
    return fieldnames, rows


def check_file_ledger(
    repo_root: Path,
    ledger_path: Path,
    *,
    strict_release: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    if not ledger_path.is_file():
        return [f"missing_file:{ledger_path.relative_to(repo_root)}"], {}

    fieldnames, rows = _read_csv_rows(ledger_path)
    required_cols = [
        "path",
        "blob_sha",
        "kind",
        "owner",
        "in_scope",
        "scope_rationale",
        "review_method",
        "review_status",
        "linked_findings",
        "linked_tests",
        "notes",
    ]
    missing_cols = [c for c in required_cols if c not in fieldnames]
    if missing_cols:
        errors.append(f"ledger_missing_columns:{','.join(missing_cols)}")

    tracked = _git_ls_files(repo_root)
    head_blobs = _git_ls_tree_head(repo_root)

    seen_paths: set[str] = set()
    status_counts: dict[str, int] = {}
    stale_shas = 0
    invalid_statuses = 0
    unreviewed_in_scope = 0

    for row in rows:
        rel_path = row.get("path", "").strip()
        if not rel_path:
            errors.append("ledger_empty_path_row")
            continue
        if rel_path in seen_paths:
            errors.append(f"ledger_duplicate_path:{rel_path}")
            continue
        seen_paths.add(rel_path)

        status = row.get("review_status", "").strip()
        status_counts[status] = status_counts.get(status, 0) + 1
        if status not in VALID_REVIEW_STATUSES:
            invalid_statuses += 1
            errors.append(f"ledger_invalid_status:{rel_path}:{status}")

        blob_sha = row.get("blob_sha", "").strip()
        if rel_path == _LEDGER_REL:
            if blob_sha != "SELF":
                stale_shas += 1
                errors.append(f"ledger_self_sha_must_be_SELF:{blob_sha}")
        elif rel_path in head_blobs:
            if blob_sha != head_blobs[rel_path]:
                stale_shas += 1
                if stale_shas <= 20:
                    errors.append(
                        f"ledger_stale_blob_sha:{rel_path}:{blob_sha}!={head_blobs[rel_path]}"
                    )

        if strict_release and row.get("in_scope", "").strip().lower() in ("true", "yes", "1"):
            if status in ("INVENTORIED", "FINDING_OPEN", "IN_REMEDIATION"):
                unreviewed_in_scope += 1
                if unreviewed_in_scope <= 20:
                    errors.append(f"strict_release_unresolved_file:{rel_path}:{status}")

    missing_from_ledger = sorted(tracked - seen_paths)
    extra_in_ledger = sorted(seen_paths - tracked)
    for p in missing_from_ledger[:20]:
        errors.append(f"ledger_missing_tracked_file:{p}")
    for p in extra_in_ledger[:20]:
        errors.append(f"ledger_extra_untracked_file:{p}")

    stats = {
        "tracked_count": len(tracked),
        "head_blob_count": len(head_blobs),
        "ledger_row_count": len(rows),
        "missing_from_ledger": len(missing_from_ledger),
        "extra_in_ledger": len(extra_in_ledger),
        "stale_shas": stale_shas,
        "invalid_statuses": invalid_statuses,
        "unreviewed_in_scope": unreviewed_in_scope,
        "status_counts": dict(sorted(status_counts.items())),
    }
    return errors, stats


def check_finding_register(
    register_path: Path,
    *,
    strict_release: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    if not register_path.is_file():
        return [f"missing_file:{register_path}"], {}

    fieldnames, rows = _read_csv_rows(register_path)
    required_cols = [
        "finding_id",
        "family",
        "severity",
        "package",
        "source_anchors",
        "disposition",
        "baseline_probe",
        "fix_commit",
        "regression_tests",
        "acceptance_gates",
        "crosslinks",
        "notes",
    ]
    missing_cols = [c for c in required_cols if c not in fieldnames]
    if missing_cols:
        errors.append(f"register_missing_columns:{','.join(missing_cols)}")

    seen_ids: set[str] = set()
    disp_counts: dict[str, int] = {}
    for row in rows:
        fid = row.get("finding_id", "").strip()
        if not fid:
            errors.append("register_empty_finding_id")
            continue
        if fid in seen_ids:
            errors.append(f"register_duplicate_finding_id:{fid}")
            continue
        seen_ids.add(fid)

        sev = row.get("severity", "").strip()
        if sev not in VALID_SEVERITIES:
            errors.append(f"register_invalid_severity:{fid}:{sev}")

        disp = row.get("disposition", "").strip()
        disp_counts[disp] = disp_counts.get(disp, 0) + 1
        if disp not in VALID_DISPOSITIONS:
            errors.append(f"register_invalid_disposition:{fid}:{disp}")

        if disp in ("VERIFIED", "FIXED_VERIFIED") and not row.get("regression_tests", "").strip():
            errors.append(f"register_verified_without_regression:{fid}")

        if strict_release and sev in ("P0", "P1") and disp not in RESOLVED_DISPOSITIONS:
            errors.append(f"strict_release_unresolved_finding:{fid}:{sev}:{disp}")

    required_ids = (
        list(EXPECTED_CU_IDS)
        + list(EXPECTED_MM_IDS)
        + list(EXPECTED_AGKI_IDS)
        + list(EXPECTED_CU_R_IDS)
    )
    missing_ids = [rid for rid in required_ids if rid not in seen_ids]
    for rid in missing_ids:
        errors.append(f"register_missing_required_id:{rid}")

    stats = {
        "row_count": len(rows),
        "missing_required_ids": len(missing_ids),
        "disposition_counts": dict(sorted(disp_counts.items())),
    }
    return errors, stats


def check_matrix(
    path: Path,
    pk_cols: tuple[str, ...],
    label: str,
    *,
    strict_release: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    if not path.is_file():
        return [f"missing_file:{label}:{path}"], {}

    fieldnames, rows = _read_csv_rows(path)
    missing_cols = [c for c in pk_cols if c not in fieldnames]
    if missing_cols:
        errors.append(f"{label}_missing_pk_columns:{','.join(missing_cols)}")
        return errors, {"row_count": len(rows)}

    if not rows:
        errors.append(f"{label}_empty")
        return errors, {"row_count": 0}

    status_col = next(
        (c for c in ("review_status", "audit_status", "status", "disposition") if c in fieldnames),
        None,
    )
    seen_pks: set[tuple[str, ...]] = set()
    duplicates = 0
    unresolved = 0
    status_counts: dict[str, int] = {}
    for row in rows:
        pk = tuple(row.get(c, "").strip() for c in pk_cols)
        if not any(pk):
            errors.append(f"{label}_empty_pk")
            continue
        if pk in seen_pks:
            duplicates += 1
            errors.append(f"{label}_duplicate_pk:{'|'.join(pk)}")
        seen_pks.add(pk)
        if status_col is not None:
            st = row.get(status_col, "").strip()
            status_counts[st] = status_counts.get(st, 0) + 1
            if strict_release and st in UNRESOLVED_MATRIX_STATUSES:
                unresolved += 1
                if unresolved <= 20:
                    errors.append(f"strict_release_unresolved_{label}:{'|'.join(pk)}:{st}")

    stats: dict[str, Any] = {
        "row_count": len(rows),
        "duplicates": duplicates,
        "unresolved": unresolved,
    }
    if status_col is not None:
        stats["status_col"] = status_col
        stats["status_counts"] = dict(sorted(status_counts.items()))
    return errors, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify CU coverage ledgers and finding register")
    parser.add_argument(
        "--strict-release",
        action="store_true",
        help="Fail on unresolved P0/P1 findings or unreviewed in-scope files (C9 gate).",
    )
    parser.add_argument(
        "--profile",
        choices=("local_single_writer", "full_release"),
        default="local_single_writer",
        help="Target deployment profile reported alongside strict-release checks.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    audit_dir = repo_root / "reports" / "audit"

    all_errors: list[str] = []
    summary: dict[str, Any] = {
        "strict_release": args.strict_release,
        "profile": args.profile,
    }

    e, s = check_file_ledger(
        repo_root,
        audit_dir / "CU_FILE_COVERAGE_LEDGER.csv",
        strict_release=args.strict_release,
    )
    all_errors.extend(e)
    summary["file_ledger"] = s

    e, s = check_finding_register(
        audit_dir / "CU_FINDING_REGISTER.csv",
        strict_release=args.strict_release,
    )
    all_errors.extend(e)
    summary["finding_register"] = s

    for filename, pk_cols, label in (
        (
            "CU_CAPABILITY_CONTRACT_MATRIX.csv",
            ("capability_name", "provider", "registration_site"),
            "capability_matrix",
        ),
        ("CU_ENTRYPOINT_MATRIX.csv", ("entrypoint_id",), "entrypoint_matrix"),
        ("CU_STATE_AUTHORITY_MATRIX.csv", ("store_id",), "state_authority_matrix"),
    ):
        e, s = check_matrix(
            audit_dir / filename, pk_cols, label, strict_release=args.strict_release
        )
        all_errors.extend(e)
        summary[label] = s

    summary["verified"] = len(all_errors) == 0
    summary["error_count"] = len(all_errors)
    summary["errors"] = all_errors
    print(json.dumps(summary, indent=2))
    return 0 if summary["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
