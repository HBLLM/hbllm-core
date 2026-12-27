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
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIT = ROOT / "HBLLM_Rust_Migration" / "audit"
CURRENT = ROOT / "reports" / "migration-current"
PROGRESS = ROOT / "reports" / "migration-progress"
GENERATOR_VERSION = "hbllm.migration_report_generator.v2"

_PROGRESS_KEY_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("entrypoint_closure_211.tsv", "entrypoint_matrix.tsv", ("entrypoint_id",)),
    ("capability_closure_84.tsv", "capability_contract_matrix.tsv", ("capability_name",)),
    ("state_authority_current_16.tsv", "state_authority_matrix.tsv", ("store_id",)),
    ("finding_register_current_99.tsv", "finding_register.tsv", ("finding_id",)),
    ("inventory_current_2028.tsv", "inventory.tsv", ("path",)),
    ("test_port_current_3600.tsv", "test-port.tsv", ("path", "line", "test")),
)
_RS_PATH_RE = re.compile(r"(rust/[A-Za-z0-9_./-]+\.rs)")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RUST_FN_DEF_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]")
_RUST_ITEM_DEF_RE = re.compile(
    r"\b(?:struct|enum|trait|fn|type|const|static|mod)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_PROGRESS_OWNER_TABLES: tuple[str, ...] = (
    "acceptance_cases.tsv",
    "architecture.tsv",
    "milestone.tsv",
    "state_authority_matrix.tsv",
)


def _extract_symbol_base(spec: str) -> str:
    """Extract base Rust identifier from `Foo(Arg)`, `Foo.field`, or `Foo::Bar`."""
    tail = spec.split("::")[-1].strip()
    m = _IDENT_RE.match(tail)
    return m.group(0) if m else ""


def reconcile_row_level_evidence(
    *,
    tables: dict[str, list[dict[str, str]]],
    progress_dir: pathlib.Path = PROGRESS,
    repo_root: pathlib.Path = ROOT,
    test_outcomes: dict[str, str] | None = None,
) -> dict[str, object]:
    """Perform actual row-level Python-to-Rust evidence reconciliation & stale-ref detection."""
    rust_root = repo_root / "rust"
    rust_file_text: dict[str, str] = {}
    rust_file_items: dict[str, set[str]] = {}
    rust_test_stems: set[str] = set()
    rust_fn_defs: set[str] = set()
    rust_all_items: set[str] = set()
    if rust_root.is_dir():
        for p in rust_root.rglob("*.rs"):
            rel = p.relative_to(repo_root).as_posix()
            txt = p.read_text(encoding="utf-8", errors="ignore")
            rust_file_text[rel] = txt
            items = set(_RUST_ITEM_DEF_RE.findall(txt))
            rust_file_items[rel] = items
            rust_all_items.update(items)
            rust_fn_defs.update(_RUST_FN_DEF_RE.findall(txt))
            if "/tests/" in f"/{rel}":
                rust_test_stems.add(p.stem)
            elif "/src/bin/" in f"/{rel}":
                rust_all_items.add(p.stem)
                rust_all_items.add(p.stem.replace("-", "_"))

    stale_owner_files: list[dict[str, str]] = []
    stale_owner_symbols: list[dict[str, str]] = []
    stale_test_refs: list[dict[str, str]] = []
    unmatched_progress_keys: list[dict[str, str]] = []
    missing_proof_files: list[dict[str, str]] = []
    stale_progress_owners: list[dict[str, str]] = []
    open_progress_owners: list[dict[str, str]] = []
    progress_owners_checked = 0
    executed_ok = 0
    executed_missing = 0
    executed_unpassed = 0
    rows_checked = 0

    # Cross-check closure tables against migration-progress by stable key + verify proof files.
    if progress_dir.is_dir():
        for cur_name, prog_name, key_cols in _PROGRESS_KEY_SPECS:
            prog_p = progress_dir / prog_name
            cur_rows = tables.get(cur_name, [])
            if not prog_p.is_file():
                unmatched_progress_keys.append({"table": cur_name, "key": f"missing:{prog_name}"})
                continue
            prog_rows = _load_tsv(prog_p)
            prog_keys = {tuple(r.get(c, "") for c in key_cols) for r in prog_rows}
            for row in cur_rows:
                k = tuple(row.get(c, "") for c in key_cols)
                if k not in prog_keys:
                    unmatched_progress_keys.append({"table": cur_name, "key": "|".join(k)})
            for prow in prog_rows:
                proof_rel = prow.get("proof", "").strip()
                if proof_rel and not (progress_dir / proof_rel).is_file():
                    missing_proof_files.append({"table": prog_name, "proof": proof_rel})
        for prog_name in _PROGRESS_OWNER_TABLES:
            prog_p = progress_dir / prog_name
            if not prog_p.is_file():
                continue
            for prow in _load_tsv(prog_p):
                native_owner = prow.get("native_owner", "").strip()
                if not native_owner:
                    continue
                progress_owners_checked += 1
                row_id = (
                    prow.get("id")
                    or prow.get("gate")
                    or prow.get("store_id")
                    or prow.get("work_id")
                    or "unknown"
                )
                if native_owner.upper() == "OPEN":
                    open_progress_owners.append(
                        {"table": prog_name, "row_id": row_id, "ref": native_owner}
                    )
                    continue
                sym = _extract_symbol_base(native_owner)
                if sym and sym not in rust_all_items:
                    stale_progress_owners.append(
                        {"table": prog_name, "row_id": row_id, "ref": native_owner}
                    )

    # Inspect owner files, owner symbols, and evidence test references across closure tables.
    for cur_name in (
        "entrypoint_closure_211.tsv",
        "capability_closure_84.tsv",
        "state_authority_current_16.tsv",
        "finding_register_current_99.tsv",
    ):
        for row in tables.get(cur_name, []):
            rows_checked += 1
            row_id = (
                row.get("entrypoint_id")
                or row.get("capability_name")
                or row.get("state_id")
                or row.get("store_id")
                or row.get("finding_id")
                or "unknown"
            )
            owner_raw = (row.get("current_rust_owner") or row.get("handler_source") or "").strip()
            if owner_raw:
                for part in owner_raw.split("+"):
                    seg = part.strip()
                    if not seg:
                        continue
                    m = _RS_PATH_RE.search(seg)
                    if m:
                        rel_f = m.group(1)
                        if rel_f not in rust_file_text:
                            stale_owner_files.append(
                                {"table": cur_name, "row_id": row_id, "ref": rel_f}
                            )
                        elif "::" in seg:
                            sym = _extract_symbol_base(seg)
                            if sym and sym not in rust_file_items[rel_f]:
                                stale_owner_symbols.append(
                                    {
                                        "table": cur_name,
                                        "row_id": row_id,
                                        "ref": f"{rel_f}::{sym}",
                                    }
                                )
            ev_raw = row.get("evidence_test", "").strip()
            if ev_raw:
                for part in ev_raw.split("+"):
                    ref = part.strip()
                    if not ref:
                        continue
                    ident = ref.split("::")[-1].strip()
                    if ident not in rust_test_stems and ident not in rust_fn_defs:
                        stale_test_refs.append({"table": cur_name, "row_id": row_id, "ref": ref})
                    if test_outcomes is not None:
                        if ref in test_outcomes:
                            st = test_outcomes[ref]
                            if st == "ok":
                                executed_ok += 1
                            else:
                                executed_unpassed += 1
                        else:
                            prefix = f"{ref}::"
                            target_hits = [
                                v for k, v in test_outcomes.items() if k.startswith(prefix)
                            ]
                            if not target_hits:
                                executed_missing += 1
                            elif all(v == "ok" for v in target_hits):
                                executed_ok += 1
                            else:
                                executed_unpassed += 1

    total_stale = (
        len(stale_owner_files)
        + len(stale_owner_symbols)
        + len(stale_test_refs)
        + len(unmatched_progress_keys)
        + len(missing_proof_files)
        + len(stale_progress_owners)
    )
    return {
        "rows_checked": rows_checked,
        "progress_owners_checked": progress_owners_checked,
        "open_progress_owners_count": len(open_progress_owners),
        "total_stale_references": total_stale,
        "stale_breakdown": {
            "stale_owner_files": len(stale_owner_files),
            "stale_owner_symbols": len(stale_owner_symbols),
            "stale_test_refs": len(stale_test_refs),
            "unmatched_progress_keys": len(unmatched_progress_keys),
            "missing_proof_files": len(missing_proof_files),
            "stale_progress_owners": len(stale_progress_owners),
        },
        "executed_evidence": {
            "outcomes_supplied": test_outcomes is not None,
            "matched_ok": executed_ok,
            "missing_from_log": executed_missing,
            "failed_or_ambiguous": executed_unpassed,
        },
        "stale_owner_files": stale_owner_files,
        "stale_owner_symbols": stale_owner_symbols,
        "stale_test_refs": stale_test_refs,
        "unmatched_progress_keys": unmatched_progress_keys,
        "missing_proof_files": missing_proof_files,
        "stale_progress_owners": stale_progress_owners,
        "open_progress_owners": open_progress_owners,
    }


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


def build_row_level_backlog(
    *,
    tables: dict[str, list[dict[str, str]]],
    progress_dir: pathlib.Path = PROGRESS,
    discovery_total: int = 0,
) -> tuple[dict[str, object], list[dict[str, str]]]:
    """Build an accurate row-level migration backlog without bulk-closing any unresolved row."""
    items: list[dict[str, str]] = []
    by_category: dict[str, int] = {}
    by_table: dict[str, int] = {}
    by_subsystem: dict[str, int] = {}

    def _add(
        table: str,
        row_id: str,
        category: str,
        status: str,
        subsystem: str,
        detail: str,
    ) -> None:
        items.append(
            {
                "table": table,
                "row_id": row_id,
                "category": category,
                "status": status,
                "subsystem": subsystem,
                "detail": detail,
            }
        )
        by_category[category] = by_category.get(category, 0) + 1
        by_table[table] = by_table.get(table, 0) + 1
        by_subsystem[subsystem] = by_subsystem.get(subsystem, 0) + 1

    for row in tables.get("entrypoint_closure_211.tsv", []):
        approval = row.get("owner_approval", "")
        disp = row.get("current_disposition", "")
        if disp == "RETIRED_NON_CORE_410" and approval != "SIGNED_APPROVED":
            _add(
                "entrypoint_closure_211.tsv",
                row.get("entrypoint_id", ""),
                "owner_approval_required",
                approval or "UNSIGNED",
                "serving/entrypoints",
                row.get("path_or_symbol", ""),
            )
        elif approval == "ALIAS_CONTRACT_VERIFY":
            _add(
                "entrypoint_closure_211.tsv",
                row.get("entrypoint_id", ""),
                "alias_contract_verify",
                approval,
                "serving/entrypoints",
                row.get("detail", ""),
            )

    for row in tables.get("capability_closure_84.tsv", []):
        dp = row.get("deep_parity", "")
        if dp and dp != "VERIFIED":
            cat = (
                "fail_closed_unsupported" if dp == "FAIL_CLOSED_NO_PYTHON" else "deep_parity_audit"
            )
            _add(
                "capability_closure_84.tsv",
                row.get("capability_name", ""),
                cat,
                dp,
                "hbllm/hcir/capabilities",
                row.get("handler_source", ""),
            )

    for row in tables.get("finding_register_current_99.tsv", []):
        disp = row.get("current_rust_disposition", "")
        if "OPEN" in disp or "BLOCKED" in disp or "PARTIAL" in disp:
            cat = "env_blocked" if "BLOCKED" in disp else "deep_parity_audit"
            _add(
                "finding_register_current_99.tsv",
                row.get("finding_id", ""),
                cat,
                disp,
                f"findings/{row.get('family', 'unknown')}",
                row.get("evidence_test", ""),
            )

    for row in tables.get("inventory_current_2028.tsv", []):
        disp = row.get("current_disposition", "")
        if "OPEN" in disp or "BLOCKED" in disp:
            p = row.get("path", "")
            parts = p.split("/")
            sub = "/".join(parts[:3]) if len(parts) >= 3 else parts[0]
            cat = (
                "needs_classification"
                if disp == "OPEN_NEEDS_CLASSIFICATION"
                else "python_to_rust_port"
            )
            _add(
                "inventory_current_2028.tsv",
                p,
                cat,
                disp,
                sub,
                row.get("owner_group", ""),
            )

    for row in tables.get("test_port_current_3600.tsv", []):
        disp = row.get("current_disposition", "")
        if "OPEN" in disp or "BLOCKED" in disp:
            p = row.get("path", "")
            parts = p.split("/")
            sub = "/".join(parts[:3]) if len(parts) >= 3 else parts[0]
            _add(
                "test_port_current_3600.tsv",
                f"{p}:{row.get('line', '')}:{row.get('test', '')}",
                "test_port",
                disp,
                sub,
                row.get("baseline_native_test", ""),
            )

    arch_p = progress_dir / "architecture.tsv"
    if arch_p.is_file():
        for prow in _load_tsv(arch_p):
            if prow.get("native_owner", "").strip().upper() == "OPEN":
                _add(
                    "architecture.tsv",
                    prow.get("id", ""),
                    "open_architecture_gate",
                    "OPEN",
                    "architecture",
                    prow.get("requirement", ""),
                )

    summary: dict[str, object] = {
        "total_backlog_rows": len(items),
        "by_category": dict(sorted(by_category.items())),
        "by_table": dict(sorted(by_table.items())),
        "top_subsystems": dict(sorted(by_subsystem.items(), key=lambda kv: (-kv[1], kv[0]))[:20]),
        "discovery_51680_open_m6_review": discovery_total,
    }
    return summary, items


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
    audit_digests: dict[str, str] = {}
    source_digests: dict[str, str] = {}
    for p in sorted(AUDIT.glob("*.tsv")):
        dig = _sha256_file(p)
        audit_digests[p.name] = dig
        input_digests[f"audit/{p.name}"] = dig

    tables: dict[str, list[dict[str, str]]] = {}
    for name in TABLE_FILES:
        src = source_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing source migration table: {src}")
        dst = out_dir / name
        shutil.copyfile(src, dst)
        dig = _sha256_file(src)
        source_digests[name] = dig
        input_digests[f"source/{name}"] = dig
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
    parsed_outcomes: dict[str, str] | None = None
    if test_outcomes is None or not test_outcomes.is_file():
        blocking_reasons.append("missing_test_outcomes")
        test_identities: dict[str, object] = {"present": False}
    else:
        try:
            from scripts.validate_migration_current import build_rust_target_meta, parse_cargo_log
        except ImportError:
            from validate_migration_current import (  # type: ignore[no-redef]
                build_rust_target_meta,
                parse_cargo_log,
            )
        parsed_outcomes, log_diag = parse_cargo_log(
            test_outcomes,
            target_meta=build_rust_target_meta(ROOT),
        )
        test_identities = {
            "present": True,
            "file": str(test_outcomes),
            "sha256": _sha256_file(test_outcomes),
            "observation_count": log_diag["observation_count"],
            "passed_total": log_diag["passed_total"],
            "failed_total": log_diag["failed_total"],
            "ignored_total": log_diag["ignored_total"],
            "truncated": log_diag["truncated"],
            "count_mismatch": log_diag["count_mismatch"],
            "ordering_error": log_diag["ordering_error"],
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

    # Actual row-level Python-to-Rust evidence reconciliation & stale-reference measurement!
    row_rec = reconcile_row_level_evidence(
        tables=tables,
        progress_dir=PROGRESS,
        repo_root=ROOT,
        test_outcomes=parsed_outcomes,
    )
    (out_dir / "row_level_reconciliation.json").write_text(
        json.dumps(row_rec, indent=2) + "\n", encoding="utf-8"
    )
    measured_stale = int(str(row_rec["total_stale_references"]))
    if measured_stale > 0:
        blocking_reasons.append(f"stale_references:{measured_stale}")

    # Reconcile truthful bucket counts across closure tables (never bulk-closing open rows!).
    tp_disps = _count_dispositions(tables["test_port_current_3600.tsv"])
    cap_disps = _count_dispositions(tables["capability_closure_84.tsv"])
    ep_disps = _count_dispositions(tables["entrypoint_closure_211.tsv"])
    fr_disps = _count_dispositions(tables["finding_register_current_99.tsv"])
    exec_ev = row_rec["executed_evidence"]
    verified_exec_ok = int(str(exec_ev["matched_ok"])) if isinstance(exec_ev, dict) else 0
    reconciliation: dict[str, object] = {
        "verified_evidence_refs_ok": verified_exec_ok,
        "verified_equivalents": 0,
        "baseline_preserved_claims": fr_disps.get("VERIFIED_BASELINE_PRESERVED", 0),
        "intentionally_changed": ep_disps.get("CONSOLIDATED_ALIAS", 0),
        "python_only_tests": tp_disps.get("PYTHON_ARCH_GATE_ACTIVE", 0),
        "unsupported_capabilities": cap_disps.get("UNAVAILABLE_FAIL_CLOSED", 0),
        "pending_approval": len(ret_rows) - ret_signed,
        "missing_proof": (
            tp_disps.get("OPEN_NEEDS_ROW_LEVEL_PORT", 0)
            + tp_disps.get("OPEN_NEEDS_ROW_LEVEL_RUST_PORT", 0)
        ),
        "stale_references": measured_stale,
        "stale_breakdown": row_rec["stale_breakdown"],
    }

    # Accurate row-level migration backlog (zero bulk approvals, zero dropped unresolved rows).
    backlog_summary, backlog_items = build_row_level_backlog(
        tables=tables,
        progress_dir=PROGRESS,
        discovery_total=disc_total,
    )
    (out_dir / "row_level_backlog.json").write_text(
        json.dumps(
            {
                "generator_version": GENERATOR_VERSION,
                "head_before_reports": head_sha,
                **backlog_summary,
                "items": backlog_items,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (out_dir / "row_level_backlog.tsv").open("w", newline="", encoding="utf-8") as bfh:
        bw = csv.DictWriter(
            bfh,
            fieldnames=["table", "row_id", "category", "status", "subsystem", "detail"],
            delimiter="\t",
        )
        bw.writeheader()
        bw.writerows(backlog_items)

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
        "entrypoint_211": ep_disps,
        "capability_84": cap_disps,
        "finding_register_99": fr_disps,
        "state_authority_16": len(tables["state_authority_current_16.tsv"]),
        "inventory_2028": _count_dispositions(tables["inventory_current_2028.tsv"]),
        "test_port_3600": tp_disps,
        "reconciliation": reconciliation,
        "backlog_summary": backlog_summary,
        "discovery_51680_total": disc_total,
        "discovery_by_source": disc_by_src,
        "audit_digests": audit_digests,
        "source_digests": source_digests,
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
