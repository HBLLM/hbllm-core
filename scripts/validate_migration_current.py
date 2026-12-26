#!/usr/bin/env python3
"""Reproducible strict validator for additive `reports/migration-current/` closure tables.

Checks:
1. All baseline TSV keys in `HBLLM_Rust_Migration/audit/` match 1:1 with the corresponding
   `reports/migration-current/*.tsv` table (zero missing keys, zero extra keys, zero duplicates).
2. Every row referencing a Rust owner file or test target resolves to a real path / real test
   identifier in `rust/`.
3. `summary.json` counts match the exact row counts computed from the TSV files (rejects
   aggregate reports that hide missing or unverified rows).
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIT = ROOT / "HBLLM_Rust_Migration" / "audit"
CURRENT = ROOT / "reports" / "migration-current"

TABLE_SPECS = [
    ("entrypoint_matrix.tsv", "entrypoint_closure_211.tsv", ["entrypoint_id"]),
    ("capability_contract_matrix.tsv", "capability_closure_84.tsv", ["capability_name"]),
    ("state_authority_matrix.tsv", "state_authority_current_16.tsv", ["store_id"]),
    ("finding_register.tsv", "finding_register_current_99.tsv", ["finding_id"]),
    ("inventory.tsv", "inventory_current_2028.tsv", ["path"]),
    ("test-port.tsv", "test_port_current_3600.tsv", ["path", "line", "test"]),
]


def load_tsv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def validate_all() -> tuple[bool, dict]:
    errors: list[str] = []
    report: dict = {"tables": {}, "discovery_records": 0, "errors": errors}

    # Pre-index Rust test file names & test function names for real identifier checks.
    rust_files = {str(p.relative_to(ROOT)) for p in (ROOT / "rust").rglob("*.rs")}
    rust_test_stems = {p.stem for p in (ROOT / "rust").rglob("tests/*.rs")}
    rust_all_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "rust").rglob("*.rs")
    )

    for base_name, cur_name, key_cols in TABLE_SPECS:
        base_path = AUDIT / base_name
        cur_path = CURRENT / cur_name
        if not base_path.exists() or not cur_path.exists():
            errors.append(f"missing table pair: {base_name} / {cur_name}")
            continue
        base_rows = load_tsv(base_path)
        cur_rows = load_tsv(cur_path)

        base_keys = [tuple(r.get(c, "") for c in key_cols) for r in base_rows]
        cur_keys = [tuple(r.get(c, "") for c in key_cols) for r in cur_rows]

        if len(base_keys) != len(set(base_keys)):
            errors.append(f"{base_name}: duplicate baseline keys")
        if len(cur_keys) != len(set(cur_keys)):
            errors.append(f"{cur_name}: duplicate current keys")

        missing = sorted(set(base_keys) - set(cur_keys))
        extra = sorted(set(cur_keys) - set(base_keys))
        if missing:
            errors.append(f"{cur_name}: missing {len(missing)} baseline keys (e.g. {missing[:3]})")
        if extra:
            errors.append(f"{cur_name}: extra {len(extra)} unknown keys (e.g. {extra[:3]})")

        # Validate referenced owner files & evidence test identifiers.
        missing_owners = 0
        missing_tests = 0
        for row in cur_rows:
            owner = row.get("current_rust_owner", "")
            if owner and "::" in owner:
                rel_file = owner.split("::", 1)[0].strip()
                if rel_file not in rust_files:
                    missing_owners += 1
            ev = row.get("evidence_test", "").strip()
            if ev:
                for part in ev.split("+"):
                    ident = part.split("::")[-1].strip()
                    if ident and ident not in rust_test_stems and ident not in rust_all_text:
                        missing_tests += 1
        if missing_owners:
            errors.append(
                f"{cur_name}: {missing_owners} rows reference nonexistent Rust owner file"
            )
        if missing_tests:
            errors.append(
                f"{cur_name}: {missing_tests} rows reference nonexistent Rust test identifier"
            )

        # Disposition breakdown
        disp_counts: dict[str, int] = {}
        for row in cur_rows:
            disp = (
                row.get("current_disposition")
                or row.get("current_rust_disposition")
                or "UNSPECIFIED"
            )
            disp_counts[disp] = disp_counts.get(disp, 0) + 1

        report["tables"][cur_name] = {
            "baseline_rows": len(base_rows),
            "current_rows": len(cur_rows),
            "missing_keys": len(missing),
            "extra_keys": len(extra),
            "missing_owners": missing_owners,
            "missing_tests": missing_tests,
            "dispositions": disp_counts,
        }

    # Discovery summary check (8 tables summing to 51,680)
    disc_path = CURRENT / "discovery_summary_51680.tsv"
    if not disc_path.exists():
        errors.append("missing discovery_summary_51680.tsv")
    else:
        disc_rows = load_tsv(disc_path)
        total = 0
        for row in disc_rows:
            src_rel = row.get("source_file", "")
            cnt = int(row.get("record_count", "0"))
            total += cnt
            src_p = ROOT / src_rel
            if not src_p.exists():
                errors.append(f"discovery source missing: {src_rel}")
            else:
                actual = max(0, len(load_tsv(src_p)))
                if actual != cnt:
                    errors.append(
                        f"discovery count mismatch for {src_rel}: summary={cnt} actual={actual}"
                    )
        report["discovery_records"] = total
        if total != 51_680:
            errors.append(f"discovery total mismatch: expected 51680, got {total}")

    # Summary.json cross-check (reject aggregate drift hiding missing rows)
    summary_path = CURRENT / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        table_map = {
            "entrypoint_211": "entrypoint_closure_211.tsv",
            "capability_84": "capability_closure_84.tsv",
            "finding_register_99": "finding_register_current_99.tsv",
            "inventory_2028": "inventory_current_2028.tsv",
            "test_port_3600": "test_port_current_3600.tsv",
        }
        for sum_key, tsv_name in table_map.items():
            if tsv_name in report["tables"] and sum_key in summary:
                actual_disp = report["tables"][tsv_name]["dispositions"]
                if summary[sum_key] != actual_disp:
                    errors.append(
                        f"summary.json {sum_key} mismatch: summary={summary[sum_key]} actual={actual_disp}"
                    )
        if "state_authority_16" in summary and "state_authority_current_16.tsv" in report["tables"]:
            actual_sa = report["tables"]["state_authority_current_16.tsv"]["current_rows"]
            if summary["state_authority_16"] != actual_sa:
                errors.append(
                    f"summary.json state_authority_16={summary['state_authority_16']} != {actual_sa}"
                )
        if summary.get("discovery_51680_total") != report["discovery_records"]:
            errors.append(
                f"summary.json discovery_51680_total={summary.get('discovery_51680_total')} != {report['discovery_records']}"
            )
    else:
        errors.append("missing summary.json")

    return len(errors) == 0, report


def main() -> int:
    ok, report = validate_all()
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if ok else "FAIL"
        print(
            f"migration-current validation: {status} (errors={len(report['errors'])}, discovery={report['discovery_records']})"
        )
        for name, info in report["tables"].items():
            print(
                f"  {name}: {info['current_rows']}/{info['baseline_rows']} missing={info['missing_keys']} extra={info['extra_keys']} bad_owners={info['missing_owners']} bad_tests={info['missing_tests']}"
            )
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
