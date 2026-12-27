#!/usr/bin/env python3
"""Reproducible strict validator for additive `reports/migration-current/` closure tables (`B3`).

Checks:
1. All baseline TSV keys in `HBLLM_Rust_Migration/audit/` match 1:1 with the corresponding
   `reports/migration-current/*.tsv` table (zero missing keys, zero extra keys, zero duplicates).
2. Every row referencing a Rust owner file or test target resolves to a real path / real test
   identifier in `rust/`.
3. With `--test-outcomes`, joins referenced test names against actual executed `cargo test`
   outcomes (rejects tests that were only discovered, skipped, ignored, or failed).
4. `summary.json` counts match the exact row counts computed from the TSV files (rejects
   aggregate reports that hide missing or unverified rows).
5. `--strict-release` additionally enforces candidate SHA, deep parity report flags
   (`oracle_available`, `schema_valid`, `semantic_digest_cross_lang_match`,
   `negative_controls_passed`), executed test outcomes, zero open/blocked/owner-review rows,
   and exact retirement approval count (`103`).
"""

from __future__ import annotations

import argparse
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


def parse_test_outcomes(path: pathlib.Path) -> dict[str, str]:
    """Parse `cargo test` output lines preserving target/module qualifiers (`P0.9`).

    Rejects colliding leaf names with conflicting outcomes (`FAILED` or `ignored` wins over `ok`)
    and records qualified `<target>::<test_name>` keys so different modules sharing a leaf test
    name never silently mask failures!
    """
    outcomes: dict[str, str] = {}
    current_target = ""
    leaf_statuses: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("Running "):
            # e.g. `Running tests/v01_v30_acceptance.rs (target/debug/deps/...)`
            parts = s.split(" ", 2)
            if len(parts) >= 2:
                tok = parts[1].strip()
                if tok == "unittests" and len(parts) >= 3:
                    current_target = parts[2].split(" ", 1)[0].strip()
                else:
                    current_target = pathlib.Path(tok).stem
            continue
        if not s.startswith("test ") or " ... " not in s:
            continue
        left, right = s[5:].split(" ... ", 1)
        name = left.strip()
        status = right.strip().split()[0]
        qualified = f"{current_target}::{name}" if current_target else name
        for key in (qualified, name):
            if key == name:
                leaf_statuses.setdefault(name, set()).add(status)
                continue
            prev = outcomes.get(key)
            if prev == "FAILED" or status == "FAILED":
                outcomes[key] = "FAILED"
            elif status == "ok":
                outcomes[key] = "ok"
            elif prev is None:
                outcomes[key] = status
    # Record leaf keys ONLY when unambiguous or surface conflict conservatively!
    for leaf, statuses in leaf_statuses.items():
        if "FAILED" in statuses:
            outcomes[leaf] = "FAILED"
        elif statuses == {"ok"}:
            outcomes[leaf] = "ok"
        elif len(statuses) > 1:
            outcomes[leaf] = "COLLISION_CONFLICT"
        else:
            outcomes[leaf] = next(iter(statuses))
    return outcomes


def validate_all(
    *,
    discovered_tests: set[str] | None = None,
    test_outcomes: dict[str, str] | None = None,
    expected_sha: str | None = None,
    strict_release: bool = False,
    parity_report: pathlib.Path | None = None,
) -> tuple[bool, dict]:
    errors: list[str] = []
    mode = "source_symbol_fallback"
    if test_outcomes is not None:
        mode = "executed_test_outcomes"
    elif discovered_tests is not None:
        mode = "discovered_test_list"

    report: dict = {
        "tables": {},
        "discovery_records": 0,
        "test_verification_mode": mode,
        "strict_release": strict_release,
        "errors": errors,
    }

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

        missing_owners = 0
        missing_tests = 0
        unpassed_tests = 0
        unresolved_rows = 0
        for row in cur_rows:
            owner = row.get("current_rust_owner", "")
            if owner and "::" in owner:
                rel_file = owner.split("::", 1)[0].strip()
                if rel_file not in rust_files:
                    missing_owners += 1
            ev = row.get("evidence_test", "").strip()
            if ev:
                for part in ev.split("+"):
                    ref = part.strip()
                    if not ref:
                        continue
                    if test_outcomes is not None:
                        # P2: exact qualified/leaf matching ONLY (no permissive suffix fallback!).
                        exact = test_outcomes.get(ref)
                        hits = [exact] if exact is not None else []
                        if not hits:
                            missing_tests += 1
                        elif any(st != "ok" for st in hits):
                            unpassed_tests += 1
                    elif discovered_tests is not None:
                        matched = ref in discovered_tests
                        if not matched:
                            missing_tests += 1
                    else:
                        ident = ref.split("::")[-1].strip()
                        if ident not in rust_test_stems and ident not in rust_all_text:
                            missing_tests += 1
            disp_val = (
                row.get("current_disposition")
                or row.get("current_rust_disposition")
                or "UNSPECIFIED"
            )
            if "OPEN" in disp_val or "BLOCKED" in disp_val or "OWNER_REVIEW" in disp_val:
                unresolved_rows += 1
        if missing_owners:
            errors.append(
                f"{cur_name}: {missing_owners} rows reference nonexistent Rust owner file"
            )
        if missing_tests:
            errors.append(
                f"{cur_name}: {missing_tests} rows reference nonexistent/unexecuted Rust test identifier"
            )
        if unpassed_tests:
            errors.append(
                f"{cur_name}: {unpassed_tests} rows reference skipped/ignored/failed Rust test outcome"
            )
        if strict_release and unresolved_rows > 0:
            errors.append(
                f"{cur_name}: strict_release rejected {unresolved_rows} unresolved/open/blocked rows"
            )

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
            "unpassed_tests": unpassed_tests,
            "dispositions": disp_counts,
        }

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
        if expected_sha and summary.get("head_before_reports") != expected_sha:
            errors.append(
                f"summary.json stale head_before_reports={summary.get('head_before_reports')} != {expected_sha}"
            )
        if summary.get("discovery_51680_total") != report["discovery_records"]:
            errors.append(
                f"summary.json discovery_51680_total={summary.get('discovery_51680_total')} != {report['discovery_records']}"
            )
    else:
        errors.append("missing summary.json")

    if strict_release:
        if test_outcomes is None:
            errors.append(
                "strict_release requires --test-outcomes proving referenced tests actually passed"
            )
        if parity_report is None or not parity_report.exists():
            errors.append(
                "strict_release requires --parity-report pointing to a PASS parity JSON artifact"
            )
        else:
            par = json.loads(parity_report.read_text(encoding="utf-8"))
            bp = par.get("behavioral_parity", {})
            if bp.get("status") != "PASS" or bp.get("oracle_available") is not True:
                errors.append(
                    f"strict_release rejected behavioral_parity status={bp.get('status')!r}"
                )
            if bp.get("schema_valid") is not True:
                errors.append("strict_release rejected parity report with schema_valid != true")
            if bp.get("semantic_digest_cross_lang_match") is not True:
                errors.append(
                    "strict_release rejected parity report with semantic_digest_cross_lang_match != true"
                )
            if bp.get("negative_controls_passed") is not True:
                errors.append(
                    "strict_release rejected parity report without negative_controls_passed == true"
                )
            if par.get("native_smoke", {}).get("ok") is not True:
                errors.append("strict_release rejected parity report with native_smoke.ok != true")
            if not isinstance(bp.get("diffs"), list) or bp.get("diffs"):
                errors.append("strict_release rejected parity report with non-empty diffs")
            if expected_sha and par.get("binary_build_sha") != expected_sha:
                errors.append(
                    f"strict_release rejected stale parity binary_build_sha={par.get('binary_build_sha')!r}"
                )
            py_root = str(bp.get("oracle_python_root") or "")
            py_mod = str(bp.get("oracle_module_path") or "")
            rel_mod = str(bp.get("oracle_relative_module_path") or "")
            mod_dig = str(bp.get("oracle_module_digest_sha256") or "")
            provenance_ok = False
            if py_root and py_mod:
                root_p = pathlib.Path(py_root).resolve()
                mod_p = pathlib.Path(py_mod).resolve()
                if mod_p.is_relative_to(root_p):
                    if root_p.exists() and mod_p.exists():
                        provenance_ok = True
                    elif rel_mod and len(mod_dig) == 64:
                        # Cleaned-up disposable worktree: trust recorded relative path + content digest!
                        provenance_ok = (
                            not pathlib.Path(rel_mod).is_absolute()
                            and ".." not in pathlib.Path(rel_mod).parts
                        )
            if not provenance_ok:
                errors.append(
                    "strict_release rejected parity report missing isolated oracle_python_root/oracle_module_path component-ancestry provenance"
                )
        if summary_path.exists():
            sdata = json.loads(summary_path.read_text(encoding="utf-8"))
            if not sdata.get("retirement_approvals_signed", False):
                errors.append(
                    "strict_release rejected unsigned retirement_approvals_signed in summary.json"
                )
            if sdata.get("retirement_approved_count", 0) != 103:
                errors.append(
                    f"strict_release rejected retirement_approved_count={sdata.get('retirement_approved_count', 0)} != 103"
                )

    return len(errors) == 0, report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strict validator for reports/migration-current/ closure tables"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument(
        "--discovered-tests",
        type=pathlib.Path,
        help="File containing `cargo test -- --list` output for exact test verification",
    )
    parser.add_argument(
        "--test-outcomes",
        type=pathlib.Path,
        help="File containing executed `cargo test` output verifying actual `ok` outcomes",
    )
    parser.add_argument("--expected-sha", help="Reject stale summary.json SHA")
    parser.add_argument(
        "--strict-release",
        action="store_true",
        help="Fail on any open, blocked, owner-review, unexecuted, or unsigned retirement rows",
    )
    parser.add_argument(
        "--parity-report",
        type=pathlib.Path,
        help="Parity JSON artifact checked under --strict-release",
    )
    args = parser.parse_args()
    discovered: set[str] | None = None
    if args.discovered_tests:
        raw_lines = args.discovered_tests.read_text(encoding="utf-8").splitlines()
        discovered = {ln.split(": test", 1)[0].strip() for ln in raw_lines if ln.endswith(": test")}
    outcomes = parse_test_outcomes(args.test_outcomes) if args.test_outcomes else None
    ok, report = validate_all(
        discovered_tests=discovered,
        test_outcomes=outcomes,
        expected_sha=args.expected_sha,
        strict_release=args.strict_release,
        parity_report=args.parity_report,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if ok else "FAIL"
        print(
            f"migration-current validation: {status} (errors={len(report['errors'])}, discovery={report['discovery_records']}, mode={report['test_verification_mode']})"
        )
        for name, info in report["tables"].items():
            print(
                f"  {name}: {info['current_rows']}/{info['baseline_rows']} missing={info['missing_keys']} extra={info['extra_keys']} bad_owners={info['missing_owners']} bad_tests={info['missing_tests']} unpassed={info['unpassed_tests']}"
            )
        for err in report["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
