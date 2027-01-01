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
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIT = ROOT / "HBLLM_Rust_Migration" / "audit"
CURRENT = ROOT / "reports" / "migration-current"
PINNED_PYTHON_BASELINE_SHA = "88842481e8c49f068f66d53cd32ee47e95a947ca"
_HASH_SUFFIX_RE = re.compile(r"-[0-9a-f]{8,}$")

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


def _normalize_target_identity(
    header_line: str,
    target_meta: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[str, str, str, str]:
    """Extract `(package, target_kind, target_name, profile)` from a Cargo `Running ...` line."""
    # Examples:
    #   Running unittests src/lib.rs (target/debug/deps/pkg_a-12ab34cd)
    #   Running tests/collection_document_recovery.rs (target/debug/deps/collection_document_recovery-9f8e7d6c)
    s = header_line.strip()
    target_kind = "unknown"
    source_path = ""
    bin_path = ""
    if " (" in s and s.endswith(")"):
        left, right = s[len("Running ") :].split(" (", 1)
        bin_path = right[:-1].strip()
        lparts = left.strip().split(None, 1)
        if len(lparts) == 2 and lparts[0] in ("unittests", "tests", "benches"):
            target_kind = lparts[0]
            source_path = lparts[1].strip()
        else:
            source_path = left.strip()
            target_kind = "tests" if source_path.startswith("tests/") else "unittests"
    else:
        source_path = s[len("Running ") :].strip()
    bin_stem = pathlib.Path(bin_path).name if bin_path else pathlib.Path(source_path).stem
    bin_stem = _HASH_SUFFIX_RE.sub("", bin_stem)
    profile = "default"
    norm_bin = bin_path.replace("\\", "/")
    if "/release/" in norm_bin:
        profile = "release"
    elif "/debug/" in norm_bin:
        profile = "debug"
    pkg = bin_stem
    tname = bin_stem
    if target_meta and bin_stem in target_meta:
        pkg, mk, mt = target_meta[bin_stem]
        if mk:
            target_kind = mk
        if mt:
            tname = mt
    elif source_path.startswith("tests/"):
        tname = pathlib.Path(source_path).stem
    return pkg, target_kind, tname, profile


_FOOTER_COUNTS_RE = re.compile(
    r"^test result: (ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed;\s+(\d+) ignored"
)
_FILTERED_OUT_RE = re.compile(r";\s*(\d+)\s+filtered out")
_RUNNING_BANNER_RE = re.compile(r"^running\s+(\d+)\s+tests?$")
_DOC_TESTS_RE = re.compile(r"^Doc-tests\s+(\S+)$")
_CARGO_PKG_NAME_RE = re.compile(r'^\s*name\s*=\s*"([^"]+)"', re.MULTILINE)


def build_rust_target_meta(repo_root: pathlib.Path = ROOT) -> dict[str, tuple[str, str, str]]:
    """Map unambiguous integration test binary stems to `(package, 'tests', target_name)`."""
    meta: dict[str, tuple[str, str, str]] = {}
    ambiguous: set[str] = set()
    rust_root = repo_root / "rust"
    if not rust_root.is_dir():
        return meta
    for cargo_toml in sorted(rust_root.glob("*/Cargo.toml")):
        m = _CARGO_PKG_NAME_RE.search(cargo_toml.read_text(encoding="utf-8", errors="ignore"))
        if not m:
            continue
        pkg = m.group(1)
        tests_dir = cargo_toml.parent / "tests"
        if not tests_dir.is_dir():
            continue
        for tf in sorted(tests_dir.glob("*.rs")):
            stem = tf.stem
            if stem in ambiguous:
                continue
            if stem in meta and meta[stem][0] != pkg:
                meta.pop(stem, None)
                ambiguous.add(stem)
                continue
            meta[stem] = (pkg, "tests", stem)
    return meta


def parse_cargo_log(
    path: pathlib.Path,
    *,
    target_meta: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Parse `cargo test` output preserving package/target/profile identity and ordering.

    Rules:
    - Never collapses distinct binaries sharing `src/lib.rs` onto one key.
    - Rejects ambiguous short references (`AMBIGUOUS_COLLISION`) even when all candidates pass.
    - Enforces strict Cargo output ordering (`Running ...` -> `running N test(s)` -> `test ...`
      -> `test result: ...`), flagging `ordering_error=True` on out-of-order lines.
    - Sums observed vs footer counts per `Running ...` target so nested aborting/passing child
      test runners stay accurate while forged/mismatched footers set `count_mismatch=True`.
    - `FAILED` wins over `ignored`, which wins over `ok`.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    outcomes: dict[str, str] = {}
    observations: list[dict[str, str]] = []
    short_sources: dict[str, dict[str, set[str]]] = {}
    current_identity: tuple[str, str, str, str] | None = None
    open_target = False
    target_headers = 0
    result_footers = 0
    truncated_targets = 0
    failed_footers = 0
    unparseable_lines = 0
    count_mismatch = False
    ordering_errors: list[str] = []
    running_stack: list[int] = []
    cur_passed = 0
    cur_failed = 0
    cur_ignored = 0
    tgt_obs_p = 0
    tgt_obs_f = 0
    tgt_obs_i = 0
    tgt_ftr_p = 0
    tgt_ftr_f = 0
    tgt_ftr_i = 0
    passed_total = 0
    failed_total = 0
    ignored_total = 0

    def _flush_target() -> None:
        nonlocal count_mismatch, tgt_obs_p, tgt_obs_f, tgt_obs_i, tgt_ftr_p, tgt_ftr_f, tgt_ftr_i
        if (tgt_obs_p, tgt_obs_f, tgt_obs_i) != (tgt_ftr_p, tgt_ftr_f, tgt_ftr_i):
            count_mismatch = True
        tgt_obs_p = tgt_obs_f = tgt_obs_i = 0
        tgt_ftr_p = tgt_ftr_f = tgt_ftr_i = 0
        running_stack.clear()

    def _merge_status(prev: str | None, new: str) -> str:
        if prev == "FAILED" or new == "FAILED":
            return "FAILED"
        if prev == "ignored" or new == "ignored":
            return "ignored"
        if prev is None:
            return new
        return prev if prev != "ok" else new

    for lineno, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        dt_m = _DOC_TESTS_RE.match(s)
        if s.startswith("Running ") or dt_m:
            if open_target:
                truncated_targets += 1
            if target_headers > 0:
                _flush_target()
            if dt_m:
                crate = dt_m.group(1)
                current_identity = (crate, "doctests", crate, "default")
            else:
                current_identity = _normalize_target_identity(s, target_meta)
            open_target = True
            target_headers += 1
            cur_passed = 0
            cur_failed = 0
            cur_ignored = 0
            continue
        rb_m = _RUNNING_BANNER_RE.match(s)
        if rb_m:
            if current_identity is None:
                ordering_errors.append(f"line {lineno}: running_banner_before_target_header")
            elif not open_target:
                ordering_errors.append(f"line {lineno}: running_banner_after_target_closed")
            else:
                running_stack.append(int(rb_m.group(1)))
            continue
        if s.startswith("test result:"):
            result_footers += 1
            is_failed_footer = "FAILED" in s
            m = _FOOTER_COUNTS_RE.match(s)
            if not m:
                unparseable_lines += 1
                f_pass = f_fail = f_ign = 0
            else:
                f_status, f_pass, f_fail, f_ign = (
                    m.group(1),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                )
                if f_status == "FAILED" or f_fail > 0:
                    is_failed_footer = True
                tgt_ftr_p += f_pass
                tgt_ftr_f += f_fail
                tgt_ftr_i += f_ign
            filt_m = _FILTERED_OUT_RE.search(s)
            filtered_out = int(filt_m.group(1)) if filt_m else 0
            footer_total = f_pass + f_fail + f_ign
            if current_identity is None:
                ordering_errors.append(f"line {lineno}: footer_before_running_header")
            elif not open_target:
                ordering_errors.append(f"line {lineno}: footer_after_target_closed")
            elif not running_stack:
                ordering_errors.append(f"line {lineno}: footer_without_matching_running_banner")
            elif running_stack[-1] == footer_total:
                running_stack.pop()
                if not running_stack:
                    open_target = False
            elif filtered_out == 0 and footer_total in running_stack:
                # Outer target finished cleanly after an aborting child runner exited without a footer.
                idx = len(running_stack) - 1 - running_stack[::-1].index(footer_total)
                del running_stack[idx:]
                if not running_stack:
                    open_target = False
            else:
                ordering_errors.append(f"line {lineno}: footer_count_mismatch_with_running_banner")
                count_mismatch = True
                running_stack.pop()
                if not running_stack:
                    open_target = False
            if is_failed_footer:
                failed_footers += 1
            cur_passed = 0
            cur_failed = 0
            cur_ignored = 0
            continue
        if not s.startswith("test ") or " ... " not in s:
            if s.startswith("error:") and "could not compile" in s:
                failed_footers += 1
            continue
        if current_identity is None:
            ordering_errors.append(f"line {lineno}: test_line_before_running_header")
        elif not open_target:
            ordering_errors.append(f"line {lineno}: test_line_after_target_closed")
        elif not running_stack:
            ordering_errors.append(f"line {lineno}: test_line_before_running_banner")
        left, right = s[5:].split(" ... ", 1)
        name = left.strip()
        raw_status_tok = right.strip().split()[0] if right.strip() else ""
        # Rust prints `#[ignore = "reason"]` as `... ignored, <reason>`.
        status_tok = "ignored" if raw_status_tok == "ignored," else raw_status_tok
        if not name or status_tok not in ("ok", "FAILED", "ignored", "bench"):
            unparseable_lines += 1
            continue
        if status_tok == "ok":
            cur_passed += 1
            tgt_obs_p += 1
            passed_total += 1
        elif status_tok == "FAILED":
            cur_failed += 1
            tgt_obs_f += 1
            failed_total += 1
        elif status_tok == "ignored":
            cur_ignored += 1
            tgt_obs_i += 1
            ignored_total += 1
        if current_identity is None:
            pkg, tkind, tname, prof = ("unknown", "unknown", "unknown", "default")
        else:
            pkg, tkind, tname, prof = current_identity
        full_key = f"{pkg}::{tkind}::{tname}::{prof}::{name}"
        pkg_target_key = f"{pkg}::{tname}::{name}"
        outcomes[full_key] = _merge_status(outcomes.get(full_key), status_tok)
        observations.append(
            {
                "package": pkg,
                "target_kind": tkind,
                "target_name": tname,
                "profile": prof,
                "test_path": name,
                "status": status_tok,
            }
        )
        # Track short/ambiguous keys alongside their distinct source identities.
        source_id = f"{pkg}::{tkind}::{tname}::{prof}"
        for short_key in (pkg_target_key, f"{tname}::{name}", name):
            if short_key == full_key:
                continue
            by_src = short_sources.setdefault(short_key, {})
            by_src.setdefault(source_id, set()).add(status_tok)

    for short_key, by_src in short_sources.items():
        all_statuses: set[str] = set()
        for sts in by_src.values():
            all_statuses.update(sts)
        if "FAILED" in all_statuses:
            outcomes[short_key] = "FAILED"
        elif "ignored" in all_statuses and len(by_src) > 1:
            outcomes[short_key] = "COLLISION_CONFLICT"
        elif "ignored" in all_statuses:
            outcomes[short_key] = "ignored"
        elif len(by_src) > 1:
            # Section 4A: reject ambiguous short references even when all candidates pass!
            outcomes[short_key] = "AMBIGUOUS_COLLISION"
        elif all_statuses == {"ok"}:
            outcomes[short_key] = "ok"
        else:
            outcomes[short_key] = "COLLISION_CONFLICT"

    _flush_target()
    truncated = (
        open_target
        or truncated_targets > 0
        or target_headers == 0
        or result_footers == 0
        or target_headers > result_footers
    )
    diag: dict[str, Any] = {
        "target_headers": target_headers,
        "result_footers": result_footers,
        "truncated_targets": truncated_targets,
        "failed_footers": failed_footers,
        "count_mismatch": count_mismatch,
        "ordering_error": bool(ordering_errors),
        "ordering_errors": ordering_errors[:25],
        "passed_total": passed_total,
        "failed_total": failed_total,
        "ignored_total": ignored_total,
        "truncated": truncated,
        "zero_tests": len(observations) == 0,
        "unparseable_lines": unparseable_lines,
        "observation_count": len(observations),
        "observations": observations,
    }
    return outcomes, diag


def parse_test_outcomes(path: pathlib.Path) -> dict[str, str]:
    """Parse `cargo test` output lines preserving package/target/profile qualifiers."""
    outcomes, _ = parse_cargo_log(path)
    return outcomes


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    return _sha256_bytes(path.read_bytes())


def verify_oracle_git_provenance(
    bp: dict[str, Any],
    par: dict[str, Any],
    *,
    repo_root: pathlib.Path = ROOT,
    expected_oracle_sha: str = PINNED_PYTHON_BASELINE_SHA,
) -> list[str]:
    """Recompute pinned oracle module digest from Git object bytes (`Section 4C`)."""
    errs: list[str] = []
    commit_sha = str(bp.get("oracle_commit_sha") or par.get("python_baseline_sha") or "")
    rel_mod = str(bp.get("oracle_relative_module_path") or "")
    recorded_mod_digest = str(bp.get("oracle_module_digest_sha256") or "")
    py_root = str(bp.get("oracle_python_root") or "")
    py_mod = str(bp.get("oracle_module_path") or "")

    if commit_sha != expected_oracle_sha:
        errs.append(
            f"strict_release rejected oracle_commit_sha={commit_sha!r} != {expected_oracle_sha!r}"
        )
        return errs
    if not rel_mod or pathlib.Path(rel_mod).is_absolute() or ".." in pathlib.Path(rel_mod).parts:
        errs.append(f"strict_release rejected invalid oracle_relative_module_path={rel_mod!r}")
        return errs
    if len(recorded_mod_digest) != 64:
        errs.append("strict_release rejected missing/malformed oracle_module_digest_sha256")
        return errs
    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit_sha, "HEAD"],
        capture_output=True,
        cwd=str(repo_root),
    )
    if anc.returncode != 0:
        errs.append(
            f"strict_release rejected oracle commit {commit_sha} not reachable/ancestor of HEAD"
        )
        return errs
    blob = subprocess.run(
        ["git", "show", f"{commit_sha}:{rel_mod}"],
        capture_output=True,
        cwd=str(repo_root),
    )
    if blob.returncode != 0:
        errs.append(f"strict_release could not read pinned git object {commit_sha}:{rel_mod}")
        return errs
    expected_mod_digest = _sha256_bytes(blob.stdout)
    if recorded_mod_digest != expected_mod_digest:
        errs.append(
            f"strict_release oracle_module_digest_sha256 mismatch for {commit_sha}:{rel_mod} "
            f"(recorded={recorded_mod_digest} git_object={expected_mod_digest})"
        )
    if py_root and py_mod:
        root_p = pathlib.Path(py_root).resolve()
        mod_p = pathlib.Path(py_mod).resolve()
        if not mod_p.is_relative_to(root_p):
            errs.append(
                "strict_release rejected parity report oracle_module_path escaping oracle_python_root"
            )
        elif root_p.exists() and mod_p.is_file():
            live_digest = _sha256_file(mod_p)
            if live_digest != expected_mod_digest:
                errs.append(
                    f"strict_release live worktree oracle file digest mismatch "
                    f"(live={live_digest} git_object={expected_mod_digest})"
                )
    else:
        errs.append("strict_release rejected parity report missing oracle_python_root/module_path")

    # Verify fixture digest against current fixture file when available.
    fix_raw = str(par.get("fixture") or "")
    recorded_fix_dig = str(par.get("fixture_digest_sha256") or "")
    fix_path = (
        pathlib.Path(fix_raw)
        if fix_raw
        else repo_root / "tests" / "fixtures" / "parity_shared_fixture.json"
    )
    if not fix_path.is_file():
        fix_path = repo_root / "tests" / "fixtures" / "parity_shared_fixture.json"
    if fix_path.is_file():
        actual_fix_dig = _sha256_file(fix_path)
        if recorded_fix_dig != actual_fix_dig:
            errs.append(
                f"strict_release fixture_digest_sha256 mismatch "
                f"(recorded={recorded_fix_dig!r} actual={actual_fix_dig})"
            )
    return errs


def validate_all(
    *,
    report_dir: pathlib.Path | None = None,
    discovered_tests: set[str] | None = None,
    test_outcomes: dict[str, str] | None = None,
    test_outcomes_path: pathlib.Path | None = None,
    log_diagnostics: dict[str, Any] | None = None,
    expected_sha: str | None = None,
    expected_oracle_sha: str = PINNED_PYTHON_BASELINE_SHA,
    strict_release: bool = False,
    parity_report: pathlib.Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    active_current = report_dir or CURRENT
    errors: list[str] = []
    mode = "source_symbol_fallback"
    if test_outcomes is not None:
        mode = "executed_test_outcomes"
    elif discovered_tests is not None:
        mode = "discovered_test_list"

    report: dict[str, Any] = {
        "report_dir": str(active_current),
        "tables": {},
        "discovery_records": 0,
        "test_verification_mode": mode,
        "strict_release": strict_release,
        "errors": errors,
    }
    if log_diagnostics is not None:
        report["test_log_diagnostics"] = {
            k: v for k, v in log_diagnostics.items() if k != "observations"
        }
        if strict_release:
            if log_diagnostics.get("zero_tests"):
                errors.append("strict_release rejected zero-test cargo log")
            if log_diagnostics.get("truncated"):
                errors.append("strict_release rejected truncated cargo log")
            if log_diagnostics.get("failed_footers", 0) > 0:
                errors.append("strict_release rejected cargo log containing FAILED summary")
            if log_diagnostics.get("count_mismatch"):
                errors.append("strict_release rejected cargo log with footer count mismatch")
            if log_diagnostics.get("ordering_error"):
                errors.append(
                    f"strict_release rejected cargo log ordering error: {log_diagnostics.get('ordering_errors')}"
                )
            if log_diagnostics.get("unparseable_lines", 0) > 0:
                errors.append("strict_release rejected cargo log with unparseable test lines")

    rust_files = {str(p.relative_to(ROOT)) for p in (ROOT / "rust").rglob("*.rs")}
    rust_test_stems = {p.stem for p in (ROOT / "rust").rglob("tests/*.rs")}
    rust_all_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "rust").rglob("*.rs")
    )

    signed_retirements = 0
    total_retirements = 0
    for base_name, cur_name, key_cols in TABLE_SPECS:
        base_path = AUDIT / base_name
        cur_path = active_current / cur_name
        if not base_path.exists() or not cur_path.exists():
            errors.append(f"missing table pair: {base_name} / {cur_name}")
            continue
        base_rows = load_tsv(base_path)
        cur_rows = load_tsv(cur_path)
        if cur_name == "entrypoint_closure_211.tsv":
            for row in cur_rows:
                if row.get("current_disposition") == "RETIRED_NON_CORE_410":
                    total_retirements += 1
                    if row.get("owner_approval") == "SIGNED_APPROVED":
                        signed_retirements += 1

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
        deep_audit_unresolved_rows = 0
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
            deep_val = row.get("deep_wire_parity", "") or row.get("deep_parity", "")
            if any(tok in deep_val for tok in ("OPEN", "BLOCKED", "OWNER_REVIEW")):
                deep_audit_unresolved_rows += 1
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
        if strict_release and deep_audit_unresolved_rows > 0:
            errors.append(
                f"{cur_name}: strict_release rejected {deep_audit_unresolved_rows} unresolved deep-audit rows"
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
            "deep_audit_unresolved_rows": deep_audit_unresolved_rows,
            "dispositions": disp_counts,
        }

    disc_path = active_current / "discovery_summary_51680.tsv"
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

    summary_path = active_current / "summary.json"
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
            errors.extend(
                verify_oracle_git_provenance(
                    bp,
                    par,
                    repo_root=ROOT,
                    expected_oracle_sha=expected_oracle_sha,
                )
            )
            if bp.get("native_replay_status") != "VERIFIED_NATIVE_S3_EXECUTED":
                errors.append(
                    f"strict_release rejected native_replay_status={bp.get('native_replay_status')!r} "
                    f"(must equal 'VERIFIED_NATIVE_S3_EXECUTED')"
                )
            elif test_outcomes is not None:
                # Recompute native replay verification independently from raw outcome log + receipt!
                req_s3 = (
                    "replay_and_sleep_consolidation::s3_multimodal_replay_physical_noop_eviction_and_access_check",
                    "replay_and_sleep_consolidation::s3_consolidation_process_crash_recovery_and_provisional_execution_block",
                )
                for req_k in req_s3:
                    st = test_outcomes.get(req_k)
                    if st != "ok":
                        errors.append(
                            f"strict_release recomputed S3 replay test {req_k} status={st!r} != 'ok'"
                        )
                rec = bp.get("native_replay_receipt")
                if not isinstance(rec, dict):
                    errors.append(
                        "strict_release rejected parity report missing native_replay_receipt"
                    )
                else:
                    for dk in ("replay_node_delta", "replay_edge_delta", "replay_rev_delta"):
                        if type(rec.get(dk)) is not int or rec.get(dk) != 0:
                            errors.append(
                                f"strict_release rejected native_replay_receipt.{dk}={rec.get(dk)!r}"
                            )
                    if (
                        rec.get("replay_idempotent") is not True
                        or rec.get("replay_graph_digest_unchanged") is not True
                    ):
                        errors.append(
                            "strict_release rejected invalid native_replay_receipt boolean flags"
                        )
        report["retirement_approvals"] = {
            "signed": signed_retirements,
            "total": total_retirements,
        }
        if total_retirements != 103 or signed_retirements != 103:
            errors.append(
                f"strict_release rejected recomputed retirement approvals "
                f"{signed_retirements}/{total_retirements} (expected 103/103)"
            )
        if summary_path.exists():
            sdata = json.loads(summary_path.read_text(encoding="utf-8"))
            if not sdata.get("source_sha") or not sdata.get("generator_version"):
                errors.append(
                    "strict_release rejected summary.json missing source_sha or generator_version"
                )
            if sdata.get("release_status") == "UNKNOWN":
                errors.append("strict_release rejected UNKNOWN release_status in summary.json")
            # Recompute and verify recorded manifest digests to detect post-generation tampering!
            digs = sdata.get("input_digests")
            if isinstance(digs, dict):
                for rel_k, exp_dig in digs.items():
                    target_p: pathlib.Path | None = None
                    if rel_k.startswith("audit/"):
                        target_p = AUDIT / rel_k[len("audit/") :]
                    elif rel_k.startswith("source/"):
                        target_p = active_current / rel_k[len("source/") :]
                    if target_p is not None:
                        if not target_p.is_file():
                            errors.append(f"strict_release manifest file missing: {rel_k}")
                        elif _sha256_file(target_p) != exp_dig:
                            errors.append(f"strict_release manifest digest mismatch: {rel_k}")
            else:
                errors.append("strict_release rejected summary.json missing input_digests")
            ti = sdata.get("test_identities")
            if test_outcomes_path is not None and test_outcomes_path.is_file():
                if not isinstance(ti, dict) or ti.get("sha256") != _sha256_file(test_outcomes_path):
                    errors.append("strict_release summary test_identities.sha256 mismatch")
            pa = sdata.get("parity_artifact")
            if parity_report is not None and parity_report.is_file():
                if not isinstance(pa, dict) or pa.get("sha256") != _sha256_file(parity_report):
                    errors.append("strict_release summary parity_artifact.sha256 mismatch")
            if not sdata.get("retirement_approvals_signed", False):
                errors.append(
                    "strict_release rejected unsigned retirement_approvals_signed in summary.json"
                )
            if sdata.get("retirement_approved_count", 0) != signed_retirements:
                errors.append(
                    f"strict_release summary retirement_approved_count="
                    f"{sdata.get('retirement_approved_count', 0)} != recomputed {signed_retirements}"
                )
            rec_json_p = active_current / "row_level_reconciliation.json"
            if not rec_json_p.is_file():
                if sdata.get("generator_version") == "hbllm.migration_report_generator.v2":
                    errors.append(
                        "strict_release missing row_level_reconciliation.json for v2 generated report"
                    )
            else:
                rec_data = json.loads(rec_json_p.read_text(encoding="utf-8"))
                measured_stale = rec_data.get("total_stale_references")
                sum_stale = (sdata.get("reconciliation") or {}).get("stale_references")
                if sum_stale != measured_stale:
                    errors.append(
                        f"strict_release summary stale_references={sum_stale!r} != measured {measured_stale!r}"
                    )
                if isinstance(measured_stale, int) and measured_stale > 0:
                    errors.append(
                        f"strict_release rejected {measured_stale} stale row-level references"
                    )

    return len(errors) == 0, report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strict validator for reports/migration-current/ closure tables"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument(
        "--report-dir",
        type=pathlib.Path,
        default=CURRENT,
        help="Directory containing generated migration-current TSVs and summary.json",
    )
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
        "--expected-oracle-sha",
        default=PINNED_PYTHON_BASELINE_SHA,
        help="Pinned Python reference commit SHA verified via git show",
    )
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
    outcomes: dict[str, str] | None = None
    log_diag: dict[str, Any] | None = None
    if args.test_outcomes:
        outcomes, log_diag = parse_cargo_log(
            args.test_outcomes,
            target_meta=build_rust_target_meta(ROOT),
        )
    ok, report = validate_all(
        report_dir=args.report_dir,
        discovered_tests=discovered,
        test_outcomes=outcomes,
        test_outcomes_path=args.test_outcomes,
        log_diagnostics=log_diag,
        expected_sha=args.expected_sha,
        expected_oracle_sha=args.expected_oracle_sha,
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
