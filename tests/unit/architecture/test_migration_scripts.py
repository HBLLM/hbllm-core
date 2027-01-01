"""Regression tests for Sections 4A–4C and ef361efe Items 1–3 migration scripts."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

from scripts.compare_python_rust_parity import (
    REQUIRED_S3_REPLAY_TESTS,
    compute_parity_verdict,
    evaluate_native_replay_status,
)
from scripts.generate_migration_current import (
    generate_candidate_reports,
    reconcile_row_level_evidence,
)
from scripts.validate_migration_current import (
    PINNED_PYTHON_BASELINE_SHA,
    parse_cargo_log,
    parse_test_outcomes,
    validate_all,
    verify_oracle_git_provenance,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent


def test_parse_test_outcomes_prevents_lib_rs_collision(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "cargo.log"
    for statuses in (("ignored", "ok"), ("ok", "ignored"), ("FAILED", "ok"), ("ok", "ok")):
        text = "".join(
            f"Running unittests src/lib.rs (target/debug/deps/{pkg})\n"
            f"test checks::x ... {st}\n"
            f"test result: {'FAILED' if st == 'FAILED' else 'ok'}. 1 passed; 0 failed; 0 ignored\n"
            for pkg, st in zip(("pkg_a", "pkg_b"), statuses, strict=True)
        )
        log.write_text(text, encoding="utf-8")
        out = parse_test_outcomes(log)
        if "FAILED" in statuses:
            assert out["checks::x"] == "FAILED"
        elif "ignored" in statuses:
            assert out["checks::x"] == "COLLISION_CONFLICT"
            # Ignored required run cannot be satisfied by another target!
            assert any(k.startswith("pkg_a::") and v == "ignored" for k, v in out.items()) or any(
                k.startswith("pkg_b::") and v == "ignored" for k, v in out.items()
            )
        else:
            # Ambiguous short reference MUST be rejected even when ALL candidates pass!
            assert out["checks::x"] == "AMBIGUOUS_COLLISION"


def test_parse_cargo_log_detects_truncated_zero_and_failed_runs(tmp_path: pathlib.Path) -> None:
    trunc = tmp_path / "trunc.log"
    trunc.write_text("Running tests/a.rs (target/debug/deps/a-abcd1234)\ntest foo ... ok\n")
    _, d_trunc = parse_cargo_log(trunc)
    assert d_trunc["truncated"] is True

    empty = tmp_path / "empty.log"
    empty.write_text("test result: ok. 0 passed; 0 failed; 0 ignored\n")
    _, d_empty = parse_cargo_log(empty)
    assert d_empty["zero_tests"] is True

    bad = tmp_path / "bad.log"
    bad.write_text(
        "Running tests/a.rs (target/debug/deps/a-12345678)\n"
        "test foo ... mystery_status\n"
        "test result: FAILED. 0 passed; 1 failed; 0 ignored\n"
    )
    _, d_bad = parse_cargo_log(bad)
    assert d_bad["unparseable_lines"] == 1
    assert d_bad["failed_footers"] == 1


def test_generate_and_validate_candidate_reports_rejects_bad_states(
    tmp_path: pathlib.Path,
) -> None:
    out_dir = tmp_path / "gen"
    summary = generate_candidate_reports(out_dir=out_dir)
    assert summary["retirement_approved_count"] == 0
    assert summary["retirement_approvals_signed"] is False
    assert summary["release_status"] == "BLOCKED"
    blocking = summary["blocking_reasons"]
    assert isinstance(blocking, list)
    assert "missing_test_outcomes" in blocking
    assert "missing_parity_report" in blocking

    # Strict release rejects unsigned retirements, stale SHA, missing parity, and failed logs.
    bad_log = tmp_path / "bad.log"
    bad_log.write_text("test result: ok. 0 passed; 0 failed; 0 ignored\n")
    outcomes, diag = parse_cargo_log(bad_log)
    ok, report = validate_all(
        report_dir=out_dir,
        test_outcomes=outcomes,
        log_diagnostics=diag,
        expected_sha="deadbeef",
        strict_release=True,
        parity_report=tmp_path / "missing_parity.json",
    )
    assert not ok
    joined = "\n".join(report["errors"])
    assert "stale head_before_reports" in joined
    assert "zero-test" in joined
    assert "unsigned retirement_approvals_signed" in joined
    assert "recomputed retirement approvals 0/103" in joined


def test_oracle_git_provenance_hermetic_temp_repo(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "repo"
    (repo / "hbllm").mkdir(parents=True)
    (repo / "tests" / "fixtures").mkdir(parents=True)
    init_file = repo / "hbllm" / "__init__.py"
    init_file.write_text('"""hermetic oracle."""\n', encoding="utf-8")
    fix_file = repo / "tests" / "fixtures" / "parity_shared_fixture.json"
    fix_file.write_text("{}\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=str(repo), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()

    real_digest = hashlib.sha256(init_file.read_bytes()).hexdigest()
    fix_digest = hashlib.sha256(fix_file.read_bytes()).hexdigest()
    good_bp = {
        "oracle_commit_sha": sha,
        "oracle_relative_module_path": "hbllm/__init__.py",
        "oracle_module_digest_sha256": real_digest,
        "oracle_python_root": str(tmp_path / "gone_wt"),
        "oracle_module_path": str(tmp_path / "gone_wt" / "hbllm" / "__init__.py"),
    }
    good_par = {"fixture": str(fix_file), "fixture_digest_sha256": fix_digest}
    assert (
        verify_oracle_git_provenance(good_bp, good_par, repo_root=repo, expected_oracle_sha=sha)
        == []
    )
    bad_fix_errs = verify_oracle_git_provenance(
        good_bp,
        dict(good_par, fixture_digest_sha256="f" * 64),
        repo_root=repo,
        expected_oracle_sha=sha,
    )
    assert any("fixture_digest_sha256 mismatch" in e for e in bad_fix_errs)
    bad_bp = dict(good_bp, oracle_module_digest_sha256="0" * 64)
    errs = verify_oracle_git_provenance(bad_bp, good_par, repo_root=repo, expected_oracle_sha=sha)
    assert any("mismatch" in e for e in errs)
    trav_bp = dict(good_bp, oracle_relative_module_path="../escape.py")
    assert any(
        "invalid oracle_relative_module_path" in e
        for e in verify_oracle_git_provenance(
            trav_bp, good_par, repo_root=repo, expected_oracle_sha=sha
        )
    )
    live_root = tmp_path / "live_wt"
    (live_root / "hbllm").mkdir(parents=True)
    live_file = live_root / "hbllm" / "__init__.py"
    live_file.write_text("# tampered\n", encoding="utf-8")
    live_bp = dict(good_bp, oracle_python_root=str(live_root), oracle_module_path=str(live_file))
    assert any(
        "live worktree" in e
        for e in verify_oracle_git_provenance(
            live_bp, good_par, repo_root=repo, expected_oracle_sha=sha
        )
    )


def test_oracle_git_provenance_pinned_baseline_integration(tmp_path: pathlib.Path) -> None:
    blob = subprocess.run(
        ["git", "show", f"{PINNED_PYTHON_BASELINE_SHA}:hbllm/__init__.py"],
        capture_output=True,
        cwd=str(ROOT),
        check=True,
    ).stdout
    real_digest = hashlib.sha256(blob).hexdigest()
    fix_path = ROOT / "tests" / "fixtures" / "parity_shared_fixture.json"
    fix_digest = hashlib.sha256(fix_path.read_bytes()).hexdigest()
    good_bp = {
        "oracle_commit_sha": PINNED_PYTHON_BASELINE_SHA,
        "oracle_relative_module_path": "hbllm/__init__.py",
        "oracle_module_digest_sha256": real_digest,
        "oracle_python_root": str(tmp_path / "gone_wt"),
        "oracle_module_path": str(tmp_path / "gone_wt" / "hbllm" / "__init__.py"),
    }
    good_par = {"fixture": str(fix_path), "fixture_digest_sha256": fix_digest}
    assert verify_oracle_git_provenance(good_bp, good_par, repo_root=ROOT) == []


def test_native_replay_rejects_truncated_failed_footer_and_missing_deltas(
    tmp_path: pathlib.Path,
) -> None:
    decision = {
        "concept_alias": "alpha",
        "abstained": False,
        "candidate_count": 1,
        "learning_count": 1,
    }
    full_receipt = {
        "replay_idempotent": True,
        "replay_node_delta": 0,
        "replay_edge_delta": 0,
        "replay_rev_delta": 0,
        "replay_graph_digest_unchanged": True,
        "replay_decision": decision,
    }
    missing_deltas = {
        "replay_idempotent": True,
        "replay_node_delta": 0,
        "replay_graph_digest_unchanged": True,
        "replay_decision": decision,
    }
    hdr = "Running tests/replay_and_sleep_consolidation.rs (target/debug/deps/replay_and_sleep_consolidation-abcd1234)\n"
    tests_ok = "".join(f"test {k.split('::')[-1]} ... ok\n" for k in REQUIRED_S3_REPLAY_TESTS)

    log = tmp_path / "s3.log"
    for label, text, rec, rc in (
        ("truncated", hdr + "running 2 tests\n" + tests_ok, full_receipt, 0),
        (
            "failed_footer_third_test",
            hdr
            + "running 3 tests\n"
            + tests_ok
            + "test third_case ... FAILED\ntest result: FAILED. 2 passed; 1 failed; 0 ignored\n",
            full_receipt,
            0,
        ),
        (
            "count_mismatch",
            hdr
            + "running 2 tests\n"
            + tests_ok
            + "test result: ok. 9 passed; 0 failed; 0 ignored\n",
            full_receipt,
            0,
        ),
        (
            "missing_edge_rev_deltas",
            hdr
            + "running 2 tests\n"
            + tests_ok
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            missing_deltas,
            0,
        ),
        (
            "nonzero_exit",
            hdr
            + "running 2 tests\n"
            + tests_ok
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            full_receipt,
            101,
        ),
        (
            "missing_exit_code",
            hdr
            + "running 2 tests\n"
            + tests_ok
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            full_receipt,
            None,
        ),
        (
            "bool_exit_code",
            hdr
            + "running 2 tests\n"
            + tests_ok
            + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            full_receipt,
            False,
        ),
        (
            "missing_running_banner",
            hdr + tests_ok + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            full_receipt,
            0,
        ),
    ):
        log.write_text(text, encoding="utf-8")
        st, _ = evaluate_native_replay_status(
            native_vec=rec,
            expected_replay_decision=decision,
            s3_outcomes_path=log,
            s3_outcomes_sha="abc",
            candidate_sha="abc",
            s3_exit_code=rc,
        )
        assert st != "VERIFIED_NATIVE_S3_EXECUTED", f"{label} falsely verified!"

    # Positive control: running banner + complete footer + matching counts + explicit zero deltas + exit 0!
    log.write_text(
        hdr + "running 2 tests\n" + tests_ok + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
        encoding="utf-8",
    )
    st_ok, _ = evaluate_native_replay_status(
        native_vec=full_receipt,
        expected_replay_decision=decision,
        s3_outcomes_path=log,
        s3_outcomes_sha="abc",
        candidate_sha="abc",
        s3_exit_code=0,
    )
    assert st_ok == "VERIFIED_NATIVE_S3_EXECUTED"


def test_post_generation_manifest_tamper_rejected(tmp_path: pathlib.Path) -> None:
    out_dir = tmp_path / "gen"
    generate_candidate_reports(out_dir=out_dir)
    # Modify one generated source TSV after summary.json recorded its digest.
    ep = out_dir / "entrypoint_closure_211.tsv"
    ep.write_text(ep.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ok, report = validate_all(report_dir=out_dir, strict_release=True)
    assert not ok
    assert any(
        "manifest digest mismatch: source/entrypoint_closure_211.tsv" in e for e in report["errors"]
    )
    assert any(
        "entrypoint_closure_211.tsv: strict_release rejected 103 unresolved deep-audit rows" in e
        for e in report["errors"]
    )
    assert any(
        "capability_closure_84.tsv: strict_release rejected 83 unresolved deep-audit rows" in e
        for e in report["errors"]
    )
    assert json.dumps(report["errors"])


def test_parse_cargo_log_ordering_doctests_and_nested_runners(tmp_path: pathlib.Path) -> None:
    bad_cases = {
        "test_before_running": (
            "test a ... ok\nRunning tests/t.rs (target/debug/deps/t-abcd1234)\n"
            "running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored\n"
        ),
        "test_before_banner": (
            "Running tests/t.rs (target/debug/deps/t-abcd1234)\n"
            "test a ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored\n"
        ),
        "footer_before_running": (
            "test result: ok. 1 passed; 0 failed; 0 ignored\n"
            "Running tests/t.rs (target/debug/deps/t-abcd1234)\nrunning 1 test\ntest a ... ok\n"
        ),
        "extra_footer_after_close": (
            "Running tests/t.rs (target/debug/deps/t-abcd1234)\nrunning 1 test\ntest a ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored\n"
        ),
        "running_after_close": (
            "Running tests/t.rs (target/debug/deps/t-abcd1234)\nrunning 1 test\ntest a ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored\nrunning 1 test\n"
        ),
        "banner_footer_mismatch": (
            "Running tests/t.rs (target/debug/deps/t-abcd1234)\nrunning 1 test\ntest a ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored\n"
        ),
    }
    for name, body in bad_cases.items():
        p = tmp_path / f"{name}.log"
        p.write_text(body, encoding="utf-8")
        _, diag = parse_cargo_log(p)
        assert diag["ordering_error"] is True, f"{name} failed to flag ordering_error: {diag}"

    # Valid nested passing child + nested aborting child + Doc-tests (0 and 1).
    good = tmp_path / "good_nested.log"
    good.write_text(
        "Running tests/parent_a.rs (target/debug/deps/parent_a-abcd1234)\n"
        "running 2 tests\n"
        "running 1 test\n"
        "test child_ok ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.01s\n"
        "test parent_1 ... ok\n"
        "test parent_2 ... ok\n"
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s\n"
        "Running tests/parent_b.rs (target/debug/deps/parent_b-ef123456)\n"
        "running 2 tests\n"
        "running 1 test\n"
        "test parent_b_1 ... ok\n"
        "test parent_b_2 ... ok\n"
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s\n"
        "   Doc-tests pkg_empty\n"
        "running 0 tests\n"
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
        "   Doc-tests pkg_one\n"
        "running 1 test\n"
        "test rust/pkg_one/src/lib.rs - (line 1) ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s\n",
        encoding="utf-8",
    )
    outcomes, diag = parse_cargo_log(good)
    assert diag["ordering_error"] is False, diag
    assert diag["count_mismatch"] is False, diag
    assert diag["truncated"] is False, diag
    assert outcomes["parent_a::parent_1"] == "ok"

    # Rust `#[ignore = "reason"]` emits `... ignored, <reason>` and must match footer count cleanly,
    # while malformed `ok,` / `FAILED,` tokens remain rejected as unparseable.
    ign_reason = tmp_path / "ignored_with_reason.log"
    ign_reason.write_text(
        "Running tests/bench_t.rs (target/debug/deps/bench_t-abcd1234)\n"
        "running 2 tests\n"
        "test ignored_with_msg ... ignored, run explicitly with --release\n"
        "test normal_ok ... ok\n"
        "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s\n",
        encoding="utf-8",
    )
    ign_out, ign_diag = parse_cargo_log(ign_reason)
    assert ign_diag["unparseable_lines"] == 0, ign_diag
    assert ign_diag["ignored_total"] == 1, ign_diag
    assert ign_diag["count_mismatch"] is False, ign_diag
    assert ign_out["bench_t::ignored_with_msg"] == "ignored"

    bad_comma = tmp_path / "bad_ok_comma.log"
    bad_comma.write_text(
        "Running tests/bench_t.rs (target/debug/deps/bench_t-abcd1234)\n"
        "running 1 test\n"
        "test bogus_ok ... ok, reason\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n",
        encoding="utf-8",
    )
    _, bad_diag = parse_cargo_log(bad_comma)
    assert bad_diag["unparseable_lines"] == 1, bad_diag
    assert bad_diag["count_mismatch"] is True, bad_diag

    # Interleaved output: long-running notice, compiler warning stderr, nested child between parent lines, and concatenation.
    interleaved = tmp_path / "interleaved.log"
    interleaved.write_text(
        "Running tests/par_a.rs (target/debug/deps/par_a-11112222)\n"
        "running 3 tests\n"
        "test par_1 ... ok\n"
        "test par_2 has been running for over 60 seconds\n"
        "warning: unused variable in helper test\n"
        "running 1 test\n"
        "test child_mid ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.01s\n"
        "test par_2 ... ok\n"
        "test par_3 ... ok\n"
        "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 61.00s\n"
        "Running tests/par_a.rs (target/debug/deps/par_a-33334444)\n"
        "running 1 test\n"
        "test par_fp_only ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s\n",
        encoding="utf-8",
    )
    i_out, i_diag = parse_cargo_log(interleaved)
    assert i_diag["ordering_error"] is False, i_diag
    assert i_diag["count_mismatch"] is False, i_diag
    assert i_diag["truncated"] is False, i_diag
    assert i_diag["passed_total"] == 5
    assert i_out["par_a::par_2"] == "ok"
    assert i_out["par_a::par_fp_only"] == "ok"


def test_row_level_backlog_generation_preserves_every_unresolved_row(
    tmp_path: pathlib.Path,
) -> None:
    out_dir = tmp_path / "backlog_gen"
    summary = generate_candidate_reports(out_dir=out_dir)
    backlog_json = out_dir / "row_level_backlog.json"
    backlog_tsv = out_dir / "row_level_backlog.tsv"
    assert backlog_json.is_file()
    assert backlog_tsv.is_file()
    bl = json.loads(backlog_json.read_text(encoding="utf-8"))
    assert bl["total_backlog_rows"] == len(bl["items"])
    assert bl["by_category"]["owner_approval_required"] == 103
    assert bl["by_category"]["open_architecture_gate"] == 1
    assert bl["by_category"]["test_port"] == 3355
    assert summary["backlog_summary"]["total_backlog_rows"] == bl["total_backlog_rows"]


def test_compute_parity_verdict_optional_required_oracle_matrix() -> None:
    """A01: report verdict, status, and exit code agree across all 12 combinations."""
    cases = [
        # (require_oracle, oracle_ok, diffs, replay_status, expect_ok, expect_status, expect_rc)
        (False, False, [], "VERIFIED_NATIVE_S3_EXECUTED", True, "SMOKE_ONLY_ORACLE_ABSENT", 0),
        (False, False, [], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "SMOKE_ONLY_ORACLE_ABSENT", 1),
        (False, True, [], "VERIFIED_NATIVE_S3_EXECUTED", True, "PASS", 0),
        (False, True, [], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "PASS", 1),
        (False, True, ["diff"], "VERIFIED_NATIVE_S3_EXECUTED", False, "FAIL", 1),
        (False, True, ["diff"], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "FAIL", 1),
        (True, False, [], "VERIFIED_NATIVE_S3_EXECUTED", False, "BLOCKED_NO_ORACLE", 3),
        (True, False, [], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "BLOCKED_NO_ORACLE", 3),
        (True, True, [], "VERIFIED_NATIVE_S3_EXECUTED", True, "PASS", 0),
        (True, True, [], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "PASS", 1),
        (True, True, ["diff"], "VERIFIED_NATIVE_S3_EXECUTED", False, "FAIL", 1),
        (True, True, ["diff"], "UNVERIFIED_MISSING_S3_EVIDENCE", False, "FAIL", 1),
    ]
    for req, o_ok, diffs, rep_st, exp_ok, exp_st, exp_rc in cases:
        got_ok, got_st, got_rc = compute_parity_verdict(
            native_smoke_ok=True,
            py_free_ok=True,
            neg_ok=True,
            native_replay_status=rep_st,
            oracle_ok=o_ok,
            require_oracle=req,
            parity_diffs=diffs,
        )
        assert (got_ok, got_st, got_rc) == (exp_ok, exp_st, exp_rc)


def test_comparator_main_propagates_unverified_native_replay_to_exit_code(
    tmp_path: pathlib.Path,
) -> None:
    out_json = tmp_path / "parity.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_python_rust_parity.py"),
            "--out",
            str(out_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out_json.is_file(), proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    bp = report["behavioral_parity"]
    assert bp["native_replay_status"] != "VERIFIED_NATIVE_S3_EXECUTED"
    assert report["ok"] is False
    assert proc.returncode == 1


def test_row_level_reconciliation_detects_all_stale_categories(tmp_path: pathlib.Path) -> None:
    (tmp_path / "rust" / "demo" / "src").mkdir(parents=True)
    (tmp_path / "rust" / "demo" / "src" / "lib.rs").write_text(
        "// fake_comment_sym fake_comment_test\n"
        "pub struct RealOwner {}\n"
        "pub fn real_test_fn_full_name() {}\n",
        encoding="utf-8",
    )
    prog = tmp_path / "progress"
    (prog / "proof").mkdir(parents=True)
    (prog / "proof" / "ok.txt").write_text("ok\n", encoding="utf-8")
    (prog / "entrypoint_matrix.tsv").write_text(
        "entrypoint_id\tproof\nEP-1\tproof/ok.txt\nEP-2\tproof/missing.txt\n",
        encoding="utf-8",
    )
    (prog / "acceptance_cases.tsv").write_text(
        "gate\tnative_owner\nG01\tdemo::MissingOwner\nG11\tOPEN\n",
        encoding="utf-8",
    )
    (prog / "capability_contract_matrix.tsv").write_text(
        "capability_name\tproof\ncap.a\t\ncap.b\t\n",
        encoding="utf-8",
    )
    for empty_name, hdr in (
        ("state_authority_matrix.tsv", "store_id\tproof\n"),
        ("finding_register.tsv", "finding_id\tproof\n"),
        ("inventory.tsv", "path\tproof\n"),
        ("test-port.tsv", "path\tline\ttest\tproof\n"),
    ):
        (prog / empty_name).write_text(hdr, encoding="utf-8")

    tables = {
        "entrypoint_closure_211.tsv": [
            {"entrypoint_id": "EP-1", "evidence_test": "real_test_fn_full_name"},
            {"entrypoint_id": "EP-UNMATCHED", "evidence_test": "fake_comment_test"},
        ],
        "capability_closure_84.tsv": [
            {
                "capability_name": "cap.a",
                "handler_source": "rust/demo/src/deleted.rs::RealOwner",
                "evidence_test": "real_test_fn",
            },
            {
                "capability_name": "cap.b",
                "handler_source": "rust/demo/src/lib.rs::fake_comment_sym",
                "evidence_test": "real_test_fn_full_name",
            },
        ],
        "state_authority_current_16.tsv": [],
        "finding_register_current_99.tsv": [],
        "inventory_current_2028.tsv": [],
        "test_port_current_3600.tsv": [],
    }
    rec = reconcile_row_level_evidence(
        tables=tables,
        progress_dir=prog,
        repo_root=tmp_path,
        test_outcomes={"real_test_fn_full_name": "ok"},
    )
    bd = rec["stale_breakdown"]
    assert isinstance(bd, dict)
    assert bd["stale_owner_files"] == 1
    assert bd["stale_owner_symbols"] == 1
    assert bd["stale_test_refs"] == 2  # comment-only fake AND shorthand prefix
    assert bd["unmatched_progress_keys"] == 1
    assert bd["missing_proof_files"] == 1
    assert bd["stale_progress_owners"] == 1
    assert rec["open_progress_owners_count"] == 1
    assert rec["total_stale_references"] == 7
    ev = rec["executed_evidence"]
    assert isinstance(ev, dict)
    assert ev["matched_ok"] == 2

    # strict_release rejects summary/reconciliation mismatch AND nonzero measured stale references.
    out_dir = tmp_path / "gen_stale"
    generate_candidate_reports(out_dir=out_dir)
    rec_p = out_dir / "row_level_reconciliation.json"
    bad_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    bad_rec["total_stale_references"] = 3
    rec_p.write_text(json.dumps(bad_rec, indent=2) + "\n", encoding="utf-8")
    ok, report = validate_all(report_dir=out_dir, strict_release=True)
    assert not ok
    joined = "\n".join(report["errors"])
    assert "stale_references=0 != measured 3" in joined
    assert "3 stale row-level references" in joined

    rec_p.unlink()
    ok_missing, report_missing = validate_all(report_dir=out_dir, strict_release=True)
    assert not ok_missing
    assert any("missing row_level_reconciliation.json" in e for e in report_missing["errors"])
