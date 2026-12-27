"""Regression tests for Sections 4A–4C and ef361efe Items 1–3 migration scripts."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess

from scripts.compare_python_rust_parity import (
    REQUIRED_S3_REPLAY_TESTS,
    evaluate_native_replay_status,
)
from scripts.generate_migration_current import generate_candidate_reports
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
        ("truncated", hdr + tests_ok, full_receipt, 0),
        (
            "failed_footer_third_test",
            hdr
            + tests_ok
            + "test third_case ... FAILED\ntest result: FAILED. 2 passed; 1 failed; 0 ignored\n",
            full_receipt,
            0,
        ),
        (
            "count_mismatch",
            hdr + tests_ok + "test result: ok. 9 passed; 0 failed; 0 ignored\n",
            full_receipt,
            0,
        ),
        (
            "missing_edge_rev_deltas",
            hdr + tests_ok + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            missing_deltas,
            0,
        ),
        (
            "nonzero_exit",
            hdr + tests_ok + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
            full_receipt,
            101,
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

    # Positive control: complete footer + matching counts + explicit zero deltas + exit 0!
    log.write_text(
        hdr + tests_ok + "test result: ok. 2 passed; 0 failed; 0 ignored\n",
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
    assert json.dumps(report["errors"])
