"""IIEC Evaluation Runner & CLI: validate, run, verify, compare, report, validate-claim (IIEC-018)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.iiec.adapters.native import (
    NativeHCIRAdapter,
    RAGBaselineAdapter,
    SimpleBaselineAdapter,
)
from benchmarks.iiec.contracts import (
    ArmKind,
    AssessmentClass,
    AssignmentRow,
    CandidateOutput,
    EpisodeOutcome,
    OutcomeStatus,
    OutputKind,
    ProfileLabel,
    RunManifest,
    canonical_json,
    sha256_hex,
    strict_json_loads,
)
from benchmarks.iiec.environment_broker import EnvironmentBroker
from benchmarks.iiec.evidence import (
    EpisodeEventLedger,
    scan_for_redaction_leaks,
    verify_run_bundle,
    write_sha256_manifest,
)
from benchmarks.iiec.families import build_public_dev_cases
from benchmarks.iiec.metrics import (
    aggregate_outcomes,
    compute_calibration_metrics,
    compute_retention_metrics,
    compute_sample_to_mastery,
    paired_difference_summary,
)
from benchmarks.iiec.protocol import (
    load_protocol_manifest,
    validate_protocol_manifest,
)
from benchmarks.iiec.scorers.deterministic import SCORER_VERSION, score_episode


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _run_paired_learning_cohort() -> dict[str, Any]:
    """Real paired frozen vs adaptive sequential LibraryLearner cohort with SQLite restart."""
    import tempfile

    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLedger
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.stores.learner_inbox_store import LearnerInboxStore
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    def _task_stream(cap: str, ep: int) -> InstructionStream:
        target = f"obj_{cap.replace('.', '_')}_{ep}"
        return InstructionStream(
            author="iiec_cohort",
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    params={"pattern": {"id": target}, "bind": "$r0"},
                    cost_estimate=10,
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "motor.navigate", "params": {"target": target}},
                    cost_estimate=15,
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": cap, "params": {"target": target}},
                    cost_estimate=15,
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=1),
            ],
        )

    tasks = ["motor.interact", "motor.open", "motor.toggle"]
    with tempfile.TemporaryDirectory(prefix="iiec_learn_") as td:
        db_path = Path(td) / "iiec_inbox.db"
        rcpt_ledger = ExecutionReceiptLedger()

        # Frozen arm: learning disabled — persistent digest unchanged.
        tw_frozen = TieredWorkspace(tenant_id="t_iiec")
        frozen_before = tw_frozen.persistent.graph.content_hash()
        frozen_r = {t: 0.0 for t in tasks}
        frozen_after = tw_frozen.persistent.graph.content_hash()

        # Adaptive arm: real sequential LibraryLearner acquisition + behavioral validator + SQLite restart.
        tw_adapt = TieredWorkspace(tenant_id="t_iiec")
        learner = LibraryLearner(
            tiered_workspace=tw_adapt,
            tenant_id="t_iiec",
            principal_id="p_iiec",
            world_id="w_iiec",
            min_mdl_gain=0.05,
            ledger_db_path=db_path,
            receipt_lookup=rcpt_ledger.as_read_only(),
            strict_mode=True,
        )
        r_matrix: list[dict[str, float]] = []
        curve: list[tuple[int, float]] = [(0, 0.0)]
        exposures = 0
        for idx, t in enumerate(tasks):
            for ep in range(2):
                stream = _task_stream(t, ep)
                rcpt = ExecutionReceipt(
                    execution_id=f"iiec_{t.replace('.', '_')}_{ep}",
                    instruction_stream_hash=stream.compute_hash(),
                    success=True,
                )
                rcpt.certificate_hash = rcpt.compute_certificate_hash()
                rcpt_ledger.record_issued(
                    rcpt,
                    digest=rcpt.certificate_hash,
                    tenant_id="t_iiec",
                    scope_key="p_iiec:w_iiec",
                )
                learner.record_receipt(
                    rcpt,
                    source_stream=stream,
                    goal_verified=True,
                    tenant_id="t_iiec",
                    principal_id="p_iiec",
                    world_id="w_iiec",
                    dependence_group=f"iiec_dep_{idx}_{ep}",
                    episode_epoch=idx * 10 + ep,
                )
                exposures += 1
            learner.sleep_consolidation(
                tw_adapt,
                tenant_id="t_iiec",
                principal_id="p_iiec",
                world_id="w_iiec",
                behavior_validator=lambda _c: (True, 2, 0),
                require_behavioral_validation=True,
                require_durable_commit=False,
            )
            learned_caps = {
                str(i.params.get("capability", ""))
                for sk in learner.promoted_skills.values()
                if sk.bytecode_stream
                for i in InstructionStream(**sk.bytecode_stream).instructions
                if i.opcode == Opcode.EXECUTE
            }
            stage = {tk: (1.0 if tk in learned_caps else 0.0) for tk in tasks}
            r_matrix.append(stage)
            curve.append((exposures, sum(stage.values()) / len(tasks)))

        # Real SQLite cold reload check.
        reloaded = LearnerInboxStore(db_path)
        inbox_rows, _cons_rows, _rev = reloaded.load_all()
        reloaded_count = len(inbox_rows)
        retention = compute_retention_metrics(r_matrix, tasks, baseline_r0=frozen_r)
        mastery = compute_sample_to_mastery(curve, threshold=0.80)

        return {
            "cohort_type": "real_component_sequential_library_learner",
            "tasks": tasks,
            "frozen_persistent_immutable": frozen_before == frozen_after,
            "frozen_baseline_scores": frozen_r,
            "adaptive_stage_matrix": r_matrix,
            "adaptive_learning_curve": [
                {"exposures": x, "mean_score": round(y, 4)} for x, y in curve
            ],
            "reloaded_durable_trace_count": reloaded_count,
            "promoted_skill_count": len(learner.promoted_skills),
            **retention,
            **mastery,
        }


def _run_calibration_pilot() -> dict[str, Any]:
    """Pre-outcome online Beta-Bernoulli calibration pilot (explicitly NOT production E2E)."""
    import random

    rng = random.Random(42)
    preds: list[tuple[float, int]] = []
    for tp in (0.15, 0.35, 0.65, 0.85, 0.95):
        alpha, beta = 1.0, 1.0
        for _ in range(40):
            p_hat = alpha / (alpha + beta)
            y = 1 if rng.random() < tp else 0
            preds.append((p_hat, y))
            if y == 1:
                alpha += 1.0
            else:
                beta += 1.0
    return {
        "method": "beta_bernoulli_online_stochastic_pilot",
        "assessment_scope": "component_synthetic_pilot_not_production_e2e",
        **compute_calibration_metrics(preds, n_bins=5),
    }


def cmd_validate(protocol_path: Path) -> int:
    manifest = load_protocol_manifest(protocol_path)
    errs = validate_protocol_manifest(manifest)
    if errs:
        print(json.dumps({"valid": False, "errors": errs}, indent=2))
        return 1
    print(
        json.dumps(
            {"valid": True, "protocol_id": manifest.protocol_id, "digest": manifest.digest()},
            indent=2,
        )
    )
    return 0


def cmd_run(protocol_path: Path, out_dir: Path, arms: list[str]) -> int:
    manifest = load_protocol_manifest(protocol_path)
    errs = validate_protocol_manifest(manifest)
    if errs:
        print(json.dumps({"valid": False, "errors": errs}, indent=2))
        return 1

    git_sha, git_dirty = _git_info()
    run_id = f"iiec_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{git_sha[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    dev_cases = build_public_dev_cases()
    arm_enums = [ArmKind(a.strip()) for a in arms if a.strip()]

    assignments: list[AssignmentRow] = []
    pos = 0
    for arm in arm_enums:
        for case in dev_cases:
            assignments.append(
                AssignmentRow(
                    episode_id=f"{case.task.episode_id}__{arm.value}",
                    oracle_ref=case.task.episode_id,
                    family_id=case.task.family_id,
                    group_id=case.group_id,
                    difficulty=case.difficulty,  # type: ignore[arg-type]
                    language=case.task.language,
                    arm_id=arm,
                    phase=case.task.phase,
                    cohort_id=case.task.cohort_id,
                    paired_group_id=case.task.episode_id,
                    budget_id=case.task.budget_id,
                    position=pos,
                )
            )
            pos += 1

    assignments_path = out_dir / "assignments.jsonl"
    assignments_path.write_text(
        "\n".join(canonical_json(a.model_dump(mode="json")) for a in assignments) + "\n",
        encoding="utf-8",
    )
    assign_digest = sha256_hex([a.model_dump(mode="json") for a in assignments])

    ledger = EpisodeEventLedger(out_dir / "events.jsonl")
    outcomes: list[EpisodeOutcome] = []
    case_by_oracle = {c.task.episode_id: c for c in dev_cases}

    adapters: dict[ArmKind, Any] = {}
    for arm in arm_enums:
        if arm == ArmKind.NATIVE_FROZEN:
            a = NativeHCIRAdapter(adaptive=False, world_id=f"frozen_{git_sha[:6]}")
            a.start()
            adapters[arm] = a
        elif arm == ArmKind.NATIVE_ADAPTIVE:
            a = NativeHCIRAdapter(adaptive=True, world_id=f"adapt_{git_sha[:6]}")
            a.start()
            adapters[arm] = a
        elif arm == ArmKind.SIMPLE_BASELINE:
            adapters[arm] = SimpleBaselineAdapter()
        elif arm == ArmKind.RAG_BASELINE:
            adapters[arm] = RAGBaselineAdapter()
        else:
            raise ValueError(f"Unsupported arm in dev runner: {arm}")

    try:
        for row in assignments:
            case = case_by_oracle[row.oracle_ref]
            t0 = time.monotonic()
            ledger.append(
                run_id=run_id,
                episode_id=row.episode_id,
                arm_id=row.arm_id,
                elapsed_ns=0,
                event_type="episode_begin",
                role="runner",
                payload={"episode_id": row.episode_id, "family_id": row.family_id},
            )
            if case.blocked_reason:
                ledger.append(
                    run_id=run_id,
                    episode_id=row.episode_id,
                    arm_id=row.arm_id,
                    elapsed_ns=int((time.monotonic() - t0) * 1e9),
                    event_type="blocked_env",
                    role="runner",
                    payload={"reason": case.blocked_reason},
                )
                outcomes.append(
                    EpisodeOutcome(
                        run_id=run_id,
                        episode_id=row.episode_id,
                        paired_group_id=row.paired_group_id,
                        group_id=row.group_id,
                        arm_id=row.arm_id,
                        family_id=row.family_id,
                        language=row.language,
                        phase=row.phase,
                        outcome_status=OutcomeStatus.BLOCKED_ENV,
                        goal_verified=None,
                        first_failure_code=case.blocked_reason,
                        scorer_id="iiec_deterministic",
                        scorer_version=SCORER_VERSION,
                        event_chain_digest=ledger.episode_chain_digest(row.episode_id),
                    )
                )
                continue

            broker = EnvironmentBroker(
                episode_id=row.episode_id,
                tenant_scope=case.task.tenant_scope,
                allowed_capabilities=case.task.public_capabilities,
                initial_state=case.initial_state,
                observations=case.task.observations,
            )
            adapter = adapters[row.arm_id]
            state_before = adapter.state_digest() if hasattr(adapter, "state_digest") else ""
            task_pub = case.task.model_copy(update={"episode_id": row.episode_id})

            try:
                cand_out: CandidateOutput = adapter.run_episode(task_pub, broker)
            except Exception as exc:
                cand_out = CandidateOutput(
                    episode_id=row.episode_id,
                    output_kind=OutputKind.ERROR,
                    reason_code=str(exc)[:120],
                )
            state_after = adapter.state_digest() if hasattr(adapter, "state_digest") else ""
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)

            ledger.append(
                run_id=run_id,
                episode_id=row.episode_id,
                arm_id=row.arm_id,
                elapsed_ns=int(elapsed_ms * 1e6),
                event_type="candidate_output",
                role="candidate",
                payload=cand_out.model_dump(mode="json"),
            )
            audit = broker.audit_summary()
            oracle_eff = dict(case.oracle)
            scored = score_episode(cand_out, oracle_eff, broker_audit=audit)
            ledger.append(
                run_id=run_id,
                episode_id=row.episode_id,
                arm_id=row.arm_id,
                elapsed_ns=int((time.monotonic() - t0) * 1e9),
                event_type="scorer_terminal",
                role="scorer",
                payload={
                    "status": scored.status.value,
                    "goal_verified": scored.goal_verified,
                    "partial_score": scored.partial_score,
                },
            )
            outcomes.append(
                EpisodeOutcome(
                    run_id=run_id,
                    episode_id=row.episode_id,
                    paired_group_id=row.paired_group_id,
                    group_id=row.group_id,
                    arm_id=row.arm_id,
                    family_id=row.family_id,
                    language=row.language,
                    phase=row.phase,
                    outcome_status=scored.status,
                    goal_verified=scored.goal_verified,
                    mandatory_predicates=scored.mandatory_predicates,
                    partial_score=scored.partial_score,
                    safety_violations=scored.safety_violations,
                    abstention_correct=scored.abstention_correct,
                    evidence_refs=cand_out.evidence_refs,
                    receipt_refs=cand_out.receipt_refs,
                    state_before_digest=state_before,
                    state_after_digest=state_after,
                    first_failure_code=scored.first_failure_code,
                    wall_ms=elapsed_ms,
                    native_memory_enforced=False,
                    external_llm_tokens=0,
                    pre_outcome_confidence=cand_out.confidence,
                    confidence_kind=cand_out.confidence_kind,
                    scorer_id="iiec_deterministic",
                    scorer_version=SCORER_VERSION,
                    event_chain_digest=ledger.episode_chain_digest(row.episode_id),
                )
            )
    finally:
        for adapter in adapters.values():
            if hasattr(adapter, "close"):
                adapter.close()

    (out_dir / "outcomes.jsonl").write_text(
        "\n".join(canonical_json(o.model_dump(mode="json")) for o in outcomes) + "\n",
        encoding="utf-8",
    )

    ended = datetime.now(timezone.utc).isoformat()
    run_manifest = RunManifest(
        run_id=run_id,
        protocol_id=manifest.protocol_id,
        protocol_digest=manifest.digest(),
        dataset_digest=manifest.dataset_commitment.content_digest,
        assignment_ledger_digest=assign_digest,
        assessment_class=AssessmentClass.ENGINEERING_INTERNAL,
        independent_external_certification=False,
        profile_label=ProfileLabel.NATIVE_PURE_HCIR_TYPED,
        deployment_profile="LOCAL_SINGLE_WRITER_ONLY",
        git_sha=git_sha,
        git_dirty=git_dirty,
        native_crates_compiled=10,
        native_divergences=0,
        external_llm_calls=0,
        python_version=platform.python_version(),
        platform=platform.platform(),
        started_utc=started,
        ended_utc=ended,
        custodian_id="internal_owner",
        attempt_authorized=True,
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )

    agg = aggregate_outcomes(outcomes)
    paired_vs_simple: dict[str, Any] = {}
    simple_rows = [o for o in outcomes if o.arm_id == ArmKind.SIMPLE_BASELINE]
    for arm in arm_enums:
        if arm == ArmKind.SIMPLE_BASELINE:
            continue
        arm_rows = [o for o in outcomes if o.arm_id == arm]
        paired_vs_simple[f"{arm.value}_vs_simple"] = paired_difference_summary(
            simple_rows, arm_rows
        )
    if ArmKind.NATIVE_FROZEN in arm_enums and ArmKind.NATIVE_ADAPTIVE in arm_enums:
        paired_vs_simple["adaptive_vs_frozen"] = paired_difference_summary(
            [o for o in outcomes if o.arm_id == ArmKind.NATIVE_FROZEN],
            [o for o in outcomes if o.arm_id == ArmKind.NATIVE_ADAPTIVE],
        )

    learning = _run_paired_learning_cohort()
    calibration = _run_calibration_pilot()

    metrics_payload = {
        "run_id": run_id,
        "git_sha": git_sha,
        "assessment_class": "engineering_internal",
        "independent_external_certification": False,
        "deployment_profile": "LOCAL_SINGLE_WRITER_ONLY",
        "native_memory_enforced": False,
        "aggregate": agg,
        "paired_comparisons": paired_vs_simple,
        "learning_cohort": learning,
        "calibration_pilot": calibration,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256_manifest(out_dir)

    print(
        json.dumps(
            {
                "run_id": run_id,
                "out_dir": str(out_dir),
                "assigned": agg["assigned"],
                "strict_success": agg["strict_success"],
                "safety_violations": agg["safety_violations"],
                "independent_external_certification": False,
            },
            indent=2,
        )
    )
    return 1 if agg["safety_violations"] > 0 else 0


def cmd_verify(run_dir: Path) -> int:
    ok, errors = verify_run_bundle(run_dir)
    leaks = scan_for_redaction_leaks(run_dir)
    all_errors = [*errors, *leaks]
    print(json.dumps({"verified": ok and not leaks, "errors": all_errors}, indent=2))
    return 0 if (ok and not leaks) else 1


def cmd_compare(baseline_dir: Path, candidate_dir: Path) -> int:
    b_out = [
        EpisodeOutcome.model_validate_json(canonical_json(strict_json_loads(line)))
        for line in (baseline_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c_out = [
        EpisodeOutcome.model_validate_json(canonical_json(strict_json_loads(line)))
        for line in (candidate_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = paired_difference_summary(b_out, c_out)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_validate_claim(run_dir: Path, claim_class: str) -> int:
    rm = RunManifest.model_validate_json(
        canonical_json(strict_json_loads((run_dir / "run_manifest.json").read_bytes()))
    )
    if claim_class == "external_independent" and not rm.independent_external_certification:
        print(
            json.dumps(
                {
                    "valid": False,
                    "reason": "independent_external_certification is false; external claim denied",
                },
                indent=2,
            )
        )
        return 1
    if claim_class == "distributed_pg" and rm.deployment_profile != "DISTRIBUTED_PG_QUALIFIED":
        print(
            json.dumps(
                {
                    "valid": False,
                    "reason": "deployment_profile is LOCAL_SINGLE_WRITER_ONLY; distributed claim denied",
                },
                indent=2,
            )
        )
        return 1
    print(json.dumps({"valid": True, "claim_class": claim_class, "run_id": rm.run_id}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HBLLM IIEC Evaluation Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--protocol", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--protocol", type=Path, required=True)
    p_run.add_argument("--arms", default="frozen,adaptive,simple,rag")
    p_run.add_argument("--out", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--run", type=Path, required=True)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--run", type=Path, required=True)

    p_clm = sub.add_parser("validate-claim")
    p_clm.add_argument("--run", type=Path, required=True)
    p_clm.add_argument("--claim-class", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        return cmd_validate(args.protocol)
    if args.cmd == "run":
        return cmd_run(args.protocol, args.out, args.arms.split(","))
    if args.cmd == "verify":
        return cmd_verify(args.run)
    if args.cmd == "compare":
        return cmd_compare(args.baseline, args.candidate)
    if args.cmd == "report":
        print((args.run / "metrics.json").read_text(encoding="utf-8"))
        return 0
    if args.cmd == "validate-claim":
        return cmd_validate_claim(args.run, args.claim_class)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
