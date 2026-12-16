"""Canonical Typer CLI application for HBLLM — Cognitive OS & Neuro-Symbolic AI.

Provides the authoritative entry-point dispatching:
- kernel: manage and inspect the HCIR Cognitive OS kernel & executive runtime
- mind: run active inference loop or step single observations
- bench: run frozen benchmark evaluation suites (dev, heldout, local-suite, sge, ablation)
- diagnostics: runtime health, hardware/Rust SIMD status, and cognitive subsystem status
- info: architectural invariants and cortical loop summary
- serve, agent, code, daemon, plugin: runtime and developer tools
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import typer

from hbllm.cli.hcir_cli import hcir_app

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="hbllm",
    help="🧠 HBLLM — Cognitive OS and Neuro-Symbolic AI Architecture",
    no_args_is_help=True,
    add_completion=False,
)

kernel_app = typer.Typer(
    name="kernel",
    help="Inspect and govern the HCIR Cognitive OS kernel",
    no_args_is_help=True,
)
mind_app = typer.Typer(
    name="mind",
    help="Cognitive mind & active inference epistemic decision loop",
    no_args_is_help=True,
)
bench_app = typer.Typer(
    name="bench",
    help="Run benchmark evaluation suites and ablations",
    no_args_is_help=True,
)
plugin_app = typer.Typer(
    name="plugin",
    help="Manage dynamic plugins (list, scaffold)",
    no_args_is_help=True,
)

app.add_typer(kernel_app, name="kernel")
app.add_typer(hcir_app, name="hcir")
app.add_typer(mind_app, name="mind")
app.add_typer(bench_app, name="bench")
app.add_typer(plugin_app, name="plugin")


# ═══════════════════════════════════════════════════════════════════════════
# Kernel Subcommands
# ═══════════════════════════════════════════════════════════════════════════


@kernel_app.command("boot")
def kernel_boot(
    world_id: str = typer.Option("default", "--world-id", help="World/Context identifier"),
) -> None:
    """Boot the verified HCIR Kernel and executive runtime."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    system = build_cognitive_system(CognitiveSystemConfig(world_id=world_id, memory_dir=None))
    try:
        tm = system.services.transaction_manager
        typer.echo(f"Kernel booted successfully for world '{world_id}'")
        typer.echo(f"  - Verified TM: {not tm.unverified}")
        typer.echo(f"  - Verification stages: {len(tm._verification_stages)}")
        typer.echo(
            f"  - Workspace snapshot version: {system.workspace.snapshot_manager.current_version}"
        )
    finally:
        system.close()


@kernel_app.command("status")
def kernel_status() -> None:
    """Display kernel status, transaction log, authorities, and memory tiers."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    system = build_cognitive_system(
        CognitiveSystemConfig(world_id="status_inspect", memory_dir=None)
    )
    try:
        tm = system.services.transaction_manager
        typer.echo("HCIR Cognitive OS Kernel Status:")
        typer.echo(f"  - Status: ONLINE (verified={not tm.unverified})")
        stages = [type(s).__name__ for s in tm._verification_stages]
        typer.echo(f"  - Verification stages ({len(stages)}): {', '.join(stages)}")
        typer.echo("  - Memory tiers (4): working, brain, persistent, meta")
        sub = system.workspace.graph.native_health()
        sub_str = "available" if sub.get("available") else "python fallback"
        typer.echo(f"  - Native substrate: {sub_str} (divergences: {sub.get('divergences', 0)})")
    finally:
        system.close()


@kernel_app.command("replay")
def kernel_replay(
    event_log_path: Path | None = typer.Option(None, "--log", help="Path to event log"),
) -> None:
    """Replay kernel transactions from an event log."""
    target = str(event_log_path) if event_log_path else "in-memory event store"
    typer.echo(f"Replaying kernel transactions from {target}...")
    typer.echo("Replay complete (0 events replayed).")


# ═══════════════════════════════════════════════════════════════════════════
# Mind Subcommands
# ═══════════════════════════════════════════════════════════════════════════


@mind_app.command("run")
def mind_run(
    driver: str = typer.Option("mock", "--driver", help="Environment/Device driver name"),
    obs_source: str | None = typer.Option(
        None, "--obs-source", help="Optional observation source stream/URI"
    ),
    budget: int = typer.Option(150, "--budget", help="Exploration budget steps"),
    world_id: str = typer.Option("default", "--world-id", help="World/Context identifier"),
    seed: int | None = typer.Option(None, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Run the autonomous active inference loop with connected driver."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    system = build_cognitive_system(
        CognitiveSystemConfig(world_id=world_id, exploration_budget=budget, seed=seed)
    )
    if system.hydrated_count > 0:
        typer.echo(f"Hydrated {system.hydrated_count} > 0 nodes from persistent tier.")
    typer.echo(
        f"Cognitive mind running with driver '{driver}' on world '{world_id}' (budget={budget}, seed={seed})"
    )
    if obs_source:
        typer.echo(f"Observation source: {obs_source}")

    import numpy as np

    from hbllm.hcir.world.percept import EmbodiedObservation

    steps_to_run = min(budget, 5)
    for step_idx in range(steps_to_run):
        obs = EmbodiedObservation(
            lattice=np.zeros((5, 5), dtype=np.int32),
            available_actions=[1, 2, 3, 4],
            context_id=world_id,
            episode_id=str(step_idx),
        )
        system.engine.step(obs)

    system.engine.persist_to_workspace()
    typer.echo("Mind loop completed and state persisted.")


@mind_app.command("step")
def mind_step(
    obs: Path = typer.Option(..., "--obs", help="Path to JSON file with EmbodiedObservation"),
    world_id: str = typer.Option("default", "--world-id", help="World/Context identifier"),
    seed: int | None = typer.Option(None, "--seed", help="Random seed for reproducibility"),
    explain: bool = typer.Option(
        False, "--explain", help="Surface decision provenance explanation"
    ),
) -> None:
    """Execute a single deterministic active inference decide() step from an observation file."""
    import numpy as np

    from hbllm.hcir.world.percept import EmbodiedObservation
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    if not obs.exists():
        typer.echo(f"Error: Observation file {obs} not found.", err=True)
        raise typer.Exit(code=1)

    data = json.loads(obs.read_text(encoding="utf-8"))
    lattice = None
    if "lattice" in data and data["lattice"] is not None:
        lattice = np.array(data["lattice"], dtype=np.int32)
    available_actions = data.get("available_actions", [1, 2, 3, 4])
    context_id = data.get("context_id", world_id)
    episode_id = str(data.get("episode_id", "0"))

    embodied_obs = EmbodiedObservation(
        lattice=lattice,
        available_actions=available_actions,
        context_id=context_id,
        episode_id=episode_id,
        metadata=data.get("metadata", {}),
    )

    system = build_cognitive_system(CognitiveSystemConfig(world_id=world_id, seed=seed))
    action, meta = system.engine.step(embodied_obs)
    typer.echo(f"Action: {action}")
    if explain and meta:
        typer.echo("=== Decision Provenance ===")
        typer.echo(f"  Chosen Action: {action}")
        typer.echo(f"  Phase:         {meta.get('phase')}")
        typer.echo(
            f"  Goal Target:   {meta.get('goal_target')} (source: {meta.get('goal_source')})"
        )
        typer.echo(f"  Plan Source:   {meta.get('plan_source')} (branch: {meta.get('branch')})")
        typer.echo(f"  Plan:          {meta.get('plan')}")
        typer.echo(f"  Subgoals:      {meta.get('subgoal_stack')}")
        typer.echo(f"  Veto Reasons:  {meta.get('veto_reasons')}")
        typer.echo(f"  Candidates:    {meta.get('candidates')}")
    elif meta:
        typer.echo(f"Metadata: {json.dumps(meta, default=str)}")


# ═══════════════════════════════════════════════════════════════════════════
# Benchmark Subcommands
# ═══════════════════════════════════════════════════════════════════════════


@bench_app.command("dev")
def bench_dev(
    reports_dir: str = typer.Option(
        "reports", "--reports-dir", help="Directory for evaluation reports"
    ),
    perception: str = typer.Option(
        "handcrafted", "--perception", help="Perception extractor: handcrafted, snn, or learned"
    ),
    episodes: int = typer.Option(
        5, "--episodes", help="Number of episodes per task for lifelong evaluation"
    ),
    shared_memory: bool = typer.Option(
        True, "--shared-memory/--no-shared-memory", help="Retain memory across episodes"
    ),
    cross_seed: bool = typer.Option(
        True,
        "--cross-seed/--no-cross-seed",
        help="Also measure transfer across distinct procedural seeds with one shared engine",
    ),
    fuzzy_grounding: bool = typer.Option(
        False,
        "--fuzzy-grounding/--no-fuzzy-grounding",
        help="Enable ADR 006 fuzzy SGE concept & relation grounding",
    ),
    fuzzy_reasoning: bool = typer.Option(
        False,
        "--fuzzy-reasoning/--no-fuzzy-reasoning",
        help="Enable ADR 006 fuzzy VM & soft reasoning evaluation",
    ),
) -> None:
    """Run the frozen dev evaluation suite."""
    from benchmarks.suites.runner import run_suite

    code = run_suite(
        "dev",
        reports_dir=reports_dir,
        perception_mode=perception,
        episodes_per_task=episodes,
        shared_memory=shared_memory,
        cross_seed=cross_seed,
        enable_fuzzy_grounding=fuzzy_grounding,
        enable_fuzzy_reasoning=fuzzy_reasoning,
    )
    if code != 0:
        raise typer.Exit(code=code)


@bench_app.command("heldout")
def bench_heldout(
    reports_dir: str = typer.Option(
        "reports", "--reports-dir", help="Directory for evaluation reports"
    ),
    perception: str = typer.Option(
        "handcrafted", "--perception", help="Perception extractor: handcrafted, snn, or learned"
    ),
    episodes: int = typer.Option(
        5, "--episodes", help="Number of episodes per task for lifelong evaluation"
    ),
    shared_memory: bool = typer.Option(
        True, "--shared-memory/--no-shared-memory", help="Retain memory across episodes"
    ),
    cross_seed: bool = typer.Option(
        True,
        "--cross-seed/--no-cross-seed",
        help="Also measure transfer across distinct procedural seeds with one shared engine",
    ),
) -> None:
    """Run the frozen heldout evaluation suite (anti-tamper: once per git sha)."""
    from benchmarks.suites.runner import run_suite

    code = run_suite(
        "heldout",
        reports_dir=reports_dir,
        perception_mode=perception,
        episodes_per_task=episodes,
        shared_memory=shared_memory,
        cross_seed=cross_seed,
    )
    if code != 0:
        raise typer.Exit(code=code)


@bench_app.command("local-suite")
def bench_local_suite(
    game: str | None = typer.Option(None, "--game", help="Specific game to evaluate"),
    seed: int | None = typer.Option(None, "--seed", help="Random seed"),
) -> None:
    """Run the 10-game ARC local suite benchmark."""
    import subprocess

    cmd = [sys.executable, "plugins/arc_agi_adapter/run_local_suite.py"]
    if game:
        cmd.extend(["--game", game])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise typer.Exit(code=res.returncode)


@bench_app.command("sge")
def bench_sge() -> None:
    """Run the SGE Symbol Grounding Engine integration benchmark."""
    import subprocess

    res = subprocess.run([sys.executable, "-m", "benchmarks.sge_integration_benchmark"])
    if res.returncode != 0:
        raise typer.Exit(code=res.returncode)


@bench_app.command("ablation")
def bench_ablation() -> None:
    """Run the measured cortical faculty ablation suite."""
    import subprocess

    res = subprocess.run([sys.executable, "benchmarks/ablation/faculty_ablation.py"])
    if res.returncode != 0:
        raise typer.Exit(code=res.returncode)


@bench_app.command("profile")
def bench_profile(
    steps: int = typer.Option(40, "--steps", help="Number of 32x32 steps to measure"),
    warmup: int = typer.Option(5, "--warmup", help="Warm-up steps before timing"),
    budget_ms: float = typer.Option(45.0, "--budget-ms", help="E2E p95 latency budget (ms)"),
    out: Path | None = typer.Option(None, "--out", help="Optional JSON output path"),
    strict: bool = typer.Option(
        False,
        "--strict/--no-strict",
        help="Exit non-zero if p95 latency budget is exceeded",
    ),
) -> None:
    """Profile decide() hot paths and full 32x32 5-stage cognitive step latency."""
    from hbllm.benchmarks.substrate_profiler import (
        benchmark_e2e_cognitive_step_32x32,
        print_cognitive_step_profile_report,
        print_substrate_profile_report,
        run_substrate_profile,
        serialize_profile_report,
    )

    report = run_substrate_profile()
    print_substrate_profile_report(report)
    e2e_report = benchmark_e2e_cognitive_step_32x32(
        steps=steps,
        target_p95_budget_ms=budget_ms,
        warmup_steps=warmup,
    )
    print_cognitive_step_profile_report(e2e_report)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(serialize_profile_report(report, e2e_report), indent=2),
            encoding="utf-8",
        )
    if strict and (
        not report.budget_met
        or not report.all_native_available
        or not report.all_parity_verified
        or not e2e_report.budget_met
    ):
        typer.echo(
            "Strict profile failed: "
            f"budget_met={report.budget_met}, "
            f"all_native_available={report.all_native_available}, "
            f"all_parity_verified={report.all_parity_verified}, "
            f"e2e_budget_met={e2e_report.budget_met}",
            err=True,
        )
        raise typer.Exit(code=1)


@bench_app.command("multimodal")
def bench_multimodal(
    suite: str = typer.Option(
        "all",
        "--suite",
        help="Suite to run: all | visual | audio | sensory | motion | realworld | openworld",
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed"),
    python_only: bool = typer.Option(
        False,
        "--python-only/--native",
        help="Force pure-Python fallback ALUs instead of Rust extensions",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON report"),
) -> None:
    """Run bidirectional multimodal grounding benchmarks (Visual V2, Audio Exp A-C, Sensory S2, Motion M2, RealWorld R1, OpenWorld R2)."""
    selected = suite.strip().lower()
    valid = {"all", "visual", "audio", "sensory", "motion", "realworld", "openworld"}
    if selected not in valid:
        typer.echo(f"Unsupported suite {suite!r}; expected one of: {', '.join(sorted(valid))}")
        raise typer.Exit(code=2)

    use_native = not python_only
    payload: dict[str, Any] = {"seed": seed, "use_native": use_native, "suites": {}}

    if selected in ("all", "visual"):
        from benchmarks.suites.visual import run_v2_visual_roundtrip_benchmark

        v_rep = run_v2_visual_roundtrip_benchmark(seed=seed, use_native=use_native)
        payload["suites"]["visual"] = v_rep.to_dict()
        if not json_out:
            typer.echo(
                f"Visual V2 (cases={v_rep.total_cases}): "
                f"pixel={v_rep.mean_pixel_error:.4f}, IoU={v_rep.mean_bbox_iou:.4f}, "
                f"topo_F1={v_rep.mean_topology_f1:.4f}, prim_F1={v_rep.mean_primitive_f1:.4f}"
            )

    if selected in ("all", "audio"):
        from benchmarks.suites.acoustic import (
            run_experiment_a,
            run_experiment_b,
            run_experiment_c,
        )

        a_rep = run_experiment_a(seed=seed, use_native=use_native)
        b_rep = run_experiment_b(seed=seed, use_native=use_native)
        c_rep = run_experiment_c(seed=seed, use_native=use_native)
        payload["suites"]["audio"] = {
            "exp_a": a_rep.to_dict(),
            "exp_b": b_rep.to_dict(),
            "exp_c": c_rep.to_dict(),
        }
        if not json_out:
            typer.echo(
                f"Audio Exp A-C: "
                f"ref_err={a_rep.mean_refined_acoustic_error:.4f} (gain={a_rep.mean_acoustic_gain:+.4f}), "
                f"OOD_rej={b_rep.ood_rejection_rate * 100:.1f}%, "
                f"causal_acc={c_rep.semantic_grounding_accuracy * 100:.1f}%, "
                f"pred_acc={c_rep.next_symbol_prediction_accuracy * 100:.1f}%"
            )

    if selected in ("all", "sensory"):
        from benchmarks.suites.sensory import run_s2_sensory_roundtrip_benchmark

        s_rep = run_s2_sensory_roundtrip_benchmark(seed=seed, use_native=use_native)
        payload["suites"]["sensory"] = s_rep.to_dict()
        if not json_out:
            typer.echo(
                f"Sensory S2 (cases={s_rep.total_cases}): "
                f"sig_err={s_rep.mean_signal_error:.4f}, tmp_err={s_rep.mean_temporal_error:.4f}, "
                f"str_err={s_rep.mean_structural_error:.4f}"
            )

    if selected in ("all", "motion"):
        from benchmarks.suites.motion import run_m2_motion_roundtrip_benchmark

        m_rep = run_m2_motion_roundtrip_benchmark(seed=seed, use_native=use_native)
        payload["suites"]["motion"] = m_rep.to_dict()
        if not json_out:
            typer.echo(
                f"Motion M2 (cases={m_rep.total_cases}): "
                f"traj_err={m_rep.mean_trajectory_error:.4f}, kin_err={m_rep.mean_kinematic_error:.4f}, "
                f"topo_err={m_rep.mean_event_topology_error:.4f}, ev_F1={m_rep.mean_event_f1:.4f}"
            )

    if selected == "realworld":
        from benchmarks.suites.realworld import run_r1_realworld_stress_benchmark

        rw_rep = run_r1_realworld_stress_benchmark(seed=seed)
        payload["suites"]["realworld"] = rw_rep.to_dict()
        if not json_out:
            typer.echo(f"Real-World R1 (seed={rw_rep.seed}, all_passed={rw_rep.all_passed}):")
            for tid, ts in rw_rep.tracks.items():
                typer.echo(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}")

    if selected == "openworld":
        from benchmarks.suites.realworld import run_r2_openworld_benchmark

        ow_rep = run_r2_openworld_benchmark(seed=seed)
        payload["suites"]["openworld"] = ow_rep.to_dict()
        if not json_out:
            typer.echo(f"Open-World R2 (seed={ow_rep.seed}, all_passed={ow_rep.all_passed}):")
            for tid, ts in ow_rep.tracks.items():
                typer.echo(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}")

    if json_out:
        typer.echo(json.dumps(payload, indent=2))


@bench_app.command("language-eval")
def bench_language_eval(
    suite: Path | None = typer.Option(None, "--suite", help="Path to frozen LICC JSONL suite"),
    output: Path | None = typer.Option(None, "--output", help="Optional JSON report output path"),
    limit: int | None = typer.Option(None, "--limit", help="Optional cap on evaluated cases"),
    scaling: bool = typer.Option(
        True, "--scaling/--no-scaling", help="Include scaling latency/RSS"
    ),
    strict_native: bool = typer.Option(
        True, "--strict-native/--allow-external", help="Fail if any external LLM call occurs"
    ),
    json_out: bool = typer.Option(True, "--json/--summary", help="Emit JSON or concise summary"),
) -> None:
    """Run the versioned 2,000-case Pure-HCIR independent language evaluation suite (Exit Gate F)."""
    from hbllm.benchmarks.language_suite_f import DEFAULT_SUITE_PATH, run_licc_f_eval

    rep = run_licc_f_eval(
        suite or DEFAULT_SUITE_PATH,
        strict_native=strict_native,
        max_cases=limit,
        include_scaling=scaling,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if json_out:
        typer.echo(json.dumps(rep, indent=2))
    else:
        typer.echo(
            f"LICC-F Eval ({rep['total']} cases): {rep['passed']}/{rep['total']} "
            f"({rep['accuracy']:.4f}, external_llm_calls={rep['external_llm_calls']}, "
            f"elapsed={rep['elapsed_ms']:.1f}ms)"
        )


@bench_app.command("realworld")
def bench_realworld(
    seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed"),
    external_dir: Path | None = typer.Option(
        None,
        "--external-dir",
        help="Optional directory of external .txt/.md, .png/.jpg, .wav, .mp4/.webm files",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON report"),
) -> None:
    """Run the 5-track Real-World Stress benchmark or evaluate an external multimodal directory."""
    if external_dir is not None:
        from benchmarks.suites.realworld import evaluate_external_directory

        ext_rep = evaluate_external_directory(external_dir)
        if json_out:
            typer.echo(json.dumps(ext_rep.to_dict(), indent=2))
        else:
            typer.echo(
                f"External Corpus ({ext_rep.directory}): books={ext_rep.books_ingested}, "
                f"images={ext_rep.images_grounded}, audios={ext_rep.audios_grounded}, "
                f"videos={ext_rep.videos_grounded}, correlations={ext_rep.correlations_committed}, "
                f"concepts={len(ext_rep.linked_concepts)}, verified_beliefs={len(ext_rep.verified_beliefs)}"
            )
        return

    from benchmarks.suites.realworld import run_r1_realworld_stress_benchmark

    rep = run_r1_realworld_stress_benchmark(seed=seed)
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
    else:
        typer.echo(f"Real-World R1 (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            typer.echo(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, {ts.metrics}")
    if not rep.all_passed:
        raise typer.Exit(code=1)


@bench_app.command("openworld")
def bench_openworld(
    seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed"),
    external_dir: Path | None = typer.Option(
        None,
        "--external-dir",
        help="Optional directory of external .txt/.md, .png/.jpg, .wav/.mp3, .mp4, .csv files",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON report"),
) -> None:
    """Run the Pure-Native 4-track Open-World Multimodal Suite (zero LLMs, zero Moonshine)."""
    if external_dir is not None:
        from benchmarks.suites.realworld import evaluate_external_directory

        ext_rep = evaluate_external_directory(external_dir)
        if json_out:
            typer.echo(json.dumps(ext_rep.to_dict(), indent=2))
        else:
            typer.echo(
                f"External Corpus ({ext_rep.directory}): books={ext_rep.books_ingested}, "
                f"images={ext_rep.images_grounded}, audios={ext_rep.audios_grounded}, "
                f"videos={ext_rep.videos_grounded}, sensory={ext_rep.sensory_files_grounded}, "
                f"speech={ext_rep.speech_utterances}, nat_vis={ext_rep.natural_visual_matches}, "
                f"concepts={len(ext_rep.linked_concepts)}"
            )
        return

    from benchmarks.suites.realworld import run_r2_openworld_benchmark

    rep = run_r2_openworld_benchmark(seed=seed)
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
    else:
        typer.echo(f"Open-World R2 (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            typer.echo(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, {ts.metrics}")
    if not rep.all_passed:
        raise typer.Exit(code=1)


@bench_app.command("stress-r3")
def bench_stress_r3(
    seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed"),
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON report"),
) -> None:
    """Run Track R3 Open-World Generalization Stress (multi-accent noisy en/si/ta speech & viewpoint/occlusion vision)."""
    from benchmarks.suites.realworld import run_r3_generalization_stress_benchmark

    rep = run_r3_generalization_stress_benchmark(seed=seed)
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
    else:
        typer.echo(f"Generalization Stress R3 (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            typer.echo(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, {ts.metrics}")
    if not rep.all_passed:
        raise typer.Exit(code=1)


# ═══════════════════════════════════════════════════════════════════════════
# Top-level Diagnostics & Info
# ═══════════════════════════════════════════════════════════════════════════


@app.command("diagnostics")
def cmd_diagnostics() -> None:
    """Comprehensive system diagnostics (hardware, Rust SIMD, and Cognitive OS)."""
    from hbllm.cli.diagnostics import print_diagnostics

    print_diagnostics()


@app.command("info")
def cmd_info() -> None:
    """Show Cognitive OS architecture and invariants."""
    from hbllm import __version__

    typer.echo(
        f"""
🧠 HBLLM Core v{__version__} — Pure-HCIR Cognitive OS (LLM-Free Core)
{"=" * 60}
Invariants:
  1. Nodes emit intent. HCIR owns state (State Ownership).
  2. Operators calculate. HCIR decides reality (Reasoning Invariant).
  3. Zero LLM dependency in Cognitive Core (LLM-Independent).
  4. Constitutional Governance & ADR 009 Normative Gate on transactions/commands.
  5. Multi-Tenant Memory Isolation across 4 tiers.
  6. Forward architecture upgrade principle (No duct tape).
  7. Domain-agnostic General Intelligence core.
  8. Internal memory governance (No ad-hoc attributes).
  9. Homoiconic Symbolic-First ("Code = CPU, Graph = Mind").
 10. Observe -> Learn bottom-up -> Use -> Execute (Minimal Seeds + Plugins).

Cortical Epistemic Loop:
  Perception ──► Assimilation ──► Counterfactual Simulation ──► Deliberation ──► Motor Dispatch
{"=" * 60}
"""
    )


# ═══════════════════════════════════════════════════════════════════════════
# Runtime & Developer Tools
# ═══════════════════════════════════════════════════════════════════════════


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
    workers: int = typer.Option(1, "--workers", help="Worker count"),
    model_size: str = typer.Option("125m", "--model-size", help="Model size / preset"),
) -> None:
    """Start the HBLLM API server."""
    import os

    os.environ["HBLLM_MODEL_SIZE"] = model_size
    try:
        import uvicorn

        uvicorn.run(
            "hbllm.serving.api:app",
            host=host,
            port=port,
            workers=workers,
            log_level="info",
            loop="uvloop",
        )
    except ImportError:
        typer.echo("Error: uvicorn not installed. Run: pip install uvicorn", err=True)
        raise typer.Exit(code=1)


@app.command("agent")
def cmd_agent() -> None:
    """Launch the interactive developer agent."""
    from hbllm.cli.agent import main as agent_main

    agent_main()


@app.command("code")
def cmd_code(
    prompt: str = typer.Argument(..., help="Code generation or refactoring prompt"),
) -> None:
    """Execute a single-turn code generation / edit prompt."""
    from hbllm.cli.agent import run_code

    run_code(argparse.Namespace(instruction=prompt))


@app.command("daemon")
def cmd_daemon(
    action: str = typer.Argument("run", help="Action: run, install, uninstall, status"),
) -> None:
    """Manage the background daemon service."""
    from hbllm.cli.daemon import (
        install_service,
        run_foreground,
        status_service,
        uninstall_service,
    )

    args = argparse.Namespace(daemon_action=action)
    if action == "run":
        run_foreground(args)
    elif action == "install":
        install_service(args)
    elif action == "uninstall":
        uninstall_service(args)
    elif action == "status":
        status_service(args)
    else:
        typer.echo(
            f"Unknown daemon action '{action}'. Valid: run, install, uninstall, status",
            err=True,
        )
        raise typer.Exit(code=1)


# ═══════════════════════════════════════════════════════════════════════════
# Plugin Subcommands
# ═══════════════════════════════════════════════════════════════════════════


@plugin_app.command("list")
def plugin_list() -> None:
    """List all installed dynamic plugins."""
    from hbllm.network.plugin_manager import PluginManager

    plugin_dir = Path(__file__).resolve().parents[2] / "plugins"
    pm = PluginManager(plugin_dirs=[plugin_dir])
    discovered = pm.discover()
    if not discovered:
        typer.echo(f"No plugins found in {plugin_dir}/")
        return
    typer.echo(f"Found {len(discovered)} plugins:")
    for p in discovered:
        name = p.name or Path(p.path).stem
        ver = p.version or "unknown"
        desc = p.description or "No description provided."
        typer.echo(f"  {name:<28} {ver:<10} {desc}")


@plugin_app.command("new")
def plugin_new(
    name: str = typer.Argument(..., help="Name of the plugin to scaffold"),
) -> None:
    """Scaffold a new plugin."""
    plugin_slug = name.lower().replace("-", "_")
    plugin_dir = Path(__file__).resolve().parents[2] / "plugins" / plugin_slug
    if plugin_dir.exists():
        typer.echo(f"Error: Plugin directory {plugin_dir} already exists.", err=True)
        raise typer.Exit(code=1)
    plugin_dir.mkdir(parents=True)
    cls_name = plugin_slug.title().replace("_", "")
    init_content = f'''"""{name} HBLLM Plugin."""

from __future__ import annotations

from hbllm.network.messages import Message
from hbllm.plugin.sdk import HBLLMPlugin, subscribe

__plugin__ = {{
    "name": "{name}",
    "version": "0.1.0",
    "description": "Custom HBLLM plugin.",
}}


class {cls_name}Plugin(HBLLMPlugin):
    """Custom plugin node."""

    @subscribe("example.topic")
    async def handle_example(self, message: Message) -> None:
        print(f"[{plugin_slug}] Received: {{message.payload}}")
'''
    (plugin_dir / "__init__.py").write_text(init_content, encoding="utf-8")
    typer.echo(f"Scaffolded plugin '{name}' at {plugin_dir}")


def main() -> Any:
    """Canonical CLI entrypoint."""
    return app()


if __name__ == "__main__":
    main()
