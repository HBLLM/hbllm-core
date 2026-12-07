"""Acoustic perception scientific experiment suites (strictly outside hbllm core)."""

from __future__ import annotations

from benchmarks.suites.acoustic.exp_a_reconstruction import (
    ExperimentACase,
    ExperimentACaseResult,
    ExperimentAReport,
    build_experiment_a_cases,
    run_experiment_a,
)
from benchmarks.suites.acoustic.exp_b_generalization import (
    ExperimentBReport,
    RepresentationAblationResult,
    run_experiment_b,
)
from benchmarks.suites.acoustic.exp_c_semantic_grounding import (
    ExperimentCReport,
    run_experiment_c,
)

__all__ = [
    "ExperimentACase",
    "ExperimentACaseResult",
    "ExperimentAReport",
    "ExperimentBReport",
    "ExperimentCReport",
    "RepresentationAblationResult",
    "build_experiment_a_cases",
    "run_experiment_a",
    "run_experiment_b",
    "run_experiment_c",
]
