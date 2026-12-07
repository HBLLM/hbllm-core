"""Real-World Stress & Open-World Multimodal Benchmark Suite (Tracks R1-R3)."""

from __future__ import annotations

from benchmarks.suites.realworld.exp_r1_realworld_stress import (
    ExternalCorpusReport,
    RealWorldBenchmarkReport,
    RealWorldTrackSummary,
    evaluate_external_directory,
    run_r1_realworld_stress_benchmark,
)
from benchmarks.suites.realworld.exp_r2_openworld_multimodal import (
    OpenWorldBenchmarkReport,
    run_r2_openworld_benchmark,
)
from benchmarks.suites.realworld.exp_r3_generalization_stress import (
    GeneralizationStressReport,
    run_r3_generalization_stress_benchmark,
)

__all__ = [
    "ExternalCorpusReport",
    "GeneralizationStressReport",
    "OpenWorldBenchmarkReport",
    "RealWorldBenchmarkReport",
    "RealWorldTrackSummary",
    "evaluate_external_directory",
    "run_r1_realworld_stress_benchmark",
    "run_r2_openworld_benchmark",
    "run_r3_generalization_stress_benchmark",
]
