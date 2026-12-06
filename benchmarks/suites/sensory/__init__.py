"""Sensory grounding scientific benchmark suites (strictly outside hbllm core)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SensoryBenchmarkCaseResult",
    "SensoryBenchmarkReport",
    "run_s2_sensory_roundtrip_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from benchmarks.suites.sensory import exp_s2_roundtrip

        return getattr(exp_s2_roundtrip, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
