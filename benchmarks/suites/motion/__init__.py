"""Motion and video grounding scientific benchmark suites (strictly outside hbllm core)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "MotionBenchmarkCaseResult",
    "MotionBenchmarkReport",
    "run_m2_motion_roundtrip_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from benchmarks.suites.motion import exp_m2_motion_roundtrip

        return getattr(exp_m2_motion_roundtrip, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
