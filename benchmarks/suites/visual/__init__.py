"""Visual grounding scientific benchmark suites (strictly outside hbllm core)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "VisualBenchmarkCaseResult",
    "VisualBenchmarkReport",
    "run_v2_visual_roundtrip_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from benchmarks.suites.visual import exp_v2_roundtrip

        return getattr(exp_v2_roundtrip, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
