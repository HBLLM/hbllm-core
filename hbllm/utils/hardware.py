"""
Hardware Detection Utilities.

Provides a single, canonical source of truth for hardware capability detection.
Used by the pipeline, brain factory, and router to adjust behavior for
CPU-only vs GPU-accelerated environments.
"""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def is_slow_cpu() -> bool:
    """Detect whether host hardware is resource-constrained (CPU-only low core count).

    Pure-HCIR requires zero PyTorch/GPU runtime; returns ``True`` when fewer than
    2 logical CPU cores are exposed (e.g., edge/container single-core environments).
    """
    return (os.cpu_count() or 1) < 2
