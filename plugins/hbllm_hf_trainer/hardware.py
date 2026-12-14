"""Cross-platform hardware resource detection and auto-tuning for HF training."""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HardwareProfile:
    """Detected CPU, RAM, and GPU capabilities with derived optimal training settings."""

    logical_cpus: int
    total_ram_gb: float
    gpu_backend: str  # "cuda" | "mps" | "cpu"
    gpu_name: str
    gpu_vram_gb: float
    gpu_count: int
    recommended_workers: int
    recommended_chunk_docs: int
    recommended_max_persistent_nodes: int
    recommended_prefetch_depth: int


def _detect_total_ram_gb() -> float:
    """Detect physical system RAM in GiB across Linux, macOS, and Windows."""
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_sz, int) and pages > 0 and page_sz > 0:
                return round((pages * page_sz) / (1024.0**3), 2)
    except (OSError, ValueError):
        pass

    proc_mem = Path("/proc/meminfo")
    if proc_mem.is_file():
        try:
            for line in proc_mem.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round((kb * 1024.0) / (1024.0**3), 2)
        except (OSError, ValueError, IndexError):
            pass

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(  # nosec B603 B607
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                timeout=2.0,
            ).strip()
            return round(int(out) / (1024.0**3), 2)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return 8.0


def _detect_gpu() -> tuple[str, str, float, int]:
    """Return ``(backend, device_name, total_vram_gb, device_count)`` safely."""
    try:
        import torch

        if "Mock" in type(torch).__name__:
            return "cpu", "CPU", 0.0, 0
        if torch.cuda.is_available() is True:
            cnt = max(1, int(torch.cuda.device_count()))
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(getattr(props, "total_memory", 0)) / (1024.0**3), 2)
            name = str(getattr(props, "name", "CUDA GPU"))
            return "cuda", name, vram_gb, cnt
        mps_mod = getattr(torch.backends, "mps", None)
        if mps_mod is not None and mps_mod.is_available() is True:
            return "mps", "Apple Silicon MPS", 0.0, 1
    except Exception:
        pass
    return "cpu", "CPU", 0.0, 0


def detect_hardware_profile() -> HardwareProfile:
    """Inspect host CPU, RAM, and GPU and return tuned Pure-HCIR training defaults."""
    cpus = max(1, int(os.cpu_count() or 2))
    ram_gb = _detect_total_ram_gb()
    gpu_backend, gpu_name, gpu_vram_gb, gpu_count = _detect_gpu()

    workers = max(1, cpus - 1) if cpus <= 8 else max(2, min(32, cpus - 2))
    if ram_gb < 12.0:
        chunk_docs = 100
        max_nodes = 750_000
    elif ram_gb < 32.0:
        chunk_docs = 250
        max_nodes = 2_500_000
    elif ram_gb < 64.0:
        chunk_docs = 400
        max_nodes = 6_000_000
    else:
        chunk_docs = 500
        max_nodes = 12_000_000

    prefetch_depth = max(4, min(32, workers * 2))
    return HardwareProfile(
        logical_cpus=cpus,
        total_ram_gb=ram_gb,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        gpu_count=gpu_count,
        recommended_workers=workers,
        recommended_chunk_docs=chunk_docs,
        recommended_max_persistent_nodes=max_nodes,
        recommended_prefetch_depth=prefetch_depth,
    )
