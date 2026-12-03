"""Modular FastAPI routers mounted by ``hbllm.serving.api``."""

from __future__ import annotations

from hbllm.serving.routers.audio_router import router as audio_router
from hbllm.serving.routers.device_router import router as device_router
from hbllm.serving.routers.large_io_router import router as large_io_router

__all__ = ["audio_router", "device_router", "large_io_router"]
