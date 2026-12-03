"""Pure-HCIR Hugging Face dataset streaming ingestion plugin (no LoRA / no LLMs)."""

from __future__ import annotations

from plugins.hbllm_hf_trainer.trainer import (
    HFDatasetConfig,
    HFHCIRTrainer,
    HFTrainingStats,
    main,
    run_hf_training,
)

__all__ = [
    "HFDatasetConfig",
    "HFHCIRTrainer",
    "HFTrainingStats",
    "main",
    "run_hf_training",
]
