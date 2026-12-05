"""Pure-HCIR Hugging Face dataset streaming ingestion plugin (no LoRA / no LLMs)."""

from __future__ import annotations

from plugins.hbllm_hf_trainer.presets import (
    DEFAULT_CURRICULUM_PRESETS,
    HF_DATASET_PRESETS,
    HFDatasetPreset,
)
from plugins.hbllm_hf_trainer.trainer import (
    HFCurriculumReport,
    HFDatasetConfig,
    HFHCIRTrainer,
    HFTrainingStats,
    config_from_preset,
    main,
    run_best_curriculum,
    run_hf_training,
)

__all__ = [
    "DEFAULT_CURRICULUM_PRESETS",
    "HF_DATASET_PRESETS",
    "HFCurriculumReport",
    "HFDatasetConfig",
    "HFDatasetPreset",
    "HFHCIRTrainer",
    "HFTrainingStats",
    "config_from_preset",
    "main",
    "run_best_curriculum",
    "run_hf_training",
]
