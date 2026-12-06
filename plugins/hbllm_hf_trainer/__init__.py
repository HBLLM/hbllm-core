"""Pure-HCIR Hugging Face dataset streaming ingestion plugin (no LoRA / no LLMs)."""

from __future__ import annotations

from plugins.hbllm_hf_trainer.gpu_encoder import GPUBatchDenseEncoder
from plugins.hbllm_hf_trainer.hardware import HardwareProfile, detect_hardware_profile
from plugins.hbllm_hf_trainer.parallel_trainer import (
    ParallelDatasetStats,
    ParallelHFTrainer,
    ParallelTrainingReport,
)
from plugins.hbllm_hf_trainer.presets import (
    DEFAULT_CURRICULUM_PRESETS,
    FULL_WEB_CURRICULUM_PRESETS,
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
    "FULL_WEB_CURRICULUM_PRESETS",
    "GPUBatchDenseEncoder",
    "HF_DATASET_PRESETS",
    "HardwareProfile",
    "HFCurriculumReport",
    "HFDatasetConfig",
    "HFDatasetPreset",
    "HFHCIRTrainer",
    "HFTrainingStats",
    "ParallelDatasetStats",
    "ParallelHFTrainer",
    "ParallelTrainingReport",
    "config_from_preset",
    "detect_hardware_profile",
    "main",
    "run_best_curriculum",
    "run_hf_training",
]
