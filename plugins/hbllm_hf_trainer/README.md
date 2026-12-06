# HBLLM Hugging Face Pure-HCIR Trainer Plugin

Streams curated Hugging Face datasets into HBLLM's Pure-HCIR out-of-core memory (`ISpanStore` + `HybridSpanIndex` + `TieredWorkspace.persistent` + `LexicalOntologyStore`) with zero LLM weights, zero LoRA adapters, and zero GPU pretraining.

## Requirements

Install Hugging Face `datasets` alongside HBLLM:

```bash
pip install datasets
```

## Examples

### 1. Run the Curated Best Multi-Dataset Curriculum
Streams balanced slices from `openstax_books`, `cosmopedia_openstax`, `wikipedia_simple`, `fineweb_edu` (`int_score >= 4`), `sciq`, `gsm8k`, and `hendrycks_math`:
```bash
python -m plugins.hbllm_hf_trainer --list-presets
python -m plugins.hbllm_hf_trainer \
  --curriculum best \
  --max-docs 150 \
  --world-id hf_curriculum \
  --memory-dir ~/.hbllm/worlds/hf_curriculum
```

### 2. Full-Scale Multi-Worker Resumable Training (`--curriculum full`)
Auto-tunes CPU workers, chunk size, RAM node guardrail, SQLite `FTS5` + batched transactions, and CUDA/MPS batched dense vector indexing (`--dense-mode auto`) across all textbooks, science/biomedical QA, math (GSM8K, all 7 Hendrycks MATH topics, OpenR1-Math), Cosmopedia, Wikipedia (Simple & English `6.4M`), and FineWeb-Edu (`9.67M`):
```bash
python -m plugins.hbllm_hf_trainer \
  --curriculum full \
  --memory-dir data/hf_trained_brain
```
Interrupt anytime (`SIGINT`/`SIGTERM`) and re-run the same command to resume from the exact checkpoint offset.

### 3. Stream a Named Preset (`openstax_books`, `fineweb_edu`, `wikipedia_simple`, `sciq`, etc.)
```bash
python -m plugins.hbllm_hf_trainer \
  --preset fineweb_edu \
  --max-docs 5000 \
  --max-propositions 25000 \
  --world-id fineweb_edu
```

### 3. Stream Wikipedia (`wikimedia/wikipedia`) into PostgreSQL
```bash
python -m plugins.hbllm_hf_trainer \
  --dataset wikimedia/wikipedia \
  --subset 20231101.en \
  --max-docs 10000 \
  --world-id wiki_en \
  --postgres-dsn "postgresql://hbllm:secret@localhost:5432/hbllm"
```

