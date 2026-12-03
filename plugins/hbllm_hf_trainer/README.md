# HBLLM Hugging Face Pure-HCIR Trainer Plugin

Streams curated Hugging Face datasets into HBLLM's Pure-HCIR out-of-core memory (`ISpanStore` + `HybridSpanIndex` + `TieredWorkspace.persistent` + `LexicalOntologyStore`) with zero LLM weights, zero LoRA adapters, and zero GPU pretraining.

## Requirements

Install Hugging Face `datasets` alongside HBLLM:

```bash
pip install datasets
```

## Examples

### 1. Stream Educational Subsets (`HuggingFaceFW/fineweb-edu`)
```bash
python -m plugins.hbllm_hf_trainer \
  --dataset HuggingFaceFW/fineweb-edu \
  --subset sample-10BT \
  --min-score-field int_score \
  --min-score 4 \
  --max-docs 5000 \
  --max-propositions 25000 \
  --world-id fineweb_edu
```

### 2. Stream Synthetic Textbooks (`HuggingFaceTB/cosmopedia`)
```bash
python -m plugins.hbllm_hf_trainer \
  --dataset HuggingFaceTB/cosmopedia \
  --subset stanford \
  --max-docs 5000 \
  --world-id cosmopedia_knowledge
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

