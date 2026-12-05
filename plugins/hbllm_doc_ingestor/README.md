# HBLLM Book & Web Document Ingestor (`plugins/hbllm_doc_ingestor`)

Deterministic, **0-LLM CPU plugin** for ingesting textbooks, manuals, and curated web articles (`.md`, `.txt`, `.html`, `.epub`, `.pdf`, plus SSRF-guarded public `https://` URLs) into HBLLM's Pure-HCIR out-of-core memory (`ISpanStore` + disk-backed `HybridSpanIndex` + `ReadingCurriculumIngestor`).

## Usage

### Local Textbooks & Directories
```bash
python -m plugins.hbllm_doc_ingestor \
  --path ./books/physics_textbook.epub \
  --path ./notes/ \
  --world-id physics \
  --memory-dir ~/.hbllm/worlds/physics
```

### Curated Web Articles (SSRF-Guarded + Main-Content Extracted)
```bash
python -m plugins.hbllm_doc_ingestor \
  --url https://en.wikipedia.org/wiki/Photosynthesis \
  --world-id biology
```

### Epistemic Safety (ADR 009)
- Factual books (`--epistemic-modality factual`, default) commit grounded `ConceptNode` / `BeliefNode` knowledge with full span provenance.
- Fictional books (`--epistemic-modality fictional`) index searchable spans cleanly without committing real-world beliefs or executable skills.

