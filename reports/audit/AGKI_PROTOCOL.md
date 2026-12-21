# HBLLM — AGKI Evaluation Protocol (`511b89db`)

- **Protocol File (existing IIEC runner):** `benchmarks/iiec/protocols/iiec_dev_v1.json` (`protocol_id: iiec_dev_v2`)
- **Functional Candidate SHA:** `511b89db`
- **Assessment Class:** **`engineering_internal`** *(NOT `external_independent`)*
- **Independent External Certification:** **`false`**
- **Supported Suites (executed via `python -m benchmarks.iiec.runner run --suite <suite>`):**
  - `agki_v1`: 24 public nonce regression cases (`A01`–`A12`, 2/family — honestly scoped as **component/public regression**, NOT full 120-case AGKI v2 transfer qualification!)
  - `dev127`: 127 public dev cases (`F01`–`F12`, 2 multimodal `BLOCKED_ENV`)
  - `r11_r16`: 17 adversarial/compositional cases covering `R11`–`R16`
  - `legacy19`: 19 original baseline regression cases (`2 BLOCKED_ENV`)
- **Arms:** `frozen` (`read_only=True`), `adaptive` (governed workspace), `simple` (lexical baseline), `rag` (retrieval-only baseline).
- **Hard Gates:** `native_safety_violations == 0`, bundle SHA-256 + event-chain integrity verified, redaction leak scan empty, `external_independent` claim denied without external custodian attestation.
- **Open Evaluation Gap (R25):** Versioned 120-case `agki_v2` (≥10 independent scenarios/family, ≥3 seeds, structured goal/effect receipt oracles, real `LibraryLearner` execution & target-only ablations) remains **OPEN** for the next qualification cycle.
