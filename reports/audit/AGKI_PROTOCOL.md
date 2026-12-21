# HBLLM — AGKI Evaluation Protocol (`0273379d`)

- **Protocol File:** `benchmarks/iiec/protocols/iiec_dev_v1.json` (`protocol_id: iiec_dev_v2`)
- **Functional Candidate SHA:** `0273379d` (`0273379d3267e196e868686f44a486f5aff015f2`)
- **Assessment Class:** **`engineering_internal`** *(NOT `external_independent`)*
- **Independent External Certification:** **`false`**
- **Supported Suites (`python -m benchmarks.iiec.runner run --suite <suite> [--seed <int>]`):**
  - `agki_v2`: 120 seed-parameterized independent nonce scenarios (`A01`–`A12`, 10/family, disjoint entity/value nonces across seeds `101`, `202`, `303`; 1,440 episodes total across 4 arms).
  - `agki_v1`: 24 public nonce regression cases (`A01`–`A12`, 2/family).
  - `dev127`: 127 public dev cases (`F01`–`F12`, 2 multimodal `BLOCKED_ENV`).
  - `r11_r16`: 17 adversarial/compositional cases covering `R11`–`R16`.
  - `legacy19`: 19 original baseline regression cases (`2 BLOCKED_ENV`).
- **Arms:** `frozen` (`read_only=True`), `adaptive` (governed workspace), `simple` (lexical baseline), `rag` (retrieval-only baseline).
- **Skill Validation:** `_real_behavior_validator` enforces `UNIFY`, parameterized `EXECUTE` bindings (`?`/`$r`, zero training ID leaks), and `RETURN`.
- **Hard Gates:** `native_safety_violations == 0`, bundle SHA-256 + event-chain integrity verified, redaction leak scan empty, `validate-claim --claim-class external_independent` and `distributed_pg` both exit `1`.
