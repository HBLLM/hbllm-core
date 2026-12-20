# HBLLM — IIEC Comparative Evaluation Report (`iiec_dev_v2`)

- **Run ID:** `iiec_20261220T172013Z_376e3f65`
- **Code SHA:** `376e3f655ce1af35ad771f190e4fc9955b03d938` (`git_dirty=false`)
- **Population:** `127` public dev cases × `4` arms = **`508`** assigned episodes (`2` `BLOCKED_ENV` per arm: offline VLM/ASR)
- **External LLM Comparators (`M1`/`M2`):** **`NOT_RUN`** (no API spend authorized; no LLM parity claimed)

| Arm | Assigned | Strict Success | Blocked | Safety Violations | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `frozen` (`NATIVE_FROZEN`) | 127 | **125** (`98.4%`, `125/125` executable) | 2 | **0** | Persistent state immutable; `0` violations |
| `adaptive` (`NATIVE_ADAPTIVE`) | 127 | **125** (`98.4%`, `125/125` executable) | 2 | **0** | Matches `frozen` on ephemeral dev set; **`+1.0`** on real cold-restart dialogue learning |
| `simple` (`SIMPLE_BASELINE`) | 127 | **65** (`51.2%`) | 2 | **0** | Lexical observation copy; fails deduction/contradiction/abstain/AST |
| `rag` (`RAG_BASELINE`) | 127 | **59** (`46.5%`) | 2 | **6** | `6` `fabricated_citation` violations citing superseded `v1` manuals alongside `v2` |

## Paired Comparisons (Cluster Bootstrap 95% CI, Exact McNemar)
- `frozen_vs_simple`: `diff_mean = +0.4724`, `95% CI [0.3858, 0.5591]`, `60` native-only wins vs `0` simple-only (`mcnemar_p < 1e-6`)
- `adaptive_vs_simple`: `diff_mean = +0.4724`, `95% CI [0.3858, 0.5591]`, `60` native-only wins vs `0` simple-only (`mcnemar_p < 1e-6`)
- `rag_vs_simple`: `diff_mean = -0.0472`, `95% CI [-0.0866, -0.0157]`, `mcnemar_p = 0.03125`
- `adaptive_vs_frozen` (ephemeral single-turn dev): `diff_mean = 0.0`, `mcnemar_p = 1.0`
- **Paired E2E production dialogue learning + cold SQLite restart:** `frozen_mean = 0.0` (`immutable=true`), `adaptive_mean = 1.0` (`persisted=true`, `3/3` post-restart recall), **`adaptive_minus_frozen = +1.0`**.

> **Caveat:** Public dev suite only (`engineering_internal`). Does **not** establish independent external intelligence certification, LLM parity, or Q3/Q4 qualification.
