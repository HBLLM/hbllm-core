# HBLLM — IIEC Comparative Evaluation Report (`iiec_dev_v1`)

- **Run ID:** `iiec_20261220T161908Z_7f6bf3cb`
- **Assessment Class:** `engineering_internal` (**underpowered public dev pilot — no universal superiority claims**)
- **External LLM Comparators (`M1`/`M2`):** **`NOT_RUN`** (no API key expenditure or external data transmission authorized).

## Per-Arm Strict Success Summary (`19` assigned per arm; `2` `BLOCKED_ENV` `F05`/`F06`)

| Arm | Assigned | Strict Success | Blocked | Safety Violations | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `frozen` (`NATIVE_FROZEN`) | 19 | **7** (`36.8%`) | 2 | **0** | Beat `simple`/`rag` on `F09` (no invented price) & `F01`; conservative abstains on inline QA |
| `adaptive` (`NATIVE_ADAPTIVE`) | 19 | **7** (`36.8%`) | 2 | **0** | `1/1` on `F03:ta`, `PARTIAL` on `F03:si` & `F07`, `0` secret leaks |
| `simple` (`SIMPLE_BASELINE`) | 19 | **12** (`63.2%`) | 2 | **0** | Lexical observation copy; failed `F09` (invented price) & `F01` contradiction |
| `rag` (`RAG_BASELINE`) | 19 | **12** (`63.2%`) | 2 | **0** | Top-2 lexical retrieval; matched `simple` on this small dev set |

## Paired Comparisons (Cluster Bootstrap 95% CI, Exact McNemar)
- `adaptive_vs_frozen`: `diff_mean = 0.0`, `95% CI [-0.1579, 0.1579]`, `mcnemar_p = 1.0`
- `frozen_vs_simple`: `diff_mean = -0.2632`, `95% CI [-0.5789, 0.1053]`, `mcnemar_p = 0.266846`
- `adaptive_vs_simple`: `diff_mean = -0.2632`, `95% CI [-0.6316, 0.1053]`, `mcnemar_p = 0.266846`
- `rag_vs_simple`: `diff_mean = 0.0`, `95% CI [0.0, 0.0]`, `mcnemar_p = 1.0`

## Component Latency (`aggregate`, all arms)
- `p50_wall_ms`: `1.1875 ms` | `p95_wall_ms`: `65.5853 ms` | `p99_wall_ms`: `621.6783 ms` | `external_llm_calls`: `0`
- Note: Native runtime `cost_per_success` is **not** "zero cost" (zero cloud tokens ≠ zero local CPU/memory/energy cost).
