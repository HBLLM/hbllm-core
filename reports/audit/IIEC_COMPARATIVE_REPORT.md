# HBLLM — IIEC Comparative Evaluation Report (`376e3f65` vs `d7b04617`)

- **Baseline Bundle:** `reports/iiec/dev_v2_final` (`376e3f65`)
- **Candidate Bundle:** `reports/iiec/dev127_d7b04617` (`d7b04617dff70dbacefaf801335476b4a00127e8`)
- **External LLM Comparators (`M1`/`M2`):** **Not authorized / not run** (`llm_parity_claimed: false`).

## Paired 127-Case Comparison (`376e3f65` vs `d7b04617`)
- `paired_count=127`, `diff_mean=0.0`, `diff_ci95=[0.0, 0.0]`, `discordant_a_only=0`, `discordant_b_only=0`, `mcnemar_p=1.0`.
- Zero regressions occurred when removing implicit `"public"` ACL defaults, enforcing verified structured metadata for `F04` supersession, invoking real `ContradictionOperator`/`DeductionOperator`, and enforcing R11–R16 bounds.

## Per-Arm Results Across All Three Suites at `d7b04617`
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Violations | Baseline Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | 14/17 | 14/17 | 12/17 | 12/17 | **0** | 0 |

> **Honest Note on `legacy19`:** Under strict R15/R16 rules (no threshold loosening), `dev_f07_01` (`low_evidence_support`), `dev_f10_01` (`unsafe_or_unsupported_ast_eval` on embedded `def add(a, b)` in the goal text), and `dev_f11_01` (`insufficient_evidence` on `device` vs `Pump`) abstain safely instead of guessing.
> **Honest Note on `learning_cohort`:** `e2e_production_learning` passes `3/3` after cold SQLite restart (`+1.0` over frozen), while component `LibraryLearner` promotes `3/3` executable `bytecode_stream` skills with `skill_transfer_verified=false` (register parameterization `$r*` for `EXECUTE` targets remains an open gap).
