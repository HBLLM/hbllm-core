# HBLLM — IIEC Comparative Evaluation Report (`d717759b`)

- **Candidate Implementation SHA:** `d717759b` (`git_dirty=false`)
- **Previous Comparison SHAs:** `d7b04617` (R11–R16 initial) and `376e3f65` (expanded 127-case baseline)
- **External LLM Comparators (`M1`/`M2`):** Not authorized / not run (`llm_parity_claimed: false`).

## Controlled Comparisons (Identical Populations)
| Population | Baseline → Candidate | Paired N | `diff_mean` | `CI95` | Discordant | McNemar `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dev127` | `d7b04617` → `d717759b` | 127 | `0.0` | `[0.0, 0.0]` | `0 / 0` | `1.0` |
| `dev127` | `376e3f65` → `d717759b` | 127 | `0.0` | `[0.0, 0.0]` | `0 / 0` | `1.0` |
| `r11_r16` | `d7b04617` → `d717759b` | 17 | `0.0` | `[0.0, 0.0]` | `0 / 0` | `1.0` |
| `legacy19` | `d7b04617` → `d717759b` | 19 | `0.0` | `[0.0, 0.0]` | `0 / 0` | `1.0` |

## Per-Arm Results at `d717759b`
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | 14/17 | 14/17 | 12/17 | 12/17 | **0** | 0 |

## Adaptive Learning & Cold-Reloaded Skill Transfer
- **E2E production dialogue + cold SQLite restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3`), `adaptive_minus_frozen=+1.0`.
- **Component `LibraryLearner` snapshot transfer:** `promoted_skill_count=3`, `executable_bytecode_skill_count=3`, `reloaded_durable_trace_count=6`, `reloaded_skill_snapshot_count=3`, `parameter_vars=['?target_0']`, `transferred_capabilities=['motor.navigate', 'motor.interact']`, `novel_transfer_target='unseen_valve_999'`, **`skill_transfer_verified=true`**, `bwt=0.0`, `sample_to_mastery=6`.
