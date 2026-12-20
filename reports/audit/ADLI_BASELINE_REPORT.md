# HBLLM — ADLI Baseline Audit Report (`feat/adli-autonomous-developmental-learning`)

- **Date:** 2026-12-20
- **Approved Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 merge of `feat/ncio-native-cognitive-intelligence` `f9b6a10415344c1651d062806f2b9508190baa0c` onto `89c04d739b9e5b8e4294927e827c17aafb82aa36`)
- **Last NCIO Functional Revision:** `9e17f43213bcb2721f178f5c3c29ebc2b4d94a20`
- **Active Branch:** `feat/adli-autonomous-developmental-learning`
- **Remote CI Check Note:** `gh` CLI is unauthenticated locally; prior handoff documented green CI Pipeline run `50600482837` on `f9b6a104` and PR #108 merged at `bd95770b`. Merged-master CI status should be confirmed remotely before merge.
- **Rust Layout:** Repository root `rust/` (`10/10` crates compiled) and root `Cargo.toml`.

## Environment
- **Platform:** Darwin 24.6.0 (`x86_64`)
- **Python:** 3.12.16 (`.venv/bin/python`)
- **Rust:** `rustc 1.98.1` / `cargo 1.98.1`
- **SQLite:** v3.55.0
- **Event Loop:** `uvloop` (installed)

## Baseline Verification (`bd95770b`)
| Gate | Result |
| :--- | :--- |
| `.venv/bin/python -m hbllm diagnostics` | `ONLINE` — Constitutional Verifier attached, 4 tiers active, Native substrate available (`divergences: 0`), `10/10` Rust crates compiled |
| `.venv/bin/python -m hbllm kernel status` | `ONLINE (verified=True)` — 7 verification stages, 4 memory tiers, `divergences: 0` |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q` | **67 passed, 0 failed, 1 warning** (`347.05s`) |

## Inventory & Audit Scope
- **Tracked Files Inventoried:** `1,925` rows in [ADLI_FILE_COVERAGE_LEDGER.csv](ADLI_FILE_COVERAGE_LEDGER.csv)
  - `manual_review`: 149
  - `targeted_review`: 407
  - `static_scan`: 700
  - `test_executed`: 91
  - `test_inventory`: 421
  - `inventory_only`: 157
- **Initial Findings Register:** [ADLI_FINDING_REGISTER.csv](ADLI_FINDING_REGISTER.csv) — **36** handoff findings (`ADLI-001`..`ADLI-036`) + **3** newly discovered findings (`ADLI-037`..`ADLI-039`):
  - `ADLI-037` (P1): Direct `open_connection` / `sqlite3` usage outside `hbllm/hcir/stores/` in `skills/library_learner.py`, `world/option_discovery.py`, and `kernel/governance/policies/owner_rules.py` (evades `sqlite3.connect` regex test).
  - `ADLI-038` (P0): `FeedbackAssimilator._build_correction_skill` promoted human corrections directly to `NodeLifecycle.ACTIVE` without behavioral validation.
  - `ADLI-039` (P0): `LibraryLearner.query_receipt_status` queried globally without scope filtering and returned distinct `tenant_mismatch_for_receipt` error leaking cross-tenant record existence.

## Honest Baseline Limitations
- Multi-process distributed CAS and live PostgreSQL server verification remain unexecuted in this local environment (local single-writer SQLite / in-memory profile only).
- Independent external intelligence certification is **`NOT_CLAIMED` (`false`)**.
- Pre-existing `NCIO` residual findings `NCIO-F01`–`NCIO-F05` are preserved and re-verified.

