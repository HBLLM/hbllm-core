# NCIO Release Readiness Report (`feat/ncio-native-cognitive-intelligence`)

**Status:** **VERIFIED** (40/40 findings `VERIFIED_FIXED`).

## Verified Health & Latency Gates
- **`AGENTS.md` rule size:** `22,379 bytes` (`< 24 KB`).
- **`python -m hbllm diagnostics`:** Kernel Services `online`, Constitutional Verifier `attached`, Transaction Governance `verified`, `4` memory tiers active, Native Substrate `available (divergences: 0)`, `10/10` Rust crates compiled.
- **`python -m hbllm kernel status`:** `ONLINE (verified=True)`, `7` verification stages active, `divergences: 0`.
- **`python -m hbllm bench profile --strict`:** **PASSED**
  - Empirical Decisional Cycle: `p50=0.153 ms`, `p95=0.211 ms` (`<= 10.0 ms`, 4/4 parity `MATCH`).
  - End-to-End `32x32` Cognitive Cycle (`steps=40`): Wall `p50=6.06 ms`, `p95=13.88 ms`, `max=22.62 ms` (`<= 45.0 ms`); CPU `p50=4.75 ms`, `p95=10.38 ms`, `max=11.55 ms`.

## Verified Benchmark Evidence
- **`hbllm bench dev --fuzzy-grounding --fuzzy-reasoning`** (`1a6ba666`, zero regression vs `89c04d73`):
  - Zero-shot (`n=80`): `generality=0.7130`, `solve_rate=0.9375` (`75/80`, 95% CI `[0.8619, 0.973]`), `deaths=5` (`exploration=0`).
  - Cross-seed transfer (`n=76`): `transfer_solve_rate=1.0000` (95% CI `[0.9519, 1.0]`), `skills=468`.
  - Replay (5 eps): `generality=0.8197` (`5/5` on all 4 tasks); latency `p50=11.19 ms`, `p95=43.15 ms`.
- **Frozen Disjoint NCIO Corpus (`benchmarks/ncio/eval_ncio_corpus.py`, `disjoint_verified=true`):**
  - `dev_500.jsonl`: **500/500** (`1.0000`, Wilson 95% CI `[0.9924, 1.0]`), `p50=1.1638 ms`, `p95=22.2674 ms`.
  - `independent_2000.jsonl`: **2000/2000** (`1.0000`, Wilson 95% CI `[0.9981, 1.0]`), `p50=1.2386 ms`, `p95=21.0591 ms`.

## Verified Test Evidence
- **Rust workspace (`cargo test --workspace --no-default-features`):** **154 passed, 0 failed** across all 10 crates.
- **`tests/unit/hcir/ tests/unit/architecture/`:** initial run `1645 passed, 16 failed, 2 skipped`; all **16/16** failures root-caused, fixed, and re-verified passing (`task-1654`: 4/4, `task-1661`: 22/23, `task-1666`: 1/1).
- **New Batch A–C + VOI regression tests:** **13 passed, 0 failed** (`a431bfbf`) + **12 passed, 0 failed** (`NCIO-012` VOI + Batch B + NCIO-3).
- **`plugins/` suite:** **359 passed, 0 failed** (`task-1709`).
- **Pre-commit (`a431bfbf`):** Ruff ✓, Ruff format ✓, MyPy (`1175 files, 0 issues`) ✓, Bandit ✓, Cargo fmt/check/clippy ✓.

## Honest Residual Notes
- **Sealed `heldout` suite:** Intentionally NOT executed (requires an `eval-*` release tag).
- **`graphify update .`:** Added `.graphifyignore` pruning `target/` (`166,905` files), `.venv/` (`80,871` files), `graphify-out/` (`8,261` files), `checkpoints/`, `reports/dev/`, and `reports/profile/`. Upstream `graphify` (`detect.py`) still stalls in per-file ignore evaluation; not a core HBLLM issue.
