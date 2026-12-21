# HBLLM — AGKI Test Results (`0273379d`)

- **Functional Candidate SHA:** `0273379d` (`0273379d3267e196e868686f44a486f5aff015f2`)
- **Consolidated pytest (17 dirs/modules):** **`368 passed, 2 warnings, 0 failed in 86.81s`**
- **Pre-commit (`0273379d`):** Ruff lint/format ✓ (`4 files`), MyPy ✓ (`1,212 source files`), Bandit ✓
- **Rust (`10/10` crates):** `cargo fmt --all -- --check` ✓, `cargo check --workspace` ✓, `cargo clippy --workspace --all-targets -- -D warnings` ✓, `cargo test --workspace --no-default-features` **`154 passed, 0 failed, 0 ignored`**
- **Diagnostics & Kernel:** `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `10/10` crates compiled, `0` divergences
- **Uncontended Strict Latency Profile (`steps=20, warmup=5`):** Decisional cycle `p50=0.150 ms`, `p95=0.213 ms` (<= `10.0 ms`); `32×32` E2E wall `p50=2.88 ms`, `p95=6.99 ms`, `max=7.19 ms`, CPU `p50=2.84 ms`, `p95=6.55 ms`, `max=6.70 ms` (<= `45.0 ms`)
- **IIEC/AGKI Suites (all 7 bundles `verified: true, errors: [], leak_findings: []`, `0` native violations across 2,188 episodes):**
  - `agki_v2` `s101`: `325/480` (`frozen`/`adaptive` `118/120`, `simple` `49/120`, `rag` `40/120`, `0` native viol)
  - `agki_v2` `s202`: `332/480` (`frozen`/`adaptive` `120/120`, `simple` `51/120`, `rag` `41/120`, `0` native viol)
  - `agki_v2` `s303`: `330/480` (`frozen`/`adaptive` `120/120`, `simple` `50/120`, `rag` `40/120`, `0` native viol)
  - `agki_v1`: `64/96` (`frozen`/`adaptive` `23/24`, `0` native viol; honest `agki_a11_superseded_current` abstention)
  - `dev127`: `374/508` (`frozen`/`adaptive` `125/125`, `2 BLOCKED_ENV`, `0` native viol)
  - `legacy19`: `56/76` (`frozen`/`adaptive` `16/17`, `2 BLOCKED_ENV`, `0` native viol; honest `dev_f11_01` abstention)
  - `r11_r16`: `51/68` (`frozen`/`adaptive` `17/17`, `0` native viol)
- **Claim Denial Gates:** `external_independent` exited `1`; `distributed_pg` exited `1`.
- **Guardrails:** `hbllm/runtime/bootstrap.py = 376 LOC` (`<= 380`), `AGENTS.md = 22,379 bytes` (`< 24 KB`).
- **Blocked Locally:** Clean Docker (`docker not found`), PostgreSQL (`psql`/`pg_isready not found`), Remote GitHub CI (`gh` unauthenticated).
