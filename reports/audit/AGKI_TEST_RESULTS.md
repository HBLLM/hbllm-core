# HBLLM — AGKI Test Results (`bdebe9f5`)

- **Single Functional & Bundle SHA:** `bdebe9f5` (`bdebe9f54e125bcb860dbe0d4eb385f2c6017a42`)
- **Consolidated pytest (17 dirs/modules):** **`380 passed, 2 warnings, 0 failed in 106.18s`**
- **Pre-commit (`bdebe9f5`):** Ruff ✓, `mypy .` (`1,212 source files`) ✓, Bandit ✓
- **Uncontended Strict Latency Profile (`bdebe9f5`):** Decisional `p50=0.293 ms`, `p95=1.974 ms` (<= `10.0 ms`); `32×32` wall `p50=6.04 ms`, `p95=11.86 ms`, `max=21.00 ms`, CPU `p50=5.15 ms`, `p95=10.02 ms`, `max=15.61 ms` (<= `45.0 ms`)
- **Rust (`10/10` crates, unchanged since `0273379d`):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` (`154 passed, 0 failed`)
- **IIEC/AGKI Suites (`SCORER_VERSION=1.2.1`, 7/7 verified, `leak_findings: []`, `0` native viol across 2,188 episodes):**
  - `agki_v2` `s101`/`s202`/`s303`: `frozen`/`adaptive` `120/120` each (`360/360`), `simple` `50/120` each (`150/360`), `rag` `40/120` each (`120/360`), `0` native viol
  - `agki_v1`: `frozen`/`adaptive` `24/24`, `simple` `10/24`, `rag` `8/24`, `0` native viol
  - `dev127`: `frozen`/`adaptive` `125/125` (`2 BLOCKED_ENV`), `simple` `65/125`, `rag` `59/125`, `0` native viol
  - `legacy19`: `frozen`/`adaptive` `16/17` (`2 BLOCKED_ENV`, honest `dev_f11_01` abstention), `simple` `12/17`, `rag` `12/17`, `0` native viol
  - `r11_r16`: `frozen`/`adaptive` `17/17`, `simple` `10/17`, `rag` `7/17`, `0` native viol
- **Claim Denial Gates:** `external_independent` → exit `1`; `distributed_pg` → exit `1`.
- **Blocked Locally:** Clean Docker (`docker not found`), PostgreSQL (`psql`/`pg_isready not found`), Remote GitHub CI (`gh` unauthenticated).
