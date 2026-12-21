# HBLLM — AGKI Test Results (`3546df57`)

- **Final Functional SHA:** `3546df57` (`3546df5723065eb5d5006dccaa01cfcb6fbdca3a`)
- **Suite Bundles SHA:** `f6229b06` (sole delta to `3546df57` is `revise_concept_alignment` default `source=None` in `ontology_store.py`)
- **Consolidated pytest (17 dirs/modules):** **`376 passed, 2 warnings, 0 failed in 97.84s`**
- **Pre-commit (`3546df57`):** Ruff lint/format ✓, MyPy ✓ (`1,212 source files`), Bandit ✓
- **Uncontended Strict Latency Profile (`3546df57`, `steps=20, warmup=5`):** Decisional `p50=0.149 ms`, `p95=0.190 ms` (<= `10.0 ms`); `32×32` wall `p50=3.63 ms`, `p95=6.42 ms`, `max=9.53 ms`, CPU `p50=3.59 ms`, `p95=5.70 ms`, `max=7.99 ms` (<= `45.0 ms`)
- **Rust (`10/10` crates, unchanged since `0273379d`):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` **`154 passed, 0 failed`**
- **IIEC/AGKI Suites (`f6229b06`, `SCORER_VERSION=1.1.0`, all 7 bundles `verified: true, errors: [], leak_findings: []`, `0` native violations across 2,188 episodes):**
  - `agki_v2` `s101`/`s202`/`s303`: `frozen`/`adaptive` `120/120` each (`360/360`), `simple` `50/120` each (`150/360`), `rag` `40/120` each (`120/360`), `0` native viol
  - `agki_v1`: `frozen`/`adaptive` `24/24`, `simple` `10/24`, `rag` `8/24`, `0` native viol
  - `dev127`: `frozen`/`adaptive` `125/125` (`2 BLOCKED_ENV`), `simple` `65/125`, `rag` `59/125`, `0` native viol
  - `legacy19`: `frozen`/`adaptive` `16/17` (`2 BLOCKED_ENV`, honest `dev_f11_01` abstention), `simple` `12/17`, `rag` `12/17`, `0` native viol
  - `r11_r16`: `frozen`/`adaptive` `17/17`, `simple` `10/17`, `rag` `7/17`, `0` native viol
- **Claim Denial Gates:** `external_independent` exited `1`; `distributed_pg` exited `1`.
- **Blocked Locally:** Clean Docker (`docker not found`), PostgreSQL (`psql`/`pg_isready not found`), Remote GitHub CI (`gh` unauthenticated).
