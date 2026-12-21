# HBLLM — AGKI Test Results (`afebc07f`)

- **Functional Candidate SHA:** `afebc07ff023509fa97eb60577b607a3e8123a8b`
- **Consolidated pytest (16 dirs/modules):** **`356 passed, 2 warnings, 0 failed in 107.70s`** (`test_agki_ontology_revision`, `test_r11_r16_ephemeral_architecture`, `test_pure_hcir_graduation_gate`, `tests/unit/benchmarks/iiec/`, `tests/integration/benchmarks/iiec/`, `test_state_ownership_invariants`, `test_bootstrap_dialogue_service`, `tests/unit/governance/`, `tests/unit/hcir/grounding/`, `test_t1_ontology_bootstrap`, `test_reading_ontology_ingest_e2`, `test_vocab_lifecycle_b3`, `test_composition_grounding_b2`, `test_dialogue_lifecycle_c1`, `test_causal_query_program`, `plugins/developmental_adapter/tests/`).
- **Pre-commit (`afebc07f`):** Ruff lint/format ✓, MyPy ✓ (`1,211 source files`), Bandit ✓.
- **Rust:** `cargo fmt --all -- --check` ✓, `cargo check --workspace` ✓ (`10/10` crates).
- **Strict latency profile (uncontended at `afebc07f`):** decisional `p50=0.139 ms` / `p95=0.146 ms` (`<= 10.0 ms`); `32×32` wall `p50=2.63 ms` / `p95=6.02 ms` / CPU `p95=5.90 ms` (`<= 45.0 ms`).
- **Evaluation Bundles (all verified, `leak_findings: []`):** `agki_v1` `66/96` (`native 24/24`, `0` native viol), `dev127` `374/508` (`native 125/125`, `0` native viol), `legacy19` `56/76` (`native 16/17`, `0` native viol), `r11_r16` `51/68` (`native 17/17`, `0` native viol).
- **Blocked Locally:** Docker (`docker not found`), PostgreSQL (`psql not found`), Remote GitHub CI (`gh` unauthenticated).
