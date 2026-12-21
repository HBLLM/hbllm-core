# HBLLM — AGKI Release Report (`afebc07f`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Functional Candidate SHA:** `afebc07ff023509fa97eb60577b607a3e8123a8b` (`git_dirty=false`)
- **Disposition:** **`BLOCKED`** *(for full merge / external qualification solely due to `docker:unavailable`, `gh:unauth`, `psql:unavailable`; **internally ready for maintainer review**)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Requirement Summary (`AGKI-001`–`AGKI-048`)
- **`18` `FIXED_VERIFIED`**, **`24` `VERIFIED_EXISTING`**, **`3` `DEFERRED_CRASP`** (`AGKI-029`–`031`, phase-locked under ADR 011), **`3` `BLOCKED_ENV`** (`AGKI-032`, `AGKI-038`, `AGKI-047`).
- Zero new parallel subsystems, zero new opcodes, zero external LLM imports, `bootstrap.py` untouched at `376 LOC` (`<= 380`), `AGENTS.md` = `22,379 bytes` (`< 24 KB`).

## Critical Root-Cause Fixes (`3ea6f2e2` + `afebc07f`)
1. **`LexicalOntologyStore` (`S03`/`S05`, `AGKI-009`/`012`/`043`):** Added `(max_depth, revision)` to `_is_a_cache` key; added `is_a_detailed()` distinguishing `true`/`false`/`truncated`; replaced 16-depth cycle cutoff with full bounded DAG + intra-batch cycle rejection (`pending_edges`); fixed exact inserted counts (`total_changes` delta); enforced `math.isfinite()` on semantic relation & alignment weights; incremented `_revision` on mutations.
2. **`GroundedConceptRegistry` (`S06`/`S07`, `AGKI-017`/`020`/`044`):** Gated `register()` and `record_prediction()` on `tx.is_committed`; refused missing concepts; bounded `_prediction_history` to last 20 outcomes.
3. **`AnalogyOperator` (`S11`, `AGKI-022`):** Rejected analogical transfer when a reversed directed edge of the same type already exists between mapped endpoints.
4. **`EpistemicCuriosityController` (`S09`, `AGKI-006`/`034`):** Keyed testimony `BeliefNode` IDs by SHA-256 URL digest so independent sources never overwrite each other; preserved `unverified_testimony` / `non_executable=True`.
5. **`ephemeral_evidence.py` (`S01`, `AGKI-013`/`R18`):** Enforced same-stem identifier matching (`box_a` vs `box_b`, `coil_x` vs `coil_y`), distinguished reporters (`Sensor A reports valve_1`) from entities (`Sensor A voltage`), excluded lifecycle modifier adjectives from mandatory attribute subsets, and abstained (`taxonomic_relation_not_entailed`) on unproved taxonomic `is-a` queries instead of echoing premise sentences.

## Evaluation Suites at `afebc07f` (`git_dirty=false`)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`agki_v1` (24 fresh nonce cases)** | **24/24** | **24/24** | 10/24 | 8/24 | **0** | 4 (`1 simple`, `3 rag`) |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |

- **`agki_v1` delta (`3ea6f2e2` → `afebc07f`):** `60/96` → **`66/96`** (`frozen`/`adaptive` `21/24` → **`24/24`**).
- **All 4 bundles verified:** `verified: true, errors: [], leak_findings: []`; `external_independent` claim denied as expected.
- **E2E learning + cold SQLite restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3`), `delta=+1.0`.
- **Cold-reloaded `LibraryLearner` snapshot transfer:** `promoted=3`, `executable=3`, `reloaded_traces=6`, `parameter_vars=['?target_0']`, `transferred_capabilities=['motor.navigate', 'motor.interact']`, `skill_transfer_verified=true` (`unseen_valve_999`), `bwt=0.0`, `sample_to_mastery=6`.

## Verification Gates at `afebc07f`
- **Consolidated pytest (16 dirs/modules):** **`356 passed, 2 warnings, 0 failed in 107.70s`**.
- **Pre-commit (`afebc07f`):** Ruff lint/format ✓, MyPy ✓ (`1,211 source files`), Bandit ✓.
- **Rust (`10/10` crates):** `cargo fmt --all -- --check` ✓, `cargo check --workspace` ✓.
- **Diagnostics & Strict Profile (uncontended):** kernel `ONLINE` (7 stages), `10/10` crates (`divergences: 0`), decisional `p50=0.139 ms` / `p95=0.146 ms` (`<= 10.0 ms`), `32×32` wall `p50=2.63 ms` / `p95=6.02 ms` / CPU `p95=5.90 ms` (`<= 45.0 ms`).

## Remaining External Qualification Blockers
- Clean Docker OpenSSL build (`docker not found`), remote GitHub CI (`gh` unauthenticated), live PostgreSQL multi-process CAS (`psql not found`, keeping `LOCAL_SINGLE_WRITER_ONLY`), offline VLM/ASR (`2/20` multimodal cases), external LLM comparators (`M1`/`M2`), and separate independent custodian (`independent_external_certification=false`).
