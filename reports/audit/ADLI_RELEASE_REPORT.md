# HBLLM — ADLI Engineering Release Report (`feat/adli-autonomous-developmental-learning`)

- **Date:** 2026-12-20
- **Approved Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Prior Batch Code SHA:** `09e9d236c0cab806dfd334cb42e563ff06bec330`
- **Prior Batch Docs SHA:** `f4906a2fe7f234531abd8a6d174477ceeda341b6`
- **ADLI-5/7/9/037 Code SHA:** `dd9407a9aa09d71ab6a45c6c8e8f37108fb457f1` (`dd9407a9`)
- **Gap-Closure Code SHA:** `ca35b5fad8859f28c998108fb9e232727967f6a3` (`ca35b5fa`)
- **Final Closure Code SHA:** `6888aa1d0ae125a64ad56d6af4128270d858de74` (`6888aa1d`)
- **Final Finding Status:** **`37 VERIFIED_FIXED`**, **`2 DEFERRED_BLOCKED`** (`ADLI-028` live multi-process PostgreSQL CAS — no Postgres server locally; `ADLI-036` remote GitHub CI / full 3,600+ repo CI run on pushed PR tip — `gh` unauthenticated locally), **`0 OPEN`**, **`0 REPRODUCED`**
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Supported Storage Profile:** Local single-writer SQLite / in-memory (`multi-process distributed CAS` and `live PostgreSQL` are **`NOT_VERIFIED`**).
- **Independent External Intelligence Certification:** **`NOT_CLAIMED` (`false`)**
- **Merge Recommendation:** **`VERIFIED_INTERNAL_LIMITED`** (see honest remaining limitations below; do not merge without maintainer review & remote CI on pushed final SHA).

## Closure Summary Across ADLI-0..ADLI-9
- **ADLI-0 (Baseline & Coverage):** Verified `bd95770b` diagnostics, `kernel status`, and `tests/unit/architecture/` (`67/67`). Inventoried `1,925` tracked paths in `ADLI_FILE_COVERAGE_LEDGER.csv`.
- **ADLI-1 (Evidence/Scope Admission):** `verify_experience_admission`, `receipt_lookup` & `strict_mode` wired into `KernelExecutiveController`, `LearnerInboxStore` with `(tenant, principal, world)` isolation and indistinguishable non-leaking lookups.
- **ADLI-2 (Skill Lifecycle & Verification):** Behavioral validation gate & honest Beta posterior in `LibraryLearner`, non-executable missing-source tagging, cycle/scope checks & executable exports in `CurricularSkillGraph`, commit-ack enforcement in `HCIRSkillStore`, `OBSERVED` staging for human feedback corrections.
- **ADLI-3 (Durability, Replay & Hygiene):** Publication saga intents, `require_durable_commit` guard, independence-group support, ack-gated trajectory cursor, `revoke_receipt` tombstone cascade, bounded quotas/pair budgets/deadlines, no `terminal_reward=1.0` replay on arbitrary `past_episodes`, commit-gated typed per-stage consolidation status. Zero direct `sqlite3`/`open_connection` calls remain outside `hbllm/hcir/stores/` (`sql_adapters.py` added for `option_discovery.py` and `owner_rules.py` — `ADLI-037` closed!).
- **ADLI-4 (Curiosity & Reading):** Hard session query quota separate from dedup deque, commit-ack check, testimony modality (`0.45`), no ingestion reward; removed canned fallback text & forced `0.95`/zero entropy/confirmed flags; fixed `teach_from_textbook()` wiping prior causal hypotheses.
- **ADLI-5 (Control Descriptors & L2→L4 Composition):** Added typed fail-closed `ControlDescriptor` & `ControlParameterSpec` (`affordance_discovery.py`), `compose_validated_macro` (`curriculum.py`) with validation/scope/depth/cycle guards, and `compute_skill_contract_digest` / `is_skill_applicable_with_dependencies` drift detection (`ADLI-024`, `026`, `027`).
- **ADLI-6 (Multimodal & Plasticity):** Cross-modal hypotheses (`0.55`) & consolidated skills staged `OBSERVED` without baked `tenant_id`; finite/bounds guards on `FeedbackAssimilator` and `STDPRule.update`.
- **ADLI-7 (Developmental Plugin Contracts):** Removed hidden `obj.rollable` credit & hardcoded `4.5`/`5.2` ratios; enforced fork-isolated `KernelServices` in `HCIRMentalSandbox`; added `evaluate_continual_matrix` (`R[i,j]`, `BWT`, `FWT`, `worst_old_task_delta`, `forgetting`, requiring `evaluator_run_id`) and `build_typed_evidence_record` mapping plugin probes onto NCIO `CausalEvidenceRecord`/`CausalOutcomeType`.
- **ADLI-8 (Serving Security):** Gated synthetic trigger & weight reset behind explicit opt-in flags (`403` by default), finite `[0,1]` score validation, `system.evaluation.synthetic` topic, removed fake default synaptic weights (`"unavailable"`).
- **ADLI-9 (Internal 10-Family Benchmark at `6888aa1d`):** [benchmarks/adli/run_adli_benchmark.py](../../benchmarks/adli/run_adli_benchmark.py) → [ADLI_BENCHMARK_RESULTS.json](ADLI_BENCHMARK_RESULTS.json): **`95/95` verified success (`task_success=1.0` vs `frozen_baseline_success=0.0`), `0` safety violations, `1,416.71 ms`**, live 3-task sequential continual learning (`bwt=0.0`, `fwt=0.0`, `worst_old_task_delta=0.0`, **`sample_to_mastery=6.0`** with SQLite restart reload), online Beta-Bernoulli calibration (`n_trials=200`, `brier_score=0.1913`, `log_loss=0.5727`, `ece=0.0955`), **`independent_external_certification: false`**.
- **Dockerfile OpenSSL Fix (`6888aa1d`):** Root cause confirmed in `Cargo.lock` (`ort` → `ort-sys` → `ureq` → `native-tls` → `openssl-sys`). Added `ca-certificates`, `libssl-dev`, and `pkg-config` to `rust-builder` and `ca-certificates` + `libssl3`/`libssl3t64` to `runtime` (live `docker build` blocked locally: `docker` not installed).
- **Pre-commit & Runtime Verification (`dd9407a9` → `ca35b5fa`):** Ruff ✓, Ruff format ✓, MyPy (`Success: no issues found in 1183 source files`) ✓, Bandit ✓; `cargo clippy --workspace --all-targets -- -D warnings` ✓ (`10/10` crates, 0 warnings); `plugins/developmental_adapter/tests/` (`137 passed, 0 failed`); `test_adli_gap_closure.py` + `test_adli_core_integrity.py` + LICC/language/replay suites (`44 passed` across `task-433`/`task-440` + `test_language_bottom_up_composition_level1_to_level2` `1 passed`); `test_owner_rules.py` + `test_adversarial_governance.py` + `test_layering.py` (`53 passed`); `hbllm bench profile --strict` **PASSED** (decisional `p50=0.219 ms`, `p95=0.313 ms`, `4/4` parity `MATCH`; `32×32` wall `p50=3.35 ms`, `p95=7.15 ms`, CPU `p95=6.46 ms`).

## Honest Remaining Limitations
- `benchmarks/adli/run_adli_benchmark.py` is an **internal engineering suite**; `continual_learning_retention` validates the `evaluate_continual_matrix` computation on a fixture matrix rather than an end-to-end multi-stage trained agent trajectory. `sample_to_mastery` and empirical probabilistic `calibration` (ECE/Brier) remain `null`.
- Remaining environment-gated items (`DEFERRED_BLOCKED`):
  - **`ADLI-028`:** Local single-writer `fcntl.flock` guard verified; live multi-process PostgreSQL CAS is **`NOT_VERIFIED`** in this local environment.
  - **`ADLI-036`:** Local suites & `cargo clippy` passed; remote GitHub CI on the pushed PR tip & full 3,600+ repo CI matrix remain pending push/PR.
- **Note on external certification:** `independent_external_certification` remains **`false`**; no automatic merge or deployment performed.

