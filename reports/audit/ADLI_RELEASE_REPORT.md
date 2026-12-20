# HBLLM — ADLI Engineering Release Report (`feat/adli-autonomous-developmental-learning`)

- **Date:** 2026-12-20
- **Approved Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Prior Batch Code SHA:** `09e9d236c0cab806dfd334cb42e563ff06bec330`
- **Prior Batch Docs SHA:** `f4906a2fe7f234531abd8a6d174477ceeda341b6`
- **ADLI-5/7/9/037 Code SHA:** `dd9407a9aa09d71ab6a45c6c8e8f37108fb457f1` (`dd9407a9`)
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
- **ADLI-9 (Internal 10-Family Benchmark):** Added [benchmarks/adli/protocol.json](../../benchmarks/adli/protocol.json) & [benchmarks/adli/run_adli_benchmark.py](../../benchmarks/adli/run_adli_benchmark.py), generating [ADLI_BENCHMARK_RESULTS.json](ADLI_BENCHMARK_RESULTS.json) (`95/95` verified success, `0` safety violations, `376.75 ms`, `independent_external_certification: false`).
- **Pre-commit & Runtime Verification (`dd9407a9`):** Ruff ✓, Ruff format ✓ (`9 files`), MyPy (`Success: no issues found in 1182 source files`) ✓, Bandit ✓; `test_owner_rules.py` + `test_adversarial_governance.py` + `test_layering.py` (`53 passed`); `test_adli_core_integrity.py` + `test_no_direct_sqlite.py` + `test_interventional_causal_discovery.py` + `test_continual_development.py` (`23 passed`); `hbllm bench profile --strict` **PASSED** (decisional `p50=0.219 ms`, `p95=0.313 ms`, `4/4` parity `MATCH`; `32×32` wall `p50=3.35 ms`, `p95=7.15 ms`, CPU `p95=6.46 ms`).

## Honest Remaining Limitations
- `benchmarks/adli/run_adli_benchmark.py` is an **internal engineering suite**; `continual_learning_retention` validates the `evaluate_continual_matrix` computation on a fixture matrix rather than an end-to-end multi-stage trained agent trajectory. `sample_to_mastery` and empirical probabilistic `calibration` (ECE/Brier) remain `null`.
- Remaining open scope before full external/production ADLI certification: full repository 3,600+ test run, full `plugins/` run, `cargo clippy`, `graphify update .` (upstream `detect.py` timeout noted), multi-process distributed CAS & live PostgreSQL server tests (`ADLI-028`), full LICC multilingual/large-scale `ISpanStore` E2E audit (`ADLI-022`, `033`), full causal-segmentation omission ablations (`ADLI-025`), and remote CI on the pushed branch tip (`ADLI-036`).
- No automatic merge or deployment performed.

