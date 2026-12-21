# HBLLM — Cognitive Unification Test Results (`CU_TEST_RESULTS`)

## Package C0 — Baseline Verification Evidence (`master` @ `a9839785c730a691b459a08a57d1381c1b402f26`)

- **Date:** 2026-12-21
- **Branch:** `feat/cognitive-contract-unification` (created from clean `master` `a9839785`)
- **Rebase Delta vs. Handoff Pinned SHA (`a72d0296`):** 25 files changed (PR #111 AGKI merge)
- **Host / OS:** `Darwin 24.6.0 x86_64` (macOS)
- **Python:** `3.12.16` (`.venv/bin/python`)
- **Rust / Cargo:** `rustc 1.98.1`, `cargo 1.98.1`
- **Tracked Files at Baseline:** `2,001` (exact `git ls-files -z`)
- **Production Runtime Files Modified in C0:** `0`

### Baseline Gates Executed

| Gate | Verbatim Command | Exit Code | Result |
|---|---|:---:|---|
| Architecture tests | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q --tb=short` | `0` | `67 passed, 1 warning in 657.32s` |
| HCIR / AGKI / IIEC gates | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_agki_ontology_revision.py tests/unit/hcir/test_r11_r16_ephemeral_architecture.py tests/unit/hcir/test_pure_hcir_graduation_gate.py -q --tb=short` | `0` | `37 passed, 2 warnings in 92.60s` |
| Runtime diagnostics | `.venv/bin/python -m hbllm diagnostics` | `0` | `10/10` Rust crates compiled, 4 memory tiers active, native substrate divergences: `0` |
| Kernel status | `.venv/bin/python -m hbllm kernel status` | `0` | `ONLINE (verified=True)`, 7 verification stages, 4 memory tiers, divergences: `0` |
| Latency profile (strict) | `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` | `0` | Decisional `p50=0.268 ms`, `p95=0.313 ms` (≤ `10.0 ms`); `32×32` wall `p50=8.28 ms`, `p95=18.19 ms`, `max=34.40 ms` (≤ `45.0 ms`); CPU `p50=5.16 ms`, `p95=11.30 ms`, `max=11.97 ms` |
| IIEC protocol validation | `.venv/bin/python -m benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json` | `0` | `valid=true`, `protocol_id=iiec_dev_v2`, `digest=90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| Rust Clippy | `cargo clippy --workspace --all-targets -- -D warnings` | `0` | `0` warnings across all 10 crates |
| Rust Tests | `PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features` | `0` | `154 passed, 0 failed` (unit tests + doc-tests across 10 crates). *Note: initial run without `PYO3_PYTHON` failed with exit `101` because system Python was `3.10` (`abi3-py311` requires `>=3.11`); matching CI's `PYO3_PYTHON` resolved cleanly.* |
| CU Baseline Red Probes | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_cu_baseline_probes.py -v --tb=short` | `0` | `14 xfailed, 1 warning in 29.31s` (`strict=True`, `0` unexpected passes, `0` errors) |
| Ruff lint & format (new C0 files) | `.venv/bin/ruff check scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py && .venv/bin/ruff format --check scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py` | `0` | `All checks passed!`, `2 files already formatted` |
| MyPy (new C0 files, `--follow-imports=silent`) | `.venv/bin/mypy --follow-imports=silent scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py --config-file pyproject.toml` | `0` | `Success: no issues found in 2 source files` (*Note: concurrent transitive `mypy` without `--follow-imports=silent` hit `mypy 2.4.1` `INTERNAL ERROR`, exit `2`*) |

### Environment Blockers (`BLOCKED_ENV` — Honestly Recorded)

| Dependency | Probe | Status | Impact |
|---|---|---|---|
| Docker | `command -v docker` | `BLOCKED_ENV` (not found) | Clean Docker/OpenSSL build not runnable locally |
| PostgreSQL | `command -v psql && command -v pg_isready` | `BLOCKED_ENV` (not found) | Live multi-process PostgreSQL CAS not runnable locally; `LOCAL_SINGLE_WRITER_ONLY` retained |
| GitHub CLI auth | `gh auth status` | `BLOCKED_ENV` (`not logged into any GitHub hosts`) | Remote GitHub CI triggers/inspection blocked locally |

### C0 Introspection Summary

- **Live capabilities registered (`KernelServices.create_default` & `build_cognitive_system`):** `84` (with `84` sandbox policies)
- **FastAPI/WS routes scanned statically across `hbllm/serving/**/*.py`:** `199` (`22` mounted directly on `hbllm.serving.api.app`)
- **Non-HTTP entrypoints added (CLI, MCP, registry, scheduler, proactive, coordinator, device, runtime):** `12` (`211` total rows in `CU_ENTRYPOINT_MATRIX.csv`)
- **State stores inventoried (`CU_STATE_AUTHORITY_MATRIX.csv`):** `16`
- **Bindings registered (`CU_FINDING_REGISTER.csv`):** `86` (`29` `CU-001..029`, `48` `MM-001..048`, `9` `AGKI-R19..R26`)

### Baseline Red Probes Confirmed (`14/14 XFAIL`)

- `test_cu001_studio_workspace_isolated_per_tenant` (`CU-001`)
- `test_cu004_session_turns_scoped_by_principal` (`CU-004`)
- `test_cu006_speculative_resolver_rejects_math_discover_by_effect` (`CU-006`)
- `test_cu007_planning_generate_candidates_fails_closed_on_solver_error` (`CU-007`)
- `test_cu008_world_capability_fails_closed_without_kernel` (`CU-008`)
- `test_cu009_cognitive_abi_has_no_optimistic_defaults` (`CU-009`)
- `test_cu013_registry_execute_capability_requires_principal_and_mode` (`CU-013`)
- `test_cu015_safety_arbiter_fails_closed_on_nan_variance` (`CU-015`)
- `test_cu016_personalization_slug_collision_and_reserved_metadata` (`CU-016`)
- `test_cu017_executive_runtime_rejects_missing_terminal_reward` (`CU-017`)
- `test_cu018_proactive_event_carries_principal_audience` (`CU-018`)
- `test_cu019_scheduled_task_carries_scope_and_generation` (`CU-019`)
- `test_cu020_autonomy_tracker_rejects_string_false_outcome` (`CU-020`)
- `test_cu027_studio_kg_surfaces_backend_error_instead_of_empty` (`CU-027`)

---

## Package C1 — Authority, Identity, Scope & Safety Floor

- **Baseline Probes Promoted Out of `xfail` (`7/7 PASS`):** `CU-001`, `CU-004`, `CU-013`, `CU-015`, `CU-016`, `CU-018`, `CU-027`.
- **Remaining Baseline Probes (`7/7 XFAIL`):** `CU-006`, `CU-007`, `CU-008`, `CU-009`, `CU-017`, `CU-019`, `CU-020`.
- **Unexpected Defect Caught During C1 Testing:** `_TRUSTED_PURE_MATH_CAPABILITIES` in `hbllm/hcir/replay_debugger.py` includes `math.discover` (because it sets `frozenset(MATH_CAPABILITIES)`). C1 explicitly denies `math.discover`, `memory.store`, `memory.forget`, and `knowledge.ingest` in `cognitive_registry._is_capability_allowed_read_only`; C2 will replace the shared allowlist with pure effect descriptors.
- **C1 Verification Gates:**
  - `tests/unit/architecture/test_cu_baseline_probes.py` + `tests/unit/architecture/test_cu_c1_authority.py` + `tests/unit/serving/` + `tests/unit/network/` + `tests/unit/hcir/test_personalization.py` + `tests/unit/hcir/test_cycle2_hb001_hb017.py`: initial run `518 passed, 7 xfailed, 5 failed`; after fixing all 5 items (including moving `coordinator._send_message` inside `try:` to prevent leaked futures and explicit `math.discover` denial), targeted rerun `tests/unit/architecture/test_cu_baseline_probes.py` + `test_cu_c1_authority.py` + `test_adli_release_verification.py` + `test_multi_agent_coordination.py` + `test_text_math_and_agent_capabilities.py` + `test_event_sourced_resume.py` + `test_event_store_envelope_integrity.py` passed: **`39 passed, 7 xfailed, 2 warnings` (`EXIT_C1_RERUN=0`)**.
  - `ruff check` + `ruff format --check` across all 18 modified/new C1 files: **`All checks passed! 18 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C1 commit (`226921aa`).

---

## Package C2 — Contracts, ABI, Pure Effect Allowlist, Atomic Proofs, Calibration & Attention

- **Baseline Probes Promoted Out of `xfail` (`3/3 PASS`):** `CU-006`, `CU-009`, `CU-020` (`10/14` total promoted; `4/14` remaining for C4/C7: `CU-007`, `CU-008`, `CU-017`, `CU-019`).
- **Key Fixes Verified:**
  - `CU-009`: `CapabilityStatus` / `CapabilityEffectClass` enums, fail-closed `UNKNOWN` default and unique `context_id`/`receipt_id`, `normalize_capability_status` (incl. `OK`/`COMPLETED` aliases), fail-closed `_format_capability_result`.
  - `CU-006` / `CU-013`: canonical `PURE_MATH_CAPABILITIES` (excludes `math.discover`) shared by `replay_debugger.py` and `_SpeculativeCapabilityResolver` (+ unsafe tag/permission check); `MathCapabilityExecutor` denies `math.discover` in `read_only`/`speculative` mode and blocks live handle substitution; `MathematicalCorpusEngine` commits nodes + valid edges in ONE atomic transaction.
  - `CU-020`: `EpistemicCalibrator` strictly requires `bool` outcomes; `EvidenceRecord` rejects non-finite/negative/bool timestamps; `EvidenceCalibrator` tags invalid/unknown fallbacks honestly; `DependencyGroupEvidenceFusion` tracks independent support/refute strengths and emits `has_conflict`/`epistemic_state="conflicted"`.
  - `CU-021`: `AttentionManager` enforces `max_focus_nodes`, reserves conflict slots for `PredictionErrorNode`s, filters by `(tenant_id, principal_id)`, and respects `read_only=True`.
  - `CU-028` (foundation): `ClockDomain` and validated `TemporalSpan` (`comparable_with`).
- **C2 Verification Gates:**
  - Initial run (`test_cu_baseline_probes.py`, `test_cu_c1_authority.py`, `test_cu_c2_contracts.py`, `test_cycle2_hb001_hb017.py`, `test_r11_r16_ephemeral_architecture.py`, `test_math_corpus_and_persistent_boot.py`, `test_text_math_and_agent_capabilities.py`, `test_snapshot_replay_changes.py`, `test_epistemic_frontier_exploration.py`, `test_hcir_consensus_and_attention.py`, `test_response_planning_d2.py`, `test_final03_output_verification.py`): `91 passed, 4 xfailed, 4 failed` (caught `COMPLETED` status alias used by `agent_capabilities.py`, dummy sandbox probe registered under `math.discover` in `test_cycle2_hb001_hb017.py`, and `PredictionErrorNode` field names in new test).
  - After fixes, targeted rerun (`test_cu_baseline_probes.py`, `test_cu_c2_contracts.py`, `test_cycle2_hb001_hb017.py`, `test_text_math_and_agent_capabilities.py`): **`42 passed, 4 xfailed, 6 warnings` (`EXIT_C2_RERUN=0`)**.
  - `ruff check` + `ruff format --check` across all 14 modified/new C2 files: **`All checks passed! 14 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C2 commit (`302d2afd`).

---

## Packages C3 & C4 — Math Exactness, Fail-Closed World/Planning & Fenced Scheduler

- **Baseline Probes Promoted Out of `xfail` (`3/3 PASS`):** `CU-007`, `CU-008`, `CU-019` (`13/14` total promoted; `1/14` remaining for C7: `CU-017`).
- **Key Fixes Verified:**
  - `CU-029` / `CU-006`: `_MAX_MATH_EXPR_LEN = 4096`, strict variable validation, optional `exact=True` `Fraction` arithmetic, `value_kind` classification, `UNSUPPORTED` for complex results, additive dimensional unit mismatch checking, and `proof_verified` flag on `compute_math_discover`.
  - `CU-007`: wired real `CounterfactualPlanner` + `HierarchicalGoalDecomposer` in `KernelServices.create_default`; removed invented default candidates, first-candidate fallback on solver error, default `energy_available=100`, and fake `SUCCESS` without planner/decomposer; added DFS cycle detection on `dependencies`.
  - `CU-008`: every world capability returns `UNAVAILABLE` when `kernel=None` or epistemic method missing; `world.sync_twin` denied in `read_only=True`; real `kernel.predict` evaluation in `world.select_action`; explicit `epistemic_kind` tags (`predicted`, `observed_state`, `action_recommendation`, `actual_sync`).
  - `CU-019`: `ScheduledTask` gains `tenant_id`, `principal_id`, `generation`, `recurring_id`, `deadline_mono`, `allowed_effect_class`, `accepted`; queue-full closes coroutine and records `REJECTED`; `cancel_recurring` fences already-queued ticks; expired deadlines record `EXPIRED`.
- **C3–C4 Verification Gates:**
  - Updated 2 legacy tests that previously asserted the removed synthetic fallbacks (`test_hcir_world_capabilities_and_kernel.py`, `test_hcir_capabilities_interconnection.py`, plus `test_text_math_and_agent_capabilities.py` asserting fail-closed `NO_RESULT` on `"plan deploy verification pipeline"` without candidate actions).
  - Full C3–C4 suite (`test_cu_baseline_probes.py`, `test_cu_c1_authority.py`, `test_cu_c2_contracts.py`, `test_cu_c3_c4_math_world_planning.py`, `test_hcir_world_capabilities_and_kernel.py`, `test_hcir_capabilities_interconnection.py`, `test_math_corpus_and_persistent_boot.py`, `test_text_math_and_agent_capabilities.py`, `test_daemon_proactive.py`, `test_serving_modules_coverage.py`): **`84 passed, 1 xfailed, 1 warning in 15.99s` (`EXIT_C3C4_FINAL=0`)**.
  - `ruff check` + `ruff format --check` across all 10 modified/new C3–C4 files: **`All checks passed! 10 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C3–C4 commit (`920d0c2f`).

---

## Package C5 — Chat, Large I/O, Multimodal Dialogue, Proofs, Artifacts & Safe Docs

- **Key Fixes Verified:**
  - `CU-002` / `MM-002` / `MM-003` / `MM-009` / `MM-025`: `multimodal_dialogue_endpoint` rejects ambiguous dual `text` + `wav_b64` with `400`; `MultimodalDialogueRuntime.process_text` removes hardcoded `0.92`/`0.94`, tags assertions `attributed_claim` & commands `proposal_only=True`, preserves `source_language`, and performs zero mutations in `read_only=True`.
  - `CU-003` / `MM-021`: `_try_pure_hcir_chat_result` returns structured terminal status across REST, SSE, WS, and OpenAI; terminal states (`pending_intervention`, `budget_exceeded`, `cancelled`, `denied`, `refused`, `conflicted`, `unsupported`) never fall back to brain re-execution.
  - `CU-005`: `LargeIOService.process_large_turn` computes full-content SHA-256 `doc_id` (not `text[:2048]`), forwards `principal_id`, and supports ephemeral `read_only=True` (`InMemorySpanStore`).
  - `CU-012`: `typed_conclusions_to_response_plan` preserves all `proof_ids`/`derivation_ids` in `ResponsePlan.proof_ids` and forces `grounded=False` for hypothetical/unverified/conflicted conclusions.
  - `CU-016` (completion): `apply_response_style` preserves critical safety/negation/status qualifier sentences even under concise verbosity (`<= 0.3`).
  - `CU-025`: `OutputCompiler` escapes HTML elements/attributes AND HTML comments (`--` neutralized) in `_synth_html` + `_pad_to_target` (caught real comment-breakout XSS in testing) and marks `data-artifact-status="scaffold"`.
  - `CU-026`: `document_extractors.py` enforces bounded ZIP extraction (member count/size/total/compression ratio + traversal rejection), XML DTD/entity rejection, full SHA-256 `content_sha256` `doc_id`s across EPUB/DOCX/XLSX, and XLSX `<f>` formula provenance (`formula_cells`, `has_cached_formulas`, `formula_provenance`).
- **C5 Verification Gates:**
  - Broad C5 suite (`test_cu_baseline_probes.py`, `test_cu_c5_chat_io_artifacts.py`, `test_response_planning_d2.py`, `test_final03_output_verification.py`, `test_personalization.py`, `test_output_compiler.py`, `test_output_compiler_hardening.py`, `test_large_io_transducer_and_serving.py`, `test_chat_completions_hcir.py`, `test_streaming.py`): `51/51` existing tests passed, `1 xfailed` (`CU-017`).
  - After fixing 3 test/attr refs and the HTML comment XSS breakout in `_pad_to_target`, `test_cu_c5_chat_io_artifacts.py` + `test_output_compiler.py` + `test_output_compiler_hardening.py`: **`16 passed, 1 warning` (`EXIT_C5_HTML=0`)**.
  - `ruff check` + `ruff format --check` across all 9 modified/new C5 files: **`All checks passed! 9 files already formatted` (`exit 0`)**.
