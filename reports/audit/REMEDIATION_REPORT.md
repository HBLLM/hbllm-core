# HBLLM Stage 5 Remediation & Verification Report

- **Branch:** `fix/reaudit-hb059-hb083`
- **Verified Frozen Code Commit SHA:** `5ace589664ee532b33dd2968a336356499c7514c`
- **Verified Frozen Code Tree Hash:** `95abe950e2cf2ecb44695e88fd1627106c9d2061`
- **Deliverables:**
  - [REMEDIATION_REPORT.md](REMEDIATION_REPORT.md)
  - [MASTER_FINDING_REGISTER.csv](MASTER_FINDING_REGISTER.csv)
  - [FILE_COVERAGE_LEDGER.csv](FILE_COVERAGE_LEDGER.csv)

> [!IMPORTANT]
> **Scope & Honesty Boundary:** This report records focused remediation, execution qualification, and CI verification on frozen code revision `5ace5896` (branch `fix/reaudit-hb059-hb083`). Passing unit, acceptance, integration, Rust, and profiler checks **do not** establish full repository-wide semantic coverage or production readiness: of `1,835` tracked git blobs in tree `95abe950`, `1,832` non-report blobs are pinned in `FILE_COVERAGE_LEDGER.csv` (`709` `tracked_not_semantically_audited`, `1,078` `ci_executed_not_semantically_audited`, `45` `focused_remediated_verified`), while the `3` Stage 5 report files (`REMEDIATION_REPORT.md`, `MASTER_FINDING_REGISTER.csv`, `FILE_COVERAGE_LEDGER.csv`) are accounted here separately to avoid self-referential SHA hashes. Pre-existing untracked host files `reports/audit/2026-12-14_project_audit.md` and `reports/audit/coverage.csv` remain untouched outside git index. Historical Wave 1 findings `HB-001`–`HB-058` remain `NOT_REASSESSED`.

---

## 1. Key Remediations Landed Through `5ace5896`

1. **`LA-02` Destination `write_fence` Lifetime & Transfer Isolation (`hbllm/hcir/kernel/transaction_manager.py`, `hbllm/hcir/workspace.py`, `hbllm/hcir/workspace_tiers.py`, `hbllm/hcir/tier_transfer.py`, `tests/unit/hcir/test_tiered_workspace.py`):**
   - Extended `TransactionManager.commit()` / `_commit()` and `HCIRWorkspaceState.commit_operations()` with `external_fence_store`, acquiring `(source_store.batch(), dest_store.write_fence())` in canonical resolved DB-path order (`min` first, `max` second to prevent opposite-store ABBA deadlocks) and committing the primary source batch **before** releasing the destination `write_fence` across both normal `demote()` and `reconcile_pending_transfers()`.
   - Added `store_lock_key()` and `assert_no_aliased_sqlite_stores()` in `tier_transfer.py` to fail closed before mutation when distinct `SQLiteEventStore` instances alias the same file, and canonicalized `.tier_xfer.lock` paths with `Path.resolve()`.
   - Added `TestLA02DestinationWriteFenceLifetime` acceptance tests covering post-precondition ordinary destination `REMOVE_NODE` blocking under independent OS processes (`demote` & `reconcile`), `reconcile_pending_transfers()` source commit failure / destination lock timeout / `os._exit(44)` interruption recovery, concurrent opposite-store transfers (`alpha.db <-> zeta.db`), and aliased SQLite failure (`4 passed in 26.53s` standalone and included in full CI `3484 passed`).
2. **Test `HOME` Hygiene (`tests/unit/hcir/test_hcir_seed_and_cli.py`, `plugins/hbllm_hf_trainer/tests/test_hf_trainer.py`):**
   - Isolated `test_cli_hcir_inspect_and_print_from_booted_and_persistent_stores` and `test_hf_presets_and_multi_dataset_curriculum_adapters` to `tmp_path` via `monkeypatch.setenv("HOME", ...)` while retaining the fail-closed runtime upgrade guard (`assert_no_unmigrated_legacy_learning_dir`).
3. **Prior Branch Remediations Preserved (`53fc0bc6` Baseline):**
   - **`R1` / `HB-071`:** Centralized `legacy_sanitized_tenant_name()`, `tenant_learning_scope_dir()`, fail-closed legacy boot guard (`tenant_paths.py`, `services.py`), and `migrate_legacy_tenant_learning_ledgers()` validating `authorized_tenants`, inspecting both `tenant_id` and `tenant_scope`, quarantining ambiguous DBs, and verifying row identity/cross-DB linkage (`store_wiring.py`).
   - **`R3` / `HB-084`:** Strict completion status & cancellation handling in `parse_positive_backend_acknowledgement()` (`action.py`) with `System` + `TTS` composition tests (`test_audit_hb084_hb098.py`).
   - **`R4` / `HB-119`:** Structured claim validation in `_normalize_evidence_claim()` / `_evidence_matches_constraint()` (`symbolic_adapter.py`).

---

## 2. Verification Matrix Observed at `5ace5896`

| Check | Exact Command / Scope | Outcome / Metrics | Exit Code |
|---|---|---|---|
| **CI Unit & Hermetic Plugin Suite (Real Host `$HOME`)** | `HBLLM_FORCE_NATIVE_SYNTH=1 HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/ plugins/ --ignore=plugins/highway_env_adapter/tests/test_highway_env_adapter.py --ignore=plugins/metadrive_adapter/tests/test_metadrive_adapter.py --ignore=plugins/mujoco_adapter/tests/test_mujoco_adapter.py --ignore=plugins/multiagent_pomdp_adapter/tests/test_multiagent_pomdp_adapter.py -m "not slow" -q --tb=short` | `3484 passed, 3 skipped, 2 deselected, 495 warnings` (`1429.99s` / `23m49s`); zero `$HOME` override required after test hygiene fixes | `0` |
| **`TestLA02DestinationWriteFenceLifetime` Acceptance Suite** | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_tiered_workspace.py -k TestLA02DestinationWriteFenceLifetime -v --tb=short` | `4 passed, 42 deselected` (`26.53s`), also inside full CI | `0` |
| **Clean `HOME` + SymSpell Guard Check** | `TMP_HOME=$(mktemp -d) && HOME="$TMP_HOME" HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_hcir_seed_and_cli.py::test_cli_hcir_inspect_and_print_from_booted_and_persistent_stores plugins/hbllm_hf_trainer/tests/test_hf_trainer.py::test_hf_presets_and_multi_dataset_curriculum_adapters tests/unit/hcir/test_reading_comprehension_and_normalizer.py::test_symspell_normalizer_speed_and_precision_guards -v` | `3 passed` (`4.22s`) | `0` |
| **Pure-HCIR Graduation Gate** | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_pure_hcir_graduation_gate.py -q --tb=short` | `1 passed` (`5.19s`) | `0` |
| **Integration Suite (non-Postgres)** | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/integration/ --ignore=tests/integration/test_postgres_stores_live.py -m "not slow" -q --tb=short` | `84 passed` (`148.39s`) | `0` |
| **Strict Substrate Profiler** | `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` | `10/10` crates; Decisional `p50=0.279 ms`, `p95=0.503 ms` (`PASSED <= 10.0 ms`); `32x32` Wall `p50=9.23 ms`, `p95=35.49 ms`, `max=98.89 ms` (`PASSED`), CPU `p50=5.73 ms`, `p95=10.30 ms`, `max=11.13 ms` | `0` |
| **CLI Diagnostics & Kernel Status** | `.venv/bin/python -m hbllm diagnostics && .venv/bin/python -m hbllm kernel status` | `ONLINE (verified=True)`, `7` verification stages, `4` tiers, `10/10` Rust crates, `0` divergences | `0` |
| **Rust Workspace (`10/10` Crates)** | `cargo fmt --all -- --check && cargo clippy --workspace -- -D warnings && cargo check --workspace` + per-crate `cargo clippy/test -p <crate> --no-default-features` (`PYO3_PYTHON=.venv/bin/python`) | `10/10` crates clean; `150` pure-Rust unit/doc tests passed (`0` failed): `hbllm_compute` (`15`), `hbllm_concept_extract` (`15`), `hbllm-data-tools` (`14+1`), `hbllm_hcir_graph` (`10`), `hbllm_knowledge_graph` (`15`), `hbllm_perception_rs` (`30`), `hbllm_semantic_search` (`15`), `hbllm_simulation_engine` (`16`), `hbllm_structure_matcher` (`6`), `hbllm-tokenizer` (`12+1`) | `0` |
| **Lint, Format, Typing, Security** | `.venv/bin/ruff check .`, `ruff format --check .`, `.venv/bin/mypy .`, `bandit -r hbllm/ plugins/ -c pyproject.toml --severity-level medium -q` | `1558` files formatted/linted clean; `mypy`: `1122` source files clean; `bandit` passed (also via `5ace5896` pre-commit) | `0` |
| **Docs, Rules & Knowledge Graph** | `mkdocs build --strict -d /tmp/hbllm_mkdocs_check`, `wc -c AGENTS.md .agents/rules/*.md`, `graphify update .` | Docs built in `33.17s`; `AGENTS.md` `22,379` bytes (`<24,000`), rules `2,097–3,395` bytes; `graphify`: `33,876` nodes, `93,463` edges, `1,062` communities | `0` |

### Focused Qualifications & Environment Disclosures

1. **Post-Primary-Commit Destination Fence-Exit Failure (`transaction_manager.py:531–547`):** Verified via disposable SQLite stores on `5ace5896` without altering frozen code:
   - `reconcile_pending_transfers()` with injected exception on `dest_store.write_fence().__exit__()` after `batch` commit leaves source deleted in SQLite/RAM and destination intact (zero compensation), propagates the fence error, and upon retry on a reopened `TieredWorkspace` settles cleanly (`reconciled == 1`, zero `unresolved_transfers`, single `NODE_REMOVED` event, intact hash chains on both stores).
   - `demote()` under the same post-commit `write_fence()` exit exception reconciles via its durable source-removal path and returns `True` without compensating destination.
2. **Controlled Legacy `HOME` Guard Qualification:** Disposable `.hbllm/worlds/default/tenants/default/option_dedup.db` fixture verified `assert_no_unmigrated_legacy_learning_dir` still fails closed (`RuntimeError: Unmigrated legacy tenant learning directory`) while host-isolated CLI/HF tests ignore ambient legacy `~/.hbllm` state.
3. **`test_symspell_normalizer_speed_and_precision_guards` Timing Profile (Investigating CI Run `49509872174`):** Across `n=25` runs on `5ace5896` with `12,000` vocab words (`elapsed_ms < 25.0` threshold preserved unrelaxed), `first=10.970 ms`, `min=2.229 ms`, `p50=2.465 ms`, `p95=3.220 ms`, `max=10.970 ms`. `cProfile` (`104,825` calls in `0.072s`) confirms lazy `_ensure_index()` (`631` `add_word` indexing calls) plus initial `LexicalOntologyStore` SQLite lookups (`is_trusted_word`, `get_word_frequency`) execute on the first loop inside the timer, explaining why shared CI VM cold-disk/CPU contention can spike the cold pass (`255.83 ms` observed on `ac219e1` GitHub run `49509872174`, vs passing run `49509883009`).
4. **`HBLLM_FORCE_NATIVE_SYNTH=1` on macOS:** Sandboxed non-GUI macOS sessions time out `/usr/bin/say` after `5s`; setting `HBLLM_FORCE_NATIVE_SYNTH=1` uses the same pure-Rust formant synthesizer path exercised on Linux CI.

---

## 3. Supported Topology, Upgrade & Qualification Boundaries

1. **Cross-Tier Concurrent Transfers (`LA-02`):** Qualified **only** for outermost canonical transactions over distinct, local POSIX/SQLite files with `allow_volatile_demotion=False` (refusing durable-to-volatile destructive moves) and rejecting aliased SQLite connections. Nested transfer transactions, Windows file locking, and distributed PostgreSQL shared-tier locking remain unsupported topologies.
2. **Option Learning & Offline Migration (`HB-071`):** Only local SQLite receipt-backed learning is qualified; distributed PostgreSQL durable option learning intentionally fails closed (`(None, True, False)`). Existing installations upgrading across the scoped-path layout require offline migration via `migrate_legacy_tenant_learning_ledgers()` with authoritative `authorized_tenants` inventory, no active writers, preserved `.backup_legacy/` backups, and manual operator resolution of any `_quarantine/` or `.staging_*` directories.
3. **Action-to-Learning Pipeline (`HB-084`):** No unified wired runtime automatically connects `ActionValidationGateway -> ActionProvider -> ExecutionReceiptLedger -> LibraryLearner`; excluded from release claims.

---

## 4. Finding Register Counts & Unrun Host Gates

- **Finding Register (`MASTER_FINDING_REGISTER.csv`, `n=159`: `HB-001`–`HB-139` + `LA-01`–`LA-20`):**
  - `VERIFIED_CLOSED`: `35` (`HB-085`–`HB-098`, `HB-102`, `HB-119`, `HB-124`, `LA-01`–`LA-14`, `LA-17`–`LA-20`, with `LA-02` explicitly scoped to POSIX/SQLite distinct-store transfers)
  - `PARTIAL`: `2` (`HB-071` — SQLite/migration closed, PostgreSQL fail-closed disabled; `HB-084` — adapters/composition closed, automatic E2E wiring unsupported)
  - `LOCALLY_ADDRESSED`: `62` (Wave 4/5 regression-tested findings pending independent semantic/cross-service recertification)
  - `INTEGRATION_BLOCKED`: `2` (`LA-15`, `LA-16` — static Dockerfile/Helm fixes committed; `docker`/`helm` CLIs absent on host)
  - `NOT_REASSESSED`: `58` (`HB-001`–`HB-058` awaiting full semantic audit resumption)
- **Explicitly Unrun / Environment-Blocked on Local macOS Host:** `docker build` (`LA-15`), `helm template`/`helm lint` (`LA-16`), `tests/integration/test_postgres_stores_live.py` (no local PostgreSQL/Redis), 4 deselected external simulator suites (`highway_env_adapter`, `metadrive_adapter`, `mujoco_adapter`, `multiagent_pomdp_adapter`), and network `pip-audit`.
