# HBLLM — Native Cognitive Intelligence Optimization (NCIO) Baseline Report

- **Branch:** `feat/ncio-native-cognitive-intelligence`
- **Pinned Master Baseline SHA:** `89c04d739b9e5b8e4294927e827c17aafb82aa36` (PR #107 merge of `fix/licc-language-intelligence` `3045b877787fa492774e8aae86f4ff0542102754` onto `adf38d34c593aa68acd1603c7cc9d11dd259e6b9`, `git diff 3045b877..89c04d73` empty)
- **Host / Environment:** `Darwin 24.6.0 (x86_64)`, Python `3.12.16` (`.venv/bin/python`), `rustc 1.98.1`, `cargo 1.98.1`, SQLite `v3.55.0`, `uvloop` installed, 10/10 Rust crates compiled (`Native Substrate Acceleration: ENABLED`)
- **Runtime Flags:** `HBLLM_DATABASE_URL=""` (SQLite mode on macOS host; live PostgreSQL/Redis integration & Linux `bwrap` namespace tests remain environment-blocked on macOS host and require Linux CI)

---

## 1. Line-by-Line Audit Coverage Summary (NCIO-0)

All 532 scoped files (`hbllm/hcir/**` = 436 blobs, `hbllm/runtime/**`, `hbllm/benchmarks/**`, `rust/**`) are inventoried in [`NCIO_FILE_COVERAGE_LEDGER.csv`](NCIO_FILE_COVERAGE_LEDGER.csv) with git blob SHAs and exact line counts:
- **`hbllm/hcir/` Total Blobs:** **436 / 436** covered (`422` `.py` + `14` data/seed/yaml), including:
  - Root `hbllm/hcir/`: 49 files (`SEMANTIC_REVIEWED`)
  - `adapters/`: 11 files (`SEMANTIC_REVIEWED`)
  - `algorithms/`: 10 files (`SEMANTIC_REVIEWED`)
  - `capabilities/`: 20 files (`SEMANTIC_REVIEWED`)
  - `grounding/`: 97 files (`SEMANTIC_REVIEWED`)
  - `kernel/`: 40 files (`SEMANTIC_REVIEWED`)
  - `language/`: 61 files (`VERIFIED_RUNTIME` for LICC-verified files + `SEMANTIC_REVIEWED` for interface/bridge & `BASELINE_RECORDED` files)
  - `memory/`: 2 files (`SEMANTIC_REVIEWED`)
  - `planning/`: 29 files (`SEMANTIC_REVIEWED`)
  - `reasoning/`: 31 files (`SEMANTIC_REVIEWED`)
  - `seed/`: 11 files (`SEMANTIC_REVIEWED`)
  - `skills/`: 8 files (`SEMANTIC_REVIEWED`)
  - `snn/`: 17 files (`SEMANTIC_REVIEWED`)
  - `stores/`: 10 files (`SEMANTIC_REVIEWED`)
  - `world/`: 40 files (`SEMANTIC_REVIEWED`)
- **Entrypoint Reachability (Static AST BFS from `bootstrap.py`, `dialogue_service.py`, `store_wiring.py`, `api.py`, `cognitive_registry.py`, `mcp_server.py`, `cli/main.py`):** `344 / 422` `hbllm/hcir/*.py` modules statically imported; `78` modules are lazy/optional/experimental/unused adapters (`adapters/*`, `grounding/audio/*`, `delta_transport.py`, etc.).

---

## 2. Baseline Verification & Benchmark Runs (`89c04d73`)

### A. Static Checks, Architecture Gates & Rust Tests
- **Diagnostics & Kernel Status:** `.venv/bin/python -m hbllm diagnostics` & `kernel status` -> `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `10/10` Rust crates compiled, `0` divergences.
- **Architecture Invariants:** `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q` -> **`67 passed`** (`AGENTS.md` `22,379` bytes `< 24 KB`).
- **Pure-HCIR Graduation Gate:** `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_pure_hcir_graduation_gate.py -q` -> **`1 passed`**.
- **Lint, Format, Typecheck & Security:**
  - `.venv/bin/ruff check .` -> `All checks passed!`
  - `.venv/bin/ruff format --check .` -> `1612 files already formatted`
  - `.venv/bin/mypy . --no-error-summary` -> `Success` (0 errors)
  - `.venv/bin/bandit -r hbllm/ plugins/ -c pyproject.toml --severity-level medium -q` -> `0` failed issues (exit `0`)
- **Rust Workspace:**
  - `cargo fmt --all -- --check` & `cargo clippy --workspace -- -D warnings` -> **PASSED**
  - `PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features` -> **PASSED** across all 10 crates. *(Note: running without `PYO3_PYTHON=.venv/bin/python` fails on macOS because system `python3` is 3.10 vs `abi3-py311`.)*

### B. Performance Profile & Dev Benchmark Suite
- **Strict Substrate & E2E Profile (`.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` on idle CPU):**
  - Graph Snapshotting (500 nodes): Python `7.749 ms` vs Rust `0.021 ms` (`369.0x`, parity `MATCH`)
  - Topological Components (`32x32`): Python `2.098 ms` vs Rust `0.116 ms` (`18.1x`, parity `MATCH`)
  - Collision Cone Sweep (5 trajectories): Python `0.002 ms` vs Rust `0.002 ms` (`MATCH`)
  - A* Geodesic Path (`30x30`): Python `5.313 ms` vs Rust `0.107 ms` (`49.7x`, parity `MATCH`)
  - Empirical Decisional Cycle (`n=30`): `p50=0.235 ms`, `p95=0.241 ms` (`<= 10.0 ms` PASSED)
  - End-to-End `32x32` Cognitive Cycle (`steps=20`): Wall `p50=4.04 ms`, `p95=10.08 ms`, `max=11.37 ms` (`<= 45.0 ms` PASSED); CPU `p50=4.05 ms`, `p95=9.03 ms`, `max=9.48 ms`
- **Dev Suite (`.venv/bin/python -m hbllm bench dev --fuzzy-grounding --fuzzy-reasoning`, report [`dev_handcrafted_20261217_102421.json`](../dev/dev_handcrafted_20261217_102421.json)):**
  - Zero-shot (`n=80`): `generality=0.7130`, `solve_rate=0.9375`, `95% CI=[0.8619, 0.973]`, `deaths=5 (exploration=0)` (`grid_nav_dev=0.75`, `grid_push_dev=1.0`, `continuous_reach_dev=1.0`, `symbolic_rules_dev=1.0`)
  - Cross-seed transfer (`n=76`): `transfer_solve_rate=1.0000`, `skills=468`
  - Latency: `p50=22.33 ms`, `p95=103.60 ms`
  - Reference baselines on identical dev suite: `random=0.0292 (1/80)`, `fatal_memory_bfs=0.4171 (24/80)`, `dyna_q=0.0797 (3/80)`, `rules_known_planner=0.8630 (77/80)`, `object_centric_hypothesis=0.8033 (67/80)`, `oracle=0.8877 (80/80)`, `no_grounding=0.1171 (3/80)`, `demonstration=0.7986 (3/4)`.
- **Note on CLI subcommands:** `python -m hbllm bench independent` is not a CLI subcommand (`widened_dev`, `independent`, and `novelty` are suites under `benchmarks/suites/*.yaml`, distinct from `hbllm bench dev` / `language-eval`).

---

## 3. Finding Reproductions & ADR 012–018 Classification

### A. Contract Defect Reproductions (`NCIO-001`–`NCIO-019`)
Executed via standalone probe on pinned `89c04d73`:
- **Reproduced (18):** `NCIO-001` (overwrite + stale `action_id`), `NCIO-002` (unscoped no-focus `FrozenGraphView` exposing cross-tenant/forgotten nodes), `NCIO-003` (`confidence=0.0 -> 1.0` + `"all "` substring fact drop), `NCIO-004` (`0.05`-confidence mixed `is`/`has`/`can` generalized at `conf=1.0`), `NCIO-005` (word-overlap abduction fallback with `evidence_refs=[]`), `NCIO-006` (AND hyperedge `A+B->C` split so `A` alone proposed transitive edge), `NCIO-007` (1-hop sensitivity with fixed `conf=0.8`), `NCIO-008` (weak `0.2` obs -> `{open:1.0}` + absent likelihood default `1.0`), `NCIO-009` (repeated identical probe confirms `1.0` + missing `did_move` falsifies), `NCIO-010` (2 eligibility coincidences directly register causal rule in `TransitionKnowledgeBase`), `NCIO-011` (`budget_fit=0.5` admits 150ms estimate over 100ms budget), `NCIO-012` (wrong-answer operator gets `reliability=0.525`), `NCIO-013` (executive cycle applies `+1.0` reward without goal completion check), `NCIO-014` (`SkillCompiler` promotes `ACTIVE`, `success_rate=1.0` without behavioral eval), `NCIO-015` (`num_simulations=0` still runs 16 simulations via `max(16, 0)`), `NCIO-016` (zero-cost `noop` receives invented `info_gain=0.4`, `future_val=0.8`), `NCIO-017` (`AnalogyOperator` proposes `CAUSES` edges directly in source when structural match succeeds), `NCIO-019` (`SpecializationBenchmark` ignores `_expected` and prints literal `"800.0 ms (LLM)"`).
- **Partially Mitigated (1):** `NCIO-018` (`SimulationOperator` cleanly labels `assessment_mode="heuristic_advisory"` and `authoritative_dispatch_gate=False`, `conf=0.3`, while `planning/hierarchical.py` still emits fixed constants `0.82`–`0.92` and drops `>64x64` obstacles).
- **Additional Line-by-Line Findings (`NCIO-023`–`NCIO-040`):** Cataloged in [`NCIO_FINDING_REGISTER.csv`](NCIO_FINDING_REGISTER.csv), notably P0 gaps in `interpreter.py` (`Opcode.UNIFY` missing `_filter_matches_by_tenant`), `counterfactual_planner.py` (forked `ASSERT` without `branch_name` mutating main workspace), `normative.py` (`MODIFY_NODE` constraint bypass), `transaction_manager.py` (strict-mode `rollback()` failure + `_drain_events` race), `capability_sandboxing.py` (`open(int_fd)` audit hook bypass), `memory_capabilities.py` (unsandboxed host FS read + `admin_override` param), `web_capabilities.py` (missing `ProxyHandler({})` SSRF bypass), `library_learner.py` / `option_discovery.py` (global `receipt_key` collision & unscoped outbox recovery), `actions/gateway.py` vs `renderers.py` (`text` vs `utterance_text` mismatch), and `universal.py` (`exhausted_fallback` unvetted action dispatch).

### B. ADR 012–018 Implementation Classification (at `89c04d73`)
| ADR | Title | Current Status in Source |
|---|---|---|
| **ADR 012** | Verified State and Execution Evidence | **Partial** — `ReceiptStore` v4 digests, `CommitAuthorityRegistry`, `replay_debugger` isolation, and `ActionValidationGateway` exist (`HB-001..017` closed), but `transaction_manager` strict `rollback()` fails (`NCIO-026`), Rust `hash_edge` drops properties/order (`NCIO-037`), and `gateway.py`/`renderers.py` mismatch (`NCIO-031`). |
| **ADR 013** | Verified Executable Knowledge Lifecycle | **Partial** — `stream_verifier` CFG dataflow, `LibraryLearner` inbox & MDL, and `ConstitutionalVerifier` supersession checks exist, but `SkillCompiler` still promotes `ACTIVE` on static check alone (`NCIO-014`), `library_learner` has global `receipt_key` & pre-commit promotion (`NCIO-030`), and `skill_chunker`/`declarative`/`skill_store` omit `verify_stream`. |
| **ADR 014** | Unified Belief, Evidence and Causal Semantics | **Partial** — `EpistemicRealizationPolicy`, 4-valued `TruthState`, `EpistemicExperimentSelector`, and causal mediation exist, but `WorldBeliefGraph` mixes additive/order-dependent fusion (`NCIO-008`), `CausalDiscoveryEngine` falsifies on missing `did_move` (`NCIO-009`), SNN promotes coincidence (`NCIO-010`), and truth maintenance lacks cross-graph retraction. |
| **ADR 015** | Resource-Bounded Reflective Cognition | **Partial** — `CognitiveBudget`, `ResourceBudget`, and `OperatorRegistry` exist, but `UnifiedReasoningRuntime` snapshots before budget gate, `registry.py` learns execution status rather than correctness (`NCIO-011`, `NCIO-012`), `ExecutiveController` drops commit/goal correlation (`NCIO-013`), and SNN `ReasoningNetwork.evaluate()` mutates STDP on read (`NCIO-036`). |
| **ADR 016** | Open-World Semantic and Multimodal Generalization | **Partial** — LICC `MeaningIR` / `ResponsePlan` / `ClaimVerifier` (`ADR 019–023`) and multimodal grounding stacks exist, but cross-modal clock/SR mismatches (`NCIO-021`), `ObservationEnvelope` validation gaps, `MeaningIR` -> `UnifiedReasoningRuntime` split (`NCIO-020`), and table/repair verifier gaps (`NCIO-034`) remain. |
| **ADR 017** | Concurrent and Federated Trust Boundaries | **Partial** — `PrincipalContext`, `RBAC`, `DelegationGrant`, `SQLiteEventStore` `write_fence` (`LA-02`) exist, but `PostgresEventStore.compact()` lacks `pg_advisory_xact_lock` & tenant partitioning (`NCIO-038`), `normative.py` skips `MODIFY_NODE` (`NCIO-025`), and sandbox audit hooks allow `open(int_fd)` (`NCIO-027`). |
| **ADR 018** | Autonomous Micro-Action Discovery & Developmental Skill Hierarchy | **Partial** — `AffordanceDiscovery`, `ConditionedActionDynamics`, `LibraryLearner`, and `OptionDiscovery` exist, but lack unified authorized reversible experimentation, independent held-out behavioral validation prior to `ACTIVE`, and clean negative learning (`NCIO-014`, `NCIO-030`). |

---

## 4. Known Environmental Blockers & Baseline Limitations
1. **macOS Host vs Linux/PostgreSQL CI:** Live PostgreSQL (`test_postgres_stores_live.py`) and Linux `bwrap` / `RLIMIT_AS` namespace isolation require Ubuntu/Linux CI (`tests/integration/`).
2. **Pre-existing Synthetic Benchmark Gaps:** `hbllm/benchmarks/runner.py` (`SpecializationBenchmark`) and `language_suite_f.py` (`450` constant-probe loop iterations) are non-certifying baselines (`NCIO-019`, `NCIO-040`).
3. **Human Evaluation Panel & External LLM Comparator:** Not yet executed; remains deferred until NCIO-7 with explicit opt-in isolation.

