# HBLLM — Remaining Work & Hugging Face Knowledge Ingestion Guide

> **Baseline:** Branch `audit/2026-12-02-remediation` (10 remediation commits on top of `master` addressing all P0, P1, P2, and initial P3 items from [`reports/audit/2026-12-02_full_project_audit.md`](../../reports/audit/2026-12-02_full_project_audit.md)).

---

## 1. Completed Baseline (`audit/2026-12-02-remediation`)

The following audit waves are implemented, verified, and committed:

- **P0 Security, Multi-Tenancy & Data Integrity (`e26845aa`):** Live HTTP routing via per-tenant `CognitiveSystemRegistry`, fixed FastAPI middleware ordering, `sys_execute()` routed through `capability_resolver.resolve_and_execute()`, JSON/msgpack `spawn` sandboxing, fail-closed `SQLiteEventStore` HMAC/chain verification, tenant scoping on `CALL`/`UNIFY`/`WAIT`/`POST /v1/feedback`, Studio/Edge topic lockdown, and aligned prod configs.
- **P1 Core Correctness, Rust Safety, Packaging & ABI (`7ff4e130`, `bb074414`):** Rust `compute_kernel`/`simulation_engine`/`semantic_search`/`data_tools`/`perception` FFI hardening, true node/edge removal + BLAKE3 parity in `rust/hcir_graph` & `NativeGraphAdapter`, `fork()` query-engine rebind, out-of-core `HybridSpanIndex` RAM fix, wheel asset inclusion (`language/profiles/*.json`, `benchmarks/tasks/*.json`), fast wheel AST/import check, `13/13` Rust crate ABI gate, and `--strict` CI substrate gate (`Combined Decisional Cycle p95 = 0.190 ms`).
- **P2 Architecture & Hygiene (`9a25a28c`, `b32e7d11`):** Tenant-filtered workspace hydration, cascading node removal in Python `NativeGraphAdapter`, `AGENTS.md` / `README.md` / `SECURITY.md` synchronization, CLI diagnostics & kernel status fixes.
- **P3 Persistence, Strict Typing, Evals & Guardrails (`afa8aca8`, `5ffbde04`, `9e2c23aa`, `e894b004`):** `PostgresEventStore` & `PostgresSpanStore` implemented and wired into `bootstrap.py` (`store_wiring.py`) and `CognitiveSystemRegistry` (`HBLLM_DATABASE_URL`), strict `mypy` overrides enabled on `hbllm.hcir.stores.*`, `hbllm.hcir.kernel.*`, `hbllm.runtime.bootstrap`, `hbllm.runtime.store_wiring`, and `hbllm.serving.cognitive_registry`, multilingual held-out suite (`benchmarks/suites/language_multilingual_heldout.yaml`), and `MAX_NEW_MODULE_LINES = 2600` LOC ceilings on oversized modules.

---

## 2. Prioritized Remaining Work

### Tier 1 — High-Impact Engineering & Production Scale

1. **Modular Decomposition of the 4 LOC-Capped Modules (`<= 2,600 LOC` target):**
   - `hbllm/hcir/planning/universal.py` (3,792 LOC) — split planning phases, skill compilation, and replace the module-global 1-worker `_EXECUTOR` with a per-system or context-scoped executor.
   - `hbllm/drivers/cognitive_blackbox.py` (3,762 LOC) — split episode/runner adapters, state serialization, and telemetry helpers.
   - `hbllm/hcir/sexpr.py` (3,573 LOC) — split iterative parser/serializer from node codecs and digest helpers.
   - `hbllm/serving/api.py` (3,535 LOC) — split router modules (`chat`, `large_io`, `studio`, `admin`), classify fallback reasons explicitly, scrub raw utterances from `INFO` logs, and clean up streaming bus subscriptions on disconnect.
2. **Live PostgreSQL & Multi-Replica Helm Readiness:**
   - Run live `psycopg` integration tests in CI against a real PostgreSQL container exercising `PostgresEventStore`, `PostgresSpanStore`, and concurrent `CognitiveSystemRegistry` workers.
   - Transition `helm/hbllm/values-production.yaml` from `replicaCount: 1` + `Recreate` to `replicaCount >= 2` + `RollingUpdate` once PostgreSQL persistence is enabled in deployment tests.
   - Either wire `HBLLM_BUS_BACKEND=redis` in `_boot_brain()` + include `redis` in the runtime image (`Dockerfile`), or remove the dead configuration option.
3. **Dead / Orphan Code & Dual-Stack Consolidation:**
   - Audit and retire or wire the 21 zero-importer modules outside `hbllm/hcir/`, the 20/23 unused `hbllm/hcir/snn/` modules, and the 3 unused Rust crates (`hbllm_confidence`, `hbllm_policy_eval`, `hbllm_network_utils`).
   - Consolidate or retire the legacy `hbllm/memory/` stack in favor of `TieredWorkspace` + `ISpanStore`.
4. **Decide SGE / `CorticalGroundingBridge` Fate:**
   - Either properly wire `CorticalGroundingBridge` into `UniversalSymbolicPlanner` (fixing `ctx=None` calls and deleted `HCIRSymbolicWorldTheory` references) and demonstrate `Δ > 0` on appearance/scale-shifted closed-loop tasks, or set `enable_grounding=False` by default.

### Tier 2 — Domain Purity, Language, Training & Static Analysis

1. **Invariant #7 & #9 Purity Cleanup:**
   - Relocate domain-specific chess evaluation heuristics (`adversarial_kinematics.py` and `rust/simulation_engine/src/adversarial_search.rs`) into `plugins/chess_adapter` (or learnable priors).
   - Move hardcoded English verb/regex dispatch tables from `hbllm/hcir/kernel/command_dispatcher.py` and `hbllm/hcir/language/core/discourse.py` into declarative `seed/constructions_*.yaml` programs.
   - Complete the 4-step unknown-instruction `QUERY`/`WAIT` resolution path across `compiler.py` and `TieredWorkspace` persistent/working tiers.
2. **Hugging Face Streaming Ingestion Adapter (See §3):**
   - Build a streaming adapter (`datasets.load_dataset(..., streaming=True)`) feeding `OutOfCoreTrainingCorpus` (`hbllm/training/out_of_core_training.py`) and `ReadingCurriculumIngestor` (`hbllm/hcir/language/reading_curriculum.py`) in bounded batches with URL/hash deduplication, length/quality filtering, and optional batched PostgreSQL transactions.
   - Address `HybridSpanIndex` memory scaling (eviction/sharding or on-disk inverted index for >1M spans) so multi-million-document ingestion does not exhaust RAM with Python posting lists.
3. **Remaining Correctness Edge Cases:**
   - `hbllm/hcir/planning/output_compiler.py`: detect same-wave sibling contradictions and run contract/contradiction checks on resumed units; align DPO `chosen`/`rejected` truncation limits.
   - `hbllm/hcir/validation.py` (`GraphValidator._check_dependency_cycles`): fix missed 2-node cycles when a node carries a sibling edge.
   - Bind `ContextNavigatorOperator` via `bind_substrates()` in the default operator registry.
   - Secure `plugins/hbllm_telegram` (require allowlisted user/chat auth) and clean up stale `hbllm.experiment.statistics` imports in `babyai_adapter`.
4. **Static Analysis Ratchet Expansion:**
   - Progressively move `hbllm.serving.*`, `hbllm.hcir.world.*`, `hbllm.hcir.planning.*`, and `hbllm.hcir.language.*` into strict `[[tool.mypy.overrides]]` in `pyproject.toml`.
   - Expand `tests/unit/architecture/test_structural_debt_ratchet.py` and `test_homoiconic_invariants.py` to scan all of `hbllm/hcir/**` and `adapters/`.

### Tier 3 — Algorithmic Capability & Benchmark Research

1. **Benchmark Triage & Sealed Held-Out v2 Refresh:**
   - Triage the `dev` suite regression (`grid_nav`, `one_shot_imitation`), commit reproducible JSON reports for `widened_dev` and Large-IO (`500k+`/`1M+`), and cut a fresh sealed `eval-*` Held-Out v2 milestone.
2. **Closed-Loop Generalization & Transfer:**
   - Improve `widened_dev` scores on `long_horizon` (`0.35`) and `stochastic_dynamics` (`0.45`, `20.8%` deaths).
   - Eliminate negative cross-seed transfer on `heldout` `partial_observability` (`80.0% -> 52.6%`).
3. **External Baselines:**
   - Add automated Stockfish Elo benchmarking for `plugins/chess_adapter` and expand mathematical theory-discovery evaluation beyond smoke tests.

---

## 3. Learning from Hugging Face Datasets (Pure-HCIR Only)

HBLLM focuses strictly on **Pure-HCIR out-of-core symbolic cognition** (no LoRA adapters and no neural LLM weight pretraining):

- **Pure-HCIR Out-of-Core Ingestion (`OutOfCoreTrainingCorpus` + `ReadingCurriculumIngestor` + `HybridSpanIndex` + `plugins/hbllm_hf_trainer`):**
  - **How it works:** Deterministic, CPU-only, single-pass ingestion. Documents are streamed cleanly via `plugins/hbllm_hf_trainer`, chunked into `ISpanStore` (`SQLiteSpanStore` / `PostgresSpanStore`), indexed in `HybridSpanIndex` + `HierarchicalCorpusIndex`, and parsed into structured propositions (`is_a`, `causes`, `requires`, `enables`, `has_property`) committed into `TieredWorkspace` (`ConceptNode`, `BeliefNode`) and `LexicalOntologyStore`.
  - **Knowledge acquisition speed:** **Orders of magnitude faster than gradient-trained LLMs on clean factual/educational text.** Once a batch finishes ingesting on CPU, spans and extracted causal/taxonomic triples are immediately queryable and usable by symbolic reasoning and `ContextNavigatorOperator` — zero multi-epoch gradient descent required.
  - **Current practical limits:**
    - **Scale & Storage:** Easy for **10k–5M curated clean documents** via `plugins/hbllm_hf_trainer/`.
    - **Noise Sensitivity:** `ReadingCurriculumIngestor` relies on deterministic construction/regex patterns. Dirty web scrapes (boilerplate, SEO spam, ads, fragmented HTML) pollute the graph or extract low-value triples.
    - **RAM / Throughput:** `HybridSpanIndex` keeps inverted posting dictionaries in RAM, and `SQLiteSpanStore` / per-proposition transactions limit single-node ingest throughput on multi-TB crawls without batched Postgres writes + sharded/on-disk postings.

### Recommended Hugging Face Dataset Strategy

- **Start small and high-signal (Pure-HCIR):**
  - Clean encyclopedic & textbook prose: `wikimedia/wikipedia` (subset), Simple English Wikipedia, `HuggingFaceTB/cosmopedia` (textbook/wiki synthetic subset), `HuggingFaceFW/fineweb-edu` filtered to high educational score (`score >= 4`).
  - Domain & reasoning corpora: OpenStax textbooks, `allenai/sciq`, `openai/gsm8k`, `hendrycks/competition_math` (for `MathematicalCorpusEngine` / symbolic reasoning).
- **Avoid for raw symbolic ingestion:** Unfiltered CommonCrawl / RedPajama / raw web dumps unless pre-filtered for clean declarative sentences and deduplicated first.

> Repository baseline prepared for **`v0.1.0`** Pure-HCIR release with wiped local knowledge stores (`~/.hbllm/` and repo `data/` / `checkpoints/` / `*.db`).

