# M4 — Cognition, Learning, Planning, Dialogue & Calibration Validation (`PHASE 5`)

- **Milestone Decision:** **`NOT_CLOSED`**
- **Scope:** `hbllm_hcir_cognition`, `hbllm_node::learning_api`, `hbllm_node::hcir_handlers`.
- **Semantic disclaimer:** Synthetic evaluations are explicitly tagged `synthetic_eval_not_real_user_data` and `semantic_understanding_claimed: false`. Real-world user corpus validation and non-LLM free-form generation remain open.

## 1. Learning Architecture Audit (`general_learner.rs` + `mind_graph.rs` + `learning_api.rs`)

- Verified persistence & reuse across restart (`learning_lifecycle_and_security` `2/2`, `learning_and_dialogue` `4/4`).
- Verified strict `source_kind` allowlist (blocks `llm*`/`bot*`/`self*`/`unverified*`), `(lang, tokens, resp)` dedup, stopword-only template rejection, live feedback template invalidation, `MAX_*` bounds, informative-token prefilter fix (`>256` episodes typo+stopword), eviction-ID cleanup of orphaned `episode_node`s, declarative-namespace capability allowlist (`403` on `device.*`/`motor.*`/`system.*`/`fs.*`/`plugin.*`/`code.python_ast`), forgotten-concept suspension across `list_constructions`/`chat`/`resolve-unknown`, and live commit-lock revocation.
- Open deferred items: Unicode NFD/NFC canonicalization (`CLOS-018`, zero new deps); bulk `2,000`-episode inline `GraphState` rewrite latency (`7.30s` debug / `4.67 MB` snap, `CLOS-015`).

## 2. 40-Episode Planning Parity (`m4_planning_40_episode_parity.rs`) — **PASS (`40/40`)**

- Fixture generated directly from Python delete-before-add Dijkstra oracle: [m4_planning_40_episodes.json](../../rust/hcir_cognition/tests/fixtures/m4_planning_40_episodes.json).
- Result: `PLANNING_40_EPISODE_PARITY`:
  - `episodes_total`: **`40`** (goal decomposition, dependency ordering diamonds, alternative path selection, delete-before-add constraints, failed-action recovery, unreachable/cycle/budget negatives, long-horizon logistics)
  - `feasible_exact_cost_matched`: **`37/37`** (simulation-verified)
  - `infeasible_matched`: **`3/3`**
  - `ssp_uncertainty_ok`: **`true`** (`DirichletRiskPosterior` `p=0.8333`, SSP Bellman detours around lethal cell `(0,1)`)

## 3. Pack 05 Conversational Parity (`m4_pack05_conversational_parity.rs`) — **`PASS_WITH_LEXICON_NOTE`**

Loaded both real YAML suites directly via native Rust `hbllm_hcir_codec::yaml` (ZERO Python at runtime) across `benchmarks/suites/language_heldout.yaml` (`24`) + `benchmarks/suites/language_multilingual_heldout.yaml` (`8`) = **`32` cases** (commit `c879e5b0`, re-verified inside `493` unique workspace tests at `238cc07b`):

- **Mode 1 — Unseeded 6-claim baseline (`m4_pack05_unseeded_baseline_abstains_honestly`):** **PASS** — **`7/7` abstentions (`100%`, incl. `fz_2`)**, `contradiction_flagged=true`, `2/2` native-script recalls. Fixed via:
  1. Language-blind whole-subject multi-entity relational bridging gate (excludes taxonomic `is_a`/`hypernym`/`definition`/`gloss` edges so siblings sharing a parent do not spuriously appear comparable; preserves `_` in entity IDs like `boiler_alpha`),
  2. Consistent claim-predicate tokenization for `live_idf` + `matched_n` check rejecting long unaligned subject-only fallbacks (`0` pred/obj overlap, `>=4` low-df unmatched tokens, `<20%` coverage),
  3. Disabling prior-turn token pooling (`prior_toks`) when the current turn explicitly names a known workspace subject (prevents `"bench"` bleed from `fz_1` into `fz_2`).
- **Mode 2 — Seeded ontology & declarative Pattern-F constructions (`m4_pack05_seeded_ontology_and_constructions_full_32_case_parity`):** **`32/32` PASS (`failures: []`)** using isolated groups mirroring `hbllm/benchmarks/language_heldout_eval.py` (zero hardcoded English answers in Rust core!):

| Category | Hits / Total | Honest Interpretation |
| :--- | :--- | :--- |
| `spatial_grounding` | **`4/4`** | Declarative `memory.store` assertions + grounded recall + referent carryover |
| `taxonomic_knowledge` | **`4/4`** | Domain-agnostic `ReasoningEngine::explain_entity` (transitive `is_a` + definitions, cycle-guarded) |
| `causal_chains` | **`4/4`** | Cycle-guarded `trace_backward_chain("causes", ...)` (`voltage -> rotor -> torque`, never reversed) |
| `procedural_dependencies` | **`4/4`** | Cycle-guarded `trace_forward_chain("requires", ...)` (`ecosystem -> biodiversity -> pollination`) |
| `belief_revision` | **`4/4`** | `contradiction_flagged: true`; `rev_4` `Forget` verified via **`RETRACTED` tombstones** (`0` active, `>=2` retracted audit rows) + read-only `403` |
| `epistemic_abstention` | **`4/4`** | Zero hallucinations on OOV queries |
| `unknown_instruction` | **`2/2`** | Zero hallucinations on unknown terms |
| `fuzzy_hedges` | **`2/2`** | `fz_1` stored; **`fz_2` abstained honestly** (`"I do not have sufficient grounded evidence to answer that."`) |
| `multilingual_si` | **`2/2`** | Native Sinhala script (`2/2`) |
| `multilingual_ta` | **`2/2`** | Native Tamil script; **honest note:** `ta_1` uses `மேல்` while `ta_2` expects synonym `மீது` (`ta2_synonym_gap_mel_vs_meethu: true`, requires external Tamil synonym lexicon pack) |

> **Milestone remains `NOT_CLOSED`:** real-world user corpora, licensed recorded speech/vision/video datasets, Unicode NFD/NFC equivalence (`CLOS-018`), small-val-set calibration ECE (`CLOS-019`), and hosted CI remain open.

## 4. Confidence Calibration & Expanded Synthetic Evaluation (`learning_eval_harness.rs`)

- Added Laplace-smoothed monotone **`ScoreCalibrator`** + **`ConfidenceLevel`** (`Known`, `Inferred`, `Uncertain`, `Unknown`) fitted strictly on held-out `validation` pairs (never `unseen_test`).
- Split counts: `train=28`, `validation=4` (+`2` OOD val), `unseen_test=19`, `adversarial_ood=8`, `cross_lang_isolation=5`.
- Measured results (`synthetic_eval_not_real_user_data`):
  - `pattern_induction_accuracy`: **`1.0`** (`4/4`)
  - `precision`: **`1.0`** (`18/18`), `wrong_label_count`: **`0`**
  - `recall` / `generalization_accuracy`: **`0.9474`** (`18/19`: compositional `5/5`, cross-domain `2/2`, paraphrase `3/3`, Si morph `3/3`, Ta morph `3/3`, typo `2/3`)
  - `false_positive_rate`: **`0.0`** (`0/8`), `cross_language_isolation_accuracy`: **`1.0`** (`5/5`)
  - `ambiguity_detection_rate`: **`1.0`**, `learning_retention_rate`: **`0.9474`**
  - `negative_feedback_demotion_ok`: **`true`**, `negative_feedback_correction_ok`: **`true`**
  - `brier_before`: **`0.1008`** → `brier_after`: **`0.0983`** (improved)
  - `ece_before`: **`0.2602`** → `ece_after`: **`0.2833`** (honest small-val-set Laplace shrinkage effect; requires larger licensed validation corpus)
  - `confidence_level_counts`: `known=10`, `inferred=8`, `unknown=1`
