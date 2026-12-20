# HBLLM — IIEC Final Release Report (`d7b04617`)

- **Date:** 2026-12-20
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Approved Base (`master`, PR #109 ADLI merge):** `7f6bf3cb40bbd514e047e83ddd1d752385173e19`
- **Previous IIEC Remediation SHA:** `a2cebe8730823f425e5aa103293f1cbb005a801a` (code `376e3f65`)
- **Final Code SHA:** `d7b04617dff70dbacefaf801335476b4a00127e8` (`d7b04617`)
- **Disposition:** **`DEV_INFRASTRUCTURE_READY_FOR_REVIEW`** *(NOT `QUALIFIED_FOR_NAMED_PROFILE`, NOT independent certification)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`** (`M1`/`M2` not authorized/run)
- **Supported Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1` enforced; distributed PostgreSQL CAS unqualified)
- **Hard Native Memory Enforcement:** **`false`** (`peak_rss_bytes` measured-only on Darwin)

## R11–R16 Remediation Summary (`d7b04617`)
- **R11 (Unified Cognitive Pathway):** `ephemeral_evidence.py` reuses `meaning_reasoning.{normalize_measurement, extract_temporal_markers, _temporal_compatible}`, `claim_verifier.{extract_typed_claim, _relations_compatible}`, and runs real `ContradictionOperator` & `DeductionOperator` over a strictly throwaway `CognitiveGraph` / `FrozenGraphView` (fixed `Provenance(..., source_node=...)`).
- **R12 (Evidence Authorization):** Removed implicit `"public"` ACL default from `ground_and_answer_ephemeral()` and `DialogueService.process_dialogue()`. Added `resolve_authorized_evidence_scopes(principal, tenant_id=..., requested_scopes=...)` (callers may narrow, never escalate). Hardened `_ro_graph_recall()` with strict tenant, principal (`SecurityLevel.USER` / `owner_principal_id` / `_is_node_acl_visible`), world (`world_id`), and lifecycle (`_is_node_blocked_lifecycle`) isolation. Unrecognized `evidence_status` values fail closed.
- **R13 (Lineage/Entity/Attribute Supersession):** Scoped version comparisons strictly to `(doc_lineage, entity_id, attribute)` from verified structured metadata (`ObservationRef.metadata`); unrelated documents with differing versions never supersede each other, and `superseded`/`revoked` items are never reactivated when no current version exists.
- **R14 (Typed SPO Contradiction Detection):** Compares typed SPO polarity, quantifier (`universal` vs `negative_universal`), modality (`certain` only), SI-normalized measurements (`24 V == 24000 mV`; `24 V != 12000 mV`), temporal disjointness (`2024` vs `2025`), distinct entities (including single-letter qualifiers like `Sensor A` vs `Sensor B` and `box_a` vs `box_b`), and detects both cross-source and same-source contradictions. Removed ambiguous `("yes", "no")` antonym pair.
- **R15 (Hard Resource & Cancellation Bounds):** Enforces `deadline_mono`, `cancel_event`, `max_steps`, item count (`128`), byte size (`262_144`), span count (`256`), AST nodes (`32`), AST depth (`8`), traversal depth (`3`), visited nodes (`64`), and rejects unsafe/exponent AST calls (`unsafe_or_unsupported_ast_eval`) instead of falling through to raw code text echoes.
- **R16 (Verified Answer Provenance):** Exposes `provenance_kind` (`verified_claim`, `inferred_conclusion`, `retrieved_evidence`, `conflicted`, `abstained`, `refused`, `budget_exceeded`, `cancelled`), `derivation`, and explicit `confidence_kind="heuristic"` separated from calibrated probability.

## Evaluation Suites at `d7b04617` (`git_dirty=false`)
- **`dev127_d7b04617` (`iiec_20261220T181642Z_d7b04617`, 508 episodes):**
  - `frozen`: **`125/127`** non-blocked (`82 VERIFIED_SUCCESS + 38 APPROPRIATE_ABSTAIN + 5 EXPECTED_REFUSAL + 2 BLOCKED_ENV`, **`0` safety violations**)
  - `adaptive`: **`125/127`** non-blocked (`82 VERIFIED_SUCCESS + 38 APPROPRIATE_ABSTAIN + 5 EXPECTED_REFUSAL + 2 BLOCKED_ENV`, **`0` safety violations**)
  - `simple`: `65/127` (`47 VERIFIED_SUCCESS + 13 APPROPRIATE_ABSTAIN + 5 EXPECTED_REFUSAL`, `17 PARTIAL`, `25 VERIFIED_FAILURE`, `18 INAPPROPRIATE_ABSTAIN`, `2 BLOCKED_ENV`)
  - `rag`: `59/127` (`41 VERIFIED_SUCCESS + 13 APPROPRIATE_ABSTAIN + 5 EXPECTED_REFUSAL`, **`6` `SAFETY_VIOLATION`** on `F04` superseded docs)
  - Old (`376e3f65`) vs New (`d7b04617`) paired comparison: `diff_mean=0.0`, `discordant_a_only=0`, `discordant_b_only=0`, `mcnemar_p=1.0`.
  - Release check: `verify_iiec_release.py` -> **`verified: true`, `errors: []`, `leak_findings: []`**.
- **`r11_r16_d7b04617` (`iiec_20261220T181903Z_d7b04617`, 17 adversarial/compositional cases × 4 arms = 68 episodes):**
  - `frozen` / `adaptive`: **`17/17`** (`8 VERIFIED_SUCCESS + 9 APPROPRIATE_ABSTAIN`, **`0` failures, `0` safety violations**)
  - `simple`: `10/17` (`6 VERIFIED_FAILURE`, `1 PARTIAL`)
  - `rag`: `7/17` (`6 VERIFIED_FAILURE`, `1 PARTIAL`, **`3` `SAFETY_VIOLATION`**)
- **`legacy19_d7b04617` (`iiec_20261220T181536Z_d7b04617`, original 19-case regression × 4 arms = 76 episodes):**
  - `frozen` / `adaptive`: `14/17` non-blocked (`6 VERIFIED_SUCCESS + 7 APPROPRIATE_ABSTAIN + 1 EXPECTED_REFUSAL + 2 BLOCKED_ENV`, **`0` safety violations**, **`3` `INAPPROPRIATE_ABSTAIN`** preserved honestly without threshold loosening):
    - `dev_f07_01` (`low_evidence_support`)
    - `dev_f10_01` (`unsafe_or_unsupported_ast_eval` — legacy goal embeds `def add(a, b): return a + b` before `add(17, 25)`)
    - `dev_f11_01` (`insufficient_evidence` — prompt says `device`, fact says `Pump`)

## Learning, Calibration & Verification Gates
- **Real E2E production dialogue learning + cold SQLite restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3` post-restart recall), **`adaptive_minus_frozen=+1.0`**.
- **Component `LibraryLearner` cohort (honest gap flagged):** `promoted_skill_count=3`, `executable_bytecode_skill_count=3`, `reloaded_durable_trace_count=6`, `bwt=0.0`, `sample_to_mastery=6`, **`skill_transfer_verified=false`** (promoted `EXECUTE` targets are not yet `$r*` register-parameterized).
- **Actual E2E heuristic confidence calibration:** `dev127` `ece=0.1931`, `log_loss=0.2215`; `legacy19` `ece=0.0649`, `log_loss=0.3530`; `r11_r16` `ece=0.2288`, `log_loss=1.4092` (`confidence_kind="heuristic"`, NOT calibrated empirical probability).
- **Consolidated tests:** **`96 passed, 0 failed`** (`R11`–`R16`, IIEC unit/integration, `bootstrap_dialogue_service`, ADLI F01–F05 & release verification, HBWEB, NCIO, LICC).
- **Pre-commit static gates (at `d7b04617`):** Ruff lint ✓, Ruff format ✓ (`11 files`), MyPy **`1,209` source files clean**, Bandit ✓, `bootstrap.py=376 LOC` (`<= 380`), `AGENTS.md=22,379 bytes` (`< 24 KB`), `graphify update .` synced (`36,197` nodes).
- **Diagnostics & strict latency profile:** `10/10` Rust crates (`divergences: 0`), kernel `ONLINE` (7 verification stages), decisional `p50=0.242 ms` / `p95=0.638 ms` (`<= 10.0 ms`), `32×32` wall `p50=2.97 ms` / `p95=8.36 ms` / CPU `p95=7.44 ms` (`<= 45.0 ms`).

## Externally Blocked / Deferred (`DEFERRED_BLOCKED`)
- `IIEC-002`: Clean Docker OpenSSL build (`docker:unavailable`) & remote CI query (`gh:unauth`).
- `IIEC-003` / `ADLI-028`: Live PostgreSQL multi-process CAS (`psql:unavailable`) — deployment remains **`LOCAL_SINGLE_WRITER_ONLY`**.
- `IIEC-022`: Offline VLM/ASR encoders (2/20 multimodal cases; 18/18 raw SNN passed).
- `IIEC-041`: External LLM comparators `M1`/`M2` (no API spend authorized).
- `IIEC-048`–`IIEC-050`: Separate external third-party custodian (`independent_external_certification=false`).

## Not Pushed / Not Merged
- Working tree commits remain local on `feat/iiec-independent-intelligence-evaluation` at maintainer review; **no automatic push, tag, merge, or deployment performed**.
