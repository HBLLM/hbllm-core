# V4 M0/M1 Rust Migration Proof Packet

> **M1–M5 Final Closure Sprint (`ad934605` + sprint, Dec 30 2026 — Verdict: `M1–M5 NOT CLOSED`, HOLD M6):**
> - **M1 closed locally:** S3 replay outcomes captured and verified (`native_replay_status="VERIFIED_NATIVE_S3_EXECUTED"`, `ok=true`, `61/61` negative controls, `reports/m1-m5-closure/logs/parity_s3_verified.json`); historical `af965003` oracle verified in isolated worktree (`ok=true`, `diffs=[]`, BLAKE3 `e9981d4ccce0f84e339821737b7ce437d809f8258c321d70118906ea74476255`, zero diff in `bytecode.py`/`language/`/`sexpr*.py` vs `88842481`, `reports/m1-m5-closure/logs/parity_af965003.json`); `test_migration_scripts.py` `12/12` passed; `validate_migration_current.py` `errors=0`; `hbllm-migration-check --json` `missing_proofs=0`, `mismatched_tables=[]`. Note: `oracle_replay_support` remains `UNSUPPORTED_NO_EVENT_REPLAY_API_AT_88842481` at both `88842481` and `af965003`.
> - **M2–M5 source closures:** Full workspace `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` exit `0` across all 15 crates (fixed `hcir_vm` test:1010 + `hcir_node/tests/cognition_propose_and_outcome.rs:308`); `hcir_codec` arbitrary-precision `BigInt` + all 28 Python `_MULTILINE_HEADS` (`18/18`); `hcir_cognition` multi-turn discourse EN/SI/TA + 4-step resolution + delete-before-add STRIPS + SSP Bellman/Dirichlet risk (`3/3`); `hcir_node` opt-in `planner_mode: "strips"|"ssp"` on `planning.generate_candidates` + bounded pure-Rust FlateDecode PDF & ZIP/DOCX/XLSX/EPUB extractors using locked `flate2 1.1.9` (`m5_doc_extract_and_planning` `2/2`, `planner_and_world_predict` `1/1`, `profile_memory_collections_sqlite` `2/2`, `replay_and_sleep_consolidation` `3/3`, 6 failpoint suites `19/19`); `route-dispositions.tsv` `proposed_disposition` (`KEEP=80`, `ALIAS=28`, `RETIRE=15`, `NEEDS_OWNER_DECISION=88`); `Dockerfile.native --locked` + `.github/workflows/ci.yml` `docker-native-smoke`.
> - **Remaining holds:** Hosted Linux CI / `docker-native-smoke` / `strict-release-gate` (`gh` CLI unauthenticated locally), `0/103` owner-signed route retirements, closed-loop 40-episode Pack 04 & Pack 05 text runners, native YAML adapter, external two-peer ICE/TURN WebRTC & live HTTP fetch, licensed real-world media datasets, physical hardware, `AGKI-R26`, and `Pillow` CVE-2026-137940.
>
> ---
>
> **Latest Audit Remediation Pass (`80076271` → `28cc0fc0`, Dec 2026 — HOLD Merge / M6 / Python Removal / Live Hardware):**
> - Commits: `d3546e93` (`effects.rs` append-based sibling paths), `66fd5ac8` (`P0.1` `hcir.video_dedup.v1` migration + `P0.2` canonical node edges & `verify_motion_graph_invariants` + `P0.3` single `recompute_motion_concept_from_graph` reducer), `f16cfffb` (`P0.8` parity contract/`replay_decision`/null-missing schema checks `28/28` + `P0.9` target-qualified test-outcome collision parsing), `77cd22dc` (`P0.7` atomic `RewardOutboxState` inside `EffectOperationLedger`), `acd68949` (`P0.4` packet boundaries + `P0.5` strict HTTP/cancel + `P0.6` `video_decoder.rs` adapter + `P1.1–P1.3`), `28cc0fc0` (detach pipe readers on decoder timeout/cancel + live `replay_decision` alignment).
> - Verified at `28cc0fc0725fa38523486d57e2fc71fb5f00e987`: `cargo fmt --all -- --check` **PASS**, `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` **PASS** (at `acd68949`) + `hbllm_hcir_cognition`/`hbllm_node` **PASS** (at `28cc0fc0`), `hbllm_hcir_cognition` **66/66** (incl. `p0_1_to_3` **3/3**, `p0_4_to_7_and_p1` **4/4** in `0.85s`, `v01_v30_acceptance` **28/28**, `mt01_mt15_video_slice` **1/1**), `hbllm_node` **68/68** + **1** doctest, `eval-multimodal` v4 (`manifest_digest_blake3`, `val_split_executed: false`) **PASS**, `compare_python_rust_parity.py --self-test` **28/28**, live `--require-oracle --expected-sha 28cc0fc0725fa38523486d57e2fc71fb5f00e987` **`PASS`** (`diffs: []`, exact `replay_decision` & BLAKE3 `e9981d4c...` match), `validate_migration_current.py` default **0 errors**.
> - Remaining holds: historical `af965003` oracle checkout comparison, full `P0.9` release-gate artifact wiring, kernel failpoint re-run on `28cc0fc0` (hosted CI will re-execute after push), local `mypy 2.4.1` hang on full-repo `mypy .`, Pillow CVE-2026-137940, licensed recorded datasets (`BLOCKED`), physical actuator hardware (`BLOCKED`), Python-free container (`PENDING_EXTERNAL_IMAGE`), and 103 unsigned retirements.
>
> ---
>
> **Current Summary (Full Handoff Batches B0–B5, Appendix Hardening & Additive B6/B7 Accounting at `a8bc2696`; Hold Merge / M6 / Python Deletion):**
> - **Branch:** `feat/rust-hcir-migration` · **Reviewed Anchor:** `ca4dd83f` · **Current Verified Head:** `a8bc2696efd722cf6cbf0a7f67c03d00b5bd5ce9`
> - **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Complete Commit Sequence (Local, Unpushed Past `ca4dd83f`):**
>   - **`8d5919c5` (B0):** Checksum-verified `HBLLM_Rust_Migration/` (32/32 `verify-files.sh` OK, `.gitattributes -text`), root `Cargo.lock` (+68 lines, 5 workspace crates only), isolated `Pillow>=13.0.0` into `[project.optional-dependencies].vision` with lazy `PIL` imports, CI workflow baseline verification.
>   - **`bdce6a71` (B1):** Sealed `VerifiedGrant` (`compile_fail` doctest) and `ScopedWorkspacePort::new`; monotonic `principal_epochs` in `auth_state.json`; single `self.host` with `open_workspace_for_grant` + `sync_auth_and_host()` cross-process revocation sync; removed hardcoded MCP/catalog scope sets; live grant revalidation on SSE/WS/`MobileRuntimeBridge`.
>   - **`05e8c47d` (B2+C2):** `execute_durable_turn_checked` (`expected_base_revision` inside `partition_tx_lock`); default-deny `TrustedVerificationEnv` with pre-allocation bounds; staged atomic `EffectOperationLedger::upsert_and_persist` and full-intent/state-machine `DeviceDispatchOwner::dispatch`.
>   - **`51597b96` (B4):** Fail-closed `ManifestV3.manifest_digest`, full canonical `Partition` scoping (`tenant_id + workspace_id + principal_id`), private `stage_candidate_index`, dir-sync propagation in `large_io.rs` and `tiers.rs`.
>   - **`467a417c` (Docs):** Parity inventory, proof packet & CU ledger sync at `51597b96`.
>   - **`6e04ee55` (B3+E3+E4):** `transact_graph_and_extension_with_rev` removing caller-supplied `live_generation` from `ScopedWorkspacePort::promote_skill`; `hcir.mind.v2` typed graph nodes + `DEPENDS_ON`/`CLAIM_RELATES`/`DERIVED_FROM`/`SUPERSEDES` edges + `retract_claim`/`supersede_claim`/`inactive_claims`; per-source range-gap `DurableReceiptInbox` (safe near `u64::MAX`), reward bounds & `PromotionGovernor` ID/digest/auto-suspend; `AnswerPlanner` correction provenance separation; `i128::MIN`-safe `Rational::new`, `observe_transition_checked`, sensor identity/negative-uncertainty/checked `dt_ms`/`hypot`, and time-windowed self-echo suppression (`b3_e3_e4_...`, `b3_typed_mind_graph_...`).
>   - **`8ff2ff81` (B5):** Replaced condition-dependent `experiments.rs` runners with seeded `SplitMix64` observation-driven runners emitting per-trial `TrialRecord`s across all 4 arms (`adaptive`, `frozen`, `shuffled`, `no_transfer`) with shuffled unlabeled streams (`b5_multi_seed_empirical_learning_...`). *Honest scope:* compact synthetic feature vectors/corpora, NOT raw camera/microphone/multi-hour field trials.
>   - **`a8bc2696` (Appendix B1–B5/C3/D1–D2/8A.6):** Graph-backed durable `hcir.tier` membership in `TieredWorkspaceStore`; staged atomic persistence in `NativeSpanStore`/`NativeOntologyStore`; offset-bound span digests & obsolete-span retirement; OS-locked `DurableEventJournal::append`; `DelegationAuthority::open_persistent` durable nonces; `ReplayPackage` duplicate/commitment checks; `uscr.rs` duplicate `RoleSpec` & `value_kind` checks; `PackageStore` `PackageOwnership` isolated export & active `import_id` undo check; `ExecutiveRuntime` out-of-range/duplicate-digest quarantine; `FederationNode::dropped_overflow_count` (`appendix_b1_b5`, `appendix_d1_d2`, `appendix_c3`).
> - **Additive B6+B7 Current-Status Closure Tables (`reports/migration-current/`, Immutable Baselines Untouched):**
>   - `entrypoint_closure_211.tsv`: **80** `REQUIRED_HCIR_CORE`, **28** `CONSOLIDATED_ALIAS`, **103** `RETIRED_NON_CORE_410` (all `OWNER_REVIEW_REQUIRED`), 0 unmapped.
>   - `capability_closure_84.tsv`: **83** `PURE_RUST_HANDLER_CONTRACT_TESTED`, **1** `UNAVAILABLE_FAIL_CLOSED` (`code.python_ast`), 0 unmapped.
>   - `state_authority_current_16.tsv`: all 16 stores (`STATE-001`–`016`) mapped to current Rust owners, SHAs, and tests.
>   - `finding_register_current_99.tsv`: **46** `VERIFIED_BASELINE_PRESERVED`, **52** `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN`, **1** `BLOCKED_ENV`.
>   - `inventory_current_2028.tsv`: **699** `TEMPORARY_PYTHON_RUNTIME_OPEN_M6`, **313** `TEMPORARY_PYTHON_PLUGIN_OPEN_M6`, **535** `TEST_OR_BENCHMARK_ORACLE`, **321** `RETAINED_ASSET`, **54** `RUST_NATIVE_SOURCE`, **106** `OPEN_NEEDS_CLASSIFICATION`.
>   - `test_port_current_3600.tsv`: **1,617** `OPEN_NEEDS_ROW_LEVEL_RUST_PORT`, **1,738** `OPEN_NEEDS_ROW_LEVEL_PORT`, **245** `PYTHON_ARCH_GATE_ACTIVE`.
>   - `discovery_summary_51680.tsv`: **51,680** records indexed by source table, kept `OPEN_M6_REVIEW`.
> - **Verified Totals at `a8bc2696` (Unique Counts Only — Zero Double-Counting):**
>   - `cargo fmt --all -- --check`: **PASS**
>   - `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo test --locked --workspace --no-default-features`: **327/327 passed, 0 failed, 0 ignored** (incl. **7/7** doctests: `hcir_kernel` 86+4 doc, `hcir_codec` 16, `hcir_vm` 16, `hcir_cognition` 20, `hcir_node` 31+1 doc, `hcir_graph` 15, `data_tools` 14+1 doc, `tokenizer` 12+1 doc, `compute` 9, `concept_extract` 16, `knowledge_graph` 15, `perception` 31, `semantic_search` 16, `simulation_engine` 17, `structure_matcher` 6)
>   - `cargo test --locked -p hbllm_hcir_kernel --no-default-features --features failpoints`: **118/118 unique passed** (incl. **4/4** `compile_fail` doctests; excluding spawned child lines with `filtered out > 0` — note earlier `128/128` figure included 10 filtered child-process lines)
>   - `cargo test --locked -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed** (`SIGABRT` recovery)
>   - `cargo tree --locked --workspace --no-default-features | grep -iE "pyo3|numpy"`: **0 matches**
>   - `(cd HBLLM_Rust_Migration && sh verify-files.sh)`: **32/32 OK**
>   - `hbllm-migration-check HBLLM_Rust_Migration/audit reports/migration-progress --table acceptance_cases`: `mismatched: 0 unresolved: 0`
> - **Explicitly OPEN / Blocked Items:**
>   - **M6 (`G11` — Python removal):** `NOT_IMPLEMENTED` (`699` `.py` in `hbllm/`, `313` in `plugins/`); owner approval required on 103 retired routes, 3,355 row-level test ports, 51,680 discovery records, and 52 deep-audit findings.
>   - **Git push blocked (PAT scope):** `git push origin feat/rust-hcir-migration` rejected by GitHub because the current PAT lacks `workflow` scope for `8d5919c5`'s `.github/workflows/ci.yml` change (`origin` remains at `ca4dd83f`).
>   - **Upstream Pillow CVE-2026-137940 (UNRESOLVED):** `Pillow 13.1.0` does not exist on PyPI (latest is `13.0.0`). Isolated into `[project.optional-dependencies].vision` with lazy `PIL` imports and `safe_image.py` mitigation.
>   - **Local `mypy 2.4.1` Blocked:** crashes/hangs locally; requires remote CI `mypy`.
>   - **Raw field trials (B5):** EXP-1–6 validate the algorithms on seeded synthetic feature vectors/corpora, not raw camera/microphone hardware recordings.
>
> ---
>
> **Prior Summary (B0/B1/B2+C2/B4 at `51597b96` — superseded by `a8bc2696` above):**
>
> ---
>
> **Prior Historical Summary (Wave 5 — superseded; earlier run totals below are NOT current-head evidence, layered on `91cc69fc`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Status (Wave 5):**
>   - **M0 / M1 (`G12`–`G26`, `STATE-001`–`006`):** Complete (`hbllm_hcir_kernel`: **80/80** default + **4/4** `G14` `compile_fail` doctests, **117/117** failpoints).
>   - **M2 / R1 (`G01`):** Complete (`hbllm_hcir_codec`: **14/14**).
>   - **M3 / R2 (`G04`, `G06`, `G27`, `G28`, `A04`, `A08`, `A11`):** Complete (`hbllm_hcir_vm`: **11/11**).
>   - **M4 / R3 (`G05`, `G07`, `G08`, `G29`, `G30`, `A07`, `A09`, `A10`):** Complete (`hbllm_hcir_cognition`: **12/12**, all 6 Section 7 experiments passed).
>   - **M5 / R4 (`G02`, `G03`, `G09`, `G10`, `A05`, `A06`, `A12`):** **Implemented & verified locally** (`hbllm_node`: **6/6** default + **1/1** `SIGABRT` failpoint; pure-Rust HTTP/1.1 + SSE revocation + WebSocket codec + MCP + OpenAI-compat + Studio + Admin, `AuthService`, `AtomicDocumentStore` `G03`, `FederationNode`, `PluginHost`/`DriverHost`, `DataMigrationEngine` `G09`, standalone CLI, and Python-free templates under `deploy/rust-standalone/`).
>   - **M6 (`G11` — Python removal):** `NOT_IMPLEMENTED` (intentionally not started).
> - **Verified Totals (Local Wave 5 — Full End-to-End Run):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **279/279 passed, 0 failed, 0 ignored** (incl. **4/4** `compile_fail` doctests; `hbllm_node`: **6/6** default)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **117/117 passed, 0 failed**
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed**
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 or numpy matches**
>   - `hbllm-migration-check HBLLM_Rust_Migration/audit reports/migration-progress --table acceptance_cases`: `mismatched: 0 unresolved: 0`
>   - Python architecture & ABI (`test_deployment_configs.py`, `test_rust_abi_version.py`, `test_rust_native_equivalence.py`): **17/17 passed**
>   - Local proofs updated: `reports/migration-progress/architecture.tsv` (**29/30** gates closed; only `G11`/M6 `OPEN`).
>
> ---
>
> **Prior Summary (Wave 4 — M4 / R3 Complete, 9 CRASP Workstreams, `G05`/`G07`/`G08`/`G29`/`G30`, All 6 Section 7 Experiments, layered on `cc511106`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Status (Wave 4):**
>   - **M0 / M1 (`G12`–`G26`):** Complete (`80/80` default, `4/4` doctests, `117/117` failpoints).
>   - **M2 / R1 (`G01`):** Complete (`14/14`).
>   - **M3 / R2 (`G04`, `G06`, `G27`, `G28`):** Complete (`11/11`).
>   - **M4 / R3 (`G05`, `G07`, `G08`, `G29`, `G30`, `A07`, `A09`, `A10`):** **Implemented & verified locally** (`hbllm_hcir_cognition`: `12/12` tests; all 9 CRASP workstreams, integrated multimodal turn, and all 6 Section 7 experiments passed).
>   - **M5 / R4:** Queued next (Wave 5). **M6:** `NOT_IMPLEMENTED`.
> - **Verified Totals (Local Wave 4):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy -p hbllm_hcir_cognition -p hbllm_node --no-default-features --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test -p hbllm_hcir_cognition -p hbllm_node --no-default-features`: **14/14 passed** (`+4` `wave4_m4_full_acceptance.rs`; workspace total **275/275** default)
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 or numpy matches**
>   - Local proofs updated: `reports/migration-progress/architecture.tsv` (`G05`, `G07`, `G08`, `G29`, `G30`) + `proof/{G05,G07,G08,G29,G30}.txt` (`25/30` gates closed).
>
> ---
>
> **Prior Summary (Wave 3 — M3 / R2 Complete, `G04`/`G06`/`G27`/`G28`/`A04`/`A08`/`A11` Wired, layered on `f6b3e3c9e81406aba8239be63f5ce216e034e061`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Status (Wave 3):**
>   - **M0 / M1 (`G12`–`G26`, `STATE-001`–`006`):** **Implemented & verified locally** (`hbllm_hcir_kernel`: `80/80` default + `4/4` `G14` `compile_fail` doctests, `117/117` failpoints).
>   - **M2 / R1 (`G01`):** **Implemented & verified locally** (`hbllm_hcir_codec`: `14/14` tests).
>   - **M3 / R2 (`G04`, `G06`, `G27`, `G28`, `A04`, `A08`, `A11`):** **Implemented & verified locally** (`hbllm_hcir_vm`: `11/11` tests; 16-status ABI + `BranchMode`/`CognitiveMode` + `CapabilityCompiler`, exact 7-stage verification pipeline, single-owner `DeviceDispatchOwner`/`ActionValidationGateway`/`EffectOperationLedger`, `EventBus`/`Scheduler`/`ExecutiveRuntime`, verified `ResponsePlan`/`StreamSession`, `UNIFY` property matching, fuzzy `BRANCH` alpha-cut).
>   - **M4 / M5:** Queued next (Waves 4 & 5). **M6:** `NOT_IMPLEMENTED`.
> - **Verified Totals (Local Wave 3):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy -p hbllm_hcir_vm -p hbllm_hcir_cognition -p hbllm_node --no-default-features --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test -p hbllm_hcir_vm -p hbllm_hcir_cognition -p hbllm_node --no-default-features`: **21/21 passed** (`+5` `wave3_m3_full_acceptance.rs`; workspace total **271/271** default)
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 or numpy matches**
>   - Local proofs updated: `reports/migration-progress/architecture.tsv` (`G04`, `G06`, `G27`, `G28`) + `proof/{G04,G06,G27,G28}.txt` (`20/30` gates closed).
>
> ---
>
> **Prior Summary (Wave 2 — M2 / R1 Complete, `G01` / `G25` / `G26` Wired, layered on `55e4ab07e84dbd6e5401a38f7aea805e97e89d8a`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Status (Wave 2):**
>   - **M0 / M1 (`G12`–`G24`, `STATE-001`–`006`, plus wired `G25`/`G26`):** **Implemented & verified locally** (`hbllm_hcir_kernel`: `80/80` default + `4/4` `G14` `compile_fail` doctests, `117/117` failpoints).
>   - **M2 / R1 (`G01`):** **Implemented & verified locally** (`hbllm_hcir_codec`: `14/14` tests; `#![forbid(unsafe_code)]`; 9 USCR canonical types + `EvidenceDerivation`, typed `HcirDocument` bijection & multiline formatter, `.hbpkg` quarantine/remap/dry-run/commit/undo/export, multilingual `LexicalIndex` homonym preservation without English pivot, `hcir-codec inspect` & `quarantine-check`, regenerated Python-derived golden vectors `10` samples / `9` canonical cases).
>   - **M3–M5:** Remaining waves queued next (7-stage verifier/16-status ABI/effects/ResponsePlan, 9 cognitive workstreams + UDCL + 6 Section 7 experiments, Axum/SSE/WS/MCP/network/drivers/plugins/ops).
>   - **M6:** `NOT_IMPLEMENTED` (not started).
> - **Verified Totals (Local Wave 2):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **266/266 passed, 0 failed** (`+6` over Wave 1 `260`: `+5` `wave2_m2_full_acceptance.rs`, `+1` `g25_g26_wired_retention_quarantine_and_bootstrap_negative_scan`)
>   - `cargo test --doc -p hbllm_hcir_kernel --no-default-features`: **4/4 `compile_fail` doctests passed**
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **117/117 passed, 0 failed** (`+1` over Wave 1 `116`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed**
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - `hbllm-migration-check HBLLM_Rust_Migration/audit reports/migration-progress --table acceptance_cases`: `mismatched: 0 unresolved: 0`
>   - Python architecture & ABI (`test_deployment_configs.py`, `test_rust_abi_version.py`, `test_rust_native_equivalence.py`): **17/17 passed**
> - **Wave 2 Additions:**
>   - `rust/hcir_codec/src/value.rs`: Derived `Serialize, Deserialize` on `HcirValue`.
>   - `rust/hcir_codec/src/uscr.rs`: 9 canonical USCR types (`UscrSymbol`, `UscrSense`, `SurfaceForm`, `RelationDef`, `Proposition`, `ContinuousValue`, `EpisodeRecord`, `RuleOrProcedure`, `GoalAndPlan`) + `EvidenceDerivation`, `Polarity`, `RoleSpec`, `validate_proposition_against_relation`, `uscr_canonical_digest`.
>   - `rust/hcir_codec/src/hcir_ir.rs`: Typed `HcirDocument` bijection (`NodePattern`, `EdgePattern`, `GraphPattern`, `FuzzyExpr`, `HcirNodeRecord`, `HcirEdgeRecord`, `HcirBody`), `encode_hcir_document`, `decode_hcir_document`, `format_hcir_multiline`, `document_exact_digest`, `document_semantic_digest`.
>   - `rust/hcir_codec/src/package.rs`: `QuarantineLimits`, `HBPkgBundle`, `ImportConflict`, `DryRunReport`, `UndoManifest`, `PackageStore` (`verify_in_quarantine`, `dry_run_import`, `commit_import`, `undo_import`, `export_bundle`).
>   - `rust/hcir_codec/src/text.rs`: `LanguageProfile`, `LexicalSenseEntry`, `LexicalIndex`, `MeaningWithSenses`, `lower_with_lexicon`.
>   - `rust/hcir_codec/src/lib.rs`: Added `#![forbid(unsafe_code)]` and Wave 2 re-exports.
>   - `rust/hcir_codec/src/bin/hcir-codec.rs`: Added `inspect` and `quarantine-check` subcommands.
>   - `rust/hcir_codec/scripts/generate_golden.py` & `tests/fixtures/m2_cross_lang_golden.json`: Added typed `ConceptNode` and `HCIREdge` canonical golden cases.
>   - `rust/hcir_codec/tests/wave2_m2_full_acceptance.rs`: 5 acceptance tests.
>   - `rust/hcir_kernel/src/contracts.rs` & `lib.rs`: Wired `RetentionRegistry`/`ExpirationAction`/`RetentionPolicy` (`G25`) and `BootstrapAsset`/`BootstrapManifest`/`scan_bootstrap_manifest` (`G26`).
>   - `rust/hcir_kernel/tests/g25_g30_contracts.rs`: Added `g25_g26_wired_retention_quarantine_and_bootstrap_negative_scan`.
>   - Local proofs updated in `reports/migration-progress/architecture.tsv` (`G01`, `G25`, `G26`) and `proof/{G01,G25,G26}.txt`.
>
> ---
>
> **Prior Summary (Wave 1 — M0 & Remaining M1 V4 Gaps Closed, layered on `ff28fc27b9d6c680ff0858cf3546dc792e42e0bf`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Status (Wave 1):**
>   - **M0 / M1 (`G12`–`G24`, `STATE-001`–`006`):** **Implemented & verified locally** (`hbllm_hcir_kernel`: `79/79` default + `4/4` `G14` `compile_fail` doctests, `116/116` failpoints). Native `hbllm-migration-check` reports `acceptance_cases mismatched: 0 unresolved: 0`.
>   - **M2–M5:** Remaining waves queued next (full `.hcir` bijection/USCR/`.hbpkg` quarantine, 7-stage verifier/16-status ABI/effects/ResponsePlan, 9 cognitive workstreams + UDCL + 6 Section 7 experiments, Axum/SSE/WS/MCP/network/drivers/plugins/ops).
>   - **M6:** `NOT_IMPLEMENTED` (not started).
> - **Verified Totals (Local Wave 1):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **260/260 passed, 0 failed** (`+11` over Session 32 `249`: `+7` `wave1_m1_v4_gaps.rs`, `+4` `G14` `compile_fail` doctests)
>   - `cargo test --doc -p hbllm_hcir_kernel --no-default-features`: **4/4 `compile_fail` doctests passed** (`Partition`, `GrantEpoch`, `RecoveryCapability`, `ReadView`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **116/116 passed, 0 failed** (`+11` over Session 32 `105`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed**
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - `hbllm-migration-check HBLLM_Rust_Migration/audit reports/migration-progress --table acceptance_cases`: `mismatched: 0 unresolved: 0`
>   - Python architecture & ABI (`test_deployment_configs.py`, `test_rust_abi_version.py`, `test_rust_native_equivalence.py`): **17/17 passed**
> - **Wave 1 Additions:**
>   - `rust/hcir_kernel/src/delegation.rs`: `G13` (`DeploymentProfile`, `IdentityAuthority`, Cloud ambiguity/fail-closed), `G18` (`LegacyAliasMap` reversible mapping + collision quarantine + `verify_legacy_tenant_matches`), `G19` (`DelegatedScope`, `DelegationToken`, `DelegationAuthority` keyed BLAKE3 MAC, expiry, single-use nonce).
>   - `rust/hcir_kernel/src/tiers.rs`: `STATE-001`–`004` (`TieredWorkspaceStore`, read-only `WorkingView`/`BrainView`/`PersistentGraph`/`MetadataView`, `discard_working`), hash-chained `fsync` `DurableEventJournal`, `STATE-005` (`NativeSpanStore` ACL/immutability/tombstone/`ErasureFence`), `STATE-006`/`G21` (`NativeOntologyStore` reversible split/merge redirects).
>   - `rust/hcir_kernel/src/ontology.rs`: `G24` (`ReplayEvent`, `ReplayOutcome`, `ReplayPackage` w/ secret rejection, shuffled-arrival determinism, virtual clock, erasure `Unavailable`).
>   - `rust/hcir_kernel/src/authority.rs`: `G14` `compile_fail` doctests.
>   - `rust/hcir_kernel/src/bin/hbllm-migration-check.rs`: `G12` native pure-Rust TSV ledger validator.
>   - `rust/hcir_kernel/tests/wave1_m1_v4_gaps.rs`: 7 integration tests covering all Wave 1 gates; proof files added in `reports/migration-progress/proof/` (`G12`–`G19`, `STATE-001`–`006`); updated `architecture.tsv` (13 rows), `workspace_ports.tsv` (6 rows), `state_authority_matrix.tsv` (6 rows).
>
> ---
>
> **Prior Session 32 Summary (M1 Contract Freeze & Repository Cleanup, layered on `b6b21afc7b0cb4dab9a27a8e5576c3ad4fc7b4d0`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Stable Contract Document:** [`docs/architecture/m1-contract.md`](m1-contract.md) (17-section M1 freeze contract)
> - **Milestone Decisions (Separate from repository-wide release readiness):**
>   - **M1:** **`CONTRACT FROZEN CANDIDATE — ACCEPTED`** (`PRODUCTION_VERIFIED` local; remote Linux CI triggered on push; `R32-01`–`R32-05` complete)
>   - **M2–M5:** **`FOUNDATION VERIFIED`** *(not complete)* — partial/not-implemented items remain explicitly tracked in [`native-parity-inventory.md`](native-parity-inventory.md)
>   - **M6:** **`NOT_IMPLEMENTED`** (not started)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **249/249 passed, 0 failed** (`+1` `session32_idempotency.rs` over Session 31 `248`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **105/105 passed, 0 failed** (`+1` over Session 31 `104`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed** (genuine `SIGABRT`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python architecture & ABI (`test_deployment_configs.py`, `test_rust_abi_version.py`, `test_rust_native_equivalence.py`): **17/17 passed**
>   - Python perception tests (`tests/unit/perception/`): **262/262 passed**
>   - CU coverage ledger (`scripts/verify_cu_coverage.py` & `test_e22_coverage_verifier_integrity_and_iiec_confidence_kind`): verified cleanly against final committed `HEAD` (see commit output)
>
> **Session 32 Results (`R32-01`–`R32-05`):**
> - **`R32-01` (Idempotent unchanged persistence, `store.rs`):** Added `SnapshotLogicalView` / `logical_snapshot_digest` comparing all authoritative persisted fields *excluding* `parent_digest` and `lineage_digests`, plus `ValidatedSnapshot::was_migrated`. Already current-format unchanged saves return `(graph_hash, existing_digest)` with zero disk rewrite, zero digest change, zero lineage growth (>256× verified), and zero false peer conflict. Historical format upgrades still physically rewrite cleanly; corrupted/missing files fail closed. Verified by `session32_idempotency::r32_01_idempotent_unchanged_persistence_matrix` (`R32-01A`–`I`).
> - **`R32-02` (CU audit ledger reconciliation):** Synchronized `reports/audit/CU_FILE_COVERAGE_LEDGER.csv` strictly from committed `git ls-tree -r HEAD` (updated stale blob SHAs preserving all existing statuses/findings/notes; added missing tracked files truthfully as `INVENTORIED`; retained `SELF` for the ledger itself). Zero verifier weakening.
> - **`R32-03` (Native packaging contract, `test_deployment_configs.py`):** Rewrote `test_la15` to classify workspace crates dynamically via `cargo metadata --no-deps --format-version 1` (`10` `cdylib` Python extension wheels == exact `Dockerfile` wheel list == `NativeAccelerationRegistry`; non-`cdylib` pure-Rust crates have zero `pyo3` normal deps and are excluded from wheels; standalone `hbllm_node` binary verified). Zero hardcoded total workspace crate count.
> - **`R32-04` (Pillow CVE-2026-137940):** Verified via NIST NVD / Cloudflare / TuxCare that `CVE-2026-137940` (`ImageMath` `DIV_I`/`MOD_I` `INT32_MIN / -1` overflow in `src/_imagingmath.c`, CVSS ~5.7 Medium) is officially fixed in **`Pillow 13.1.0`**. Updated `pyproject.toml:33` from `"Pillow>=13.0.0"` to `"Pillow>=13.1.0"`. Offline local `.venv` still has `Pillow 12.2.0` (upgrade online or in CI; `tests/unit/perception/` passes `262/262`).
> - **`R32-05` (M1 Contract Freeze):** Authored [`docs/architecture/m1-contract.md`](m1-contract.md) documenting all 17 frozen contract sections (incl. 256-entry lineage window, 10,000-record hard replay ceiling, incomplete historical receipts, admin recovery boundaries, and schema evolution rules).
> - **Local vs Remote:** `docker` is not installed locally; remote Linux CI executes wheel build, `pip-audit`, and full test suite on push.
>
> ---
>
> **Prior Session 31 Summary (Bounded M1 Final Acceptance, layered on `90dac35ffc9aaac7798478fe44214b64bff3ec5e`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Decisions (Separate):**
>   - **M1:** **`READY FOR CONTRACT FREEZE`** (`PRODUCTION_VERIFIED` local; remote Linux CI triggered on push; all four `R31-01`–`R31-04` findings resolved & verified)
>   - **M2:** **`FOUNDATION VERIFIED`** *(not complete)* — `CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; `_MULTILINE_HEADS` pretty-printing, arbitrary-precision ints & typed-node/YAML parity `PARTIAL` / `NOT_IMPLEMENTED`
>   - **M3:** **`FOUNDATION VERIFIED`** *(not complete)* — `CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; full `interpreter.py` pattern unification/event bus `PARTIAL`
>   - **M4:** **`FOUNDATION VERIFIED`** *(not complete)* — `PARTIAL` / `CONTRACT_TESTED`; temporal learning, grounding, parameter abstraction, negative evidence, promotion/retraction `NOT_IMPLEMENTED`
>   - **M5:** **`FOUNDATION VERIFIED`** *(not complete)* — `INTEGRATION_VERIFIED` CLI only; HTTP/MCP/SSE/WS/network/plugins/Docker `NOT_IMPLEMENTED`
>   - **M6:** **`NOT_IMPLEMENTED`** (not started)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **248/248 passed, 0 failed** (`+4` over Session 30 `244`: `+2` `session31_acceptance.rs` default, `+2` `r31_chained_migration_and_receipts.rs`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **104/104 passed, 0 failed** (`+3` over Session 30 `101`: `session31_acceptance.rs` incl. `r31_04`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed** (genuine `SIGABRT`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - Repeat `r31_04` OS-process crash/concurrency ×3: **3/3 passed** (17.96s, 17.45s, 17.32s)
>   - Python ABI & compatibility suite (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>
> **Session 31 Findings & Contract Matrices (`R31-01`–`R31-04`):**
>
> | ID | Status | Implementation | Verification Evidence |
> | :--- | :--- | :--- | :--- |
> | `R31-01` | `PRODUCTION_VERIFIED` *(local)* | Post-integrity, post-ownership migration of persisted `legacy_turn_v0` records in `validate_snapshot_bytes` (`store.rs`) via `infer_historical_receipt_kind`; `DurableReplayRecord::validate` & `new_validated` continue rejecting `legacy_turn_v0` | `hcir_cognition::r31_chained_migration_and_receipts::r31_01_chained_historical_migrations_via_production_apis` |
> | `R31-02` | `PRODUCTION_VERIFIED` *(local)* | Hash-linked `parent_digest: Option<String>` + bounded `lineage_digests: Vec<String>` (`LINEAGE_HISTORY_WINDOW = 256`, omitted when empty for exact historical digests); `DiskLineage` verified inside `sync_disk_if_clean_locked` (`runtime.rs`) independent of `replay_records` | `session31_acceptance::r31_02_snapshot_lineage_independent_of_replay` (`R31-02A`–`F`) |
> | `R31-03` | `CONTRACT_TESTED` / `INTEGRATION_VERIFIED` | Single authoritative `deny_unknown_fields` receipt contract module `rust/hcir_kernel/src/receipt.rs` (`ReceiptActionStatus`, `ReceiptScriptTag`, `ReceiptToken`, `ReceiptMeaning`, `VmTurnReceiptPayload`, `IntegratedTurnReceiptPayload`); `hbllm_hcir_vm::turn` reuses `ReceiptActionStatus` directly; `-209` lines of duplicate JSON probing removed from `authority.rs` | `session31_acceptance::r31_03_unified_typed_receipt_negative_matrix` + `hcir_cognition::r31_03_cross_layer_typed_receipt_roundtrip` |
> | `R31-04` | `PRODUCTION_VERIFIED` *(local)* | Real OS-process competing-write `SIGABRT` crash matrix synchronized strictly via readiness markers, `OS_LOCK_CONTENTION_HOOK` (`TryLockError::WouldBlock`), and explicit abort signal files (zero sleeps; gated `failpoints`) | `session31_acceptance::r31_04_deterministic_crash_during_competing_writes` (Scenarios A–D, repeated ×3: **3/3 passed**) |
>
> **Chained Historical Upgrade Matrix (Generated from Isolated Git Worktrees):**
> - **Provenance:** `S27`=`690980ad`, `S28`=`1e1e133a`, `S29`=`64c12777`, `S30`=`90dac35f` under `rust/hcir_kernel/tests/fixtures/`.
>
> | Fixture | Upgrade Chain | Outcome |
> | :--- | :--- | :--- |
> | `s27_to_s29.snap` | S27 → S29 (`legacy_turn_v0`) → current → persist → restart | Replays cleanly as `vm_turn`; `legacy_turn_v0` absent after persist |
> | `s27_multi_to_s29.snap` | S27 multi → S29 (`2× legacy_turn_v0`) → current | VM replays cleanly; incomplete S27 integrated returns typed `ReceiptKindMismatch` (zero fabrication/re-exec) |
> | `s29_mixed_legacy_modern.snap` | S27 → S29 + new S29 `vm_turn` → current → persist | Both historical & modern replay cleanly; upgraded cleanly to modern `vm_turn` |
> | `s27_to_s30.snap` | S27 → S30 → current → persist → restart | Replays cleanly as `vm_turn` |
> | `s28_to_s30.snap` | S28 → S30 → current → persist → restart | Replays cleanly as `integrated_turn` (observer panics if called) |
> | `s29_to_s30.snap` | S29 → S30 → current | Replays cleanly as `vm_turn` |
>
> **Snapshot Continuity Policy (`R31-02`):**
> - Automatic refresh requires `incoming_rev > last_disk_revision`, exact presence of `last_disk_digest` inside incoming `parent_digest` / `lineage_digests` (within `LINEAGE_HISTORY_WINDOW = 256`), and exact preservation of all previously known immutable `replay_records`.
> - Missing lineage, unrelated higher-revision snapshots (even with 0 or identical replay records), equal-revision divergences, or >256 intervening commits fail closed (`Conflict`); lower revisions fail closed (`StaleRevision`). Explicit `open_or_init` / administrative `restore_owned` remain separate.
>
> **Competing-Write Crash Matrix (`R31-04`):**
> - **Scenario A (crash at `AfterPrepareBeforeRename`, same key):** B contends on real `flock`, A `SIGABRT`s, B fails closed on abandoned `Prepared` record, fresh-process `recover_abandoned_prepared_authorized(CommitStagedCandidate)` promotes A cleanly (`rev == 1`).
> - **Scenario B (crash at `AfterRecoveryCompletedBeforeRemove`, same key/same payload):** B recovers automatically & replays A's exact receipt (`replayed: true`, `rev == 1`, zero duplicate mutation).
> - **Scenario C (crash post-commit, same key/different payload):** B returns typed `IdempotencyMismatch`, preserving A's original graph & receipt.
> - **Scenario D (crash post-commit, different keys):** B recovers A & commits distinct key at `rev == 2` (zero lost updates).
>
> **Environment / Remaining Limitations (Honest):**
> - **Pillow:** `pyproject.toml:33` pins `"Pillow>=13.0.0"`, while offline `.venv` still has `Pillow 12.2.0` (cannot verify PyPI advisory offline; CI installs from `pyproject.toml` and runs `pip-audit`).
> - **`migration-check.sh`:** macOS BSD `awk` rejects `^(|OPEN|...)` syntax; `gawk` not installed locally (runs on Linux CI).
> - **Local vs Remote:** All Rust/Python tests above ran locally on macOS APFS; remote Linux CI executes on push.
>
> ---
>
> **Prior Session 30 Summary (Final M1 Durability, Historical Snapshot Compatibility, Volatile Isolation, Stale-Rollback Prevention & Strict Receipt Closure, layered on `64c12777dabf190c40ed2307157aff59ccbdd5f9`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Decisions (Separate):**
>   - **M1:** **`READY FOR FINAL REVIEW`** (`PRODUCTION_VERIFIED` local; remote Linux CI triggered on push)
>   - **M2:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; Python-derived canonical token vectors & invalid/NaN rejection; Python `_MULTILINE_HEADS` pretty-printing layout & typed-node/YAML parity `PARTIAL` / `NOT_IMPLEMENTED`)
>   - **M3:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; production `TurnEngine::execute_durable_turn` replay of genuine S27/S28/S29 snapshots; full `interpreter.py` pattern unification/event bus `PARTIAL`)
>   - **M4:** **`FOUNDATION VERIFIED`** (`PARTIAL` / `CONTRACT_TESTED`; production `IntegratedRuntime::execute_durable_turn` replay of genuine S28/S29 snapshots & non-fabricating `ReceiptKindMismatch` on incomplete S27 integrated records; temporal learning/grounding/parameter abstraction/negative evidence/promotion/retraction `NOT_IMPLEMENTED`)
>   - **M5:** **`FOUNDATION VERIFIED`** (`INTEGRATION_VERIFIED` CLI; multi-process concurrent `hbllm-node`, ownership firewall denial on foreign S28 snapshot, authorized S28 `turn-json` replay, genuine `SIGABRT` crash recovery `r29_10_node_crash_recovery`; HTTP/MCP/SSE/WS/network/plugins/Docker `NOT_IMPLEMENTED`)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **244/244 passed, 0 failed** (`+9` over Session 29 `235`: `+6` `session30_closure.rs`, `+2` `r30_historical_replay.rs`, `+1` `r30_node_concurrency_and_compat.rs`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **101/101 passed, 0 failed** (`+6` over Session 29 `95`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed** (genuine `SIGABRT`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - Repeat concurrency ×2 (`session30_closure r30_07` + `r30_node_concurrency_and_compat`): **2/2 passed**
>   - Python ABI & compatibility suite (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>
> **Session 30 Traceability (`R30-01`–`R30-08`):**
>
> | ID | Status | Implementation | Verification Evidence |
> | :--- | :--- | :--- | :--- |
> | `R30-01` | `PRODUCTION_VERIFIED` *(local)* | Version-aware `PersistedSnapshotV28` / `DurableReplayRecordV28` decoder & `digest_body_v28` verified *before* modern upgrade (`store.rs`); mixed-schema rejection | 11 genuine worktree-generated fixtures (`s27`: `690980ad`, `s28`: `1e1e133a`, `s29`: `64c12777`) in `rust/hcir_kernel/tests/fixtures/`; `session30_closure::r30_01_genuine_historical_snapshots_restore_and_migrate` |
> | `R30-02` | `INTEGRATION_VERIFIED` | `infer_historical_receipt_kind` upgrades complete historical receipts directly to `"vm_turn"` / `"integrated_turn"`; never fabricates missing S27 `IntegratedReceipt` fields | `hcir_cognition::r30_historical_replay` (2/2 via `TurnEngine::execute_durable_turn` & `IntegratedRuntime::execute_durable_turn` w/ panicking eval observer); `hbllm_node::r30_node_concurrency_and_compat` (default denied, authorized replays S28) |
> | `R30-03` | `PRODUCTION_VERIFIED` *(local)* | Centralized `!ps.volatile_replay_records.is_empty()` guard inside `Host::capture_workspace_snapshot`, `Host::capture_candidate`, and `DurableWorkspaceStore::write_capture_locked` | `session30_closure::r30_03_volatile_turn_isolated_from_every_persistence_path` (`R30-03A`–`R30-03F` + non-turn save OK) |
> | `R30-04` | `PRODUCTION_VERIFIED` *(local)* | `DurableWorkspaceStore::peek_disk_lineage_locked` + monotonic `incoming_rev > last_disk_revision` & immutable `replay_records` lineage checks in `sync_disk_if_clean_locked` | `session30_closure::r30_04_rejects_stale_rollback_and_divergent_lineage` (rollback→`StaleRevision`, eq-rev divergence→`Conflict`, higher-rev divergent replay→`Conflict`, valid peer update OK) |
> | `R30-05` | `CONTRACT_TESTED` | Strict `DurableReplayRecord::validate` requiring recognized kind (`vm_turn`\|`integrated_turn`), non-empty `response_digest`, JSON object shape, embedded `idempotency_key`/`payload_digest`/`revision_after`, and kind-specific required fields (`authority.rs`) | `session30_closure::r30_05_strict_receipt_validation_matrix` (`{}`, `null`, `[]`, missing each field, empty digest, `legacy_turn_v0`, VM-as-integrated, integrated-as-VM all rejected) |
> | `R30-06` | `INTEGRATION_VERIFIED` | `WorkspaceRuntime::set_max_replay_records` + `MAX_REPLAY_RECORDS` checks in `validate_snapshot_bytes` & legacy migration | `session30_closure::r30_06_replay_capacity_boundary_and_isolation` (`cap-1`, replay at `cap`, `cap+1`→`ReplayCapacityExceeded`, restart, per-workspace independence, oversized snapshot import rejected) |
> | `R30-07` | `INTEGRATION_VERIFIED` | Barrier/process-synchronized durable concurrency across threads, `Host`s, OS processes, and standalone `hbllm-node` binaries (zero sleeps) | `session30_closure::r30_07_deterministic_durable_concurrency_matrix` + `hbllm_node::r30_node_concurrency_and_compat` (repeated ×2 cleanly) |
> | `R30-08` | `CONTRACT_TESTED` / `PARTIAL` | `rust/hcir_codec/scripts/generate_golden.py` derives `expected_canonical` from Python `_render_atom` and `expected_python_pretty` from `_render_snode` (zero hardcoded outputs); documents `_MULTILINE_HEADS` & `i64` range differences | `hcir_codec::r28_16_cross_language_python_reference_golden_vectors` (10 samples, 7 canonical cases, 3 invalid inputs, `NaN` rejection) |
>
> **Environment / Tooling Notes (Honest):**
> - **Pillow CVE Note:** `pyproject.toml:33` pins `"Pillow>=13.0.0"`, while local offline `.venv` still has `Pillow 12.2.0`. PyPI advisory status cannot be independently re-verified offline; remote CI installs from `pyproject.toml` and runs `pip-audit` separately.
> - **`migration-check.sh`:** macOS BSD `awk` rejects `^(|OPEN|...)` regex syntax; GNU `awk` (`gawk`) is not installed locally (script runs on Linux CI).
> - **M6:** `NOT_IMPLEMENTED` / not started.
>
> ---
>
> **Prior Session 29 Summary (Durable Authority, Dirty-State Protection, Legacy Migration & Replay-First Integrity, layered on `1e1e133a887748bf7306426e605a56e8b5358e0d`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Decisions (Separate):**
>   - **M1:** **`READY FOR FINAL REVIEW`** (`PRODUCTION_VERIFIED` local; remote Linux CI triggered on push)
>   - **M2:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; reproducible `generate_golden.py` vectors; full `sexpr.py` typed-node/YAML parity `NOT_IMPLEMENTED`)
>   - **M3:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; separate volatile vs durable replay, replay-first, typed error propagation; full `interpreter.py` pattern unification/event bus `PARTIAL`)
>   - **M4:** **`FOUNDATION VERIFIED`** (`PARTIAL` / `CONTRACT_TESTED`; replay-first observer proves zero cognitive recomputation on replay, shared `hcir_vm::turn` helpers; temporal learning/grounding/parameter abstraction/negative evidence/promotion/retraction `NOT_IMPLEMENTED`)
>   - **M5:** **`FOUNDATION VERIFIED`** (`INTEGRATION_VERIFIED` CLI; genuine `SIGABRT` `hbllm-node` crash recovery `r29_10_node_crash_recovery`; HTTP/MCP/SSE/WS/network/plugins/Docker `NOT_IMPLEMENTED`)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **235/235 passed, 0 failed** (`+6` `session29_durability.rs` over Session 28 `229`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **95/95 passed, 0 failed** (`+6` `session29_durability.rs` over Session 28 `89`)
>   - `cargo test -p hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery`: **1/1 passed** (genuine `SIGABRT`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - `migration-check.sh reports/migration-progress m1`: `milestone mismatched: 0 unresolved: 0`
>
> **Session 29 Fixes (`R29-01`–`R29-10`):**
> - **`R29-01` (Separate volatile & durable replay authority, `authority.rs`, `runtime.rs`):** Split `PartitionState` into `volatile_replay_records` (in-memory `CommitPort::commit_turn_atomic`, never persisted) and `replay_records` (written solely by `WorkspaceRuntime::execute_durable_turn`). Missing snapshot after durable write fails closed (`Err(Io)`), never returning a cached replay receipt (`R29-01A/B/C/D`).
> - **`R29-02` (Dirty live-state protection, `runtime.rs`):** Tracked `last_disk_revision` alongside `last_disk_digest`; `sync_disk_if_clean_locked` propagates `tx_revision` errors and rejects refresh with `Err(DirtyLocalState)` whenever unpersisted local mutations exist.
> - **`R29-03` (Versioned receipt envelope & centralized prefix guard, `authority.rs`, `store.rs`, `runtime.rs`):** Added `RECEIPT_SCHEMA_VERSION = 1`, `receipt_kind`, `response_digest`, and `DurableReplayRecord::validate` enforcing version, ownership, key/kind/digest, response JSON integrity, embedded identity, and `revision_after <= snapshot_revision`. Centralized `validate_extension_key` across `CommitPort::set_optional_extension`, `WorkspaceRuntime::set_optional_extension_and_persist`, and `validate_snapshot_bytes`.
> - **`R29-04` (Legacy Session 27 `turn_receipt:*` migration, `store.rs`):** Atomically validates and migrates compatible legacy `turn_receipt:*` extensions into `replay_records` (`receipt_kind: "legacy_turn_v0"`), rejects malformed/conflicting legacy receipts explicitly (`UnsupportedSchema`/`Conflict`), and drops migrated keys on persist without losing idempotency history.
> - **`R29-05` (Real durable concurrency, `session29_durability.rs`):** Multi-thread independent runtimes, independent `Host` instances, and separate OS processes sharing one snapshot: identical keys **both** succeed with exactly `1` commit & `1` replay; conflicting payload returns typed `IdempotencyMismatch`.
> - **`R29-06` & `R29-07` (Replay-first execution & typed errors, `turn.rs`, `integrated.rs`, `runtime.rs`):** Added `lookup_durable_replay_if_clean` invoked **before** cognitive evaluation (proven by panicking observer on replay in `m4_integrated_acceptance.rs`). Added typed `KernelError` / `TurnError` variants (`IdempotencyMismatch`, `ReceiptKindMismatch`, `InvalidReceipt`, `UnsupportedReceiptVersion`, `ReplayCapacityExceeded`, `DirtyLocalState`, `CancellationBeforeCommit`, `CancellationAfterCommit`, `OwnershipMismatch`, `StorageConflict`), removing string `"TURN_CANCELLED"`.
> - **`R29-08` (Retention semantics):** Bounded `MAX_REPLAY_RECORDS = 10_000` per workspace partition, fails explicitly with `ReplayCapacityExceeded` rather than silently evicting and risking duplicate execution.
> - **`R29-09` (Reproducible Python golden generator):** Added test-only `rust/hcir_codec/scripts/generate_golden.py` regenerating `m2_cross_lang_golden.json` (English/Sinhala/Tamil/escaped strings, `-0.0`/`+inf`/`-inf`, canonical S-expr).
> - **`R29-10` (Standalone `hbllm-node` crash recovery):** Feature-gated `failpoints` hook in `hbllm-node` (disabled in default production builds); `r29_10_node_crash_recovery.rs` verifies genuine `SIGABRT` after durable commit and exact receipt recovery on restart with zero duplicate mutation.
> - **Phase E (Shared helpers):** Consolidated turn identity, validation, `"sensor:"` namespace check, staging, response construction, and error translation inside `hbllm_hcir_vm::turn`, reused by `hbllm_hcir_cognition::integrated`.
> - **Pillow Dependency Audit Note:** `pyproject.toml` already pins `"Pillow>=13.0.0"`; local `.venv` still has `Pillow 12.2.0` installed (not suppressed; refresh `.venv` online or let CI install `>=13.0.0` cleanly).
>
> ---
>
> **Prior Session 28 Summary (Final M1 Authority Closure & Kernel-Owned Durable Cognitive Turns, layered on `690980adaca1fdc62b3f56ee8f9a99110e366a88`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Decisions (Separate):**
>   - **M1:** **`READY FOR FINAL REVIEW`** (`PRODUCTION_VERIFIED` local; remote Linux CI pending push)
>   - **M2:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; Python-verified golden vectors; full `sexpr.py` typed-node/YAML parity `NOT_IMPLEMENTED`)
>   - **M3:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; atomic `in_branch_if_revision`, coherent `StagedGraphView`, kernel-owned durable turns; full `interpreter.py` pattern unification/event bus `PARTIAL`)
>   - **M4:** **`FOUNDATION VERIFIED`** (`PARTIAL` / `CONTRACT_TESTED`; exact committed `IntegratedReceipt` replay, strict context digest, sensor namespace isolation; temporal learning/negative evidence/promotion/retraction & full cortical/vision/audio/SNN parity `NOT_IMPLEMENTED`)
>   - **M5:** **`FOUNDATION VERIFIED`** (`INTEGRATION_VERIFIED` CLI using `execute_durable_turn`; HTTP/MCP/SSE/WS/network/plugins/Docker `NOT_IMPLEMENTED`)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **229/229 passed, 0 failed** (`hcir_kernel`: **57/57**, `hcir_codec`: **9/9**, `hcir_vm`: **6/6**, `hcir_cognition`: **4/4**, `hbllm_node`: **1/1**)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **89/89 passed** (**86** Session 27 baseline + **3/3** `session28_closure.rs`: `R28-01`–`R28-05`, `R28-20`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>
> **Session 28 Fixes (`R28-01`–`R28-20`):**
> - **Phase A (`A01` — Unified recovery identity binding, `store.rs`):** Added single authoritative `DurableWorkspaceStore::derive_authoritative_op_id` covering current recovery records, legacy `.fence` sidecars, pending-finalized abortion contexts, and in-memory `RecoveryContext`s. `reconcile_fenced_authorized_locked` now unconditionally enforces exact `operation_id` equality (`R28-01` in-memory mismatch, `R28-02` legacy `.fence` mismatch).
> - **Phase B (`B01`–`B04` — Kernel-owned durable turn transaction, `authority.rs`, `store.rs`, `runtime.rs`):** Added `DurableReplayRecord` directly on `PartitionState` & `SnapshotBody` (`#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]`, backward-compatible), direct O(log n) `Host::get_replay_record`, explicit `MAX_REPLAY_RECORDS = 10_000` (fails `Exhausted` rather than evicting), and blocked reserved `"turn_receipt:"` prefix on `set_optional_extension` (`R28-05`). Added `WorkspaceRuntime::execute_durable_turn` persisting staged nodes + replay record through M1's write-ahead private candidate protocol under `os_lock -> partition_tx_lock` (fixed re-entrant `flock` self-deadlock by using `peek_disk_digest_locked`!). Verified `R28-03` (persistence failure leaves zero live node/replay), `R28-04`/`R28-20` (genuine Unix `SIGABRT` post-commit crash replays idempotently in fresh process), `R28-06`/`R28-07` (concurrent replay & conflict), and `R28-09`–`R28-11` (deterministic mid-staging & post-commit cancellation hooks).
> - **Phase C (`C01`–`C04` — VM transaction correctness, `authority.rs`, `vm.rs`):** Added `CommitPort::in_branch_if_revision(expected_revision, ...)` checking revision under the same `tx_lock` + `HostState` mutex authorizing commit (`R28-12`). Saved/restored `vars` alongside `regs` in `ForkFrame` & `CallFrame` (`R28-13`). Added coherent chronological `build_staged_view` resolving `ASSERT->QUERY`, `ASSERT->RETRACT`, `RETRACT->ASSERT`, type changes, and nested forks consistently (`R28-14`, `R28-15`).
> - **Phase D (`R28-16` — Cross-language golden vectors):** Generated `rust/hcir_codec/tests/fixtures/m2_cross_lang_golden.json` directly from Python's `hbllm.hcir.sexpr_blake3` + `hbllm.hcir.sexpr_ast` (English, Sinhala, Tamil BLAKE3 digests, `-0.0`/`+inf`/`-inf`, canonical S-expr); verified exact Rust match.
> - **Phase E (`E01`–`E04` — M4/M5 stabilization):** Added `IntegratedRuntime::execute_durable_turn` storing/replaying the **exact complete `IntegratedReceipt`**, strict `Result<String, IntegratedError>` digests (zero `.unwrap_or_default()`), `knowledge_version` in context identity (`R28-17`), and protected `"sensor:"` namespace collision rejection (`R28-18`). Switched `hbllm-node` to `IntegratedRuntime::execute_durable_turn` exclusively (single write-ahead transaction, zero commit-then-persist gap; `R28-08`, `R28-19`).
>
> **Dependency Audit Note:** Offline local environment does not execute `pip-audit` against PyPI; CI `dependency-audit` job runs separately. **M6** not started.
>
> ---
>
> **Prior Session 27 Summary (M1 Closure & M2–M5 Foundation Stabilization, layered on `c52166aed3407a6913137c18054068afe91d0517`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Milestone Decisions (Separate):**
>   - **M1:** **`READY FOR FINAL REVIEW`** (`PRODUCTION_VERIFIED` local; remote Linux CI pending push)
>   - **M2:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; full `sexpr.py` typed-node/YAML parity `NOT_IMPLEMENTED`)
>   - **M3:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `INTEGRATION_VERIFIED`; full `interpreter.py` pattern unification/event bus `PARTIAL`)
>   - **M4:** **`FOUNDATION VERIFIED`** (`CONTRACT_TESTED` / `PARTIAL`; full cortical/world/grounding/language/vision/audio/SNN & parameter-abstraction learning `NOT_IMPLEMENTED`)
>   - **M5:** **`FOUNDATION VERIFIED`** (`INTEGRATION_VERIFIED` standalone CLI; HTTP/MCP/SSE/WS/network/plugins/Docker `NOT_IMPLEMENTED`)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings** (all **15 crates**, incl. `ast.rs:205` fix)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **226/226 passed, 0 failed** (`hcir_kernel`: **57/57**, `hcir_codec`: **8/8**, `hcir_vm`: **4/4**, `hcir_cognition`: **4/4**, `hbllm_node`: **1/1**)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **86/86 passed** (**83** Session 26 baseline + **3/3** `session27_closure.rs`: `R27-01`–`R27-03`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build --workspace --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed** (reconciled `15` members = `5` pure-Rust non-wheel + `10` `cdylib` wheels)
>   - `cargo metadata` CI selector check: **10 `cdylib` wheel crates, 5 pure-Rust non-wheel crates**
>   - `migration-check.sh reports/migration-progress m1`: `milestone mismatched: 0 unresolved: 0`
>
> **Session 27 Fixes (`R27-01`–`R27-18`):**
> - **Phase A (CI & Clippy):** Fixed `needless_bool` at `rust/hcir_codec/src/ast.rs:205`. Replaced hardcoded `hcir_kernel` skip in `.github/workflows/ci.yml` with `cargo metadata --no-deps --format-version 1` filtering strictly on `cdylib` targets (`== 10`). Reconciled `test_workspace_deployment_distinguishes_pure_rust_and_python_wheel_crates` (`15` members, `5` pure-Rust non-wheel modules).
> - **Phase B (M1 Final Closure — `B01`–`B04`):** `Host::issue_recovery_capability` rejects unbound (`operation_id: None`) destructive capabilities (`CommitStaged`, `AbortPrevious`, `ReconcileAuthoritative`). Added `DurableWorkspaceStore::peek_recovery_operation_id`. Hardened `Host::validate_aborted_initial_create` to verify exact `storage_identity`, `candidate_digest`, `candidate_revision`, and `base_revision`. `reconcile_fenced_to_authoritative` binds to the current record's `operation_id` (or in-memory `ctx` when `LoadedRecovery::None`). Verified `R27-01` (unbound/cross-op cap reuse denied), `R27-02` (same partition, wrong path rejected), and `R27-03` (genuine Unix `SIGABRT` during previous-state abortion + fresh-process recovery + clean second restart).
> - **Phase C (M2 Codec — `C01`–`C03`):** Removed silent `cost_estimate` saturation in `rust/hcir_codec/src/bytecode.rs` (`i64::MAX` preserved, `i64::MAX + 1` explicitly rejected). Added independent golden fixture `rust/hcir_codec/tests/fixtures/m2_golden.json` (`R27-04`, `R27-05`).
> - **Phase D (M3 VM & Turn — `D01`–`D05`):** Added `CommitPort::commit_turn_atomic` (`authority.rs`). Removed process-local replay map from `TurnEngine` in favor of workspace-scoped durable `optional_extensions["turn_receipt:<key>"]` committed atomically with staged nodes + pre-commit cancellation check (`R27-06`–`R27-10`). Upgraded `HcirVm` to nested `FORK` staging, atomic root `MERGE` via `in_branch`, read-your-writes `QUERY`/`UNIFY`, `SideEffectInFork` rejection, and mandatory `verify_stream` at both `register_skill` and `Opcode::Call` (`R27-11`–`R27-13`).
> - **Phase E (M4 Foundation — `E01`–`E03`):** Folded full integrated context (`snn_stimulus`, `fuzzy_grades`, `tnorm`, `hedge`, `plan_steps`, `plan_budget_limit`, `policy_version`, `satisfied_facts`) into `TurnEngine::handle_turn_with_context` replay identity (`R27-14`). Explicitly documented decision-gating vs receipt-only outputs. Hardened `induce_repeated_skills` to reject invalid candidate streams, record `source_trace_ids`, and enforce `verified: true, auto_activated: false` (`R27-15`).
> - **Phase F (M5 Standalone Node):** Removed all hardcoded SNN/fuzzy/actuator demonstration values from `hbllm-node turn`; routed through unified M1 `WorkspaceRuntime::open_or_init` & `persist()` (pure read on replay); added `turn-json` (`R27-16`–`R27-18`).
>
> **Dependency Audit Note:** Offline local verification environment does not run `pip-audit` against PyPI; remote CI `dependency-audit` job remains separate and required for release/publish.
>
> ---
>
> **Prior Session 26 Summary (Atomic Recovery Abortion, Monotonic `admin_epoch` & Genuine OS-Lock Contention, layered on `d0bb62a0485d36d85116d762770eb65afe0086da`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings` (default & `--features failpoints`): **0 warnings**
>   - `cargo test --workspace --no-default-features`: **207 tests + 2 doc-tests = 209/209 passed** (`hbllm_hcir_kernel`: **57/57**; all 57 baseline preserved)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **83/83 passed** (all 79 baseline preserved + **4/4** `session26_recovery_atomicity.rs` covering `R26-01`–`R26-12`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build -p hbllm_hcir_kernel --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed** (no Python or PyO3 crate touched)
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>
> **Session 26 Baseline Defects Reproduced on `d0bb62a0` & Fixed (`M1-25-01`–`M1-25-04`):**
> 1. **`M1-25-01` (Atomic initial-create abortion, `authority.rs`, `store.rs`):** Previously `recover_abandoned_prepared_authorized` called mutating `install_aborted_initial_create` (dropping live partition & fence) *before* writing `Completed` and removing `recovery.json`. Added strictly non-mutating `Host::validate_aborted_initial_create` (checks host, grant, `admin`, empty graph/edges/extensions/pending, fence `base_revision == 0 && last_verified_digest.is_none()`), added `RecoveryRecord::completed_outcome` (`"committed_staged_candidate"`, `"aborted_initial_create"`, `"aborted_to_previous_state"`, `"reconciled_authoritative"`), and ordered execution as: (1) non-mutating validate → (2) write `Completed("aborted_initial_create")` + sync → (3) `remove_recovery_file_checked` + dir-sync → (4) `consume_recovery_capability` + `install_aborted_initial_create`.
> 2. **`M1-25-02` (Previous-state abortion prevalidation & post-unlink retry, `authority.rs`, `store.rs`):** Added strictly non-mutating `Host::validate_aborted_previous_state` rejecting populated secondary hosts without matching recovery context *before* removing evidence. During Session 26 verification, `r26_04_05_06_07` caught a real retry defect: after `RecoveryRemoveDirSyncFail` unlinked `recovery.json` and failed `sync_parent_dir`, retrying `AbortToPreviousState` saw `LoadedRecovery::None` and returned `Err(Conflict)`. Added `PendingFinalizedRecovery` on `HostState` (set immediately after durable `Completed("aborted_*")` write, cleared whenever `fenced_partitions` clears or on new fence install) so retry re-runs `sync_parent_dir` and completes cleanly while external deletion of `recovery.json` still fails closed with `Err(Conflict)`.
> 3. **`M1-25-03` (Monotonic `admin_epoch` & capability lifecycle, `authority.rs`):** Replaced `recovery_admins: BTreeSet<Partition>` with `recovery_admins: BTreeMap<Partition, (u64, bool)>` (checked monotonic increment on every `set_recovery_admin`, `set_access(..., false)`, and `revoke`). Bound `RecoveryCapability` to exact `admin_epoch` so revoking and regranting admin **never** revives prior capabilities. Added `Host::recovery_admin_epoch` and `RecoveryCapability::admin_epoch`.
> 4. **`M1-25-04` (Genuine OS-lock contention proof, `store.rs`, `session26_recovery_atomicity.rs`):** Added `#[cfg(feature = "failpoints")]` `set_os_lock_contention_hook` inside `acquire_snapshot_os_lock` that calls `file.try_lock()` and fires **only** on `Err(std::fs::TryLockError::WouldBlock)` before blocking `file.lock()` (zero `unsafe`, zero sleeps). Added `PersistPausePoint::AfterAbortCompletedBeforeRemove` for deterministic `SIGABRT` crash testing inside abortion finalization.
>
> **Recovery Abortion State Transition Matrix:**
>
> | State (`phase`, `completed_outcome`) | Authority | Precondition | Durable Transition | Live Transition | Failure / Retry |
> | :--- | :--- | :--- | :--- | :--- | :--- |
> | `Prepared`, `None` (`is_initial_create: true`) | `RecoveryOp::AbortPrevious` + live `admin_epoch` | Snapshot absent, `expected_disk_digest: None`, `validate_aborted_initial_create` passes | Write `Completed("aborted_initial_create")` → unlink → `sync_parent_dir` | Consume `cap` + remove empty partition & fence **after** Step 3 | Fence & `cap` preserved; retry finishes unlink/dir-sync |
> | `Prepared`, `None` (`is_initial_create: false`) | `RecoveryOp::AbortPrevious` + live `admin_epoch` | Disk == `previous_digest`, `validate_aborted_previous_state` passes (rejects populated secondary host) | Write `Completed("aborted_to_previous_state")` → unlink → `sync_parent_dir` | Consume `cap` + install previous state & clear fence **after** Step 3 | Fence & `cap` preserved; retry finishes unlink/dir-sync |
> | `Completed`, `"aborted_initial_create"` | `RecoveryOp::AbortPrevious` | Rejects `CommitStagedCandidate` (`Conflict`) | Unlink + `sync_parent_dir` (idempotent) | Consume `cap` + clear fence | Retry idempotent via `recovery.json` or `PendingFinalizedRecovery` |
> | `Completed`, `"aborted_to_previous_state"` | `RecoveryOp::AbortPrevious` | Rejects `CommitStagedCandidate` (`Conflict`) | Unlink + `sync_parent_dir` (idempotent) | Consume `cap` + install previous state & clear fence | Retry idempotent via `recovery.json` or `PendingFinalizedRecovery` |
> | `Completed`, `"committed_staged_candidate"` | `RecoveryOp::CommitStaged` | Rejects `AbortToPreviousState` (`Conflict`) | Unlink + `sync_parent_dir` (idempotent) | Consume `cap` + restore candidate & clear fence | Retry idempotent |
>
> **Session 26 Regression Suite (`session26_recovery_atomicity.rs` — `4/4`, covering `R26-01`–`R26-12`):**
> - `r26_01_02_03_atomic_initial_create_abortion` (**`R26-01`–`R26-03`**): `RecoveryRemoveFail` keeps fence active on retained & peer handles and keeps `cap` unconsumed; persists `completed_outcome: "aborted_initial_create"`; rejects `CommitStagedCandidate` (`Conflict`); genuine Unix `SIGABRT` (`6`) + `MARKER:ABORT_INIT_COMPLETED` crash; retry with unconsumed `cap` succeeds (`rev=0`, receipt `"aborted_initial_create"`, fence & record cleared); subsequent creation writes `n_ok`.
> - `r26_04_05_06_07_previous_state_abortion_and_retry` (**`R26-04`–`R26-07`**): Populated secondary host rejected (`Conflict`) preserving both `indep` and original `recovery.json` bytes; `RecoveryRemoveDirSyncFail` (post-unlink!) keeps fence active and `cap` unconsumed; retry via `PendingFinalizedRecovery` re-runs `sync_parent_dir`, restores `n1`, clears fence & record; two clean restarts do zero work (`rec=0, apply_calls=0`).
> - `r26_08_09_10_admin_epoch_and_concurrent_capability_use` (**`R26-08`–`R26-10`**): Revoke + regrant advances `admin_epoch` (`ep3 > ep1`) permanently denying `old_cap`; fresh capability succeeds; two-thread race on one single-use capability yields exactly `1` `Ok` / `1` `Denied`; capability bound to `op-A` denied on mismatch (`Denied`).
> - `r26_11_12_genuine_os_lock_contention_and_clean_lifecycle` (**`R26-11`–`R26-12`**): Genuine `TryLockError::WouldBlock` proven across two OS processes via `p2_would_block.marker` (zero sleeps); `p2.try_wait().is_none()` before releasing `p1`; `rec1 + rec2 == 1`; two clean restarts do zero work (`apply_calls=0`, `control=1`, `lock-proof=1`).
>
> **Remaining External / Platform Notes:**
> - On Unix (`macOS APFS`, `Linux`), `sync_parent_dir` calls `File::sync_all()`; non-Unix is a no-op (no equivalent power-loss guarantee claimed there). Local verification covers simulated I/O failpoints and genuine `SIGABRT` crashes (not physical power loss).
> - Simultaneous total loss of both snapshot and `.hcir_meta/` evidence cannot be distinguished from a clean workspace.
> - Remote Linux CI run pending push (`.github/workflows/ci.yml` runs `cargo test --workspace --no-default-features` and `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`, collecting `session26_recovery_atomicity.rs` automatically). **M2–M6** not started.
>
> ---
>
> **Prior Session 25 Summary (Recovery Authority, Preconditions & Deterministic Verification, layered on `dd27469d598f4da0208d4c12e3acf954348dd972`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings` (default & `--features failpoints`): **0 warnings**
>   - `cargo test --workspace --no-default-features`: **207 tests + 2 doc-tests = 209/209 passed** (`hbllm_hcir_kernel`: **57/57**; re-run after final capability-precedence edit)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **79/79 passed** (all 75 baseline preserved + **4/4** `session25_recovery_authority.rs` covering `R25-01`–`R25-15`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build -p hbllm_hcir_kernel --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>
> **Session 25 Fixes (`M1-24-01`–`M1-24-05`):**
> 1. **`M1-24-01` (`CommitStagedCandidate` preconditions, `store.rs`):** Enforced strict disk-state validation before promoting any staged candidate: matches `candidate` → idempotent finish; matches `previous_digest && previous_revision` → allow authorized promotion; missing → allowed **only** when `is_initial_create == true`; newer/divergent/unexpected → `Err(Conflict)` preserving snapshot, recovery record, and staged candidate. Enforced `expected_disk_digest` (`StaleRevision` on mismatch). `Completed` records never authorize replacement or rollback.
> 2. **`M1-24-02` (Prevalidation before cleanup + safe same-host abort, `store.rs`, `authority.rs`):** Both `CommitStagedCandidate` and `AbortToPreviousState` prevalidate host/authority/preconditions **before** irreversible rename or metadata removal. Added `Host::install_aborted_previous_state` so same-host `AbortToPreviousState` succeeds cleanly without hitting the ordinary candidate-only predicate. Removed lock gap in `AcceptAuthoritativeDigest` by calling `reconcile_fenced_authorized_locked` under the already-held OS & partition locks.
> 3. **`M1-24-03` (Explicit administrative recovery authority, `authority.rs`, `store.rs`, `lib.rs`):** Added separate `recovery_admins` grant set (`Host::set_recovery_admin`, cleared automatically on `set_access(..., false)` / `revoke`), unforgeable single-use `RecoveryCapability` (private fields; bound to `host_id`, `partition`, `GrantEpoch`, `RecoveryOp`, `StorageIdentity`, optional `operation_id`), structured audit `RecoveryReceipt` (zero payload/secret leaks), and `*_authorized` entrypoints (`recover_abandoned_prepared_authorized`, `reconcile_fenced_authorized`, `cleanup_abandoned_staging_authorized`). Validated capability **before** reading recovery metadata (`Denied` > `Conflict` — prevents replay/unauthorized probing). Hardened `Host::install_aborted_initial_create` to refuse wiping independently populated partitions.
> 4. **`M1-24-04` (Strict staging ownership, `store.rs`):** Added `validate_staged_file_name` (single normal component, exact `<short_id>.tmp.<pid>.<seq>` format, no `.rec.`, no traversal, regular file via `symlink_metadata`, stays inside `.hcir_meta`). Enforced in both candidate promotion and `cleanup_obsolete_staging_locked`. `cleanup_abandoned_staging_authorized` verifies snapshot ownership even when no active recovery record exists.
> 5. **`M1-24-05` (Deterministic multi-process & `SIGABRT` verification, `session25_recovery_authority.rs`):** Two-process recovery proves genuine OS lock contention via synced `p1_locked.marker` / `p2_started.marker` / `p2.try_wait().is_none()` / `p1_release.marker` (zero arbitrary sleeps). Child aborts verify **both** Unix `SIGABRT` (`signal() == Some(6)`) **and** synced `marker.txt`.
>
> **Recovery Operation Authorization Matrix:**
>
> | Operation | Ordinary `WorkspaceHandle` | Requires `recovery_admin` / `RecoveryCapability` | Single-Use | Audit Receipt |
> | :--- | :--- | :--- | :--- | :--- |
> | Automatic `open_or_init` / `restore_owned` (exact candidate match) | Allowed (live grant) | No | N/A | Verified via `RecoveryRecord` |
> | `recover_abandoned_prepared_authorized(CommitStagedCandidate)` | **Denied** | Yes (`RecoveryOp::CommitStaged`) | Yes | `RecoveryReceipt` |
> | `recover_abandoned_prepared_authorized(AbortToPreviousState)` | **Denied** | Yes (`RecoveryOp::AbortPrevious`) | Yes | `RecoveryReceipt` |
> | `reconcile_fenced_authorized` / `AcceptAuthoritativeDigest` | **Denied** | Yes (`RecoveryOp::ReconcileAuthoritative`) | Yes | `RecoveryReceipt` |
> | `cleanup_abandoned_staging_authorized` | **Denied** | Yes (`RecoveryOp::CleanupStaging`) | Yes | `RecoveryReceipt` |
>
> **Session 25 Regression Suite (`session25_recovery_authority.rs` — `4/4`, covering `R25-01`–`R25-15`):**
> - `r25_01_02_03_05_07_08_preconditions_and_recovery_capability` (**`R25-01`, `R25-02`, `R25-03`, `R25-05`, `R25-07`, `R25-08`**): Verified `SIGABRT` (`6`) + `MARKER:S25_PREP`; ordinary handle rejected (`Denied`); wrong-host, wrong-op, and revoked/stale-epoch capabilities rejected (`Denied`); bad `expected_disk_digest` rejected (`StaleRevision`); newer snapshot protected (`Conflict`); valid promotion returns `RecoveryReceipt`; replaying consumed capability returns `Denied`.
> - `r25_04_06_09_same_host_abort_and_populated_protection` (**`R25-04`, `R25-06`, `R25-09`**): Same-host `AbortToPreviousState` after `RecoveryPrepareDirSync` restores `n1` and clears fence cleanly; initial-create abort refuses to wipe an independently populated partition (`Conflict`).
> - `r25_10_11_strict_staging_validation_and_cleanup_ownership` (**`R25-10`, `R25-11`**): Foreign workspace cleanup rejected (`Denied`); deletes only valid `<base>.tmp.<pid>.<seq>`, preserving non-numeric prefix lookalikes and symlinks.
> - `r25_12_to_15_deterministic_concurrent_recovery_and_lifecycle` (**`R25-12`–`R25-15`**): Deterministic two-process lock contention proof with zero sleeps; both processes succeed with `rec=0, apply_calls=0` on follow-up restart; `control` + `det-conc` served; subsequent `post-r25` write succeeds.
>
> **Remaining External / Platform Notes:**
> - On Unix (`macOS APFS`, `Linux`), `sync_parent_dir` calls `File::sync_all()`; non-Unix is a no-op (no equivalent power-loss guarantee claimed there). Local verification covers simulated I/O failpoints and genuine `SIGABRT` crashes (not physical power loss).
> - Simultaneous total loss of both snapshot and `.hcir_meta/` evidence cannot be distinguished from a clean workspace.
> - Remote Linux CI run pending push (`.github/workflows/ci.yml` collects `session25_recovery_authority.rs` automatically). **M2–M6** not started.
>
> ---
>
> **Prior Session 24 Summary (layered on `7687633bcfc074681ff18dcd3a9ef093f4401011`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: `FMT OK` / clean
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings` (default & `--features failpoints`): **0 warnings**
>   - `cargo test --workspace --no-default-features`: **207 tests + 2 doc-tests = 209/209 passed** (`hbllm_hcir_kernel`: **57/57**; all 57 baseline preserved)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **75/75 passed** (all 71 baseline preserved + **4/4** `session24_recovery_completion.rs` covering `R24-01`–`R24-15`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build -p hbllm_hcir_kernel --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>   - Self-audit grep (`let _ =` on `write_recovery_record`, `mark_recovery_uncertain`, `sync_parent_dir`, `finalize_recovery_record`): **0 matches**
>
> **Baseline Defects Reproduced on `7687633b` & Fixed:**
> 1. **`M1-23-01` (Production vs Simulated Error Equivalence):** Injected `RecoveryPrepareDirSync` returned `UncertainCommit` while real `sync_parent_dir` returned `Io` (failing to fence). Unified all production and failpoint errors behind `PersistPhase` + `classify_phase_error` (`store.rs`) using raw injected `std::io::Error`s (`injected_io_err`). Pre-replace errors stay unfenced (`Codec`/`Io`); `PrepareDirSync`, `SnapshotDirSync`, `FinalizeWrite`, `FinalizeRemove`, and `FinalizeDirSync` always return `UncertainCommit` and fence `Host` with `RecoveryContext`.
> 2. **`M1-23-02` (Universal Finalization Fencing):** Direct `save_owned_locked` propagated `finalize_recovery_record` failures without fencing `Host`. Added `finalize_with_fence` used across both direct `save_owned_locked` (covers direct save & `WorkspaceRuntime::persist`) and `WorkspaceRuntime::save_and_install_candidate_locked` (covers commit, correct, tombstone, confirmations, extensions, recovery). Secondary errors from `mark_recovery_uncertain` / `write_recovery_record` are preserved in the returned error message (zero silent `let _ =` drops).
> 3. **`M1-23-03` (Abandoned `Prepared` Recovery Without Original `Host`):** Upgraded `RecoveryRecord` to `version: 2` (backward-compatible with `v1` via serde defaults) carrying `operation_id`, `is_initial_create`, and `staged_file_name`. Added `PreparedRecoveryChoice` + `DurableWorkspaceStore::recover_abandoned_prepared` (`CommitStagedCandidate`, `AbortToPreviousState`, `AcceptAuthoritativeDigest`) and updated `reconcile_fenced_to_authoritative` to use durable `RecoveryRecord` bounds when no in-memory `RecoveryContext` exists.
> 4. **`.hcir_meta` Durability & Abandoned Staging Cleanup:** Added `ensure_meta_dir_durable` (syncs parent dir after creating `.hcir_meta`) and `DurableWorkspaceStore::cleanup_abandoned_staging` (lock-protected, ownership-verified, protects any active `staged_file_name`, idempotent, never touches unrelated files or sibling workspaces).
>
> **Complete Recovery State Transition Table:**
>
> | State | Precondition / Authority | Durable Evidence | Permitted Ops | Auto Recovery | Operator Recovery | Cleanup |
> | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
> | No record | Active grant + unfenced | Snapshot (or absent on init) | Normal R/W/save/publish/delete | N/A | N/A | `cleanup_abandoned_staging` removes orphan `<id>.tmp.*` |
> | `Prepared` (`v2`) | Written & dir-synced **before** `fs::rename` | `recovery.json` + optional `staged_file_name` | Recovery/reconcile only; ordinary ops return `UncertainCommit` | If disk == `candidate_digest`, `open_or_init`/`restore_owned` advances & clears | `recover_abandoned_prepared` (`CommitStagedCandidate`, `AbortToPreviousState`, `AcceptAuthoritativeDigest`) works in fresh process | Removes staged file only after resolution |
> | `Uncertain` | Post-rename dir-sync or install/finalize failed | `recovery.json` (`phase: uncertain`) + `RecoveryContext` (in-proc) | Recovery/reconcile only; `Denied` > `UncertainCommit` | Exact candidate match (or `is_valid_recovery_successor` on original `Host`) | `reconcile_fenced_to_authoritative` (strictly newer `tx_rev`, exact `base_rev` & `expected_disk_digest`) | `sync_parent_dir` → `Completed` → unlink → `sync_parent_dir` **before** clearing live fence |
> | `Completed` | Verified install/restore before unlink | `recovery.json` (`phase: completed`) | Recovery retry / restart | Unlink + dir-sync idempotently | Retry `restore_owned` / `open_or_init` | Unlink + dir-sync + `cleanup_obsolete_staging_locked` |
> | Legacy `.fence` | Session 22 artifact | `<stem>.fence` | Single-stem recovery only; multi-stem returns `Conflict` | Enforces candidate match if unambiguous | Inspect directory; never delete ambiguous `.fence` blindly | Removed only after verified recovery + `sync_parent_dir` |
>
> **Session 24 Regression Matrix (`session24_recovery_completion.rs` — `4/4` test functions, `R24-01`–`R24-15`):**
> - `r24_01_02_error_equivalence_and_prepare_dir_sync_fencing` (**`R24-01`, `R24-02`**): Pre-replace failpoints (`Serialize`, `Write`, `FileSync`, `Rename`, `BeforeRename`) stay unfenced with bytes untouched; `RecoveryPrepareDirSync` & `AfterRenameBeforeDirSync` return `UncertainCommit`, fence retained + fresh handles, keep record, and leave unrelated `t2` live.
> - `r24_03_04_direct_save_and_runtime_persist_finalization_fencing` (**`R24-03`, `R24-04`**): Both direct `save_owned` and `rt.persist()` with `RecoveryRemoveFail` and `RecoveryRemoveDirSyncFail` return `UncertainCommit`, fence retained + fresh handles, record `recovery_context`, recover cleanly on fresh `Host`, and do zero work on two subsequent restarts.
> - `r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation` (**`R24-05`..`R24-11`**): Genuine `std::process::abort()` child crashes verified via synced `marker.txt` (`MARKER:PREPARED_INIT`, `MARKER:PREPARED_REPL`, `MARKER:COMPLETED_BEFORE_REMOVE`, `MARKER:RECON_BEFORE_CLEANUP`). Tests wrong-partition rejection (`Denied`), corrupt staged candidate rejection (`Codec`), `CommitStagedCandidate` + `AbortToPreviousState` + fresh-process `reconcile_fenced_to_authoritative`, crash during recovery finalization (`rec1=1`, `rec2=0`), and crash during reconciliation with clean retry.
> - `r24_12_to_15_concurrent_recovery_staging_cleanup_and_lifecycle` (**`R24-12`..`R24-15`**): Two separate OS child processes recover simultaneously with zero errors and zero duplicate effects (`rec=0, apply_calls=0, query_hits=1`); `cleanup_abandoned_staging` removes only A's obsolete tmp while protecting B's tmp & unrelated files (idempotent); integrated lifecycle across commit/correct/tombstone/uncertainty/recovery preserves control, drops tombstoned `v2fact`, serves `survivor`, and leaves zero stranded records.
>
> **Platform Guarantees & Remaining External Items:**
> - **Platform durability:** On Unix (`macOS APFS`, `Linux`), `sync_parent_dir` issues `File::sync_all()` on parent directories; on non-Unix platforms `sync_parent_dir` is a no-op, so equivalent power-loss directory durability is **not** claimed there. Local tests cover simulated I/O failpoints and genuine `std::process::abort()` crashes (not physical power loss).
> - **Simultaneous total loss:** No protocol can establish freshness if both the snapshot and all `.hcir_meta/` records are simultaneously lost or rolled back.
> - **CI / External:** `.github/workflows/ci.yml` executes `--no-default-features` and `--features failpoints` (collecting `session24_recovery_completion.rs` automatically). Remote Linux CI run pending push. **M2–M6** not started.
>
> ---
>
> **Prior Session 23 Summary (layered on `594997890bad48537dea5138aad8305e3d9972ed`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings` (default & `--features failpoints`): **0 warnings**
>   - `cargo test --workspace --no-default-features`: **207 tests + 2 doc-tests = 209/209 passed** (`hbllm_hcir_kernel`: **57/57**; all 56 baseline preserved + `s4_path_derivation_disjoint_and_rejects_meta_dir`)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **71/71 passed** (all 64 baseline preserved + **7/7** `session23_recovery.rs`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed**
>   - `cargo build -p hbllm_hcir_kernel --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>
> **Baseline Reproductions on `59499789` (before fixes — `0/3` passed):**
> - **`S4`:** `workspace.snap`, `workspace.json`, and `workspace.snap.fence` collided via `with_extension("fence")`; `open_rt` on `workspace.snap.fence` failed with `Err(Denied)` (`session23_recovery.rs`).
> - **`S5`:** Missing `ws.snap` with unresolved `ws.fence` silently initialized a fresh empty workspace in `WorkspaceRuntime::open_or_init`.
> - **`S6`:** Fresh `Host` calling direct `save_owned` with the current disk digest bypassed `ws.fence` and overwrote `ws.snap`.
>
> **Session 23 Protocol Design (`store.rs`, `runtime.rs`, `authority.rs`):**
> - **Unambiguous metadata directory (`<parent>/.hcir_meta/`):** `derive_snapshot_meta_paths` hashes the **full filename bytes** (`blake3[..32]`) to produce disjoint `<id>.lock`, `<id>.recovery.json`, and exclusive `create_new(true)` staging files `<id>.tmp.<pid>.<seq>` on the same filesystem. Paths inside `.hcir_meta/` or empty/`.`.`..` filenames fail closed with `Err(Conflict)`. `DurablePublicationStore` retains its legacy `.lock` path for `g20_multiprocess` / `hcir-fixture-runner` compatibility.
> - **Write-ahead `RecoveryRecord v1` state transitions:**
>
> | Phase | Written When | Allowed Recovery Outcome | Cleanup Rule |
> | :--- | :--- | :--- | :--- |
> | `Prepared` | Atomically written & dir-synced **before** `fs::rename(tmp, snap)` | Disk matches `candidate_digest && candidate_revision` → `restore_owned` advances & clears; disk matches old/missing → fail closed (`Conflict`/`UncertainCommit`) until explicit operator action | Direct `save_owned` finalizes immediately; `WorkspaceRuntime` finalizes only after `commit_candidate_if_revision` succeeds |
> | `Uncertain` | Upgraded after post-rename `sync_parent_dir` or host-install failure | Same strict `candidate_digest && candidate_revision` verification (or explicit `reconcile_fenced_to_authoritative` for strictly newer state) | `sync_parent_dir(snap)` → `Completed` → unlink → `sync_parent_dir(meta_dir)` **before** clearing in-memory fence |
> | `Completed` | Written & dir-synced after verified install / restore | Retryable unlink + `sync_parent_dir` (idempotent on restart) | Unlink + dir-sync; errors propagate without clearing live fence |
>
> **Success point & filesystem guarantees:** Atomic commit occurs at `fs::rename(&tmp_path, path)` followed by `sync_parent_dir(path)`. Errors from prepare, rename, sync, unlink, or install are never silently discarded. Local tests verify simulated I/O failpoints (`S1`, `S7`) and genuine `std::process::abort()` child crashes (`S2`, `S3`); true physical power-loss durability depends on OS/filesystem `fsync` semantics (tested on macOS APFS `Darwin 24.6.0 x86_64`).
>
> **Session 23 Regression Matrix (`S1`–`S10`, `session23_recovery.rs` — `7/7` failpoints, `1/1` default):**
>
> | ID | Scenario | Fault Type | Observed Outcome |
> | :--- | :--- | :--- | :--- |
> | `S1` | Recovery record serialize, write, rename, dir-sync fail | Simulated I/O failpoint | Snapshot bytes unchanged; `apply_calls` unchanged; `RecoveryPrepareDirSync` retains record & fences partition |
> | `S2` | Crash after `Prepared`, before snapshot rename (initial create & replace) | Genuine `std::process::abort()` | Initial create: `open_or_init` returns `UncertainCommit` (no empty workspace); replace: returns `Conflict` (record retained) |
> | `S3` | Crash after snapshot rename, before host install | Genuine `std::process::abort()` | Stale backup rejected (`Conflict`); actual candidate recovers once (`rec1=1`), clears record; 2nd restart `rec2=0, apply_calls=0` |
> | `S4` | `workspace.snap`, `workspace.json`, `workspace.snap.fence`, `workspace.snap.lock` | Integration + default | Disjoint `.hcir_meta/<id>.*` paths; fencing `workspace.snap` leaves siblings live; `.hcir_meta/*` rejected (`Conflict`) |
> | `S5` | Fence present with missing snapshot | Integration | `open_or_init` fails closed BEFORE missing-file branch; recovery evidence retained |
> | `S6` | Existing second runtime & fresh `Host` direct save while fenced | Integration | Existing runtime fails before adapter call (`apply_calls` unchanged); fresh `Host` `save_owned` blocked; bytes unchanged |
> | `S7` | Recovery record remove & post-remove dir-sync fail during restore | Simulated I/O failpoint | Live fence stays active (`UncertainCommit`); subsequent retry succeeds & clears record |
> | `S8` | Ambiguous Session 22 legacy `.fence` with two sibling stems | Integration | Fails closed (`Conflict`); legacy `.fence` preserved byte-for-byte; invalid `.hcir_meta` path rejected |
> | `S9` | Publish/delete confirm & two clean restarts | Integration | Exactly one logical effect; `rec=0, apply_calls=0, remove_calls=0` on both restarts |
> | `S10` | Healthy create, update, delete, direct save | Integration | Zero stranded recovery records; `recovery_context=None`; survives restarts |
>
> **Upgrade & Operator Recovery Procedure:**
> - **Upgrading from Session 22:** Do not run old and new binaries concurrently against the same snapshot directory. Legacy `<stem>.fence` files are detected automatically on open/save/restore: an unambiguous single-stem marker is enforced and removed only after verified recovery + `sync_parent_dir`. An ambiguous marker (multiple files sharing `<stem>`) fails closed (`Conflict`) without deleting evidence — operator inspects the directory, moves unrelated siblings or confirms the authoritative snapshot, and never deletes `.fence` blindly.
> - **Missing snapshot with unresolved recovery record:** Do not delete `.hcir_meta/<id>.recovery.json` to force reinitialization. Inspect `recovery_record_path(snapshot_path)` and authoritative backups; restore the matching `candidate_digest` (or run explicit `reconcile_fenced_to_authoritative` with the authorized operator's verified `expected_disk_digest` and `base_revision`).
> - **Limits:** An in-memory fence alone cannot stop another OS process (durable `.hcir_meta/<id>.recovery.json` coordinates cross-process/cross-host safety under the snapshot OS lock). No protocol can detect freshness if **both** the snapshot and all `.hcir_meta/` evidence are simultaneously lost or rolled back.
> - **CI / External:** `.github/workflows/ci.yml` executes `--no-default-features` and `--features failpoints` (collecting `session23_recovery.rs`); remote Linux CI run pending push. **M2–M6** not started.
>
> ---
>
> **Prior Session 22b Summary (layered on `7b0b794ce9c55ef822edeacf801412e3cb9596de`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check` & `git diff --check`: clean
>   - `cargo clippy` (`hbllm_hcir_kernel` default & `failpoints`; `hbllm_semantic_search --no-default-features --features test-hooks`): **0 warnings**
>   - `cargo test --workspace --no-default-features`: **206 tests + 2 doc-tests = 208/208 passed** (including **56/56** `hbllm_hcir_kernel` default tests)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **64/64 passed** (+1 `durable_fence_sidecar_and_explicit_reconciliation`)
>   - `cargo test -p hbllm_semantic_search --no-default-features --features test-hooks`: **17/17 passed** (+1 `native_query_entry_barrier_blocks_cleanly_and_recovers_after_release`)
>   - `cargo build -p hbllm_hcir_kernel --no-default-features` & PyO3 tree check: **pass / 0 PyO3 matches**
>   - `hbllm_semantic_search` release wheel rebuilt via `maturin develop --release` (default features — **zero test hooks shipped**)
>   - Python suites (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`, `test_hybrid_span_index_disk.py`, `test_cu_integrated_runtime_acceptance.py`): **66/66 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>
> **Limitations Closed in Session 22b:**
> 1. **Restart-durable uncertainty fence (`<snapshot>.fence`):** Host-local `FenceSidecar` (strictly outside portable `SnapshotBody` JSON) is written atomically via `write_fence_sidecar` on every post-rename uncertainty (`AfterRenameBeforeDirSync`, `sync_parent_dir`, post-write install failure). Fresh `Host` restarts via `open_or_init` / `restore_owned` verify incoming snapshot matches `candidate_digest` & `candidate_revision`, rejecting older backups with `Err(Conflict)` while retaining `.fence`; the sidecar clears only after `sync_parent_dir` and verified install succeed (`durable_fence_sidecar_and_explicit_reconciliation` Part A).
> 2. **Explicit operator reconciliation (`R5` extended peer write):** Added `DurableWorkspaceStore::reconcile_fenced_to_authoritative(path, host, ws, expected_base_revision, expected_disk_digest, supported_features)` backed by `Host::reconcile_workspace_snapshot`. Requires authorized grant, active fence, exact `base_revision`, exact `StorageIdentity`, exact `expected_disk_digest`, and strictly newer `tx_revision > candidate_revision`; clears fence & `.fence` sidecar after `sync_parent_dir`. Ordinary `restore_owned` remains strict (`Err(Conflict)`) when peer wrote beyond pending replay (`durable_fence_sidecar_and_explicit_reconciliation` Part B).
> 3. **Extended historical fixtures with real `optional_extensions` & pending work:** Built from unmodified `hbllm_hcir_kernel` libraries exported via `git archive`:
>    - `rust/hcir_kernel/tests/fixtures/snapshot_471a714b_ext_pending.json` (SHA-256 `c44570810394583b8bb0b1559b7fb4a1db988cce297008d286d3401d615232e7`, graph hash `3c13e4ec...a84aa2`, payload digest `367f7b9f...231ce0`) → fails closed with `Err(Conflict)` preserving fixture bytes & live state.
>    - `rust/hcir_kernel/tests/fixtures/snapshot_9a5e8c01_ext_pending.json` (SHA-256 `bb121994ed341d20c2188f75d2487030ab005ee131f7397129db5e8c4a921da9`, graph hash `3c13e4ec...a84aa2`, payload digest `26c39bfe...02f61`) → fails closed with `Err(Codec(_))` preserving fixture bytes & live state.
>    - Tested via `session21_integrity.rs` (temp-copied so `.lock` sidecars never pollute `tests/fixtures/`).
> 4. **Native in-flight query barrier & GIL release (`M1-19-08`):** `PyNativeHybridSpanIndex::query` now releases the Python GIL via `py.allow_threads(...)`. Added opt-in `test-hooks` Cargo feature (excluded from `default`/release wheels) with `query` entry barrier verified by `native_query_entry_barrier_blocks_cleanly_and_recovers_after_release` (proves real native entry, deterministic barrier release, clean worker exit, and healthy subsequent query).
>
> **Remaining External / Out-of-Scope Note:**
> - Remote Linux CI run on GitHub Actions has not been executed from this local session (no push performed).
> - **M2–M6** remain untouched and pending independent owner review.
>
> ---
>
> **Prior Session 22 Summary (layered on `ab74fc1cf116f131945d9f594f1a0b8e9509650e`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check`: `FMT OK`
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings`: **0 warnings**
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **206 tests + 2 doc-tests = 208/208 passed** across 11 crates (including **56/56** `hbllm_hcir_kernel` default tests; all 55 baseline preserved + 1 new `session22_persistence` default test)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **63/63 passed** (all 59 baseline preserved + 4 `session22_persistence` tests)
>   - `cargo build -p hbllm_hcir_kernel --no-default-features`: pass
>   - `cargo tree --workspace --no-default-features -e normal,build | grep -i pyo3`: **0 matches**
>   - `test_rust_abi_version.py` + `test_rust_native_equivalence.py`: **15/15 passed**
>   - `test_hybrid_span_index_disk.py` + `test_cu_integrated_runtime_acceptance.py`: **51/51 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK**
>   - `git diff --check`: clean
>
> **Baseline Reproductions on `ab74fc1c` (before fixes — `0/3` passed):**
> - **`M1-21-01`:** `save_owned(&snap_a, &host, &ws_b, Some(&digest_a))` returned `Ok(("e7991560...", "fd4d347b..."))` instead of `Err(KernelError::Denied)` (foreign tenant overwrote A's snapshot using A's digest).
> - **`M1-21-02`:** Direct `save_owned` hitting `AfterRenameBeforeDirSync` returned `Err(UncertainCommit)`, yet `handle.read_view().get_node("n1")` still succeeded instead of returning `Err(UncertainCommit(_))`.
> - **`M1-21-03` (`R1`):** Older valid backup (rev `4`) offered at the authoritative path with exact live `expected_tx_revision` returned `Ok(("8998a658...", "fe18b41d...", 4))` instead of `Err(KernelError::Conflict)` (silently resurrected deleted content).
>
> **Session 22 Fixes (`M1-21-01`–`M1-21-03` + bonus hardening):**
> 1. **Shared Snapshot Ownership & Integrity Validator (`store.rs`):** Added `validate_snapshot_bytes` enforcing owner partition match (`Denied` **first** to prevent probing foreign integrity/schema details), recomputed BLAKE3 `digest_body`, `Envelope::validate`, canonical graph hash, and publication partition ownership. Reused in `write_capture_locked`, `peek_disk_digest_locked` (runtime preflight), and `restore_owned_locked`. Replaced `path.exists()` with `fs::read`/`fs::metadata` matching `ErrorKind::NotFound` separately from access/metadata errors. Preserved M02 rejection of unpopulated `save_owned` (`Err(Denied)`).
> 2. **Mandatory Common-Boundary Fencing (`store.rs`, `authority.rs`, `runtime.rs`):** Every post-rename failure (`AfterRenameBeforeDirSync`, `sync_parent_dir`, `AfterRenameBeforeInstall`, post-write revision drift) now calls `host.fence_partition_with_context(ws, ctx)` directly at the common boundary before returning `Err(UncertainCommit)`. Existing fences are never overwritten (`or_insert`). Also fixed `CommitPort::{upsert_node, upsert_edge}` to check `checked_add(1)` before mutating state.
> 3. **Trusted Host-Side `RecoveryContext` & Lineage Verification (`authority.rs`, `publication.rs`):** Replaced `BTreeSet<Partition>` with `BTreeMap<Partition, RecoveryContext>` holding host-local `StorageIdentity` (canonicalized parent dir + filename; never serialized into portable snapshots), `last_verified_digest`, `candidate_revision`, `candidate_digest`, `base_revision`, and exact `candidate_state`. Exposed read-only `Host::recovery_context(&ws)` for authorized diagnostics. Added `PublicationLedger::is_valid_recovery_successor` (clones candidate ledger, replays resolved pending publish/delete obligations, asserts exact structural equality + exact `tx_revision` step count).
>
> **Recovery Matrix (`R1`–`R6`, `session22_persistence.rs`):**
>
> | ID | Scenario | Observed Result | Fence / State |
> | :--- | :--- | :--- | :--- |
> | `R1` | Older valid backup offered at authoritative path with exact live `expected_tx_revision` | `Err(Conflict)` | Fence retained; deleted `doc1` not resurrected |
> | `R2` | (a) Divergent valid snapshot (rehashed struct-order digest) at same `candidate_revision`; (b) Exact candidate at alternate path | Both `Err(Conflict)` | Fence retained |
> | `R3` | Malformed JSON, wrong-owner, unsupported schema (rehashed digest), or revoked handle | `Codec` / `Denied` / `UnsupportedSchema` | Fence retained; zero live/adapter effects; `Denied` > `UncertainCommit` |
> | `R4` | Actual renamed candidate at authoritative path, then two fresh reopens | Cleared fence; `n2` live, `n1` absent; `rec1=1`, `rec2=0`, `apply_calls=0` on 2nd | Authoritative & idempotent |
> | `R5` | Fresh Host B replays pending `doc2` after Host A fenced; forged higher-rev snapshot tested separately | Forged ext: `Err(Conflict)` (fence retained); legitimate replay: accepted via `is_valid_recovery_successor` | Zero rollback; `pending=0`, `recovery_context=None` |
> | `R6` | First-ever save (`set_optional_extension_and_persist`) on empty partition hits `AfterRenameBeforeDirSync` | Same-Host `open_or_init` rejected (`Err(StaleRevision)`); explicit `restore_owned(..., Some(0), ...)` succeeds | Implicit clear blocked; `first=val` recovered |
>
> **Extended Interleaving Matrix (`T1`–`T5`, `session22_persistence.rs` — zero sleeps):**
> - **`T1` (tombstone & extension):** Writer A paused at `AfterStagingBeforeRename` + `BeforeRename` failpoint. Peer sees committed `n1` only (`k_fail` absent). Writer B (`upsert_node("n_b")`) deterministically proves `try_lock` contention via `set_tx_contention_hook` before A releases and fails (`Err(Io)`). B's accepted state is explicitly persisted via `save_owned` and survives fresh restart.
> - **`T2` (`commit_if_hash_matches` & `in_branch`):** Writer A paused at `AfterRenameBeforeHostInstall`; peer deterministically contends via `set_tx_contention_hook`, waits for install, then either serializes cleanly or gets `Err(StaleRevision)` — zero lost `k_a=v_a`.
> - **`T3` (partial multi-target):** `SearchIndex` succeeds & confirms while `EmbeddingCache` fails (`Err(Io)`); `pending_count=1`. Restart #1 recovers only `EmbeddingCache` (`rec1=1`, `t1_calls=0`, `t2_calls=1`). Restart #2 is a no-op (`rec2=0`, `0` calls).
> - **`T5` (deterministic revoke contention):** Replaced 40ms sleep with `set_revoke_contention_hook` firing inside `Host::set_access` right after `tx_lock.try_lock()` returns `None`, at both `AfterApprovalBeforeRemoval` and `AfterRemovalBeforeConfirmation`. Revocation waits until deletion completes (`doc_spans=0`), then old-epoch commit fails with `Err(Denied)`.
> - **`M1-21-02b` (post-write install failure):** `PersistFailpoint::AfterRenameBeforeInstall` fences partition with `RecoveryContext`; explicit recovery restores `n2`.
>
> **Public API Matrix Deltas (Session 22):**
> - `DurableWorkspaceStore::save_owned`: `check_grant_and_not_fenced` → `validate_snapshot_bytes` (`Denied` > `Conflict` > `UnsupportedSchema` > `StaleRevision`) → `os_lock -> partition_tx_lock -> HostState` → fences with `RecoveryContext` on any post-rename failure; rejects unpopulated partition with `Denied`.
> - `DurableWorkspaceStore::restore_owned`: `check_handle_authorized` → `validate_snapshot_bytes` → if fenced, verifies `expected_tx_revision == Some(ctx.base_revision)`, `StorageIdentity`, and exact candidate OR `is_valid_recovery_successor`; clears fence only on verified install.
> - `Host::recovery_context(&ws)`: grant-checked (`Denied`), allowed while fenced (read-only diagnostic).
> - `Host::set_access` / `CommitPort::{upsert_node, commit_if_hash_matches, in_branch}`: `#[cfg(feature = "failpoints")]` `try_lock` contention hooks only (compiled out of default/release builds).
>
> **Restart Limitations, Operational Recovery & Remaining Scope:**
> - **Restart guarantee:** In-memory `Host` fences and `RecoveryContext` do **not** survive process restart. A self-consistent snapshot alone cannot prove global freshness if all independent evidence is lost; the configured authoritative snapshot path is the single local source of truth after restart.
> - **Operational reconciliation (`R5` when peer wrote new data beyond pending replay):** Host A safely refuses with `Err(Conflict)` and stays fenced; inspect `host.recovery_context(&ws)` vs disk, then open a fresh `Host` on the authoritative path to adopt newer committed state.
> - **Historical fixtures (`471a714b`, `9a5e8c01`):** Verified via `session21_integrity.rs` (temp-copied so `.lock` sidecars never pollute `tests/fixtures/`). Note: neither commit's `hcir-fixture-runner` CLI creates snapshots with pending work or optional extensions (`save_owned` only runs on the default graph init); extended library-level fixtures with pending work/extensions are not yet archived.
> - **Cancellation (`M1-19-08`) & CI:** Unchanged — Python worker test establishes scheduling & awaiter cancellation before `orig_query` (no native test blocking hooks in release wheels). `.github/workflows/ci.yml` collects `session22_persistence.rs` automatically under both `--no-default-features` and `--features failpoints`; remote Linux CI run pending.
>
> ---
>
> **Prior Session 21 Summary (layered on `57a51103d805cd76af5e697438d7a90a5a3ddea6`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64` (macOS APFS)
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval, merge, or deploy)
> - **Verified Totals (Local):**
>   - `cargo fmt --all -- --check`: pass (0 diffs after `cargo fmt --all`)
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --all-targets -- -D warnings`: **0 warnings**
>   - `cargo clippy -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings`: **0 warnings**
>   - `cargo test --workspace --no-default-features`: **205 tests + 2 doc-tests = 207/207 passed** across 11 crates (including **55/55** `hbllm_hcir_kernel` default tests; +2 new Session 21 default tests)
>   - `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`: **59/59 passed** (+2 default +2 failpoints tests in `session21_integrity.rs`; retains `session19_matrix` `7/7` and `session20_integrity` `6/6`)
>   - `cargo build -p hbllm_hcir_kernel --no-default-features`: pass
>   - `cargo tree --workspace --no-default-features -e normal,build | grep -i pyo3`: **0 matches**
>   - `test_rust_abi_version.py` + `test_rust_native_equivalence.py`: **15/15 passed**
>   - `test_hybrid_span_index_disk.py` + `test_cu_integrated_runtime_acceptance.py`: **51/51 passed**
>   - Outside-repo wheel smoke test (`cd /tmp`): **11/11 installed native modules imported OK** (`hbllm_hcir_graph`, `hbllm_compute`, `hbllm_semantic_search`, `hbllm_structure_matcher`, `hbllm_simulation_engine`, `hbllm_perception_rs`, `hbllm_concept_extract`, `hbllm_policy_eval`, `hbllm_knowledge_graph`, `hbllm_confidence`, `hbllm_network_utils`)
>   - `git diff --check`: clean
>
> **Session 21 Fixes (`§1`–`§3`):**
> 1. **Consistent partition fencing (`§1`):** Centralized `check_grant_and_not_fenced` (`check_grant` → `Denied` FIRST, THEN `fenced_partitions` → `UncertainCommit`) across all ordinary `Host`, `ReadView`, `CommitPort`, and `save_owned` APIs. Added `Host::check_handle_authorized` (grant-only for `restore_owned_locked`) and `Host::diagnostic_tx_revision_for_recovery` (minimum safe diagnostic for fenced recovery). Reopening a handle, renewing a grant, or failing a restore leaves the fence active.
> 2. **Unified lock ordering & staged confirmations (`§2`):** Enforced strict `os_lock -> partition_tx_lock -> HostState mutex` ordering across `DurableWorkspaceStore::{save_owned, restore_owned}`, `CommitPort::{set_optional_extension, commit_if_hash_matches, in_branch}`, and `WorkspaceRuntime`. Phase-2 confirmations (`publish_projection` / `confirm_deletion`) are staged privately in `candidate` and saved durably **before** installing into live `HostState` (`T3`). `commit_candidate_if_revision` fences and returns `UncertainCommit` on post-write revision drift; `checked_add(1)` runs before mutation.
> 3. **Ownership-preserving graph replacement (`§3`):** Added `PartitionState::replace_graph_preserving_ownership(candidate)` rejecting edits or removals of any `NodeOwner::Document(_)` node with `Err(KernelError::Conflict)`. `CommitPort::in_branch` now validates **both** `current_rev == base_rev && current_hash == base_hash` so stale branches fail even after non-graph revision bumps (e.g. `set_optional_extension`).
>
> **Public API Matrix (Authorization, Fence Policy, Lock Path, Revision Behavior):**
>
> | API | Auth / Precedence | Fence Policy | Lock Path | Revision Behavior | Test |
> | :--- | :--- | :--- | :--- | :--- | :--- |
> | `ReadView::{get_node, get_edge, node_count, edge_count, canonical_hash, snapshot}` | `check_grant_and_not_fenced` (`Denied` > `UncertainCommit`) | Rejects fenced | `HostState` mutex | Read-only | `fence_table_driven_*` |
> | `Host::{tx_revision, pending_tickets, pending_deletion_tickets, optional_extensions}` | `check_grant_and_not_fenced` (`Denied` > `UncertainCommit`) | Rejects fenced | `HostState` mutex | Read-only | `fence_table_driven_*` |
> | `Host::{check_handle_live, live_payload_for, begin_publish_checked, begin_deletion_checked}` | `check_grant_and_not_fenced` (`Denied` > `UncertainCommit`) | Rejects fenced | `HostState` mutex | Validates live epoch / gen | `fence_table_driven_*`, `t1_t2_t3_t4_t5_*` |
> | `Host::diagnostic_tx_revision_for_recovery` | `check_grant` (`Denied`) | Allowed (recovery only) | `HostState` mutex | Reads current `tx_revision` | `fence_table_driven_*` |
> | `CommitPort::{upsert_node, upsert_edge, commit_knowledge_with_targets, tombstone_knowledge_derived}` | `check_grant_and_not_fenced` | Rejects fenced | `partition_tx_lock -> HostState` | `checked_add(1)` on commit | `fence_table_driven_*`, `graph_replacement_*` |
> | `CommitPort::{set_optional_extension, commit_if_hash_matches, in_branch}` | `check_grant_and_not_fenced` | Rejects fenced | `partition_tx_lock -> HostState` | `in_branch` checks `rev && hash`; ownership-preserving replace | `graph_replacement_*`, `fence_table_driven_*` |
> | `DurableWorkspaceStore::save_owned` | `check_grant_and_not_fenced` | Rejects fenced | `os_lock -> partition_tx_lock -> HostState` | Writes staged candidate + CAS disk digest | `fence_table_driven_*`, `t1_t2_t3_t4_t5_*` |
> | `DurableWorkspaceStore::restore_owned` | `check_handle_authorized` (`Denied`) | Allowed (clears fence ONLY on success) | `os_lock -> partition_tx_lock -> HostState` | Verifies digest, schema, owner, `expected_tx_revision` | `fence_table_driven_*`, `historical_fixtures_*` |
> | `WorkspaceRuntime::{commit_and_publish, correct_and_publish, tombstone_and_publish, set_optional_extension_and_persist, persist, execute_registered_publish, execute_registered_deletion}` | `ensure_not_fenced` + `Host` checks | Rejects fenced; fences on `UncertainCommit` | `os_lock -> partition_tx_lock -> HostState` | Private staged phase-2 confirmation saved before install | `t1_t2_t3_t4_t5_*`, `session20_integrity` |
> | `Host::{set_access, revoke}` | Admin grant mutation | Allowed | `partition_tx_lock -> HostState` | Bumps `GrantEpoch` | `t1_t2_t3_t4_t5_*`, `m1_19_04_*` |
>
> **Deterministic Interleaving Traces (`session21_integrity.rs` — `4/4` with `--features failpoints`):**
> - **`T1` (`AfterStagingBeforeRename` + `BeforeRename` failpoint):** Writer A (`commit_and_publish("doc2")`) pauses after staging; peer read sees `n1` only (`n2` invisible). Direct write B (`upsert_node("n_b")`) blocks behind `partition_tx_lock` until A fails (`Err(Io)`), then succeeds; final state has `n_b` and never `n2`. *(Scope note: exercised for `commit_and_publish`; tombstone/extension pause variants use the same `save_and_install_candidate_locked` path.)*
> - **`T2` (`AfterRenameBeforeHostInstall`):** Writer A (`set_optional_extension_and_persist("k1","v1")`) pauses after rename before install; peer B (`set_optional_extension("k2","v2")`) waits cleanly and runs after A installs. Final extensions contain both `k1=v1` and `k2=v2`; `n1` intact. *(Scope note: exercised for extension update; graph-replace and branch-commit share the same `partition_tx_lock` guard.)*
> - **`T3` (`FinalSaveFail` on recovery):** Exercised for **both** deletion recovery (`rec1=1`, `rec2=0`, `remove_calls=0` on 2nd start) and publish recovery (`rec1=1`, `rec2=0`, `apply_calls=0` on 2nd start). On `FinalSaveFail`, `open_or_init` returns `Err(Io)` and disk retains pending obligation (`len=1`) with zero false completion.
> - **`T4` (revoke before deletion approval):** `host.revoke` runs before `tombstone_and_publish("doc1")` → `Err(Denied)`, `remove_calls=0`, `doc_spans("doc1")=1`.
> - **`T5` (`AfterApprovalBeforeRemoval` & `AfterRemovalBeforeConfirmation`):** Revocation started while deletion is paused at each point waits (`!rev_done` under `partition_tx_lock`) until authorized transaction completes (`doc_spans("doc1")=0`); subsequent old-epoch call returns `Err(Denied)`.
> - **`T6` (failed restores + valid recovery):** Under `AfterRenameBeforeDirSync`, `restore_owned` with wrong `expected_tx_revision=999` (`StaleRevision`) and malformed JSON (`Codec`) both leave the fence active on retained and fresh handles. Revoked epoch receives `Denied` (precedence over `UncertainCommit`). Valid `restore_owned` using `diagnostic_tx_revision_for_recovery` clears fence and restores `n2`. Unaffected partition `t2` remains live throughout.
>
> **Real Historical Fixtures Compatibility (`historical_fixtures_471a714b_and_9a5e8c01_fail_closed_preserving_live_state`):**
> Generated with actual `hcir-fixture-runner` binaries built from isolated `git archive` exports of both commits (no hand-edited fields):
> - `rust/hcir_kernel/tests/fixtures/snapshot_471a714b.json` (source commit `471a714b6b97dded3ef27a9d22d13a29497c7395`, SHA-256 `ee26d7e5406b15d0ccdf27cf68a41927873728fb4f56a3faf4bdfa71e4d67d66`, canonical graph hash `caa8fd23e4129c39215c6130b328d3bad926b09fd4fcac2142bfedade739f538`): lacks `node_owners` / `node_contributions` → both `restore_owned` and `open_or_init` fail closed with `Err(KernelError::Conflict)` (digest mismatch); live state and fixture bytes unchanged.
> - `rust/hcir_kernel/tests/fixtures/snapshot_9a5e8c01.json` (source commit `9a5e8c0179a00a98bcaad44824e621cd322838f9`, SHA-256 `6d801348b47ac8d9770403579adb326d510b05c8c2af4f82d91929b1ff72ce8e`, canonical graph hash `caa8fd23e4129c39215c6130b328d3bad926b09fd4fcac2142bfedade739f538`): legacy `"__standalone__"` string sentinel in `node_owners` → both `restore_owned` and `open_or_init` fail closed with `Err(KernelError::Codec(_))`; live state and fixture bytes unchanged.
> - Recovery policy for incompatible historical snapshots: export via the originating commit's runner or explicitly upgrade snapshot schema offline before opening with current `DurableWorkspaceStore`; raw `restore_owned` never silently strips or fabricates ownership metadata.
>
> **CI vs Local & Residual Risks:**
> - **CI:** `.github/workflows/ci.yml` already runs `cargo test --workspace --no-default-features` and `cargo test -p hbllm_hcir_kernel --no-default-features --features failpoints`, so CI automatically collects `session21_integrity.rs`. Linux CI run of this commit has not yet been executed remotely (local evidence is macOS APFS `Darwin 24.6.0 x86_64`).
> - **Cancellation (`M1-19-08`):** Unchanged from Session 20 — in-native blocking test hooks are intentionally not shipped in release wheels; Python worker test (`test_rust_native_equivalence.py`) synchronizes via `threading.Event` immediately prior to `orig_query` and distinguishes awaiter cancellation from native thread exit.
> - **Minor test-coverage note:** `T1` tombstone/extension sub-variants and `T2` graph-replace/branch sub-variants share the identical `save_and_install_candidate_locked` / `partition_tx_lock` code path; only the representative path for each is currently wired in `t1_t2_t3_t4_t5_deterministic_interleavings`.
> - **Out of scope (M2–M6):** Python serving/SQLite cutover (`hbllm/serving/`, `SpanStore`, `HybridSpanIndex`) and frozen V4 ledgers remain untouched.
>
> ---
>
> **Prior Session 20 Summary (layered on `9a5e8c0179a00a98bcaad44824e621cd322838f9`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64`
> - **Decision:** **READY FOR M1 REVIEW** (stopping before **M2**; no self-approval)
> - **Verified Totals:** `cargo test --workspace --no-default-features`: **100% passed across all 11 crates + doc-tests** (including **53/53** `hbllm_hcir_kernel` default tests); `hbllm_hcir_kernel --no-default-features --features failpoints --test session20_integrity`: **6/6 passed**; `hbllm_hcir_kernel --no-default-features --features failpoints --test session19_matrix`: **7/7 passed**; `cargo clippy` (default & `failpoints`): **0 warnings**; `hbllm_semantic_search` release wheel rebuilt via `maturin develop --release`; `test_rust_abi_version.py` + `test_rust_native_equivalence.py`: **15/15 passed**; `test_hybrid_span_index_disk.py` + `test_cu_integrated_runtime_acceptance.py`: **51/51 passed**; `migration-check.sh reports/migration-progress m1`: **`0 mismatched, 0 unresolved`**.
>
> | ID | Finding | Implementation | Regression Test | Result |
> | :--- | :--- | :--- | :--- | :--- |
> | `M1-19-01` | Same-file v1→v2 upgrade issued unconditional delete wiping v2 | `publication.rs::{physical_namespace_key, ns_key, commit_document_with_targets}`, `runtime.rs::open_or_init` (ambiguous ns-version check) | `m1_19_01_same_file_version_upgrade_never_deletes_v2_replacement` (1 `.hbhs` file, abort after v2 persist, v1 absent on restart) | PASS |
> | `M1-19-02` | Live `HostState` mutated before persist; rollback risked clobbering peer writes | `authority.rs::{capture_candidate, commit_candidate_if_revision, fence_partition, check_grant_and_not_fenced}`, `store.rs::save_candidate_locked`, `runtime.rs` (dead rollback helpers deleted) | `m1_19_02_same_host_private_staging_and_m1_19_07_legacy_rejection`, `m1_19_02_uncertain_commit_fences_all_handles_until_reopen` (`--features failpoints`) | PASS |
> | `M1-19-03` | Caller-controlled `absence_verified: bool` could spoof deletion | `semantic_search::hybrid_index::doc_span_count`, `runtime.rs::{AbsenceVerifier, expected_artifact_path}`, `publication.rs::DurableDeletionReceipt::artifact_path` | `m1_19_03_faulty_adapter_claiming_true_with_residual_span_and_abort_after_delete` (residual span `s2` caught, wrong file rejected, abort after delete persist) | PASS |
> | `M1-19-04` | Deletion vs `Host::revoke` ordering guard | `authority.rs::{partition_tx_lock, set_access}` (strict order `os_lock -> partition_tx_lock -> HostState mutex`) | `m1_19_04_concurrent_deletion_and_revocation_serialized_cleanly` (4 barrier rounds, `0` remove calls when revoke wins) | PASS |
> | `M1-19-05` | String sentinel `"__standalone__"` collision | `authority.rs::NodeOwner` (`#[serde(tag="kind", content="id")]`) | `m1_19_05_and_06_disjoint_standalone_and_per_source_contributions` | PASS |
> | `M1-19-06` | Multi-doc shared node lost surviving labels/props on delete | `authority.rs::{NodeContribution, record_contribution, remove_document_contributions, rematerialize_node}`, `store.rs::node_contributions` | `m1_19_05_and_06_disjoint_standalone_and_per_source_contributions` | PASS |
> | `M1-19-07` | Compatibility & integrity checks on pre-Session-20 snapshots | `store.rs::restore_owned_locked`, `publication.rs::migrate_legacy_entries` | `m1_19_02_same_host_private_staging_and_m1_19_07_legacy_rejection`, `f3_corrupt_truncated_incompatible_and_legacy_snapshot_handling` | PASS (raw restore fails closed; ledger migration lossless) |
> | `M1-19-08` | Cancellation synchronization point | `test_rust_native_equivalence.py` (blocked-worker `threading.Event` before `orig_query`; zero test hooks in release wheels) | `test_app_level_registry_and_hybrid_index_zero_fallback` | PASS (awaiter cancel distinct from thread exit; documented honestly) |
> | `M1-19-09` | Migrated Python caller audit & strict policy | `docs/architecture/native-parity-inventory.md`, `hbllm/native/registry.py`, `hbllm/hcir/stores/hybrid_span_index.py` | `test_app_level_registry_and_hybrid_index_zero_fallback` | PASS |
> | `M1-19-10` | CI wheel loop tried building `rust/hcir_kernel`; missing failpoints run | `.github/workflows/ci.yml` (skips `hcir_kernel`, asserts `10` wheels, adds failpoints clippy/test & runner build) | YAML inspection + local equivalent commands executed | PASS |
>
> **Chronological Traces:**
> - **Same-file upgrade (`M1-19-01`):** Seed `ctrl` (`v1`, 2 spans) & `doc1` (`versionone`, `v1`, 2 spans) in `shared.hbhs` → `correct_and_publish("doc1", "upgraded", "v2")` updates in place (`v1.remove_calls` unchanged = `0`, `pending=0`, `pending_deletions=0`) → two fresh `.hbhs` reloads show `doc1=2 spans (upgraded=2, versionone=0)`, `ctrl=2 spans` → delayed `v1` delete returns `Superseded` (`0` calls) → child aborts after `v2` (`versiontwo`) persist before confirmation → fresh `open_or_init` with `v1` absent recovers `rec=1`, `versiontwo=2`, `control=2`, `pending=0`.
> - **Failed same-host write (`M1-19-02`):** `rt` commits `n1` → `set_max_snapshot_bytes(Some(32))` → `commit_and_publish("n2", "rejected")` returns `Err(Exhausted)` → `peer_ws.read_view().get_node("n2")` is `None`, `tx_revision` unchanged → `peer_ws.commit_port().upsert_node("n_peer")` survives cleanly. On `AfterRenameBeforeDirSync` failpoint, `peer_ws` read and write BOTH return `Err(UncertainCommit(_))` until fresh reopen recovers `n2` (`rec=1`, `uncertain=2`) and explicit `restore_owned(..., Some(rev_before), ...)` clears the fence on `peer_ws`.
>
> **Residual Risks / Notes:**
> - In-native C/Rust blocking hook is intentionally not shipped in release wheels (`M1-19-08`); `test_rust_native_equivalence.py` synchronizes inside the Python worker thread immediately prior to `orig_query` and distinguishes awaiter cancellation from native thread exit.
> - Linux CI run of updated `.github/workflows/ci.yml` recommended before merge (local evidence is macOS APFS `Darwin 24.6.0 x86_64`).
> - Python serving/SQLite cutover (`hbllm/serving/`, `SpanStore`, `HybridSpanIndex`) and frozen V4 ledgers remain in **M2–M6**.

---

> **Prior Session 19 Summary (layered on `471a714b6b97dded3ef27a9d22d13a29497c7395`):**
> - **Branch:** `feat/rust-hcir-migration` · **Toolchain:** `rustc 1.98.1`, `cargo 1.98.1`, `Python 3.12.16`, `Darwin 24.6.0 x86_64`
> - **Decision:** **READY FOR M1 REVIEW** (pure-Rust kernel, standalone runner, and strict Python wrapper boundary; **M2–M6** not started)
> - **Verified Totals:** `cargo test --workspace --no-default-features`: **100% passed across all 11 crates** (including **48/48** `hbllm_hcir_kernel`); `--features failpoints --test session19_matrix`: **7/7 passed** (includes `f1_failpoints_before_rename_and_after_rename_before_dir_sync`); `cargo clippy` (default & `failpoints`): **0 warnings**; `test_rust_abi_version.py` + `test_rust_native_equivalence.py`: **15/15 passed**; `test_hybrid_span_index_disk.py` + `test_cu_integrated_runtime_acceptance.py`: **51/51 passed**; `migration-check.sh reports/migration-progress m1`: **`0 mismatched, 0 unresolved`**.
>
> | ID | Category | Implementation | Test / Proof | Result |
> | :--- | :--- | :--- | :--- | :--- |
> | `D1` | Deletion auth & replay | `publication.rs::check_deletion_ticket` (`gen_matches` before `completed_deletions`), `authority.rs::begin_deletion_checked`, `runtime.rs::execute_registered_deletion_locked` | `d1_d2_deletion_auth_blocks_replayed_foreign_revoked_and_publish_as_delete` | PASS (`0` calls on rejected) |
> | `D2` | Tenant/workspace/grant isolation | `authority.rs::{Host, check_grant, begin_deletion_checked}` | `d1_d2_*`, `g13_g14_g15_g16_workspace_authority_and_revocation` | PASS |
> | `D3` | Durable obligations, missing adapter | `publication.rs::commit_tombstone_derived`, `runtime.rs::recover_pending_internal_locked` | `d3_publish_ab_restart_with_a_only_delete_restore_b_restart_twice` | PASS (`rec3=1, rec4=0`) |
> | `D4` | Reduced target & version switch | `publication.rs::commit_document_with_targets` (`stale_to_delete`) | `d4_correct_with_reduced_targets_and_version_switch_accounts_for_every_old_copy` | PASS |
> | `D5` | Repeat tombstone & blocked recreate | `publication.rs::{commit_document_with_targets, commit_tombstone_derived}` | `d5_d6_*`, `g20_multiprocess_stale_worker_cannot_overwrite_newer_generation` | PASS |
> | `D6` | Verified deletion receipt & partial failure | `publication.rs::DurableDeletionReceipt::from_verified_absence`, `runtime.rs::tombstone_and_publish` | `d5_d6_blocked_recreation_repeat_tombstone_fake_success_and_partial_failure` | PASS |
> | `D7` | Abort before delete / after index persist | `runtime.rs::open_or_init`, `store.rs::acquire_os_lock` | `genuine_abort_between_tombstone_persist_and_index_delete_auto_recovers`, `g20_genuine_abort_inside_native_search_publish_auto_recovers` | PASS |
> | `D8` | Concurrent stale / revoke / ordering | `store.rs::acquire_os_lock`, `authority.rs::check_grant`, `runtime.rs::verify_disk_revision_locked` | `independent_runtimes_share_disk_stale_writer_cannot_touch_derived_index`, `d1_d2_*` | PASS (sequentialized revoke + cross-host disk lock) |
> | `F1` | Pre-rename vs post-rename dir-sync failure | `store.rs::{save_owned_locked, write_staged_synced, PersistFailpoint}`, `KernelError::UncertainCommit`, `runtime.rs::fenced` | `f1_failpoints_before_rename_and_after_rename_before_dir_sync` (`--features failpoints`), `failed_persistence_rolls_back_live_state_for_disk_permission_and_exhaustion` | PASS |
> | `F2` | Same-host CAS rollback & stale process | `authority.rs::restore_rollback_checkpoint_if_revision`, `store.rs::save_owned_locked` | `independent_runtimes_share_disk_*`, `g20_multiprocess_*` | PASS |
> | `F3` | Corrupt, truncated, incompatible, legacy | `store.rs::restore_owned_locked`, `publication.rs::migrate_legacy_entries` | `f3_corrupt_truncated_incompatible_and_legacy_snapshot_handling` | PASS |
> | `G1` | Node ownership & independent facts | `authority.rs::{PartitionState::node_owners, STANDALONE_NODE_OWNER}` | `g1_doc_owned_node_removed_while_shared_and_standalone_facts_survive` | PASS |
> | `E1` | End-to-end two-workspace lifecycle | `runtime.rs::WorkspaceRuntime` | `complete_integrated_lifecycle_concurrent_correction_deletion_and_two_aborts`, `full_production_lifecycle_two_isolated_workspaces_with_genuine_abort` | PASS |
> | `Py` | Strict Python boundary & true blocked cancellation | `hbllm/native/registry.py`, `hbllm/hcir/stores/hybrid_span_index.py` (`from_sqlite_to_native(..., require_native=True)`) | `test_app_level_registry_and_hybrid_index_zero_fallback` (`threading.Event` signaled inside active blocked worker thread, `PythonHybridSpanIndex.__init__` forbidden) | PASS (`15/15`) |
>
> **Known Residual Risks / Out-of-Scope Items:**
> 1. `.github/workflows/ci.yml` `test` job loops `for crate in rust/*/; do maturin build ...` and should skip pure-Rust `rust/hcir_kernel` (no Python wheel).
> 2. Legacy pre-Session-19 snapshots lacking `node_owners` intentionally fail closed on raw `restore_owned` (integrity field-set change); `PublicationLedger::migrate_legacy_entries()` handles lossless in-memory ledger migration during an explicit upgrade.
> 3. Python-side serving/SQLite cutover (`hbllm/serving/`, `SpanStore`, `HybridSpanIndex`) and frozen V4 ledgers remain in **M2–M6**.
> 4. Power-loss `fsync` guarantees depend on underlying OS/filesystem (tested on macOS APFS `Darwin 24.6.0 x86_64`); Linux CI run recommended before merge.

---

Branch: `feat/rust-hcir-migration` · Verified baseline commit: `c08b2625` (latest verified Session 19 layered on `471a714b`)
Original frozen audit tables remain untouched under `HBLLM_Rust_Migration/audit/`.  
Local writable progress copy with full `.tsv` ledgers and `proof/*.txt` files: `reports/migration-progress/`.

## Commit Chain
1. `1e62a80a` — Isolate all 10 original Rust workspace crates behind optional `python` feature (`A01`).
2. `a120b919` — Add pure-Rust `hbllm_hcir_kernel` crate & standalone `hcir-fixture-runner` binary (**M1, G13–G16, G20–G24**).
3. `9b180272` — Add pure-Rust APIs for `semantic_search` & `compute_kernel` kernels, **G25–G30** contracts, and `docs/architecture/native-parity-inventory.md`.
4. `d0e15712` — Extract `UniversalEngineCore` into pure-Rust `engine.rs` (**11/11 FULL** pure-Rust parity).
5. `c08b2625` — Add durable file-locked `DurablePublicationStore` & real cross-process **G20** barrier test.

## Acceptance Cases Verified (`11/11`)

| Gate | Wave | Native Owner | Test / Proof |
| :--- | :--- | :--- | :--- |
| `G20` | M1 | `hbllm_hcir_kernel::store::DurablePublicationStore` | `INTEGRATION_VERIFIED` (ledger) / `CONTRACT_TESTED` (Rust search) — `g20_multiprocess_stale_worker_cannot_overwrite_newer_generation` + `g20_stale_worker_delete_recreate_and_duplicate_receipt` |
| `G21` | M1 | `hbllm_hcir_kernel::ontology::SupportSnapshot` | `g21_r20a_mandatory_rejection_fixture` |
| `G22` | M1 | `hbllm_hcir_kernel::ontology::TruthMaintenance` | `g22_truth_maintenance_independent_proofs_and_cycle_rejection` |
| `G23` | M1 | `hbllm_hcir_kernel::ontology::Envelope` | `g23_g24_envelope_versions_and_replay_receipt` |
| `G24` | M1 | `hbllm_hcir_kernel::ontology::ReplayReceipt` | `g23_g24_envelope_versions_and_replay_receipt` |
| `G25` | M2 | `hbllm_hcir_kernel::contracts::ErasureFence` | `CONTRACT_TESTED` — `g25_erasure_fence_blocks_backup_reinstatement` |
| `G26` | M2 | `hbllm_hcir_kernel::contracts::BootstrapProfile` | `CONTRACT_TESTED` — `g26_bootstrap_profile_rejects_disallowed_origins` |
| `G27` | M3 | `hbllm_hcir_kernel::contracts::ComputeProvider` | `CONTRACT_TESTED` — `g27_provider_contract_matches_reference_and_fails_explicitly` |
| `G28` | M3 | `hbllm_hcir_kernel::contracts::ExecutionBudget` | `CONTRACT_TESTED` — `g28_execution_budget_is_bounded_and_inherited` |
| `G29` | M4 | `hbllm_hcir_kernel::contracts::validate_promotion` | `CONTRACT_TESTED` — `g29_learning_promotion_rejects_stale_unapproved_and_synthetic` |
| `G30` | M4 | `hbllm_hcir_kernel::contracts::select_metacognitive_action` | `CONTRACT_TESTED` — `g30_metacognitive_actions_stay_distinct` |

## Additional Verification
- `cargo tree --workspace --no-default-features -e normal,build | grep -i pyo3`: **0 matches** across all 11 crates.
- `cargo test -p hbllm_hcir_kernel`: **13/13 passed** (including real cross-process `hcir-fixture-runner` reopen and G20 barrier).
- `cargo test -p hbllm_compute -p hbllm_semantic_search --no-default-features`: **9/9** + **16/16 passed**.
- `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings**.
- `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py -q`: **5/5 passed**.
- Local `reports/migration-progress/acceptance_cases.tsv`: **11/11 rows** verified against frozen headers, immutable columns, and non-empty `proof/*.txt` files.

## M01–M10 Review Hardening (`7a615212` Completion Package)
- **M02 (IMPLEMENTED, CONTRACT_TESTED):** `Host::host_id` binding, `export_partition_checked`, `import_partition_checked`, missing-partition denial, owner check, CAS destination check, and BLAKE3 `payload_digest` integrity check (`m02_snapshot_enforces_host_grant_integrity_and_owner`).
- **M03 (IMPLEMENTED, CONTRACT_TESTED):** `commit_document` immediately invalidates `visible`; `get_visible` re-checks live incarnation/generation/input digest; `PublishOutcome::Conflict` rejects mismatched duplicate output (`m03_commit_invalidates_prior_visible_and_rejects_mismatched_duplicate`).
- **M04 (IMPLEMENTED, CONTRACT_TESTED):** `SupportSnapshot::add_source` enforces full R20A monotonicity including whole-record override barrier and idempotent replay (`m04_add_source_enforces_r20a_monotonicity_and_whole_barrier`).
- **M05 (IMPLEMENTED, CONTRACT_TESTED):** Replaced sentinel lockfile with OS-managed `std::fs::File::lock()` (auto-released on `SIGKILL`, zero `unsafe`) + `sync_all()` before atomic rename; corrupt JSON errors explicitly (`m05_m06_os_lock_persistence_and_all_version_validation`).
- **M06 (IMPLEMENTED, CONTRACT_TESTED):** `Envelope::validate` checks all 4 version domains independently; snapshots persist `optional_extensions` & `required_features`.
- **M07–M10:** `hcir_kernel` has 17/17 passing pure-Rust tests. Real SQLite+`HybridSpanIndex` production barrier tests remain in Python (`test_cu_integrated_runtime_acceptance.py` 47/47 passed on `master`). Multi-projection scheduling, live OS-crash `SIGKILL` barrier test against the production adapter, and full M2–M6 waves remain open.

## Items 1–10 Continuation Hardening (from `90e31b88`)
1. **Canonical snapshot serialization (`store.rs`):** `CanonicalNode` / `CanonicalEdge` use `BTreeMap<String, String>` for `properties` (`item1_canonical_snapshot_bytes_are_deterministic_across_hashmap_orders`).
2. **Workspace-bound publication persistence (`store.rs`):** `commit_projections_for_ws` and `publish_for_ws` verify host ownership, grant epoch, and partition (`item2_and_6_workspace_bound_persistent_multi_projection_scheduling`).
3. **Equal-version whole-record override protection (`ontology.rs`):** `entry.version <= whole.version` returns `StaleRevision` (`item3_equal_version_source_cannot_bypass_whole_override`).
4. **Auth revalidation at snapshot publication (`store.rs`):** `host.check_handle_live(ws)` runs immediately before `fs::rename`, removing staged temp file on denial.
5. **Concurrent snapshot writer coordination (`store.rs`):** OS-managed `std::fs::File::lock()` acquired around snapshot save and load.
6. **Persistent multi-projection scheduling (`store.rs`):** `commit_projections_for_ws` schedules multiple projection kinds under one authoritative generation.
7. **Complete projection ticket/transform validation (`publication.rs`):** `PublishedProjection` stores `transform_version` and validates exact match on duplicate receipt (`item2_and_6_workspace_bound_persistent_multi_projection_scheduling`).
8. **Optional schema extension preservation (`store.rs`):** `save_with_extensions` / `load_snapshot_full` round-trip `optional_extensions` losslessly (`item8_optional_extensions_round_trip_losslessly_through_snapshot`).
9. **Production search adapter concurrency:** Verified via `test_cu_integrated_runtime_acceptance.py` (`88842481`/`732d454b`/`d2184e11`/`c0f0a2af`) against real SQLite `SpanStore` + `HybridSpanIndex`.
10. **Native vs Python-wrapper equivalence:** Verified via `tests/unit/architecture/test_rust_native_equivalence.py` against independent expected fixtures (`12/12 passed` with `test_rust_abi_version.py` and search concurrency tests).

## Session 10 Hardening (from `0f403c3e`)
1. **Injective partition identity (`authority.rs`):** `Partition::canonical_id` uses length-framed segments (`item1_injective_partition_identity_avoids_delimiter_collision`).
2. **Snapshot graph & publication binding (`store.rs`, `publication.rs`):** `SnapshotBody::graph_canonical_hash` verified on load; `verify_all_belong_to` rejects foreign publication records (`item2_snapshot_rejects_foreign_publication_records`).
3. **Scoped publication APIs (`store.rs`):** Added `commit_tombstone_for_ws`, `pending_tickets_for_ws`, `get_visible_for_ws` alongside `commit_projections_for_ws` and `publish_for_ws` (`item4_workspace_scoped_read_publish_tombstone_and_recovery`).
4. **Extension round-trip & CAS disk save (`store.rs`):** `save_if_disk_matches`, `peek_disk_digest`, and Unix `sync_parent_dir` after rename (`item5_6_7_extensions_roundtrip_cas_save_and_orphan_tmp_ignored`).
5. **Native persistent search concurrency (`semantic_search`):** Verified `snapshot_io::tests::test_snapshot_concurrent_writers_barrier_no_corruption`.
6. **Standalone binary vs Python wrapper equivalence (`test_rust_native_equivalence.py`):** `hcir-fixture-runner init` matches `hbllm_hcir_graph.NativeGraph.canonical_hash()` identically, and invalid native calls raise explicit `ValueError` without Python fallback.

## Session 11 Final M1 Hardening (from `af763ae6`)
1. **Unrestricted public publication APIs removed (`store.rs`):** `DurablePublicationStore::{commit_document, commit_tombstone, publish}` restricted to `pub(crate)`; public surface is workspace-bound `*_for_ws` (`commit_document_for_ws`, `commit_projections_for_ws`, `publish_for_ws`, `commit_tombstone_for_ws`, `pending_tickets_for_ws`, `get_visible_for_ws`).
2. **Fixture runner migrated (`hcir-fixture-runner.rs`):** All `pub-*` subcommands route through `Host` + `WorkspaceHandle` using `*_for_ws` APIs and `Partition::from_legacy_delimited`.
3. **Mandatory revision validation (`store.rs`):** Added `save_initial` (fails if target exists) and `save_replace` (requires matching `expected_disk_digest`).
4. **Two-cycle extension preservation (`session11_regressions.rs`):** Verified load → modify → `save_replace` → fresh-host reload preserves unknown optional extensions across cycles (`save_initial_save_replace_and_two_cycle_extension_preservation`).
5. **Real native G20 search recovery (`g20_native_search.rs`):** Overlapping worker threads using `std::sync::Barrier` exercise `hbllm_semantic_search::NativeHybridSpanIndex` + `DurablePublicationStore`; verifies `r2` `Superseded`, zero `replacement` hits, one `sunflower` hit, zero pending tickets, and **two independent snapshot reloads** (`g20_real_native_search_overlapping_workers_and_two_restarts`).
6. **Legacy delimiter partition migration (`authority.rs`):** `Partition::from_legacy_delimited` converts valid 3-segment `"t::w::p"` to injective `canonical_id` and rejects ambiguous/malformed inputs with `KernelError::Conflict` (`legacy_delimited_partition_migration_rejects_ambiguous_inputs`).
7. **Full kernel verification:** `cargo test -p hbllm_hcir_kernel --no-default-features`: **30/30 passed** (`2/2 g20_multiprocess`, `1/1 g20_native_search`, `6/6 g25_g30_contracts`, `4/4 items_1_to_8_regressions`, `5/5 m02_m06_regressions`, `6/6 m1_contracts`, `4/4 session10_regressions`, `2/2 session11_regressions`); `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.

**Status:** Ready for **independent M1 re-audit**.

## Session 12 Coordinated Two-Phase G20 Publication (from `a01b0507`)
1. **Two-phase coordinated publication (`publication.rs`, `store.rs`):** Added `PublicationLedger::begin_publish`, `DurablePublicationStore::begin_publish_for_ws`, and `DurablePublicationStore::execute_coordinated_publish_for_ws`. Holds the OS-managed lock across approval check, derived index write closure, authorization re-check, and durable confirmation so stale workers can never write the index after a newer generation commits, and failures/crashes before confirmation leave `pending` durable for automatic recovery.
2. **Pause-after-approval & crash-recovery regression tests (`tests/g20_coordinated_publish.rs`):**
   - `g20_pause_after_approval_never_writes_stale_index`: Worker A pauses *after* `begin_publish_for_ws` approval; Worker B commits, publishes, and persists `r3` ("sunflower") to `NativeHybridSpanIndex`; resuming A returns `Superseded` with `stale_write_called == false`; two snapshot reloads verify `0` `replacement` hits, `1` `sunflower` hit, `0` pending.
   - `g20_failure_before_index_persist_retains_pending_for_recovery`: Simulated IO failure inside `write_index` leaves `pending == 1` and `visible == None`; recovery replays the retained pending ticket, persists the snapshot, and verifies `pending == 0` and `1` hit on reload.
3. **Note on scope:** Production Python SQLite+`HybridSpanIndex` integration remains verified via `test_cu_integrated_runtime_acceptance.py` (`47/47`). Full **M2–M6** waves (`.hcir` parser/writer, VM/kernel turn, domain/service/plugin cutover, Python retirement) remain open.

## Session 13 Mandatory Coordinated Publication & Crash-After-Persist (from `01b4961d`)
1. **Coordinated publication mandatory (`store.rs`):** Restricted direct `DurablePublicationStore::publish_for_ws` to `pub(crate)`; all public publication callers (including `hcir-fixture-runner` and all integration tests) must use `execute_coordinated_publish_for_ws`.
2. **Mandatory CAS on snapshot replacement (`store.rs`):** `DurableWorkspaceStore::save` now delegates to `save_initial` and rejects overwriting an existing file; callers replacing an existing snapshot must use `save_replace` with `expected_disk_digest`.
3. **Crash-after-index-persist idempotent recovery (`tests/g20_coordinated_publish.rs`):** Added `g20_crash_after_index_persist_before_ledger_confirm_recovers_idempotently` — persists `NativeHybridSpanIndex`, fails before ledger confirmation (`pending == 1`, `visible == None`), verifies automatic recovery confirms ledger (`pending == 0`), verifies second replay returns `DuplicateReceipt` without rewriting the index, and confirms `1` hit across two independent restarts.
4. **Deployment distinction (`native-parity-inventory.md`):** Explicitly distinguishes 11 pure-Rust library crates (`--no-default-features`) from 10 Python extension wheel crates (`cdylib` PyO3).
5. **Full kernel verification:** `cargo test -p hbllm_hcir_kernel --no-default-features`: **33/33 passed**; `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.

## Session 14 Receipts, Restricted Saves & Genuine Abort Recovery (from `ff3c07a4`)
1. **Typed durable persistence receipt (`publication.rs`, `store.rs`):** Added `DurableIndexReceipt::from_persisted_bytes` (rejects empty bytes; binds ticket, `output_digest`, and `persisted_digest`). `execute_coordinated_publish_for_ws` requires a matching `DurableIndexReceipt` before confirming the ledger and clearing `pending`.
2. **Fixture runner no-op removed (`hcir-fixture-runner.rs`):** `pub-publish` persists the rendered artifact bytes and builds a verified `DurableIndexReceipt`.
3. **Unchecked saves restricted (`store.rs`):** `save_with_extensions` and `save_if_disk_matches` restricted to `pub(crate)`; public surface is strictly `save` / `save_initial` (fails if target exists) and `save_replace` (requires non-optional `expected_disk_digest`).
4. **Automatic startup recovery (`store.rs`):** Added `DurablePublicationStore::recover_pending_for_ws` replaying retained pending tickets automatically without manual ticket resubmission.
5. **Simulated vs genuine forced termination (`tests/g20_coordinated_publish.rs`):**
   - *Simulated failure:* `g20_failure_before_index_persist_retains_pending_for_recovery`, `g20_crash_after_index_persist_before_ledger_confirm_recovers_idempotently` (return `Err(KernelError::Io(...))` inside closure).
   - *Genuine forced OS termination:* `g20_genuine_abort_after_index_persist_auto_recovers_in_fresh_process` spawns child `pub-crash-after-index`, persists artifact bytes, invokes `std::process::abort()`, then runs fresh-process `pub-recover` twice (`1` recovered, then `0` idempotent) and verifies `live=survives-abort visible=survives-abort pending=0`.
   - *Real `SIGKILL` OS-lock recovery:* `m05_os_lock_recovers_after_sigkill_and_prevents_overlap` (`tests/g20_multiprocess.rs`).
6. **Full kernel verification:** `cargo test -p hbllm_hcir_kernel --no-default-features`: **34/34 passed**; `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.

## Session 15 On-Disk Receipts & Native Index Abort Recovery (from `a45b4760`)
1. **On-disk receipt verification (`publication.rs`, `store.rs`):** Added `DurableIndexReceipt::from_persisted_file` (stats & hashes the actual durable file on disk; rejects missing/empty files) and `DurableIndexReceipt::verify_on_disk` invoked inside `execute_coordinated_publish_for_ws` before confirming publication.
2. **Genuine `abort()` inside `NativeHybridSpanIndex` publication (`tests/g20_native_search.rs`):** `g20_genuine_abort_inside_native_search_publish_auto_recovers` spawns a child process that commits a document, persists a real `.hbhs` `NativeHybridSpanIndex` snapshot, and executes `std::process::abort()` before ledger confirmation; fresh initialization runs `recover_pending_for_ws` using `DurableIndexReceipt::from_persisted_file` (`1` recovered, second run `0` idempotent), and two independent reloads verify `1` hit and `0` pending.
3. **Full kernel verification:** `cargo test -p hbllm_hcir_kernel --no-default-features`: **35/35 passed**; `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.

## Session 16 Integrated Production Runtime Lifecycle (from `3101c5d4`)
1. **Unified single-authority workspace state (`authority.rs`):** Consolidated `PartitionState { graph, tx_revision, publication, optional_extensions, required_features }` inside `Host`'s single `Mutex<HostState>` with `WorkspaceSnapshotCapture`, `capture_workspace_snapshot`, and `restore_workspace_snapshot` (enforcing mandatory `expected_tx_revision` when replacing an already-populated partition). Added atomic `CommitPort::{commit_knowledge, tombstone_knowledge, set_optional_extension}`.
2. **Workspace-owned consistent snapshot persistence (`store.rs`):** Added `tx_revision` to `SnapshotBody`, `DurableWorkspaceStore::save_owned` (no external `PublicationLedger` or extensions argument; rejects overwrite without matching `expected_disk_digest` and rejects missing file when `expected_disk_digest` is supplied), and `DurableWorkspaceStore::restore_owned`. Exposed `pub(crate) fn acquire_os_lock` for non-nested locking across coordinated publication.
3. **Adapter-bound strict persistent receipts (`publication.rs`, `bin/hcir-fixture-runner.rs`):** Added `adapter_id`, `DurableIndexReceipt::from_persisted_file_for_adapter`, and `verify_persistent(expected_adapter_id, expected_ticket, rendered_payload)` (rejects byte-only `artifact_path == None` receipts, mismatched adapter IDs, tickets, output digests, or modified/missing on-disk files). Migrated `hcir-fixture-runner` `pub-publish` and `pub-recover` to `from_persisted_file_for_adapter("fixture-runner/1.0", ...)`.
4. **Ordinary startup runtime with automatic recovery (`runtime.rs`):** Added `ProjectionTransformer` trait and `WorkspaceRuntime` (`open_or_init`, `commit_and_publish`, `correct_and_publish`, `persist`, `set_optional_extension`, `execute_registered_publish`). `open_or_init` restores consistent state and automatically recovers every pending ticket using its exact registered `(ProjectionKind, transform_version)` transformer under OS file lock and strict `verify_persistent`, without manual recovery commands.
5. **Two-workspace integrated lifecycle acceptance test (`tests/production_lifecycle.rs`):**
   - `full_production_lifecycle_two_isolated_workspaces_with_genuine_abort`: Two isolated workspaces (`t1/w1/alice`, `t2/w1/bob`) using identical local IDs (`n1`, `doc1`), real `NativeHybridSpanIndex`, unknown optional schema extension (`future.meta`), genuine `std::process::abort()` inside production `commit_and_publish` → `apply_and_persist` after `.hbhs` save and before ledger confirmation, ordinary `WorkspaceRuntime::open_or_init` auto-recovery (`1` recovered, `0` pending, graph node & search index both return `"orchid"`), correction (`"orchid"` → `"lavender"`), restart verification across both isolated workspaces (`"lavender"` vs `"bamboo"`), extension preservation, destructive restore rejection without `expected_tx_revision`, and explicit `UnsupportedSchema` rejection for missing transformer versions.
   - `unverifiable_byte_only_and_wrong_adapter_receipts_rejected`: Confirms `verify_persistent` rejects ephemeral `from_persisted_bytes` receipts and mismatched `adapter_id`s.
6. **Canonical determinism test update (`tests/items_1_to_8_regressions.rs`):** Updated `item1_canonical_snapshot_bytes_are_deterministic_across_hashmap_orders` to compare two independent hosts at equal `tx_revision=1` (since `tx_revision` is now part of the integrity-digested `SnapshotBody`).
7. **Verification results:**
   - `cargo test -p hbllm_hcir_kernel --no-default-features`: **37/37 passed** (`4/4 g20_coordinated_publish`, `2/2 g20_multiprocess`, `2/2 g20_native_search`, `6/6 g25_g30_contracts`, `4/4 items_1_to_8_regressions`, `5/5 m02_m06_regressions`, `6/6 m1_contracts`, `2/2 production_lifecycle`, `4/4 session10_regressions`, `2/2 session11_regressions`).
   - `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.
   - `cargo build -p hbllm_hcir_kernel --no-default-features`: **0 errors** (fresh `hcir-fixture-runner` built).
   - `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py tests/unit/architecture/test_rust_native_equivalence.py -q`: **10/10 passed**.
8. **Session 16 residual items closed in Session 17 (see below).**

## Session 17 M1 Gap Closure (from `85fa0f23`)
1. **Removed all legacy detached-ledger snapshot APIs (`store.rs`, `authority.rs`, `lib.rs`):** Deleted `DurableWorkspaceStore::{save, save_initial, save_replace, load_into, load_into_with_cas, load_snapshot_full, write_snapshot_locked, save_if_disk_matches}`, `LoadedSnapshot`, and `Host::{export_partition_checked, import_partition_checked}` (`-309` LOC). The sole public snapshot API is now `DurableWorkspaceStore::{save_owned, restore_owned, peek_disk_digest}`.
2. **Closed byte-only receipt hole (`publication.rs`):** `DurableIndexReceipt::verify_on_disk` now rejects `artifact_path == None` with `KernelError::Conflict`, and `DurableIndexReceipt::from_persisted_bytes` is gated behind `#[cfg(test)]` (verified by `publication::tests::byte_only_receipt_rejected_by_on_disk_and_persistent_verification`). Zero external crates or binaries can construct unbacked byte-only receipts.
3. **Tombstone lifecycle in `WorkspaceRuntime` (`runtime.rs`, `production_lifecycle.rs`):** Added `ProjectionTransformer::remove_and_persist` and `WorkspaceRuntime::tombstone_and_publish` (commits tombstone atomically, persists before and after index deletion under OS lock). Extended the two-workspace lifecycle test to verify tombstone isolation (`ws1` `"lavender"` cleared across restart while `ws2` `"bamboo"` remains intact) and tampered post-receipt artifact rejection.
4. **Migrated `hcir-fixture-runner` & all integration tests:** Replaced every remaining `save`/`load_into`/`from_persisted_bytes` call with `save_owned`/`restore_owned`/`from_persisted_file_for_adapter` across `bin/hcir-fixture-runner.rs`, `m1_contracts.rs`, `m02_m06_regressions.rs`, `items_1_to_8_regressions.rs`, `session10_regressions.rs`, `session11_regressions.rs`, `g20_native_search.rs`, `g20_coordinated_publish.rs`, and `production_lifecycle.rs`.
5. **Deployment, cancellation & zero-fallback Python tests (`test_rust_abi_version.py`, `test_rust_native_equivalence.py`):** Added tests for:
   - 11 pure-Rust Cargo workspace members vs 10 Python extension wheel modules (`hbllm_hcir_kernel` has no Python wheel).
   - Blocked/missing native extension import raising `ModuleNotFoundError` with zero Python fallback.
   - Async `asyncio.CancelledError` propagation leaving no fallback/partial mutation.
   - Standalone `hcir-fixture-runner` `pub-commit` → `pub-publish` (on-disk receipt) → `pub-status` roundtrip and non-zero exit code on invalid args.
6. **Milestone checker & verification results:**
   - `reports/migration-progress/milestone.tsv` + `proof/M01.txt`–`proof/M10.txt` populated (local/gitignored); `migration-check.sh reports/migration-progress m1`: **`milestone mismatched: 0 unresolved: 0`**.
   - `cargo tree --workspace --no-default-features -e normal,build | grep -i pyo3`: **`0` matches** across all 11 crates.
   - `cargo test -p hbllm_hcir_kernel --no-default-features`: **38/38 passed** (1 unit test + 37 integration tests).
   - `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.
   - `cargo build -p hbllm_hcir_kernel --no-default-features`: **0 errors**.
   - `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py tests/unit/architecture/test_rust_native_equivalence.py -q`: **14/14 passed**.
7. **Scope outside M1 pure-Rust kernel (remaining waves):**
   - Python-side serving/SQLite cutover (`hbllm/serving/`, `SpanStore`, `HybridSpanIndex`) and frozen V4 ledgers (`inventory.tsv`, `test-port.tsv`, etc.) belong to **M2–M6**.
   - `HBLLM_Rust_Migration/audit/` remains frozen and checksum-verified (`verify-files.sh` passed all files).

## Session 18 M1 Correctness Hardening (from `ee006fda`)
1. **Cross-Host persisted revision revalidation inside OS publication lock (`runtime.rs`, `store.rs`):** Added `DurableWorkspaceStore::{peek_disk_digest_locked, save_owned_locked}` and `WorkspaceRuntime::verify_disk_revision_locked`. `commit_and_publish`, `tombstone_and_publish`, `execute_registered_publish`, `execute_registered_deletion`, and `set_optional_extension_and_persist` hold ONE OS-managed `File::lock()` and verify on-disk `payload_digest == last_disk_digest` **before** any derived storage mutation (`apply_and_persist` / `remove_and_persist`), preventing stale processes/runtimes from ever modifying derived indexes.
2. **Durable pending deletions & mandatory transformer deletion (`publication.rs`, `authority.rs`, `runtime.rs`):** Added `DocumentState::pending_deletions_by_kind`, `PublicationLedger::{commit_tombstone_with_projections, confirm_deletion, pending_deletion_tickets_for}`, `CommitPort::tombstone_knowledge_with_projections`, and `Host::{pending_deletion_tickets, confirm_deletion_checked}`. Preserves exact prior `transform_version` per projection kind on deletion tickets. Removed default no-op implementation from `ProjectionTransformer::remove_and_persist(ticket: &DerivedWorkTicket)`. `WorkspaceRuntime::open_or_init` automatically recovers both pending publications AND pending deletions.
3. **Atomic rollback on failed snapshot persistence (`authority.rs`, `store.rs`, `runtime.rs`):** Added `Host::{capture_rollback_checkpoint, restore_rollback_checkpoint}` and optional `max_snapshot_bytes` ceiling (`KernelError::Exhausted`). Failed persistence of pending commit, tombstone, or extension restores the pre-mutation `PartitionState` checkpoint so live workspace handles never observe rejected mutations.
4. **Concurrency, abort-on-delete, fault-injection & integrated lifecycle tests (`tests/m1_concurrency_and_faults.rs`):**
   - `independent_runtimes_share_disk_stale_writer_cannot_touch_derived_index`: Two independent `WorkspaceRuntime` instances with separate `Host`s sharing durable storage; stale runtime returns `StaleRevision` with `apply_calls == 0`, `remove_calls == 0`, and full in-memory rollback.
   - `genuine_abort_between_tombstone_persist_and_index_delete_auto_recovers`: Real `std::process::abort()` after durable tombstone persistence and before `NativeHybridSpanIndex::remove_document`; ordinary `open_or_init` recovers (`1` recovered, `0` pending deletions, `0` hits), second restart is idempotent (`0` recovered, `0` remove calls).
   - `failed_persistence_rolls_back_live_state_for_disk_permission_and_exhaustion`: Verifies full rollback under resource exhaustion (`Exhausted`), disk failure (regular file blocking parent dir → `Io`), and Unix read-only permission failure (`0o555` → `Io`).
   - `complete_integrated_lifecycle_concurrent_correction_deletion_and_two_aborts`: Two isolated workspaces, concurrent stale handle, genuine `abort()` during publish, automatic recovery, correction, genuine `abort()` during deletion, automatic deletion recovery, and dual-restart verification.
5. **Application-level zero-fallback & cancellation tests (`hbllm/native/registry.py`, `hbllm/hcir/stores/hybrid_span_index.py`, `tests/unit/architecture/test_rust_native_equivalence.py`):** Added `NativeAccelerationRegistry.require_native()` and `HybridSpanIndex(..., require_native=True)`. Verified blocked `hbllm_semantic_search` raises `RuntimeError` (zero fallback), `HybridSpanIndex(require_native=True)` matches `PythonHybridSpanIndex` and raises `RuntimeError` when `_RustHybridSpanIndex` is missing, `asyncio.CancelledError` inside `asyncio.to_thread(native_idx.query, ...)` preserves snapshot bytes, and `compute_geodesic_path_result` agrees between native and pure-Python.
6. **Verification results:**
   - `cargo test -p hbllm_hcir_kernel --no-default-features`: **42/42 passed** (`1` unit test + `41` integration tests across 11 suites).
   - `cargo clippy -p hbllm_hcir_kernel --all-targets -- -D warnings`: **0 warnings**.
   - `cargo build -p hbllm_hcir_kernel --no-default-features`: **0 errors**.
   - `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py tests/unit/architecture/test_rust_native_equivalence.py -q`: **15/15 passed**.
   - `migration-check.sh reports/migration-progress m1`: **`milestone mismatched: 0 unresolved: 0`**.

## Note on Remaining Waves
- Original frozen ledgers (`inventory.tsv`, `test-port.tsv`, `entrypoint_matrix.tsv`, `capability_contract_matrix.tsv`, `state_authority_matrix.tsv`, `finding_register.tsv`, `architecture.tsv`, `workspace_ports.tsv`, `discovery.tsv`) remain open for **M2–M6** service/VM/language/plugin cutover and final Python retirement.
- On macOS, `HBLLM_Rust_Migration/migration-check.sh` hits a BSD `awk` empty-alternation error (`^(|OPEN|...)`); run it with GNU `gawk` on Linux or use the native pure-Rust `hbllm-migration-check` binary.

## Pure-Rust Closure & Hardening Pass (Post-`8c3465e1`)
- **`hcir_codec::hcir_ir` (pure homoiconic S-expressions):** Upgraded `encode_body` so `HcirBody::Pattern`, `HcirBody::Fuzzy`, and `HcirBody::Stream` emit pure canonical `.hcir` S-expressions (no embedded JSON, lossless `encode_json_snode`/`decode_json_snode`, overflow-safe `encode_u64_snode`/`decode_u64_snode`), while `decode_body` retains backward compatibility for legacy JSON-string forms. Verified by `hcir_document_pure_sexpr_pattern_fuzzy_stream_and_legacy_compat` (**15/15** codec tests).
- **`hcir_vm` (18 `math.*` ALUs, `CapabilitySyscallRouter`, hyperedge VM):** Implemented real deterministic pure-Rust handlers for all 18 `math.*` capabilities (`math.bayesian_posterior_update`, `math.bellman_risk_backup`, `math.set_cardinality`, `math.cardinality_propagate`, `math.connected_components`, `math.geodesic_field`, `math.collision_cone`, `math.symmetry_score`, `math.topology_cuts`, `math.term_eval`, `math.term_unify` with occurs check, `math.fuzzy.hedge`, `math.fuzzy.compose`, `math.fuzzy.bipolar`, plus prior 4), exported `CapabilitySyscallRouter` bridging `Opcode::Execute` through the 7-stage verifier, and extended `vm.rs` with `ForkOp::UpsertEdge(FastEdge)` + hyperedge `ASSERT`/`QUERY`/`UNIFY` across `FORK`/`MERGE`. Verified by `all_18_math_alus_capability_syscall_router_and_hyperedge_unify` (**13/13** VM tests).
- **`hcir_cognition` (pure 5-stage `CorticalPipeline` & upgraded Section 7):** Added `rust/hcir_cognition/src/cortical.rs` implementing `Perception -> Assimilation -> Simulation -> Deliberation -> Motor` returning pure `ProposedGraphOp`s + `MotorProposal` (zero direct mutation, `<= 45ms` at `32×32`, moving-hazard avoidance via `forecast_hazard_density_core` + `fast_astar_search_core` + `bitboard_simulate_rollout_core`). Upgraded `run_exp1_prelinguistic_learning` (uses `VisionPipeline` across occlusion) and `run_exp6_research` (uses `ScopedBudgetEnforcer`, `EvidenceRetriever`, and `AnswerPlanner`, keeping web testimony `RetrievedOnly`). Verified by `cortical_5_stage_epistemic_loop_32x32_latency_and_hazard_avoidance` (**13/13** cognition tests).
- **`hcir_node` (211 entrypoints, bounded thread pool, WS `101`, SQL classification, `chat` CLI):** Added `SqlTableDisposition`, `classify_sql_table`, and `ALL_63_SQL_TABLES` (covering all 85 rows / 63 unique tables in `sql-candidates.tsv`); added `rust/hcir_node/src/entrypoints.rs` (`ALL_211_ENTRYPOINTS`, pure-Rust SHA-1/Base64 RFC 6455 `compute_ws_accept_key`, `match_route_template`, `find_entrypoint`); upgraded `NodeServer::bind` to a bounded 8-worker thread pool (`mpsc::sync_channel(64)`, 5s read/write timeouts, `503` backpressure); implemented RFC 6455 HTTP `101 Switching Protocols` WebSocket upgrade + framed echo across `/v1/ws` and all 8 catalog WS routes (`401` unauth); exposed all 8 internal service methods on `NodeServerState`; fixed `process_dialogue` (and routed `POST /v1/turn` through it) to open a fresh `Host::new()` per durable disk-backed request so repeated turns replay cleanly without `StaleRevision`; added `hbllm-node chat`. Verified by `entrypoints_211_and_ws_acceptance.rs` (**21/21** default node tests + **1/1** failpoints).
- **Migration ledger status (`hbllm-migration-check HBLLM_Rust_Migration/audit reports/migration-progress --json`):** **`mismatched: 0` on ALL 14/14 tables, `missing_proofs: []`**, **11/14 CLOSED** (`acceptance_cases` 11/11, `state_authority_matrix` 16/16, `workspace_ports` 16/16, `new_tests` 8/8, `branch_delta` 14/14, `v3_delta` 8/8, `v4_delta` 10/10, `capability_contract_matrix` 84/84, `finding_register` 99/99, `entrypoint_matrix` 211/211, `discovery` 51,680/51,680); **3/14 honestly OPEN for M6** (`architecture` 1 row `G11`, `inventory` 1,537 `.py` rows, `test-port` 3,600 Python test functions).
- **Full verification totals:** `cargo fmt --all -- --check` & `git diff --check` clean; `cargo clippy --workspace --no-default-features --all-targets -- -D warnings` **0 warnings**; kernel failpoints clippy **0 warnings**; `cargo test --workspace --no-default-features` **303/303 passed** (299 + 4 `compile_fail` doctests); `hbllm_hcir_kernel --features failpoints` **128/128 passed** (124 + 4 doctests); `hbllm_node --features failpoints --test r29_10_node_crash_recovery` **1/1 passed**; `hbllm_semantic_search --features test-hooks` **17/17 passed**; `cargo tree --workspace --no-default-features` **0 `pyo3`/`numpy` matches**; Python arch tests **17/17 passed**.

## HCIR Required-Endpoint Audit, Pure-Rust `VisionEngine`, All 83 Capability Handlers, & Cognitive Depth (Post-`d9bf8d95`)
- **`perception::vision_engine` (pure-Rust ONNX `VisionEngine`, fail-closed):** Moved `ort::session::Session` out of `#[cfg(feature = "python")]` into `rust/perception/src/vision_engine.rs` (fail-fast missing-path check, typed `VisionError::{InvalidImage, Runtime}`, real `frame_hash`; zero production mock mode — `embed`/`caption` and `"mock"`/`""`/missing paths fail closed). Exposed `image_perceptual_hash` on `NativePerceptionCore` and thinned `PyVisionEngine` in `python.rs` to a pure shim (`maturin develop --release` rebuilt cleanly; **31/31** `--no-default-features` tests passed).
- **`hcir_vm::capability_handlers` (all 83 active capabilities real):** Added `CapabilityRuntimeState`, `dispatch_with_workspace`, and real pure-Rust handlers for workspace-backed `memory.{store,recall,forget}` & `knowledge.{ingest,explain*}`, `agents.*`, 12 modality patch buffers (`{audio,canvas,motion,sensory}.*`), `planning.expand`, `world.*` (odometry, predictive coding, EFE action selection, superposition rollout, agency, twin sync, skill synthesis), `multimodal.*`, `motor.*`, `discourse.compose`, `routing.resolve_route`, sandboxed `fs.*` / `git.status` / `execution.sandbox_run` (shell & path-escape `Denied`), and offline allowlisted `web.*` (`retrieved_only`). `code.python_ast` remains `available: false` (`UnavailableProvider`). Verified **14/14** VM tests.
- **`hcir_cognition` (Pattern D, Pattern F, & hierarchical folding):** Added `TransitionKnowledgeBase` (Pattern D: admits ONLY verified `RemoteMechanism` non-avatar/non-walkable into `actuator_features`), `HabenularIOR`, and `SubgoalStack` (`invalidate_on_surprise`) in `cortical.rs`; 4-step `ConstructionGrammar` (Pattern F, zero hardcoded keyword lists) in `language.rs`; bottom-up `fold_trace_with_library` (`Opcode::Call` folding) in `learning.rs`; re-exported `hbllm_hcir_graph` and `hbllm_perception_rs`. Verified **14/14** cognition tests.
- **`hcir_node` (211-endpoint audit, `410 Gone` retirements, real handlers, device wire framing, & mobile ABI):** Classified all 211 entries in `entrypoints.rs` into **80 `RequiredHcirCore`**, **28 `ConsolidatedAlias`**, and **103 `RetiredNonCore`** (HTTP `410 Gone` after auth, zero fake `200 OK` placeholders). Added `hcir_handlers.rs` (real BM25 `/v1/large-io/{ingest,query}`, `/collections*`, BFS `/sync/semantic` -> `/knowledge/path`, WAV `/v1/audio/{synthesize,transcribe}`, `G04` `/v1/devices/{device_id}/action` failing closed with HTTP `503` when no `DeviceTransportFn` is registered and recording `EffectLifecycleState::Simulated` when `simulated: true`, `/v1/synapse/webrtc/offer`, `/interventions*`, `/personalization/profile`, `/api/plugins/install`, OpenAI-compat `/v1/chat/completions` carrying durable `hcir_receipt`, real durable `/v1/turn/stream` SSE emitting verified `ResponsePlan` chunks, `/mcp` 83 tools + `tools/call`, and WS JSON `turn`/`ping` frames on required WS routes while retired Studio WS routes return `410 Gone`). Added `query_spans` / `list_tenant_docs` (`large_io.rs`), `DeviceWireFrame` / `DeviceWireAck` (`plugins.rs`), and handle-safe `MobileRuntimeBridge` (`ffi_bridge.rs`). Verified **21/21** default node tests + **1/1** failpoints.
- **Updated verification totals:** `cargo fmt --all -- --check` & `git diff --check` clean; workspace + failpoints `clippy` **0 warnings**; `cargo test --workspace --no-default-features` **306/306 passed** (302 + 4 doctests); kernel failpoints **128/128 passed** (124 + 4 doctests); node crash recovery **1/1**; search hooks **17/17**; `cargo tree --workspace --no-default-features` **0 `pyo3`/`numpy` matches**; `hbllm-migration-check` **0 mismatches / 0 missing proofs / 11/14 closed** (only M6 `G11`/`inventory`/`test-port` open); Python arch tests **17/17 passed** (`maturin`-rebuilt `hbllm_perception_rs` wheel verified).

## Priority 3 Hardening (Out-of-Core `AtomicDocumentStore`, Pure-Rust SQLite+WAL Reader, Fused `IntegratedRuntime`, & Real Section 7 Controls)
- **`hcir_node::large_io` (out-of-core v2 `AtomicDocumentStore`):** Compact v2 manifest (`format_version: 2`, zero inline span/claim text), immutable per-generation files (`<path>.store/gens/<blake3(doc_id)>/g<gen>.json`), compressed incremental `.hbhs` + `index.seq` index snapshot (rebuilding only on missing/corrupt/stale snapshots), incremental per-document `remove_document` + `upsert_span` updates (zero O(corpus) rebuild on publish/forget), automatic v1→v2 upgrade on open, and physical directory deletion on `forget_document` (`G03`, `G25`, `G28`). Verified by `large_io::tests` (**2/2**) and `g03_atomic_document_staging_faults_reader_pinning_and_tombstone`.
- **`hcir_node::sqlite_reader` + `migration` (zero-dep pure-Rust SQLite format-3 + WAL importer):** Implemented `#![forbid(unsafe_code)]` B-tree reader (interior `0x05` / leaf `0x0D`, overflow chains, varints, serial types, `CREATE TABLE` column parsing, cycle caps) with committed-only `-wal` replay (salt/checksum validation; uncommitted `db_size_after_commit == 0` frames ignored). Wired into `DataMigrationEngine::{inspect_sqlite, migrate_sqlite}` and `hbllm-node {inspect-sqlite, migrate-sqlite}`. Verified by `g09_pure_rust_sqlite_wal_reader_overflow_and_idempotent_migration` (real `sqlite3` DB, >5 KB overflow payload, committed + poisoned uncommitted WAL frames, retired/unknown table classification, `writes_performed == 0` idempotent second pass, standalone CLI).
- **`hcir_cognition::integrated` + `hcir_kernel::receipt` (full M4 subsystem fusion):** Added optional `#[serde(default)]` inputs for `VisionPipeline`, `AudioPipeline` (`G07` self-echo rejection), `SensorFusionEngine` delta/rate math, `QuantitativeReasoner` unit-aware conflict checks, `EvidenceRetriever`/`AnswerPlanner` (`A11`), and `CorticalPipeline` 5-stage `ProposedGraphOp` staging into the exact same single atomic durable transaction. Added backward-compatible `ReceiptFusedSummary` (`skip_serializing_if = "Option::is_none"`, `deny_unknown_fields` preserved for unknown keys and legacy 6-field snapshots). Verified by `integrated_runtime_fuses_all_m4_subsystems_atomically_and_replays_cleanly` (replay skips `on_cognitive_eval` completely after cold reopen).
- **`hcir_cognition::experiments` (real control runs):** Replaced all hardcoded `frozen_score`/`shuffled_score`/`no_transfer_score` literals with actual executed `adaptive`, `frozen`, `shuffled`, and `no_transfer` condition runners across `EXP-1..EXP-6`, including `ConstructionGrammar` transfer (`EXP-2`), library folding & decoy affordance rejection (`EXP-4`), `serde_json` cold-restart >1,024 receipt replay + selective revocation (`EXP-5`), and contradiction detection (`EXP-6`).
- **Verification totals:** `cargo fmt --all -- --check` & `git diff --check` clean; strict `clippy -D warnings` clean across `hbllm_hcir_kernel`, `hbllm_hcir_cognition`, `hbllm_node` (`--no-default-features --all-targets`); `hbllm_hcir_kernel` **85/85** (default, excl. doctests), `hbllm_hcir_cognition` **15/15**, `hbllm_node` **24/24** (**124/124** total across the 3 crates); `cargo tree --workspace --no-default-features` **0 `pyo3`/`numpy` matches**.

## Priority 1 & 2 Hardening (`Dockerfile.native`, Fail-Closed Auth, Durable `NodeServerState`, Real Studio/Admin Reads)
- **Priority 1 fixes:** Bumped `deploy/rust-standalone/Dockerfile.native` from `rust:1.85-slim-bookworm` to `rust:1.88-slim-bookworm` (required for `is_multiple_of`/`as_chunks`); added collision-free length-prefixed BLAKE3 `workspace_snapshot_path` in `server.rs` and `hcir_handlers.rs` (propagating `host.set_access(...)` errors); added `DeploymentProfile` & fail-closed `resolve_auth_secret` (rejecting `"dev-local-secret"` everywhere, mandatory >=16-byte secret on `Cloud`/`SingleOrg`, persistent mode-`0600` `.local_auth_secret` on `Local`/`Embedded`), `hbllm-node mint-token`, and `hbllm_node` in `diagnostics` (all 15 crates); enforced strict HTTP `400 Bad Request` on malformed JSON across `/v1/turn/stream`, `/v1/documents`, `/v1/documents/forget`, `/v1/admin/revoke`, and `/mcp`.
- **Priority 2 durable state & real reads:** Added `Serialize`/`Deserialize` on `Scheduler`, `LearningFeedbackGate`, `PromotionGovernor`, and `ReasoningEngine`, plus `export_entries`/`import_entries` on `ScopedPreferenceStore` and `ScopedEmotionState`. Added `state_persist.rs` (`node_state.json`) and `AuthService::{save_state_to_file, load_and_merge_state}` (`auth_state.json`, monotonic revocation merging) wired into `NodeServerState::new`, mutating service methods, `/v1/admin/revoke`, and mutating catalog routes. Wired all 5 Studio/admin endpoints (`/v1/studio/{graph,skills,snn,traces}` and `/v1/admin/tenants`) to real scoped state instead of empty arrays.
- **Verification totals:** `cargo fmt --all -- --check` & `git diff --check` clean; strict `clippy -D warnings` clean across `hbllm_hcir_kernel`, `hbllm_hcir_vm`, `hbllm_hcir_cognition`, `hbllm_node`; `hbllm_hcir_cognition` **15/15**, `hbllm_hcir_vm` **14/14**, `hbllm_node` **25/25** (incl. `priority_1_2_hardening_restart_persistence_and_real_studio_admin_reads`); `cargo tree --workspace --no-default-features` **0 `pyo3`/`numpy` matches**.

## Zero-`tenant_id` Single-Authority Refactor, Homoiconic `mind_graph`, `ManifestV3` & 7-Stage Cortical Gate (Post-`8a7f9391`)
- **Removed parallel global `node_state.json` & 14 global maps (`state_persist.rs`, `server.rs`, `hcir_handlers.rs`, `ffi_bridge.rs`):** Cognitive mind state (`skill_node` w/ verified ISA v2 bytecode, `claim_node`, `tracked_object`, `affordance_node`, `causal_law`, `value_node`) now lives directly inside each partition's `WorkspaceRuntime` `GraphState`, and per-partition operational state (`emotion`, `devices`, `scheduler`, `mailboxes`, `proactive_alerts`, `consolidation_runs`, `collections`, `interventions`, `feedback_gate`, `receipt_inbox`) lives atomically inside `optional_extensions["hcir.workspace_state.v1"]` via `WorkspaceRuntime::transact_graph_and_extension`. `AdminDirectory` (`admin_directory.json`) tracks only non-cognitive partition keys for admin enumeration.
- **Zero-`tenant_id` scoped ports (`authority.rs`, `runtime.rs`, `state_persist.rs`, `large_io.rs`, `migration.rs`):** Exposed read-only `partition(&self) -> &Partition` on `WorkspaceHandle`, `ReadView`, `CommitPort`, and `WorkspaceRuntime` (keeping fields/constructors private — all 4 `compile_fail` doctests remain `compile_fail`). Routed production callers through zero-`tenant_id` `ScopedWorkspacePort`, `ScopedDocumentPort<'a>`, `ScopedDocumentReader<'a>`, `mind_graph` codecs/hydrators, and `DataMigrationEngine::migrate_sqlite_into_workspace` (plus `hbllm-node import-sqlite`). Snapshot paths hash `partition.canonical_id()` (all 3 components).
- **`ManifestV3` tenant-isolated `AtomicDocumentStore` (`large_io.rs`):** Upgraded to `format_version: 3` keyed by length-prefixed `scoped_doc_key(tenant_id, doc_id)` with crash-safe `index.<seq>.hbhs`-before-manifest ordering, single-doc rollback, auto-migration from v1/v2, and tenant-isolated forget/erasure (forgetting `"doc-shared"` in `t_alpha` never affects `t_beta`).
- **Homoiconic `ReadView` hydration & 7-stage cortical gate (`mind_graph.rs`, `integrated.rs`):** Hydrated `VisionPipeline`, `WorldModel`, and `ReasoningEngine` from `ReadView`, staged updated `tracked_object` nodes atomically (exposing `last_seen_frame` & `occluded`), and gated non-empty `CorticalPipeline` `ProposedGraphOp`s through `VerificationPipeline` (`IntegratedError::CorticalVerificationDenied`). Closed an ADR 009 taint-firewall hole where `envelope.allowed_use` values `"fictional"`/`"tainted"` were not previously flagged as tainted.
- **Fail-closed startup & strict catalog JSON (`server.rs`, `hcir_handlers.rs`, `main.rs`):** `NodeServerState::try_new` fails closed on corrupt `auth_state.json`, `admin_directory.json`, and `effects.ledger.json`; `serve` and `import-sqlite` use `try_new`; `requests_served` converted to `AtomicU64`; `/v1/admin/revoke` and `DELETE /interventions/delegations/{grant_id}` persist auth fail-closed; `parse_catalog_json_body` enforces HTTP `400` on malformed/non-object JSON across all catalog routes; corrupt workspace snapshots return HTTP `500` on `/v1/studio/graph`.
- **Verification totals:** `cargo fmt --all -- --check` & `git diff --check rust/` clean; `cargo clippy --workspace --no-default-features --all-targets -- -D warnings` **0 warnings**; `cargo test --workspace --no-default-features` **316/316 passed** (incl. **4/4** `compile_fail` doctests, `wave4_m4_full_acceptance` **9/9**, `wave5_m5_full_acceptance` **9/9**); `hbllm_hcir_kernel --no-default-features --features failpoints` **128/128 passed** (incl. **4/4** doctests); `hbllm_node --no-default-features --features failpoints --test r29_10_node_crash_recovery` **1/1 passed**; `cargo tree --workspace --no-default-features` **0 `pyo3`/`numpy` matches**; `hbllm-migration-check` **0 mismatches / 0 missing proofs / 11/14 closed** (3 M6 tables honestly open: `inventory`, `test-port`, `architecture` `G11`). All modified `.rs` files `<= 1,895` LOC (`<= 2,600` cap); `AGENTS.md` `22,379` bytes (`< 24,000`).

## Phases 1–9 Audit Remediation Addendum (`ce410c17`, `a07e9361`, `0fb68f90` — HOLD Merge / No M6)
- **Kernel IEEE-754 snapshot roundtrip fix (`0fb68f90`, `rust/hcir_kernel/Cargo.toml`):** Enabled zero-new-dependency `serde_json/float_roundtrip` after `eval-multimodal` caught `validate_snapshot_bytes` failing with `KernelError::Conflict` on `edge.weight = 0.9551727390289307` (`computed=9ece0dd0... != stored=1d5ed591...`). Locked by `store::float_roundtrip_tests::f64_edge_weight_roundtrip_preserves_snapshot_digest` (**1/1**).
- **Phases 2–6 (`a07e9361`):** True modality-neutral evidence fusion (zero fixed visual precedence, neutral missing modalities, ambiguity & provisional concepts, reversible merge/unmerge & split), bounded multi-prototype visual/audio (`<= 6`), calibrated evidence confidence, self-output rejection, universal `/v1/multimodal/observe` (`sensors` sequences, deterministic omitted timestamps, `403` policy denial), `AttachmentMeta` full-metadata replay digest, new authenticated `/v1/multimodal/{query,hypotheses,correct,concepts,evidence,relationships}` routes, in-tx `check_in_tx_learning_guard`, `DeviceDispatchOwner::{dispatch_with_postcondition,reconcile_from_trusted_observation}` (no caller bool), and developmental language (`HAS_PRONUNCIATION`, acoustic segment codes, grapheme bigrams, unseen Unicode `"◈⟡"`). Verified: `phase2_6_fusion_and_language` **5/5**, `phase4_5_ingress_and_auth` **2/2**, `r03_r08_audit_acceptance` **3/3**, `delayed_naming_e2e` **2/2**, `wave3_m3_full_acceptance` **7/7**.
- **Phases 7–9 (`0fb68f90`):** Shared-fixture Python-vs-Rust parity (`tests/fixtures/parity_shared_fixture.json`, `hbllm-node parity-eval`, embedded compile-time `HBLLM_BUILD_SHA` via `rust/hcir_node/build.rs`, CI step, `--self-test` **11/11**, live `--require-oracle` **`PASS`** w/ `diffs: []`, `oracle_opcode_count: 12`, `dynamic_links_clean: true`; honestly logs `semantic_digest_cross_lang_match: false`). Refactored `appendix_a_p0_regressions.rs` into **27** individually named `p0_*` tests (**27/27**) wired into `finding_register_current_99.tsv` (exact `--discovered-tests` match; `384` non-function citations remain across `211`/`84`/`16`/`72` non-P0 rows). `hbllm-node eval-multimodal` (5 deterministic synthetic seeds): `accuracy=1.0`, `brier=0.0075`, `false_merge=0.0`, `false_split=0.0`, `transfer=1.0`, `retention=1.0`, `correction=1.0`, `abstention=1.0`, `p50=76.6 ms`, `p95=117.79 ms` (debug).
- **Honest Blockers (HOLD):** `mypy 2.4.1` full-repo `INTERNAL ERROR` (`RC=2`, 0 file type errors emitted; targeted `mypy` on updated scripts passed), Pillow CVE-2026-137940 (isolated in `vision` extra), third-party licensed recorded datasets (`BLOCKED`), physical actuator hardware (`BLOCKED`), clean Python-free container (`PENDING_EXTERNAL_IMAGE`), `103` unsigned retirements, and `53` / `1,118` / `3,355` open rows (`validate_migration_current.py --strict-release` exits `1` as intended).
