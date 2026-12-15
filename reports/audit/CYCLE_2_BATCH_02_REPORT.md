# HBLLM — Comprehensive Semantic Audit, Cycle 2 / Batch 02 (Execution Trust `HB-001`–`HB-017`)

- **Branch:** `audit/comprehensive-semantic-review`
- **Audited Baseline (`master`):** `c51513e02ba47be393d0c1c2a99e0f0762b267d5` (tree `7fd0c5cc24dc2c9a98d75126c9614264a60cdf02`)
- **Scope:** Full line-by-line semantic inspection of all Batch 02 execution-trust modules plus live read-only runtime probe verification across `HB-001`–`HB-017` before any remediation edits.

## 1. Modules Reviewed in Full (`13` modules, `7,804` LOC)

| Path | Blob SHA (`c51513e0`) | LOC | Review Depth |
|---|---|---:|---|
| `hbllm/hcir/interpreter.py` | `4690769314c0b75c53784d7412a86222f0b8faf4` | 1,580 | Full semantic review |
| `hbllm/hcir/registers.py` | `e0420c7fceef93fe0202069a001b5d726482837d` | 264 | Full semantic review |
| `hbllm/hcir/kernel/verification.py` | `bf82c43ee35e68147e8ea0730cfefdaf2793702d` | 761 | Full semantic review |
| `hbllm/hcir/kernel/governance/constitutional_verifier.py` | `a413a508019be03241add809242738b4734cd6cf` | 408 | Full semantic review |
| `hbllm/hcir/kernel/transaction_manager.py` | `393da14a8064857af59b096534715aecbe77cb4e` | 1,373 | Full semantic review |
| `hbllm/hcir/workspace.py` | `07fb6e4206b7be4cab39358948ed14daccaab8be` | 803 | Full semantic review |
| `hbllm/hcir/kernel/services.py` | `6fd0f590478156a31834badecc3c4d9f9e2f1d4e` | 763 | Full semantic review |
| `hbllm/hcir/kernel/subprocess_sandbox.py` | `7b63d68d35f5e8316d1e4e82d2e50ec7e899b5e3` | 341 | Full semantic review |
| `hbllm/hcir/capabilities/process_execution.py` | `eb49a26dec45c46f5512b9711f48d6207a0ed1b5` | 327 | Full semantic review |
| `hbllm/hcir/kernel/capability_sandboxing.py` | `e21b287d365b3e7fd3bc8e3059852f4015e956c0` | 613 | Full semantic review |
| `hbllm/hcir/kernel/capability_resolver.py` | `98c3435b78a5e916c0137185d5873a5e18c2c545` | 462 | Full semantic review |
| `hbllm/hcir/kernel/transaction_envelope.py` | `da7aecbd6a8fa2b9b853b7a928abd4867624dacc` | 41 | Full semantic review |
| `hbllm/hcir/kernel/commit_authority.py` | `81429aa8745390bd60d65a6aa2dde945038aadd8` | 68 | Full semantic review |

*(Complemented by Batch 01 full reviews of `stream_verifier.py` (`6d7f77b9`, `309` LOC), `receipt.py` (`2bbe357b`, `390` LOC), and `replay_debugger.py` (`eac4a304`, `498` LOC).)*

## 2. Executive Assessment (`HB-001`–`HB-017` on `c51513e0`)

| ID | Status on `c51513e0` | Live Probe / Source Evidence |
|---|---|---|
| `HB-001` | **OPEN / PARTIAL** | `UNIFY` no-match + `RETURN $r0` and dict-bind `QUERY` missing key + `RETURN $r0` pass `verify_stream()` (`[]`) and fail at runtime (`VMRuntimeError`); nested `RETURN {'k': '$r7'}` passes `verify_stream()` and **succeeds** returning `{'k': None}`. `stream_verifier.py:278` skips non-`BRANCH/EXECUTE/CALL` read opcodes (`QUERY/ASSERT/UNIFY/...`), `resolve_operands` silently defaults unbound `$rN` to `None`, and `_instruction_bind_mask` treats conditional/fallible binds as unconditional. |
| `HB-002` | **LOCALLY_VERIFIED** | `MODIFY_NODE` clearing `parameters` while leaving `RETURN $r0` rejected (`HCIR_SCHEMA_VIOLATION`, `committed=False`). |
| `HB-003` | **OPEN / PARTIAL** | `execute_with_receipt()` sets `outputs` keys `['branch_mode', 'registers', 'results', 'return_value', 'scope_key', 'tenant_id']`; `ReplayDebugger.replay_stream()` omits `branch_mode`, `tenant_id`, `scope_key`, causing `ReplayStatus.DIVERGED` (`Outputs diverged from expected receipt`) even on deterministic `RETURN ['ok']`. `_compare_receipts` also checks `len(...)` counts instead of normalized tx semantics, ignores `error`/`verification_results`, uses Python `!=` (`True == 1`), and forces `atomic=False`. |
| `HB-004` | **LOCALLY_VERIFIED** | Ordinary `REPLAY` branch write rejected (`committed=False`); `merge_branch` on `BranchMode.REPLAY` rejected (`False`). |
| `HB-005` | **LOCALLY_VERIFIED** | v3 receipt digest covers full fields (`receipt.py:109–215`); `record_issued` verifies digest at admission. |
| `HB-006` | **LOCALLY_VERIFIED** | `ReceiptStore` deep-copies and seals on `store()` and `get()` (post-store author tamper isolated). |
| `HB-007` | **OPEN / PARTIAL** | Unrelated ACTIVE `SkillNode` `sk_b` (`completely_unrelated_boil_water`) supersedes `sk_a` (`unlock_door`) with `committed=True` (`constitutional_verifier.py:298–404`); `MODIFY_NODE` archiving a persistent `SkillNode` or removing a dependency referenced by active persistent skills is unchecked. |
| `HB-008` | **PARTIAL** | `HCIRExecutionContext.consume_attention` hardened, but `ResourceBudget.consume()` (`workspace.py:66–71`) still accepts `-5.0` and `float("nan")`, leaving `consumed=nan` and `is_exceeded=False`. |
| `HB-009` | **PARTIAL** | Static verifier rejects duplicate labels & `target_pc=True`, while direct `HCIRInterpreter.execute()` (`interpreter.py:1270–1272`) coerces `target_pc=True -> 1` cleanly (`success=True`). |
| `HB-010` | **LOCALLY_VERIFIED** | Cost change (`1 -> 2`) alters `compute_full_hash()` and preserves `compute_semantic_full_hash()`. |
| `HB-011` | **LOCALLY_ADDRESSED** | `_revert_in_flight()` + `_rollback_own_commits()` quarantine on failure (`transaction_manager.py:482–580`, `interpreter.py:1018–1051`); `CancelledError` mid-execution rollback quarantine surfacing and atomic-tx rejection tests needed. |
| `HB-012` | **OPEN / PARTIAL** | `TransactionManager._require_context` defaults `False`; even when `KernelTransactionEnvelope` is supplied, `_validate_context()` (`transaction_manager.py:671–767`) validates only `branch_mode` and `tenant`, ignoring blank/forged `authority_chain` actor fields (`requestor`, `executive`, `kernel`, `capability`, `actuator`). |
| `HB-013` | **PARTIAL** | Default live replay calls blocked; however `allow_live_math_alu=True` trusts `capability.startswith("math.")` without checking pure/side-effect-free permissions on the delegate policy (`replay_debugger.py:68–118`), and `recorded_outcomes` overrides `expected_receipt.capability_calls` without explicit opt-in/audit. |
| `HB-014` | **OPEN / PARTIAL** | Verified live: when `EXECUTE` sets `cancel_event`, `interpreter.py:1353–1354` raises BEFORE lines `1395–1412`, producing `capabilities_attempted=[]`, `capability_calls=[]` despite capability execution; exceptions inside `sys_execute` likewise drop attempt provenance, and `if "error" in result:` (line `1398`) classifies `{"ok": False}` without `"error"` as `capabilities_used`. |
| `HB-015` | **LOCALLY_ADDRESSED** | Length cap (`1024`) and `MAX_CFG_VISITS` (`8192`) enforced; recursive operand walkers in `stream_verifier.py` (`_collect_register_reads`) and `registers.py` (`resolve_operands`) lack explicit depth bounds. |
| `HB-016` | **OPEN / PARTIAL** | Verified live: `CapabilityResolver.resolve_and_execute` (`capability_resolver.py:344–405`) allows `policy=None` with tag `"safe"` to bypass `SandboxedExecutor` and run unsandboxed in the parent PID (`seen_pids == [parent_pid]`). `subprocess_sandbox.py:135–139,250–254` silently ignores `setrlimit` errors (`except (ValueError, OSError): pass`), network-isolation unavailability is silent, and `_audit` omits `_posixsubprocess` / `os.symlink` / `os.link`. |
| `HB-017` | **LOCALLY_VERIFIED** | `ConstitutionalVerifier.forbidden_node_types` returns `frozenset` and increments `policy_version`. |

---

## 3. Cycle 2 / Batch 02 Remediation & Post-Fix Verification (`d2b791f1`)

- **Remediation Branch & Frozen Code Commit SHA:** `fix/cycle2-hb001-hb017` @ `d2b791f1` (tree `61605162420b82991074859838d4f4d37d27cf83`)
- **All Open/Partial Batch 02 Residuals Closed (`HB-001`–`HB-017`):**
  1. **`HB-001`, `HB-009`, `HB-015` (`hbllm/hcir/stream_verifier.py`, `hbllm/hcir/registers.py`, `hbllm/hcir/interpreter.py` + producer guards):**
     - Replaced recursive traversal with iterative depth/item-bounded walkers (`MAX_OPERAND_DEPTH=64`, `MAX_OPERAND_ITEMS=4096`), enforced top-level-only `skip_keys`, enabled `(def_mask, maybe_mask)` CFG dataflow tracking `UNIFY(bind=...)` empty-match unset kills, non-definite mapping binds, `BRANCH` condition path refinement (`if_empty`/`if_not_empty`/`if_true`/`if_false`), and read checks across all 12 ISA opcodes and nested payloads.
     - Enabled `resolve_operands(..., strict_registers=True)` in `HCIRInterpreter.execute()`, rejected boolean/non-int `target_pc` and invalid `target_label` fallbacks at runtime, and guarded ungrounded `UNIFY` reads in `core_priors.hcir*`, `stdlib.py`, `learning_loop.py`, `skills/library_learner.py`, `skills/declarative.py`, `skill_chunker.py`, `reading_curriculum.py`, `synthesis_evolution.py`, `compiler.py`, `feedback.py`, and `plugins/hbllm_role_trainer/role_trainer.py`.
  2. **`HB-003`, `HB-013` (`hbllm/hcir/replay_debugger.py`):**
     - Aligned replay receipt provenance (`tenant_id`, `scope_key`, validating `branch_mode`), compared comparable outputs with `_strict_json_dumps` (`True != 1`), verified error/verification/normalized rejection and compensation semantics, matched atomic execution parity (`use_atomic`), checked live `math.*` delegate permissions/tags before allowing live math ALUs, blocked unopted `recorded_outcomes` overrides over sealed `expected_receipt.capability_calls`, and flagged unconsumed expected calls.
  3. **`HB-007` (`hbllm/hcir/kernel/governance/constitutional_verifier.py`):**
     - Hardened `_check_persistent_supersede` to cover `MODIFY_NODE` archival/deactivation of active persistent `SkillNode`s, reject cyclic/dangling `supersedes` chains, block retiring skills still referenced in active persistent skills' `skill_dependency_ids` or `CALL(skill_id=...)`, and validate non-empty contract compatibility (`postcondition_pattern` intent/domain/goal, required parameters, and executable `skill_name` parity unless `supersedes_verified=True`).
  4. **`HB-008` (`hbllm/hcir/workspace.py`), `HB-011` (`hbllm/hcir/interpreter.py`), `HB-012` (`hbllm/hcir/kernel/transaction_manager.py`):**
     - Hardened `ResourceBudget.consume()` to raise on `bool`/non-numeric, negative, `NaN`, or `Inf` amounts; marked `TransactionManager` quarantined on unrecoverable `sys_rollback` integrity failure; enforced non-empty `authority_chain` actor fields, `capability_name`, and bidirectional tenant match (including `ctx_tenant="default"` vs non-default `auth_tenant`). Note: `TransactionManager(..., require_context=False)` remains the standalone compatibility default when no `require_context=True` policy is configured.
  5. **`HB-014` (`hbllm/hcir/interpreter.py`), `HB-016` (`capability_resolver.py`, `capability_sandboxing.py`, `subprocess_sandbox.py`):**
     - Wrapped `EXECUTE` dispatch telemetry in `try/finally` so cancellation/exceptions record `capabilities_attempted`, `capabilities_failed`, and `capability_calls`, and classified `ok=False` / failure status strings as failed capabilities.
     - Closed `policy=None` + `"safe"` tag bypass on dangerous params/permissions/capability prefixes, added `_posixsubprocess.fork_exec` / `os.spawn*` / `os.vfork` / `pty.fork` / `os.symlink` / `os.link` audit blocks, and enforced `RLIMIT` clamping + `strict_isolation=True` fail-closed checks when resource limits or OS network isolation (`unshare`/`sandbox-exec`) cannot be established.
- **Post-Format Verification Summary Observed on Final Code State (`d2b791f1`):**
  - **Regression & Targeted Suites:** `410 passed` (`125.14s`) across `tests/unit/architecture/`, `tests/unit/security/`, `tests/unit/hcir/test_cycle2_hb001_hb017.py` (`9 passed` standalone in `6.90s`), `test_audit_remediation_hb001_hb038.py`, `test_reaudit_hb039_hb049.py`, `test_reaudit_hb050_hb058.py`, `test_stream_verifier.py`, `test_feedback_assimilator.py`, `test_hcir_sandboxed_dispatch.py`, `test_pure_hcir_graduation_gate.py`, `test_hcir_seed_and_cli.py`, `test_phase_m2..m4`, `test_uniform_bottom_up_learner.py`, `test_unknown_instruction_resolution.py`, `test_reading_comprehension_and_normalizer.py`.
  - **Integration Suite (`non-Postgres`):** `84 passed` (`75.77s`, excluding `tests/integration/test_postgres_stores_live.py`, `-m "not slow"`).
  - **Full CI Unit + Hermetic Plugin Run (pre-final `ruff format`):** `3,492 passed, 3 skipped, 2 deselected` (`test_symspell_normalizer_speed_and_precision_guards` spiked to `34.65ms` during parallel `graphify` CPU load and passed standalone at `<25.0ms` in `3.00s`).
  - **Static & Security Checks (`pre-commit` on `d2b791f1`):** `ruff check`, `ruff format --check`, `mypy .` (`1,123` source files, `0` issues), `bandit`, `graphify update .` (`33,906` nodes, `93,699` edges, `1,115` communities), `.venv/bin/python -m hbllm diagnostics`, `.venv/bin/python -m hbllm kernel status`, and `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` (`Decisional p95=0.188 ms`, `32x32 Wall p95=27.46 ms`, `CPU p95=5.59 ms`).

---

## 4. Differential Re-Audit Residual Closure (`R2-01`–`R2-05`, `3df52f0f`)

- **Code & Test Commit SHA:** `3df52f0f66cf39576b4d64255ee7c3ec02f4a44b` (`3df52f0f`) on `fix/cycle2-hb001-hb017`
- **Residual Fixes Implemented (`R2-01`–`R2-05`):**
  1. **`R2-01` (`HB-007` — `hbllm/hcir/kernel/governance/constitutional_verifier.py`):** Removed caller-supplied `metadata["supersedes_verified"]` bypass; contract waivers require live kernel-issued `CommitAuthorityRegistry.authorizes_system(grant_id)`. Closed empty replacement `postcondition_pattern`, empty replacement `parameters` dropping required params, missing `bytecode_stream`/`skill_name`, and `UPSERT_NODE`/`ADD_NODE`/`MODIFY_NODE` contract overwrites or deactivations of active persistent `SkillNode`s (preserving kernel-signed `system_scope` archival without replacement when not deleting).
  2. **`R2-02` (`HB-012` — `hbllm/hcir/kernel/commit_authority.py`, `transaction_envelope.py`, `transaction_manager.py`, `services.py`):** Added HMAC-SHA256 `authority_token` (`issue_envelope`, `seal_envelope`, `verify_envelope`) on `CommitAuthorityRegistry` and `KernelTransactionEnvelope`. Propagated `authority_registry` and `require_envelope` through `TransactionManager` + `spawn_for()`, wired `authority_registry=registry` in `KernelServices.create_default()`, rejected bare `HCIRExecutionContext` under `require_envelope=True` or `require_context=True` with an `authority_registry`, and eliminated `auth_tenant="default"` / `ctx_tenant="default"` wildcards against non-default tenants (requiring verified `system_scope` grant for `"system"`). **Documented compatibility boundary:** standalone/internal callers using `TransactionManager(..., require_context=False, require_envelope=False, authority_registry=None)` remain compatible for un-enveloped internal workspace/sync commits unless strict enforcement is configured.
  3. **`R2-03` (`HB-016` — `hbllm/hcir/kernel/capability_resolver.py`, `capability_sandboxing.py`, `services.py`):** Removed `policy=None` `"safe"`/`"read_only"`/`"internal"` tag bypass (default-deny whenever `SandboxManager` returns `None`). Added `strict_sandbox: bool = False` on `CapabilityResolver` and enabled `strict_sandbox=True` in `KernelServices.create_default()` (retaining `strict_sandbox=False` for standalone resolver fixtures without `SandboxManager`). Evaluated Tier-2 `IsolationMode.SUBPROCESS` + `"code"` before `SandboxedExecutor`, and propagated `strict_resource_limits -> strict_isolation` in both `CapabilityResolver` and `SandboxedExecutor.execute()`.
  4. **`R2-04` (`HB-003`, `HB-013` — `hbllm/hcir/receipt.py`, `interpreter.py`, `replay_debugger.py`):** Added `atomic`, `committed_tx_digests`, and `compensation_digests` to `ExecutionReceipt`, v3 canonical digest, `to_dict()`, `execute_with_receipt()`, and `ReplayDebugger.replay_stream()`. Shared `collect_tx_digests()` and `summarize_verification_results()` ensure replay receipts capture matching verification stage summaries and semantic tx/compensation digests; `_compare_receipts()` compares canonical tx digests, positional compensation mappings + digests, positional `outputs.results` `tx_id` provenance, verification results (serialized as dicts), and explicit `atomic` parity. Restricted `allow_live_math_alu=True` to `MATH_CAPABILITIES` with empty `required_permissions`, safe tags, explicit zero-permission `SYSTEM`/`VERIFIED` `SandboxedCapabilityPolicy`, and direct manifest-bound executor dispatch.
  5. **`R2-05` (`HB-015` — `hbllm/hcir/registers.py`, `stream_verifier.py`):** Added `validate_operand_structure()` with O(1) pre-allocation container checks (`items_seen + len(node) > max_items`) prior to child expansion in both `resolve_operands()` and `_collect_register_reads()`, enforcing depth/item caps on top-level `skip_keys` subtrees and resolved `$rN`/`?var` values.
- **Exact Observed Post-Edit Verification Commands (`3df52f0f`, macOS Darwin 24.6.0 `x86_64`, Python 3.12.16):**
  1. `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_cycle2_hb001_hb017.py tests/unit/hcir/test_hcir_sandboxed_dispatch.py tests/unit/security/ tests/unit/architecture/ -q --tb=short` — exit `0`, **`330 passed`** (`113.42s`, `0` skipped, includes `test_r2_01`–`test_r2_05` + `test_r2_additional_*`).
  2. `HBLLM_FORCE_NATIVE_SYNTH=1 HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/ plugins/*/tests/ -q --tb=short` — exit `1`, **`3,507 passed, 3 skipped, 1 failed`** (`918.55s`); all `tests/unit/` tests passed (`0` unit failures); the single failure was `@pytest.mark.slow` `plugins/chess_adapter/tests/test_mode_b_chess.py::test_mode_b_persists_across_restarts_without_re_sparring` (`search_budget_ms=250.0` returned `'ongoing'` under late-suite CPU load).
  3. `HBLLM_FORCE_NATIVE_SYNTH=1 HBLLM_DATABASE_URL="" .venv/bin/pytest plugins/chess_adapter/tests/test_mode_b_chess.py -q --tb=short` — exit `0`, **`5 passed`** (`33.56s`, standalone rerun).
  4. `HBLLM_FORCE_NATIVE_SYNTH=1 HBLLM_DATABASE_URL="" .venv/bin/pytest tests/integration/ --ignore=tests/integration/test_postgres_stores_live.py -q --tb=short` — exit `0`, **`84 passed`** (`67.77s`; live Postgres suite excluded on macOS host).
  5. `.venv/bin/ruff format --check hbllm/ tests/` — exit `0` (`1058 files already formatted`).
  6. `.venv/bin/ruff check hbllm/ tests/` — exit `0` (`All checks passed!`).
  7. `.venv/bin/mypy` (12 modified source files & pre-commit `mypy .` over `1123` source files) — exit `0` (`Success`).
  8. `.venv/bin/bandit -r hbllm/hcir/ -q -ll` — exit `1` (`High: 0`, `Medium: 1` pre-existing `hbllm/hcir/stores/ontology_store.py:226` outside patch scope; `0` findings on staged files via pre-commit).
  9. `.venv/bin/python -m hbllm diagnostics` — exit `0` (`online`, Constitutional Verifier attached, `10/10` crates compiled, `divergences: 0`).
  10. `.venv/bin/python -m hbllm kernel status` — exit `0` (`ONLINE (verified=True)`, `7` verification stages, `4` memory tiers).
  11. `.venv/bin/python -m hbllm bench profile --strict` — exit `0` (`Decisional p95 = 0.179 ms <= 10.0 ms`, `32x32 Wall E2E p95 = 5.65 ms`, `CPU p95 = 5.25 ms <= 45.0 ms`).
  12. `graphify update .` — exit `0` (`33,947 nodes, 93,922 edges, 1,129 communities`).


