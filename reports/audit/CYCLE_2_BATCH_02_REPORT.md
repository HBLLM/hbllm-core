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
