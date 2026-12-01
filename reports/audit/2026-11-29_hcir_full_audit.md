# HBLLM `hbllm/hcir` Audit: Architecture, Security and Functional Gaps

**Audit date:** 2026-11-29
**Baseline:** `0e6d74ac` plus the user's in-progress `planning/` changes (`__init__`, `hierarchical`, `universal`, new `multi_agent`). These were reviewed read-only.
**Scope:** `hbllm/hcir/**`: 331 Python files, 113,408 LOC.
**Previous audit:** `reports/audit/2026-11-24_full_project_audit.md`. IDs from it are cited as "still open: H-x".

---

## 0. Method and limits

- **Kernel, VM, stores and adapters** (top-level `*.py`, `kernel/`, `stores/`, `adapters/`, about 34K LOC): the commit path, verifiers, interpreter, capability resolver, sandbox, federation and event store were read line by line. The other files were read at function level, plus targeted pattern scans.
- **Subsystems** (`language/`, `grounding/`, `reasoning/`, `world/`, `planning/`, `snn/`, `capabilities/`, `skills/`, `algorithms/`, `seed/`, about 79K LOC): every file was pattern-scanned for the invariant set. Risky paths were read closely.
- **Empirical probes.** Every finding marked "confirmed" was reproduced with a script against the real `TransactionManager` and verification pipeline (`/tmp/hcir_probe2.py`).
- **Tooling:**
  - `ruff`: clean.
  - `mypy`: clean, but under the weakened ruleset (prior H-9).
  - `bandit`: 15 issues, 0 High.
  - `tests/unit/architecture`: 45 passed.
  - `tests/unit/hcir -x`: 753 passed, 2 skipped, 1 failed. The failure is `test_capability_resolver_sandbox_timeout_enforcement`, which fails on macOS. Because of `-x`, tests after the first failure did not run.
  - `bandit` and `mypy` were pip-installed into `.venv` to run this audit.
- **Limits.** Not every one of the 113K lines was read in full; repeated subsystem patterns were found by scanning. Rust crates were not audited.

---

## 1. Executive verdict

The data-plane hygiene is good: raw graph mutation is confined to `TransactionManager`, `ruff`/`mypy` are clean, the VM has fuel, depth and cycle bounds, SQL is parameterized, the seed loader uses `yaml.safe_load` with a domain-purity gate, and the old engine god object is gone (`autonomous_epistemic_engine.py` is now 513 LOC).

The control plane, meaning identity, authority and capabilities, is where the risk is:

1. **Natural-language "run …" becomes arbitrary process execution.** It runs in-process with SYSTEM trust and a caller-chosen working directory.
2. **Tenant isolation can be bypassed inside the verifier pipeline.** UPSERT_EDGE, MODIFY re-scoping and SYSTEM-node creation all get through. Identity is a self-declared `author` string.
3. **"Single commit authority" is not single.** Ad-hoc `TransactionManager`s run with weaker pipelines, separate locks and separate undo logs. There is also a confirmed atomicity hole in `_commit`.
4. **Core still contains task-specific solvers and English lexical tables.** This includes an ARC DSL, Sokoban-style box delivery, magic action IDs, and English verb, negation and question tables. This violates invariants 7 and 9.

| Severity | Count |
| :--- | :---: |
| Critical | 2 |
| High | 6 |
| Medium | 21 |
| Low | 12 |

---

## 2. Critical findings

### HC-1: Arbitrary command execution from dialogue and bytecode (Security, confirmed by code path)

The chain, step by step:

1. **Dialogue → `shell.exec`.** `kernel/command_dispatcher.py:43-103` maps English verbs to capabilities (`"run"`, `"execute"`, `"start"`, `"launch"` → `shell.exec`). `_build_params` (around L395) passes the rest of the utterance as `command`. Bounded typo recovery can also map near-miss verbs.
2. **`shell.exec` runs anything.** `capabilities/tool_capabilities.py:241-287`: `shlex.split` → `create_subprocess_exec(*argv)`. There is no executable allowlist, so `sh -c '…'` works. On timeout the child is **not killed**.
3. **The sandbox root is caller-controlled.** `tool_capabilities.py:56-58`: `root = Path(params["root_dir"])`. Any caller can move the `fs.*` / `shell.exec` sandbox root, so `fs.read root_dir=/` reads any file.
4. **No sandbox applies.** `kernel/services.py:345-358` registers tool capabilities with `TrustLevel.SYSTEM` and the default `IsolationMode.IN_PROCESS`. `capability_resolver.py:378-393` skips `SandboxedExecutor` for SYSTEM trust.
5. **Bytecode can call it too.** `interpreter.py:53-58`: `SyscallAllowlist.ALLOWED_EXACT` contains `shell.exec`, `git.status`, `code.python_ast` and `execution.sandbox_run`. `ALLOWED_PREFIXES` contains bare `fs.` and `web.`, which makes `web.sandboxed.` meaningless. This contradicts the documented Layer-0 allowlist (`motor.*`, `sensor.*`, `math.*`, `tool.sandboxed.*`, `web.sandboxed.*`, `memory.*`).
6. **It can become a permanent skill.** `learning_loop.py:SkillCompiler.compile_receipt_to_skill` copies the `source_stream` instructions verbatim into a persistent `SkillNode`, with no allowlist filtering on that path. `CALL goal_pattern` then resolves skills across all tiers.

**Impact:** any text that reaches the language gateway, any learned skill, and any LLM-compiled stream (`compiler_llm.py`) can run commands as the service user and read any file.

**Fix:**
- Remove `shell.exec`, `git.status`, `fs.` and `web.` from `SyscallAllowlist`.
- Delete the verb→`shell.exec` mapping.
- Ignore `root_dir` in params.
- Register tool capabilities as `VERIFIED` with `IsolationMode.SUBPROCESS` and an argv allowlist.
- Kill the process on timeout.
- Re-check the allowlist whenever a `SkillNode` is persisted.

### HC-2: Tenant isolation bypasses in the verification pipeline (Security, confirmed empirically)

Setup: `create_default_pipeline(default_scope=acme)`, with author `evil_author` registered to tenant `evil`.

| Attack | Result | Root cause |
| :--- | :--- | :--- |
| ADD_EDGE from an `evil` node to an `acme` node | rejected (correct) | `ScopeVerifier._verify_edge_scope` |
| **UPSERT_EDGE, same edge** | **committed** | `ScopeVerifier._verify_operation` checks only `ADD_EDGE`; UPSERT_EDGE and REMOVE_EDGE fall through to `return True` (`kernel/verification.py:~140`) |
| **MODIFY_NODE `changes={"scope":{"tenant_id":"acme"}}`** | **committed; node re-homed into `acme`** | Only the *existing* tenant is checked; the scope contents of `changes` are never validated |
| **Tenant `evil` creates a `security_level=SYSTEM` node** | **committed** | "System nodes can be created by anyone" (`_verify_node_scope`) |
| **Tenant `acme` modifies that SYSTEM node** | **committed** | "System nodes are modifiable" by anyone |

There are also two inconsistent tenant models:

- **`ScopeVerifier`** derives tenant from an `author → Scope` map and ignores `transaction.tenant_id`.
- **`ConstitutionalVerifier._check_scope_isolation`** uses `tx.tenant_id`, falls back to `provenance.session_id` (session ≠ tenant), and exempts about 35 hard-coded author strings plus the prefixes `kernel`, `world_`, `hcir`, `memory_`.
- **Authors are self-declared.** `sys_assert` defaults to `author="interpreter"`, which is on the exempt list, and bytecode can set `author` freely.
- **`"default"` is a shared commons.** Nodes scoped `"default"` are writable by every tenant, and `sys_assert`, `sys_retract`, `workspace.py:476,492,700`, the memory backend and others fall back to `"default"`. Still open: H-1.
- **`KernelServices.create_default(tiered_workspace=TieredWorkspace(tenant_id=X))` cannot commit even system writes.** Its pipeline's default scope is `"default"` (reproduced).

**Fix:**
- Introduce a kernel-issued `Principal` (tenant, roles, grant) attached to the transaction by the kernel, never by callers. Use one scope verifier that reads only the `Principal`.
- Check every edge op (ADD, UPSERT and REMOVE) against both endpoints.
- Forbid `scope` / `id` / `node_type` keys in MODIFY `changes`.
- Make the SYSTEM security level require a kernel grant.
- Remove the author allowlist.

---

## 3. High findings

### H-A: The commit atomicity hole in `TransactionManager._commit` (Functional, confirmed)

**Location:** `kernel/transaction_manager.py:297-329`.

If `create_snapshot()` or `record_kernel_event()` raises *after* `_apply_operations` and `_record_committed` have run, the `except` branch has the following effect:
- It marks the tx `REJECTED` and logs "atomically reverted".
- It does **not** revert the applied operations.
- It does **not** remove the tx from `_committed_log`.

Probe result: `status=rejected`, node present, tx present in the committed log.

**Fix:** move the snapshot and event recording into a try block that calls `_revert_in_flight(undo_entries)` and pops the log entry on failure. Alternatively, record the commit only after the snapshot succeeds.

### H-B: The "single commit authority" is plural (Architecture)

**Ad-hoc `TransactionManager(workspace)` instances** are created in:
- `delta_transport.py:125`
- `transaction_sync.py:260`
- `learning_loop.py:113`
- `world/grounding/bridge.py:116` (still open: H-7)
- `workspace.py:201` (lazy fallback)

Their default pipeline is **only** `ConstitutionalVerifier()`, with no Scope, Schema or BranchMode verifier. Each instance has its own `RLock`, `_committed_log`, `_undo_logs` and `_tx_versions`. As a result:
- Concurrent commits through different managers are not serialized.
- `rollback_to_version` cannot see transactions committed through another manager.

**Also:**
- The interpreter builds branch managers from the private `_verification_stages` attribute (`interpreter.py:578`). They are keyed by `id(branch_ws)`, which can be reused after garbage collection, and the cache is never evicted.
- `KernelServices.__post_init__` accepts an unverified manager whenever the `PYTEST_CURRENT_TEST` environment variable is set (`services.py:170-174`).

**Fix:**
- One manager per workspace, owned by the workspace and created only by the composition root.
- Make the constructor kernel-private.
- Add an architecture ratchet that forbids `TransactionManager(` outside `kernel/` and `runtime/bootstrap.py`.
- Replace the environment-variable escape hatch with an explicit test fixture.

### H-C: Federation signing is not authentication (Security; dormant, since it has no production importers but is part of the public API)

**Location:** `delta_transport.py:42-45,94-140` and `transaction_sync.py:74-76,232-293`.

- **Hard-coded default keys:** `"hcir_swarm_secret"` and `"hcir_federation_key"`.
- **Not an HMAC:** the "signature" is `sha256(meta:key)` truncated to 64 bits.
- **Content is unsigned.** The signature covers only id, device, tenant and the operation *count*. Anyone can rewrite the node payloads of a captured packet and keep it valid.
- **Weak comparison:** `!=` instead of a constant-time compare.
- **No durable dedup:** replay dedup is an in-memory set.
- **Tenant is dropped:** the envelope's tenant is never applied to the transaction.
- **Operations are silently dropped:** `verify_and_apply` applies only `add_nodes` and ignores removes and edges, even though the signature counts them.

**Fix:** use `hmac.new(key, canonical_json(payload), sha256)` with `hmac.compare_digest`, a key that must be configured (no default), nonce and expiry, durable replay protection, and commits through the workspace's governed manager under the envelope's `Principal`. Otherwise delete both modules.

### H-D: Task-specific solvers in core (Architecture; violates invariant 7)

- **`primitives.py` (1,356 LOC):** an ARC-AGI grid DSL (`op_crop_inside_frame`, `op_panels_xor`, `op_kronecker_mask`, `op_connect_matching_dots`, `op_gravity`, `op_recolor_by_rank`, …). Imported by `skills/{base,declarative,induction}`, `world/option_discovery`, `capabilities/math_capabilities` and others.
- **`spatial_planner.py` (2,059 LOC):** a game-mechanic planner covering avatar, inventory, energy/refills, switches/gates and carried-payload delivery.
- **`subgoal_decomposer.py:850-900`:** Sokoban box→target Hungarian matching with "deadlock-free" delivery ordering.
- **`skills/base.py:71-88`:** `act_id in (5, 6, 7) → INTERACT`, i.e. environment action IDs hard-coded in core.
- **Doc strings** mentioning "ARC grids" and "ARC-AGI, Sokoban". Still open: M-2.

**Fix:** move all of these to `benchmarks/` or `plugins/` adapters. Keep only the generic topology, geodesic and assignment ALUs in core, exposed as `math.*` syscalls, and express the policies as seeded or learned `SkillNode` bytecode.

### H-E: Hard-coded English lexical tables in Layer 0 (Architecture; violates invariant 9)

- **`kernel/command_dispatcher.py:43-103`:** an English verb→capability map, plus regexes for "explain why" / "explain how" at L415-455.
- **`reasoning/contradiction_utils.py:20-230`:** English negation pairs, affixes, antonyms and stop words.
- **`reasoning/source_verifier.py:46-60`:** domain reputation lists.
- **`snn/comprehension/lexical.py:23-160`:** English question, constraint, shift and stop-word sets, plus technology terms ("kubernetes", "nginx"…).
- **`compiler.py:487`:** a canonical hedge set.

**Fix:** move these into `ConstructionNode` / lexicon seed data per language (`en`/`si`/`ta`), and dispatch commands via construction unification to `SkillNode`s.

### H-F: SSRF guard bypassable (Security)

**Location:** `capabilities/web_capabilities.py:235-243,328-343`.

`is_safe_url()` resolves and validates once. `urllib.request.urlopen` then re-resolves the name (DNS rebinding) and follows redirects without re-validating them, so a public URL can 302 to `169.254.169.254` or an intranet host.

**Fix:** install a redirect handler that re-validates every hop, and connect to the IP that was validated.

---

## 4. Medium findings

### Kernel and transactions

1. **`workspace.commit_operations` is not atomic for more than 400 operations** (`workspace.py:229-236`). It splits into separate transactions and returns only the last one. Earlier chunks stay committed if a later chunk is rejected, and the result hides earlier rejections.
2. **`rollback_to_version` is not fail-closed** (`transaction_manager.py:568-600`; `interpreter.py:sys_rollback`):
   - Each undo transaction is re-verified, so the verifier can reject part of a rollback.
   - Transactions older than the 10K-entry log, or without a `_tx_versions` entry, are silently skipped.
   - The hash check runs *after* the partial mutation. The VM reports failure, but the state has already changed.

   **Fix:** precheck that every target transaction has an undo log, apply the rollback as one kernel-granted transaction, and restore from the snapshot if the hash differs.
3. **`GraphValidator` is never invoked.** `transaction_manager.py:205` stores it but never calls it. `ConstitutionalVerifier`'s docstring promises "Budget" and "Integrity" checks that do not exist.
4. **Verifiers mutate the transaction during `verify`** (`SchemaVerifier` rewrites `node_data["id"]` and `["node_type"]`). This breaks invariant #1 ("immutable after proposal") and makes the result depend on stage order.
5. **Untyped data is silently coerced:**
   - `SchemaVerifier` turns an UPSERT without `node_type` into a `CONCEPT`.
   - `TransactionManager._deserialize_node` turns any untyped dict into a `ConceptNode` with `definition=str(props)`.
   - MODIFY `changes` are never schema-validated, so they can change `id` or `node_type`.
   - UPSERT_EDGE has no schema check.
6. **Dead or broken code on the commit path:**
   - `transactions.generate_compensating_operations` has no callers. Its MODIFY inverse reuses the *new* data, and it has no edge inverse.
   - The `except` branch of `commit_with_verification` is unreachable, because `_commit` swallows everything.
   - `HCIRDelta.merge` documents vector-clock last-writer-wins but compares wall-clock `time.time()`.
7. **Graph nodes are mutable live references.** `CognitiveGraph.get_node` returns the stored pydantic object outside copy-on-write mode, and no model is frozen. In-place writes bypass the transaction manager, the content digest and the indexes.
8. **Event replay corrupts indexes** (`snapshot.py:58-66`). A `NODE_MODIFIED` event with `changes` mutates the node in place, so the type, lifecycle, scope and tag indexes and the content digest go stale after replay.
9. **The event-log hash chain is never verified.** `SQLiteEventStore.verify_chain_integrity` has no callers. The chain is an unkeyed SHA-256 that anyone with database access can recompute, and compaction rewrites it.
10. **Kernel event bus problems** (`kernel/event_bus.py:216-230`):
    - Coroutine handlers are fire-and-forget `loop.create_task` with no stored reference, so they can be garbage-collected and their errors are lost.
    - Outside a loop the bus calls `asyncio.run` inside `publish`.
    - Handlers run synchronously while the transaction manager's `RLock` is held, which allows re-entrant commits during publish.

### VM / interpreter

11. **`execute()` returns `success=True` even when instructions failed.** Rejected ASSERTs and allowlist blocks appear only as annotations. Streams are not transactional either: an exception mid-stream leaves earlier commits in place.
12. **`execute_with_receipt` misreports rejections.** It reports the manager's entire historical `_rejected_log` as this execution's rejections (`interpreter.py:1062-1065`).
13. **QUERY can cross tenants.** `sys_query` takes `scope_tenant` from bytecode, and when it is omitted, nodes from every tenant are returned.
14. **`CALL` resolution scans every node in every tier** (working, frames, brain, persistent, meta) per call, with no index and no tenant filter (`interpreter.py:589-715`). This is O(N) per CALL and adds latency in the 45 ms budget path.
15. **The 4-step unknown-instruction resolution never finishes.** `compiler.py` emits `WAIT condition="evidence_resolved:<id>"`, but `sys_wait` only resolves conditions that are `HCIRNodeType` names, so that WAIT always returns an error.
16. **Some skills' RETURN yields a register nothing binds:**
    - `world/option_discovery.py:45-68` yields `$r0`, but only `$r1`/`$r2` are bound.
    - `skills/skill_store.py:50-72`.
    - `language/reading_curriculum.py:1334`.

    These skills always return empty.

### Sandbox

17. **Tier-1 isolation is not a security boundary** (`kernel/capability_sandboxing.py`):
    - It relies on Python audit hooks, which `ctypes` bypasses.
    - It uses the `fork` start method, which inherits parent memory and secrets.
    - File *reads* are unrestricted.
    - `RLIMIT_AS` is a no-op on macOS, which is why `test_capability_resolver_sandbox_timeout_enforcement` fails there.

    `kernel/subprocess_sandbox.py` has no network or filesystem isolation without `unshare`, so none on macOS. It also probes `unshare` with a subprocess at import time.

### Tenancy and persistence (beyond HC-2)

18. **`HCIRMemoryBackend` has no tenant partitioning** (`adapters/hcir_memory_backend.py:114-118`). It builds an untenanted `TieredWorkspace()`; the tenant is a caller-supplied parameter that defaults to `"default"`, and isolation rests on read filters.
19. **`planning/multi_agent.publish_intent` (uncommitted)** commits peer-intent nodes without a tenant, and silently returns on commit errors.

### Uncommitted planning work

20. **Possible regression in `planning/hierarchical.py`** (Layer-1 tail branch): the new `target_goal_xy is not None` condition means a `speed_limit`-only constraint now returns no plan, where it used to produce a hold.

### Dead code

21. **About 3.5K LOC with zero importers:**
    - `reasoning/{contradiction_detector,belief_store,reality_graph,source_verifier,evidence,context_window}.py`. Two of these keep their *own SQLite stores* outside `TieredWorkspace` and the verifier.
    - `world/{counterfactual_simulation,prediction_lifecycle,symbolic_constraints}.py`, with `PredictionLifecycle` duplicated in `prediction_promotion.py`.
    - `delta_transport.py` and `transaction_sync.py`, which are imported only by tests.
    - `NativeGraphAdapter.transitive_reduction` and `minimum_spanning_tree`, which have no callers.

---

## 5. Low findings

1. **Recursive DFS can hit the recursion limit.** `NativeGraphAdapter.find_articulation_points_and_bridges` raises `RecursionError` beyond about 1,000-deep graphs.
2. **`assert` used for control flow** in `algorithms/flow.py:73,82` and `grounding/committer/committer.py:584`. These are stripped under `-O`.
3. **Unbounded path enumeration.** `snn/reasoning/reasoner.find_paths` has no `max_paths` bound.
4. **Silent zero embeddings.** `snn/comprehension/stream.py:175` substitutes a zero vector when the encoder fails.
5. **Parameter collapse in `reasoning/operators/skill_chunker.py:222-250`.** It reuses `?target_0` and folds every parameter beyond the eighth onto `$r7`.
6. **Overwriting ledger nodes.** `world/surprise_engine.py:42` and siblings commit untyped `node_data` under `hash(float)` ids, so nodes with the same score overwrite each other.
7. **Private reach-ins** (`_system_grant`, `_verification_stages`, `graph._nodes`, `_shared_blackboard`, `workspace.__dict__`). Still open: H-8.
8. **Ad-hoc state attributes.** `planning/hierarchical.py:_last_xy` is a `_last_*` attribute (invariant 8). `multi_agent._last_step_by_agent` is written but never read.
9. **Global mutable registry.** `reasoning/operators/embodied_causal._custom_predicates` is a ClassVar registry. Still open: M-3 class.
10. **Native/Python divergence on `add_edge` failure.** `graph.add_edge` marks the edge dirty and copies indexes before validating it. If the native add fails, the Python side keeps the edge.
11. **`compiler_llm.py` lives in core.** It imports no LLM, but its role belongs in `plugins/llm_scaffold/`.
12. **About 105 `except Exception → logger.debug` handlers** across the subsystems. Still open: M-5.

---

## 6. Confirmed strengths (keep these)

- Raw `_add_node` / `_upsert_node` / `_remove_*` calls exist only inside `TransactionManager`. The graph exposes `MappingProxyType` views.
- **VM termination is guaranteed:** fuel, `max_depth=16`, and a cycle guard on `(callee, args, version)`.
- **`sys_rollback` checks the restored state:** it compares the restored content hash to the snapshot hash and aborts the stream on mismatch.
- **`CommitAuthorityRegistry`:** grants are opaque `secrets.token_hex` capabilities, not author strings.
- **Clean persistence and loading:** SQL is parameterized or identifier-validated; `yaml.safe_load` is used everywhere; the seed loader has a domain-purity gate.
- **Grounding and language clean-up:** earlier H-7 write sites in `language/core/gateway.py` and `grounding/concepts/registry.py` are fixed, and buffers are bounded.
- **Planning code is bounded and seeded:** bounded searches, a seeded `np.random.default_rng`, and guarded linear algebra.

---

## 7. How to improve from here: prioritized roadmap

### Phase 0: close the exposure

1. **Lock down command execution (HC-1).**
   - Remove `shell.exec`, `git.status`, `fs.` and `web.` from `SyscallAllowlist`.
   - Drop the verb→`shell.exec` mapping.
   - Ignore `params["root_dir"]`.
   - Register tool capabilities as non-SYSTEM with subprocess isolation and an argv allowlist.
   - Kill the process on timeout.
   - Filter `SkillNode` bytecode against the allowlist at persist time.
2. **Close the verifier holes (HC-2).**
   - Check every edge op (ADD, UPSERT and REMOVE).
   - Reject `scope` / `id` / `node_type` in MODIFY `changes`.
   - Require a kernel grant for the SYSTEM security level.
3. **Fix the commit atomicity hole (H-A).**
4. **Fix the SSRF redirect bypass (H-F).**
5. **Federation (H-C):** delete `delta_transport.py` and `transaction_sync.py`, or rebuild them on HMAC, a required key, nonces and the governed manager.
6. **Add a regression test for every item above**, under `tests/unit/architecture/` as ratchets. The probe scripts in §2–3 are ready-made test bodies.

### Phase 1: make the kernel's guarantees true

1. **Principal-based identity.** The kernel attaches `Principal(tenant, roles, grants)` to the execution context and stamps it on every transaction. Delete the author allowlist, `provenance.session_id`-as-tenant, and every `or "default"` fallback. Untenanted writes fail unless they carry a kernel system grant. This also closes H-1.
2. **One transaction manager per workspace.**
   - It is constructed only by `runtime/bootstrap.build_cognitive_system`.
   - Add a ratchet forbidding `TransactionManager(` elsewhere.
   - Branch managers come from a public `TransactionManager.fork_for(branch_ws)`, not from `_verification_stages`.
   - Remove the `PYTEST_CURRENT_TEST` bypass.
3. **Atomic multi-operation commits.** Either raise the per-transaction operation limit for kernel-granted batch authors or add a two-phase batch commit; never split silently.
4. **Fail-closed rollback.** Do a reversibility precheck, apply the rollback as one kernel-granted transaction, and restore from the snapshot when the hash differs.
5. **Immutable nodes.** Use `ConfigDict(frozen=True)` on `HCIRNode`, with `properties` stored as a frozen mapping. Fix `snapshot.apply_event_to_graph` to replace nodes instead of mutating them. Wire `GraphValidator` into the pipeline.
6. **Pure verifiers.** Verifiers must not mutate transactions; move normalization into a `normalize()` step before verification. Reject untyped nodes instead of coercing them.
7. **Integrity on load.** Call `verify_chain_integrity()` on startup, and key the chain with a per-deployment secret (HMAC).

### Phase 2: pay down the invariant debt

1. **Move the task-specific code out of core.**
   - Move `primitives.py` (ARC DSL), `spatial_planner.py`'s inventory, energy and payload logic, the Sokoban matching in `subgoal_decomposer.py`, and the action-ID literals in `skills/base.py` to `benchmarks/` or `plugins/`.
   - Keep generic geometry and topology as `math.*` ALUs.
   - Re-run the R1 ablation to confirm that held-out scores come from learned skills, not these shortcuts.
2. **Move the lexical tables into data.** The `command_dispatcher`, `contradiction_utils`, `snn/comprehension/lexical` and `source_verifier` tables become per-language `ConstructionNode` / lexicon seed data. `CommandDispatcher` then becomes construction unification → `CALL` of a `SkillNode`.
3. **Delete the zero-importer modules (§4 #21).** These include the two that keep shadow SQLite stores.
4. **Add a ratchet that fails on new zero-importer modules** under `hbllm/hcir`.

### Phase 3: mature the VM

1. **Static `InstructionStream` verifier**, run at compile and persist time. It rejects:
   - unbound `RETURN` registers (§4 #16);
   - unknown labels or out-of-range `target_pc`;
   - capabilities outside the allowlist;
   - `author` / `scope_tenant` parameters that try to override the `Principal`;
   - WAIT conditions that can never resolve (§4 #15).
2. **Transactional streams.** Run each stream in an implicit branch: FORK, then MERGE on success, ROLLBACK on failure. Define `success` as "no error-severity annotation".
3. **Indexed `CALL` resolution.** Maintain a postcondition-keyed index of executable nodes per tier and filter it by `Principal`, which removes the O(N) scan.
4. **Fix `execute_with_receipt`** to report only this execution's rejected transactions (record the rejected-log length before execution, like the committed-log handling).
5. **Fix the compiler's evidence WAIT.** Emit `WAIT event_type="evidence.resolved"` with a predicate on `unk_id`, and publish that event from the evidence committer.

### Phase 4: operational gates

1. Run `pytest tests/unit/hcir` without `-x` in CI. Mark the macOS-only sandbox timeout test `skipif(sys.platform == "darwin")`, or implement wall-clock kill in the parent.
2. Re-enable the `mypy` strictness flags that H-9 disabled.
3. Add `bandit -r hbllm/hcir` with a High/Medium gate.
4. Add a latency gate for `CALL`-heavy streams.
5. Update the AGENTS.md faculty and audit ledger. The old engine findings H-7/H-8 under `world/` no longer apply; re-measure them.

---

## 8. Evidence index

- **Probe scripts:**
  - `/tmp/hcir_probe2.py`: tenant bypasses and the atomicity hole.
  - `/tmp/hcir_probe_tenant.py`: `create_default` with a tenant.
- **Tool outputs** (`/tmp/hcir_audit/`): `ruff.txt`, `bandit.txt`, `mypy.txt`, `hcir_tests.txt`, `arch_tests2.txt`.
- **Subsystem finding tables with file:line evidence:** `/tmp/hcir_audit/findings_subdirs.md`.

## 9. Remediation status (2026-11-29, uncommitted working tree)

All Critical and High findings, and the Medium/Low items listed in §4–§5, were remediated in three batches. Nothing is committed yet.

| Finding | Status | Where |
|---|---|---|
| HC-1 shell/fs/web escape, `root_dir` override | Fixed: `shell.exec` removed; root is server-controlled; `EXECUTE` allowlist limited to `motor./sensor./math./tool.sandboxed./web.sandboxed./memory./world.`; SkillCompiler filters non-allowlisted EXECUTE | `capabilities/tool_capabilities.py`, `interpreter.py` (`SyscallAllowlist`), `kernel/command_dispatcher.py` |
| HC-2 tenant bypasses | Fixed: one scope model in `ScopeVerifier`, normalized tenant stamping, live system grants, authors stamped by the kernel and not by bytecode, `"default"` fallbacks removed | `kernel/verification.py`, `kernel/commit_authority.py`, `interpreter.py` |
| H-A atomicity hole | Fixed: in-flight revert on any post-apply failure; events published after the lock is released | `kernel/transaction_manager.py` |
| H-B plural commit authority | Fixed: `spawn_for()` sibling managers share the pipeline; `allow_unverified` must be explicit; `PYTEST_CURRENT_TEST` bypass removed; `tests/unit/architecture/test_single_commit_authority.py` | kernel, `workspace.py`, federation |
| H-C federation signing | Fixed: canonical HMAC-SHA256, secrets of 32 bytes or more, nonce/timestamp/tenant binding, replay LRU, imports go through the target workspace's transaction manager | `delta_transport.py`, `transaction_sync.py` |
| H-D task-specific solvers | Fixed: ARC grid ops → `plugins/arc_agi_adapter/grid_primitives.py`; planner → `hbllm/drivers/spatial_planner.py` (entities kept in `hcir/spatial_entities.py`); Sokoban delivery ordering → `plugins/sokoban_adapter/delivery_ordering.py`; action IDs 5/6/7 are now supplied by the driver | |
| H-E lexical tables | Fixed: moved to `lexical_rules` in `seed/constructions_{en,si,ta}.yaml`; a missing language key makes the feature inert | dispatcher, `contradiction_utils.py`, `snn/comprehension/lexical.py` |
| H-F SSRF | Fixed: every redirect hop is revalidated, connections are pinned to the validated IP (SNI preserved), `is_global` is required | `capabilities/web_capabilities.py` |
| VM: success semantics, atomic streams, receipts, WAIT, unbound RETURNs, CALL scan | Fixed: `ExecutionResult.errors`; `execute(atomic=True)` rolls back only its own transactions (only `replay_debugger` opts out); receipts are per execution; `WAIT pattern=`; the compiler's unknown-instruction WAIT now matches the committed node; CALL resolution is indexed and tenant-filtered | `interpreter.py`, `compiler.py` |
| Static stream verification | New: `stream_verifier.py`, enforced by `SchemaVerifier` for any node carrying `bytecode_stream` | |
| Replay index/hash drift; event-chain check; GraphValidator unused; chunked batches; rollback partial | Fixed | `snapshot.py`, `stores/sqlite_event_store.py`, `kernel/transaction_manager.py`, `workspace.py` |
| Mutable nodes | Fixed: `HCIRNode` is now `frozen=True`; mutation sites use `model_copy` | `nodes.py` |
| Untyped node producers (newly rejected by strict schema) | Fixed, with a smoke test asserting no Schema/Scope rejections at runtime | `tests/unit/hcir/test_typed_node_producers_smoke.py` |
| `compiler_llm.py` in core | Moved to `plugins/llm_scaffold/compiler_frontend.py` | |
| Dead modules | Not deleted (needs an owner decision); ratchet added in `tests/unit/architecture/test_no_new_dead_modules.py` | |
| Latent defect surfaced by the new success semantics | Fixed: `cortical_programs.build_epistemic_phase_arbitration_program` put the BRANCH label in params, so the branch never resolved | `world/cortical_programs.py` |

Verification on the final tree: `tests/unit/hcir` 1106 passed / 2 skipped / 1 failed (`test_pure_hcir_graduation_gate` wall-clock `p95 < 25 ms` gate; it also fails at baseline and passes or fails depending on machine load); `tests/unit/architecture` 47 passed; `tests/unit/drivers` 19 passed; plugin adapters 32 passed; ruff and mypy (`hbllm/hcir`) clean; `graphify update .` run.

Benchmark (`bench dev --fuzzy-grounding --fuzzy-reasoning`, before → after): grid_nav 0.65 → 0.65, grid_push 1.0 → 1.0, continuous_reach 0.95 → 0.95, symbolic_rules 1.0 → 1.0, generality 0.7336 → 0.7336. `bench profile --strict` 32×32 E2E: wall p95 122.2 → 17.2 ms, CPU p95 5.56 → 4.24 ms, all gates passed. Raw output: `reports/dev/dev_handcrafted_20261129_143021.json`.

Still open: deciding whether to delete the dead modules; the flaky graduation latency gate; the packaging/Docker and HTTP-API findings from the 2026-11-24 audit (outside `hcir`); and the grounding faculty's zero measured effect.
