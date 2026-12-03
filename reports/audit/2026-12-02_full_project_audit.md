# HBLLM Core — Full Project Audit, Gaps & Improvement Plan

**Audit date:** 2026-12-02  
**Baseline:** `master` @ `3d74726d` (post-PRs #95 Canonical `.hcir`, #96 Universal Planning Core + Rust Search ALUs, #97 Large-Scale Out-of-Core I/O P0–P4 + Math Discovery + Serving Unification)  
**Prior baselines reconciled:** `reports/audit/2026-11-24_full_project_audit.md`, `reports/audit/2026-11-29_hcir_full_audit.md`, `reports/audit/2026-11-29_repository_gap_review.md`

---

## 1. Executive Verdict

Since the Nov 24–29 audits, the codebase made major architectural strides: legacy `hbllm/brain` is fully retired (`0` LOC), `__path__.append` shadow shims are down to `0`, all 13 Rust crates build cleanly on `pyo3 = 0.25`, `ruff` is 100% clean, `hbllm/hcir/**` remains 100% LLM-free, the Pure-HCIR graduation gate passes, and `32×32` E2E CPU latency dropped to **`2.51 ms` p95**.

However, **rapid feature shipping in PRs #95–#97 introduced serious security, isolation, correctness, and deployment regressions**, while several core governance and evaluation claims still do not hold in live execution:

1. **Live serving breaks multi-tenancy and SQLite thread safety on boot:** `_boot_brain()` registers a process-global `_state["cognitive_system"]` that preempts `CognitiveSystemRegistry` on every live HTTP route — collapsing all tenants into one workspace, triggering SQLite cross-thread errors, and rehydrating `spans.db` synchronously on the event loop on every chat request.
2. **Defense-in-depth bypasses in the VM, sandbox, event store, and HTTP edge:** `Opcode.EXECUTE` bypasses `SandboxedExecutor`, `SQLiteEventStore.verify_chain_integrity()` accepts empty hashes (`""`), `HTTPRateLimitMiddleware` is 100% bypassed due to reversed Starlette middleware order, and `DELETE /api/plugins/uninstall` allows unprivileged path-traversal `shutil.rmtree`.
3. **Production deployment configs fail or run unhardened:** `docker-compose.prod.yml` crashes on boot due to missing required production secrets, while `helm/hbllm/values-production.yaml` silently boots in `development` mode with a UID 1000 vs. Dockerfile UID ~999 clash.
4. **PR #96–#97 correctness, domain-purity, and memory gaps:** Rust SIMD UB and FFI panics, `HBZ1` span corruption on literal `"HBZ1"` prefixes, full span text retained in Rust RAM (`HybridSpanIndex`) hidden from Python `tracemalloc`, chess-specific heuristics in Layer-0 core/Rust, broken `LargeIOService` governance & `DenseVectorIndex` wiring, and `object.__setattr__` mutating frozen `SkillNode`s in live graphs.
5. **Evaluation & benchmark drift:** `hbllm bench profile --strict` **fails** at `HEAD` (`Combined Decisional Cycle p95 = 23.14 ms > 10.0 ms`), latest committed `dev` runs regressed to `0.9000` (`grid_nav = 0.65`, `one_shot_imitation = 0.00`) and are missing from `reports/dev/LEDGER.md`, grounding (`SGE`) still has `0.0000` closed-loop effect (now further disconnected after PR #96), and sealed Held-Out v2 predates ADR 006 and PRs #95–#97.

### Subsystem Scorecard

| Area | Status | Key Reality at `HEAD` (`3d74726d`) |
| :--- | :--- | :--- |
| **HCIR Kernel & VM** | **Mixed (High Risk)** | Good commit/grant foundation; undermined by `Opcode.EXECUTE` sandbox bypass, `fork()` broken `_query_engine`, `demote()` node destruction, shallow immutability, and `verify_chain_integrity()` empty-hash bypass |
| **Serving, Auth & Tenancy** | **Broken in Live Boot** | Registry design is sound, but `_boot_brain()` preempts it globally; rate limiter is dead (LIFO order); Studio plugin deletion traversal; `/v1/feedback` & sync dedup cross-tenant leaks |
| **Large-IO (P0–P4) & Math** | **Needs Hardening** | Clean LLM-free layering, but event-loop blocking, ReDoS/`pow()` DoS, `HBZ1` prefix corruption, RAM blowup in `HybridSpanIndex`, `workspace=None` verifier bypass, broken `attach_dense_encoder` |
| **World, Planning & Language** | **Mixed** | `world/` shrunk to 9.8K LOC, but `planning/universal.py` is a new 3.8K-LOC god object; frozen `SkillNode` mutation; chess heuristics in core; SGE disconnected; Mode B persistence bypasses `persistent` tier |
| **Plugins & Edge Bus** | **Unsafe** | `/v1/synapse/ws` allows arbitrary bus topic injection chained to `hbllm_terminal` (`rg --pre`), `git-workflow` (unsandboxed flag injection), and `lsp-bridge` (arbitrary file read) |
| **Rust Substrate (13 Crates)** | **Fair (Safety Gaps)** | 13/13 compiled on `pyo3 = 0.25`, 136/136 lib tests pass; x86_64 SIMD UB, PR #96 search FFI panics & 0 unit tests, `NativeGraphAdapter` deletion/hash parity broken, ABI gate checks 2/13 crates |
| **Packaging, CI & Deployment** | **Weak** | `0` shims in `hbllm/`, but wheel omits `language/profiles/*.json`, clean-wheel test times out >300s, prod Compose crashes, Helm boots in dev mode, CI lacks `--strict` profile & lockfile |
| **Benchmarks & Docs** | **Stale / Drifting** | `bench profile --strict` fails; `dev` regression unreported; `AGENTS.md`/`README.md` still document deleted 5-stage `CorticalPipeline` & 17 `world/` subpackages; `graphify-out/` stale (`7f0c7741`) |

---

## 2. Live Verification Matrix (`HEAD = 3d74726d`)

| Check | Result | Measured Details |
| :--- | :--- | :--- |
| `hbllm diagnostics` / `kernel status` | **PASS** *(side effect)* | `13/13` Rust crates compiled, 6 verification stages, 0 native divergences; writes to `~/.hbllm/worlds/diagnostics_check` |
| `ruff check` / `ruff format --check` | **PASS** | `0` lint errors; `1,399` files formatted |
| `mypy hbllm/ plugins/developmental_adapter/` | **PASS** *(weakened)* | `0` errors under 12 globally disabled error codes in `pyproject.toml:203-207` |
| `bandit -r hbllm/ plugins/ -ll` | **41 Medium, 0 High** | 15 `B615`, 9 `B608`, 7 `B104`, 7 `B310` (surfaced Studio Zip Slip/traversal), 3 `B108` |
| `pip-audit --local --strict` | **ERROR** | Aborts on local `en-core-web-sm (3.8.0)` not on PyPI |
| `pytest tests/unit/architecture/` *(excl. wheel)* | **47/47 PASS** | 310.9s; `test_clean_wheel_extract_imports_and_fastapi_app_boot` **timed out at 300s** (and >180s in isolation) |
| `pytest tests/unit/hcir/test_pure_hcir_graduation_gate.py` | **1/1 PASS** | 54.96s (NumPy 2.x/PyTorch ABI warning + multi-threaded `fork()` deprecation warning) |
| `pytest tests/unit/serving/ tests/unit/security/` | **600/600 PASS** | 199.75s (all tests bypass `lifespan` / pop `_state["cognitive_system"]`) |
| `cargo test --workspace` | **138/138 PASS** | 136 lib tests + 2 doc-tests across 13 crates (0 tests in PR #96 `adversarial_search.rs` & `graph_search.rs`) |
| `hbllm bench profile --steps 20 --warmup 5 --strict` | **FAIL (exit 1)** | E2E `32×32`: Wall p95 `17.21 ms`, CPU p95 `2.51 ms` (PASS); **Combined Decisional Cycle p95 `23.14 ms > 10.0 ms` (FAIL — Rust 500-node snapshotting took `18.20 ms`)** |
| Rule sizes, docs links, skills, `graphify` | **1 Drift** | `AGENTS.md` 20,297 B (`<24 KB`), `.agents/rules/*` OK, `0` broken `mkdocs.yml`/ADR links, 5/5 skills valid; `graphify-out/` stale (`7f0c7741` vs `3d74726d`) |

**Tracked Code Footprint:** `hbllm/` = 707 files / **224,561 LOC** (`hbllm/hcir/` = 339 files / 126,646 LOC; `hbllm/hcir/world/` = 40 files / 9,790 LOC; `hbllm/brain/` = 0 LOC; `hbllm/serving/` = 56 files / 19,196 LOC; `hbllm/memory/` = 30 files / 9,960 LOC); `experiments/` = 127 files / 33,535 LOC; `plugins/` = 280 files / 58,334 LOC; `tests/` = 401 files / 82,431 LOC; `rust/` = 31 `.rs` files / 12,338 LOC.

---

## 3. Closure Status of Prior Audit Findings (Nov 24 & Nov 29)

| Prior Finding | Status Now | Current State |
| :--- | :--- | :--- |
| Nov 24 C-1 (`__path__.append` shims) | **Fixed in core** | `0` shims in `hbllm/`; `hbllm/brain` retired. Still 6 `experiments.*` imports in `plugins/`; wheel now misses `language/profiles/*.json`. |
| Nov 24 C-2 (API serves legacy brain) | **Regressed at boot** | Routes migrated to Pure-HCIR, but `_boot_brain()` sets `_state["cognitive_system"]` globally, preempting per-tenant registry. |
| Nov 24 C-3 (Graduation gate red) | **Fixed** | Passes hermetically (`1/1`). |
| Nov 24 C-4 (Plugin RCE) | **Partially fixed** | `compiler-verification` sandboxed; `hbllm_terminal` (`rg --pre`), `git-workflow`, `lsp-bridge` still exploitable. |
| Nov 24 H-2 (`checkpoints/t4_reading` default) | **Fixed** | Defaults cleanly to `~/.hbllm/worlds/<world_id>`. |
| Nov 24 H-3 (Grounding `Δ = 0.0000`) | **Still open / worse** | `AutonomousEpistemicEngine` now passes `ctx=None` and discards results; `bridge.py` calls deleted theory methods. |
| Nov 29 HC-1 (`shell.exec` / `root_dir`) | **Fixed** | `shell.exec` removed, `root_dir` ignored, `SyscallAllowlist` tightened — but `Opcode.EXECUTE` bypasses `SandboxedExecutor` & `params["capability"]` confusion remains. |
| Nov 29 HC-2 (Verifier tenant holes) | **Mostly fixed** | `ADD`/`UPSERT`/`REMOVE` & `MODIFY` scope checks added; 5 narrower bypasses remain (`CALL skill_id`, `UNIFY`/`WAIT`, `SYSTEM` `UPSERT_EDGE`, `MODIFY_NODE` bytecode, untenanted workspace). |
| Nov 29 Gap Review P0 (SQLite threads / Helm) | **Partially fixed** | `CognitiveSystemRegistry` FIFO + Helm single-replica PVC fixed; live `_boot_brain()` override re-breaks SQLite threading & Helm misses `HBLLM_ENV=production`. |
| Nov 29 Gap Review P1 (Diagnostics / Fallback logs / CI strict) | **Still open** | `hbllm/cli/diagnostics.py:46` still writes to disk; raw utterances logged at INFO; `.github/workflows/ci.yml:128` omits `--strict`. |

---

## 4. Critical Gaps (P0 — Security, Isolation, Data Integrity & Boot)

### C-1. Live `_boot_brain()` Preempts `CognitiveSystemRegistry` Across All HTTP Routes
- **Evidence:** `hbllm/serving/api.py:296-308` creates one global `cog_sys` (`world_id="serving_default"`, `tenant_id=None`) on the main uvicorn thread and stores `_state["cognitive_system"] = cog_sys`. Every live handler checks `_state.get("cognitive_system")` *before* `cognitive_registry`: `_try_pure_hcir_chat` (`hbllm/serving/api.py:1557-1559`), `_run_on_tenant_system` (`hbllm/serving/routes/memory.py:114-116`), `_get_tenant_large_io_service` (`hbllm/serving/api.py:3270-3274`), and `_exec_tenant_capability` (`hbllm/serving/api.py:3405-3412`). `_shutdown_brain()` (`hbllm/serving/api.py:455-457`) also never calls `cog_sys.close()`.
- **Impact:** In real server boots, every tenant shares one workspace/graph, worker-thread writes hit `SQLiteEventStore` thread-affinity failures (`sqlite3.ProgrammingError`), and `_get_tenant_large_io_service` constructs a new `LargeIOService` and synchronously rehydrates `spans.db` on the asyncio event loop on **every `/v1/chat` turn**. Unit tests missed this because they pop `_state["cognitive_system"]` and skip FastAPI `lifespan`.

### C-2. `Opcode.EXECUTE` Completely Bypasses `CapabilitySandboxManager` & `SandboxedExecutor`
- **Evidence:** `hbllm/hcir/interpreter.py:219-260` calls `await services.capability_resolver.resolve(capability)` and `await executor.execute(exec_params)` directly instead of `services.capability_resolver.resolve_and_execute(...)` (`hbllm/hcir/kernel/capability_resolver.py:312-445`).
- **Impact:** All VM `EXECUTE` syscalls skip sandbox policy lookups, permission checks, subprocess isolation for `UNTRUSTED`/`VERIFIED` providers, timeouts, and cost accounting (reproduced live).

### C-3. `SandboxedExecutor` Escapes: Parent-Side `pickle` RCE, `os.open` Write Bypass & `fork()` Secret Leak
- **Evidence:** `hbllm/hcir/kernel/capability_sandboxing.py:328-539`:
  1. `parent_conn.recv()` (`L386`, `L399`) unpickles arbitrary objects returned by the untrusted child inside the unsandboxed parent process (parent RCE via `__reduce__`).
  2. `os.open(path, os.O_WRONLY | os.O_TRUNC)` emits audit event `("open", (path, None, flags))`; checking `"w" in str(mode)` (`L525-532`) evaluates `False` on `"None"`, routing writes through the read check and allowing truncation/writes under `read_roots` (including `hbllm/` source). `os.unlink`/`os.rename`/`os.chmod` are unhooked, and `startswith()` (`L529`, `L531`) omits trailing `os.sep`.
  3. POSIX `fork()` (`L328`) inherits full parent heap memory (grant tokens, `HBLLM_EVENT_CHAIN_KEY`, tenant graphs, open SQLite FDs) and triggers Python 3.12 multi-threaded `fork()` deadlock warnings.

### C-4. `SQLiteEventStore.verify_chain_integrity()` Empty-Hash Bypass & `hmac-v1` Downgrade
- **Evidence:** `hbllm/hcir/stores/sqlite_event_store.py:247-264` & `L655-666`: in `sha256-v0` mode, `legacy.startswith(stored) or expected.startswith(stored)` has no minimum length check — setting `content_hash = ''` and `previous_hash = ''` passes `verify_chain_integrity() == True` after tampering (reproduced live). `_initialize()` also trusts the DB's `chain_scheme` column (allowing silent downgrade from `hmac-v1` to `sha256-v0`), and defaults `self._chain_key = b""` if `HBLLM_EVENT_CHAIN_KEY` is unset on an `hmac-v1` DB.

### C-5. Five VM & `ScopeVerifier` Tenant/Governance Bypasses + `AgentCapabilityExecutor` Hijack
- **VM & Verifier (reproduced live):**
  - `CALL(skill_id=...)` (`hbllm/hcir/interpreter.py:691-696`) skips `_executable_nodes(ws)` tenant filtering and executes other tenants' skills directly.
  - `UNIFY` & `WAIT(pattern=...)` (`hbllm/hcir/interpreter.py:286, 445-470`; `hbllm/hcir/unification.py:469-510`) match across all tenants in shared graphs.
  - `UPSERT_EDGE` (`hbllm/hcir/kernel/verification.py:178-181, 317-347`) overwrites `SYSTEM` edges without a grant.
  - `MODIFY_NODE` (`hbllm/hcir/kernel/verification.py:468-496`) bypasses `stream_verifier`, allowing banned bytecode injection into existing `SkillNode`s.
  - Default untenanted `HCIRWorkspaceState()` makes every tx `privileged=True` (`hbllm/hcir/kernel/verification.py:107-116`).
- **`AgentCapabilityExecutor` cross-tenant hijack/delete:** `hbllm/hcir/capabilities/agent_capabilities.py:58-68` prefers caller `params["tenant_id"]`, grants `"default"` read/delegate/delete over all tenants' peers, and keys `_peers`/`_local_handlers` by unprefixed `agent_id`. `hbllm/serving/api.py:3406` & `hbllm/serving/cognitive_registry.py:235` unpack `**params` after `"tenant_id"`, letting callers overwrite `tenant_id`.

### C-6. Unprivileged Arbitrary Directory Deletion (Path Traversal) & Zip Slip in Studio Plugins API
- **Evidence:** `hbllm/serving/studio/plugins.py:56-103, 132-206`: `DELETE /api/plugins/uninstall` takes JSON `{"name": "..."}` with **no admin check** and **no path containment**, running `shutil.rmtree(self.plugins_dir / plugin_name)` — passing `"../../data/tenants"` or `"/app/data"` wipes arbitrary writable directories. `POST /api/plugins/install` uses unvalidated `urllib.request.urlopen` + `zf.extractall(target_dir)` (Zip Slip) with no RBAC.

### C-7. Edge-to-Bus Arbitrary Topic Injection Chained to Unsafe Plugins (RCE / File Read)
- **Evidence:** `/v1/synapse/ws` (`hbllm/serving/synapse_gateway.py:462-476`) lets any connected edge device publish to arbitrary internal bus topics (and `_handle_revocation_event` at `L281-300` ignores `tenant_id`, disconnecting other tenants' devices). Auto-loaded plugins reachable on that bus remain exploitable:
  - `plugins/hbllm_terminal/__init__.py:35`: allows `rg` and skips all `-*` args in `_validate_path_confinement` (`L97`) -> `rg --pre=/bin/sh` RCE and `grep --file=/etc/passwd` file read.
  - `plugins/git-workflow/git_workflow.py:29-119`: no `PermissionEngine`, no sandbox, no `--` separator (`--upload-pack` flag injection RCE), no process kill on timeout.
  - `plugins/lsp-bridge/lsp_bridge.py:226-333`: no `PermissionEngine`, no workspace path confinement, reads arbitrary source files on disk and spawns unsandboxed LSP servers.

### C-8. Unbounded CPU/RAM DoS & Event-Loop Blocking on `/v1/math/eval` and `/v1/large-io/*`
- **`math.eval` DoS:** `hbllm/hcir/capabilities/math_capabilities.py:444` exposes built-in `pow` in `_SAFE_MATH_FUNCS` bypassing the `ast.Pow` exponent guard (`pow(10, 100000000)` hangs/OOMs). Missing AST depth cap, uncaught `TypeError`/4300-digit `ValueError`/complex-JSON 500s, and unbounded `fuel` in `MathEvalRequest` (`hbllm/serving/api.py:175-181`).
- **`/v1/large-io/*` DoS & races:** `hbllm/serving/api.py:3282-3395` executes ingest, query, compile, and math discovery synchronously on the FastAPI event loop; accepts unvalidated Python ReDoS patterns (`enum_pattern`/`agg_pattern` in `hbllm/hcir/reasoning/operators/context_navigator.py:380`, `must_match` in `hbllm/hcir/planning/contract_registry.py:426`); permits unbounded `target_tokens_est` / `max_proofs`; double-materializes outputs (`api.py:3376-3377`); and races on unlocked `HierarchicalCorpusIndex` / PyO3 `&mut self` `NativeCrossSpanGraph` (`hbllm/hcir/memory/hierarchical_index.py:870-901`).

### C-9. Production Deployment Boot Crash (`docker-compose.prod.yml`) & Unhardened Helm Chart
- **Compose prod crash:** `docker-compose.prod.yml:26-33` sets `HBLLM_ENV=production` without `HBLLM_SECRET_KEY`, `HBLLM_CSRF_SECRET`, or `HBLLM_ADMIN_PASS`, triggering an unconditional `RuntimeError` at `hbllm/serving/api.py:516-528`.
- **Helm prod runs as `development` + UID mismatch:** `helm/hbllm/values-production.yaml:44-60` omits `HBLLM_ENV=production` and `helm/hbllm/templates/deployment.yaml:59` marks all `secretKeyRef`s `optional: true` (exposing `/docs`, disabling JWT `exp`, using ephemeral JWT secrets). Meanwhile `Dockerfile:66` creates system user `hbllm` (UID ~999) owning `/app`, while Helm enforces `runAsUser: 1000`, breaking `_boot_brain()`'s home-dir store.

### C-10. Rust SIMD Undefined Behavior, FFI Panics & `HBZ1` Span Data Corruption
- **x86_64 SIMD UB & data race:** `rust/compute_kernel/src/lib.rs:527-531, 813-942`: `dequantize_row_avx2` calls `_mm256_set1_epi8` without `#[target_feature(enable = "avx2,fma")]`; AVX-512 dispatch omits runtime `avx512dq`/`avx512vl` checks (and both `dequantize_row_*` functions discard SIMD registers and run scalar loops); `dequantize_4bit_simd`/`gemv_4bit_simd` (`L72-78`, `L175-182`) release the GIL over borrowed NumPy views.
- **FFI panics across 5 crates:**
  - `rust/simulation_engine/src/adversarial_search.rs:633, 1186`: `MAX_PLIES` scratch-buffer aliasing causes OOB panic when `max_depth >= 64`; unchecked `root_moves` & `height==0` panic (`L549-552`); `Duration::from_secs_f64` panics on `inf` (`L1371`); `vec![usize::MAX; max_cid + 1]` (`L249`) OOM-aborts on large `cid`.
  - `rust/semantic_search/src/lib.rs:161-172`: `batch_cosine_similarity` calls `.as_slice().unwrap()` (panics on non-contiguous NumPy views), skips `q.len() == n_cols` check, and runs Rayon holding the GIL.
  - `rust/compute_kernel/src/lib.rs:1046-1075`, `rust/data_tools/src/dedup.rs:57-81`, `rust/perception/src/lib.rs:69`: zero-dim / length-mismatch / zero-band panics and `Mutex::lock().unwrap()`.
- **`HBZ1` lossless corruption & trailing-span corruption:** `hbllm/hcir/stores/span_store.py:77-94` & `rust/semantic_search/src/span_ops.rs:151-181` treat any raw span starting with literal `b"HBZ1"` (`<256` B or incompressible) as compressed zlib, crashing reads (and decompress without size cap — zip bomb); `native_chunk_and_extract` hashes with BLAKE3 while `_digest_bytes` falls back to SHA-256 if `hbllm_hcir_graph` is absent. Re-ingesting a shorter `doc_id` (`span_store.py:807-1072`) never deletes trailing high-ordinal spans, corrupting `reconstruct_bytes()`.

### C-11. In-Place Mutation of Frozen `SkillNode`s & Chess-Specific Heuristics in Core (Invariants #1 & #7)
- **Invariant #1 breach:** `hbllm/hcir/planning/universal.py:908, 1015-1022, 1160-1167` mutates live graph `SkillNode`s via `object.__setattr__`, bypassing `frozen=True`, `TransactionManager`, digests, and event logs.
- **Invariant #7 breach + crash bug:** `hbllm/hcir/planning/adversarial_kinematics.py:446-453, 607-614, 1507-1563` and `rust/simulation_engine/src/adversarial_search.rs:21-30, 796-900` hardcode knight L-jumps, chess piece values (`9.20/5.15/3.35/3.15/200.0`), 8×8 slider cap `eff_ms = 7`, castling, pawn double-step, king shield, and endgame corner-mate gradients. Board encoding `bytes(int(x) + 8 ...)` (`adversarial_kinematics.py:1715`) crashes with `ValueError` on any generic 2-team game with class ID `>= 9`.

---

## 5. High-Severity Gaps (P1 — Reliability, Governance, Parity & Evidence)

### H-1. Reversed Middleware Stack Bypasses `HTTPRateLimitMiddleware` 100% + Remaining Edge IDORs
- **Evidence:** `hbllm/serving/api.py:1047-1072` registers middlewares in FIFO order, but Starlette executes LIFO — `HTTPRateLimitMiddleware` runs *before* `JWTAuthMiddleware`, sees `tenant_id=None` (`hbllm/serving/middleware/rate_limit.py:282-286`), and returns without limiting any request. `CORSMiddleware` and `RequestIDMiddleware` run inside `JWTAuthMiddleware`/`BodySizeLimitMiddleware` (401/413 lack CORS/`X-Request-ID`). `SecurityHeadersMiddleware`, `RBACMiddleware`, and `AuditMiddleware` are implemented but never mounted.
- **Remaining cross-tenant edge holes:** `POST /v1/feedback` (`hbllm/serving/routes/memory.py:384-444`) trusts body `tenant_id`; `_sync_dedup_cache` (`hbllm/serving/routes/memory.py:241-251`) hashes before tenant injection; `GET /studio/voice/config/{tenant_id}` (`hbllm/serving/studio/voice.py:97-114`), device/presence/handoff/XAI/timeline routes, and `hbllm/workspace/workspace_manager.py:441-483` lack tenant ownership checks; WebSockets skip JWT `exp` enforcement.

### H-2. `LargeIOService` Governance Bypass, `DenseVectorIndex` Crash, & Hidden Rust RAM Blowup
- **Verifier bypass:** `hbllm/serving/large_io_service.py:249-288, 436-457` passes `workspace=workspace` (`None`) instead of `workspace or self._workspace`, bypassing `TransactionManager`/`ConstitutionalVerifier` on ingest & compile. `discover_math_theories` commits to ephemeral `working_state` instead of `persistent`.
- **`AttributeError` crash:** `hbllm/serving/large_io_service.py:78-79` calls `self.hybrid_index.attach_dense_encoder(dense_encoder)` — a method that does not exist on `HybridSpanIndex`.
- **Not truly out-of-core (RAM leak):** Both `_PyTenantIndex` (`hbllm/hcir/stores/hybrid_span_index.py:109-197`) and Rust `TenantIndex` (`rust/semantic_search/src/hybrid_index.rs:25-210`) store full `text_raw`, `text_lower`, and `tf` maps for **every span in RAM** (hidden from Python `tracemalloc` when on Rust heap) and `remove_slot` never frees memory. `BodySizeLimitMiddleware` (`hbllm/serving/security.py:36-38`) also caps `/v1/large-io/ingest` at 5 MB and `/v1/chat*` at 1 MB, blocking `1M+`-token HTTP requests.

### H-3. Core Kernel Correctness: `fork()`, `demote()`, `compact()`, `execute(atomic=True)`, Shallow Immutability, & `sexpr.py`
- **`fork()` breaks `QUERY`:** `hbllm/hcir/workspace.py:557-564` swaps `forked._graph` without rebinding `forked._query_engine` -> every `Opcode.QUERY` inside `FORK` returns 0 matches (reproduced).
- **`demote()` destroys destination nodes:** `hbllm/hcir/workspace_tiers.py:769-814` omits `grant` on `source_ws` removal, triggering compensating `REMOVE_NODE` on `dest_ws` that deletes pre-existing nodes (reproduced). Same missing grant breaks `populate_meta_stats()` and `WebCapabilityExecutor._ingest_propositions()`.
- **Capability parameter confusion:** `hbllm/hcir/capabilities/tool_capabilities.py:55` dispatches on caller `params["capability"]`, letting `fs.read` execute `git.status` in-process under `SYSTEM` policy (reproduced).
- **Transaction edge cases:** `hbllm/hcir/stores/sqlite_event_store.py:468-482` leaves an uncommitted `DELETE` if `compact()` fails mid-insert; `index_edge`/`remove_edge_index` (`L626-630`) commit inside `batch()`; `hbllm/hcir/kernel/transaction_manager.py:338-341` leaves omitted `scope` as `"default"` and catches `Exception` (not `BaseException`/`CancelledError`), plus auto-generated node IDs produce empty undo ops (`L994-1006`).
- **VM `atomic=True`:** `hbllm/hcir/interpreter.py:1050-1089` returns `success=True` on rejected `ASSERT`/`RETRACT` and silently disables rollback once `committed_log` hits `maxlen=10_000`.
- **Shallow immutability:** `HCIREdge` lacks `frozen=True` (`hbllm/hcir/graph.py:117-132`), and nested `Scope`/`properties`/`tags` on `HCIRNode` remain mutable in-place (corrupting digests & indexes).
- **PR #95 `sexpr.py` bugs:** Unbounded recursion `RecursionError` at depth ~1500 (`hbllm/hcir/sexpr.py:475-501`), `\b`/`\f` round-trip failure (`L379-410` vs `L524`), `VisualConceptNode`/`AcousticConceptNode` sliced to `ConceptNode` (`L3081`), lone UTF-16 surrogates crash `semantic_digest()`.

### H-4. Broken Python/Rust Parity in `NativeGraphAdapter` & Unwired `NativeTransitionGraph`
- `rust/hcir_graph/src/lib.rs` lacks `remove_node`/`remove_edge` and `GraphState::with_delta_applied` (`rust/hcir_graph/src/graph.rs:149-161`) ignores removals. `hbllm/hcir/native_adapter.py:167-252, 1654-1795` returns/traverses deleted zombie nodes in `nodes_of_type`, `bfs_path`, `betweenness_centrality`, `subgraph_bfs`, and `canonical_hash`, AND computes **BLAKE3** in Rust vs **SHA-256** in Python.
- `NativeTransitionGraph` (PR #96) is imported in `hbllm/hcir/planning/synergies.py:25` and never instantiated anywhere in `hbllm/`. Persistent `NativeAdversarialSearcher` (`compute_rules_signature`, `rust/simulation_engine/src/adversarial_search.rs:112-135`) omits rule contents (stale TT reuse) and holds PyO3 `&mut self` across `py.allow_threads`.

### H-5. Mode B / Planner Persistence Never Reaches `persistent` Tier; SGE Disconnected; Language/Math Bugs
- **Ephemeral persistence & cross-tenant hydration:** `hbllm/hcir/planning/universal.py:622-628`, `hbllm/hcir/world/causal/theory.py:80-109`, and `hbllm/hcir/skills/skill_store.py:89-94` all commit to ephemeral `brain` rather than `persistent` (only `plugins/chess_adapter` manually copies 1 node to `persistent`), and `hydrate_from_workspace` scans all tiers with zero `tenant_id` filtering.
- **SGE & Fuzzy Grounding disconnected:** `hbllm/hcir/world/autonomous_epistemic_engine.py:375-393` calls `grounding_bridge.process_perception(ctx=None, ...)` and discards the return dict; `hbllm/hcir/world/grounding/bridge.py:847-855, 1291-1304` calls deleted `HCIRSymbolicWorldTheory` methods (`AttributeError`); `enable_grounding=True` adds `+24.58 ms` p50 on `widened_dev` for `Δ = 0.0000` outcome impact.
- **4-step unknown-instruction pipeline & Rule 1.9 regressions:** `hbllm/hcir/compiler.py:466-492` emits `QUERY(query_type="request_evidence")` (ignored by `sys_query`) and `WAIT`s on `working_state` while constructions commit to `brain` (always timing out after 5s). Hardcoded English verb/regex tables crept back into `hbllm/hcir/kernel/command_dispatcher.py:256-283, 445-540` and `hbllm/hcir/language/core/discourse.py:107-118`.
- **Non-executable math `SkillNode` & training bugs:** `hbllm/hcir/reasoning/operators/theory_discovery.py:114-145` emits raw string `"args": ["?arg0"]` instead of `SymTerm` dicts (crashes `term_from_dict`); axiom-dependent operators and proved theorems skip HCIR commit (`hbllm/hcir/reasoning/mathematical_corpus_bridge.py:257-317`). Out-of-core training (`hbllm/cli/train.py:434-473`, `hbllm/training/cognitive_trainer.py:164-383`, `hbllm/training/out_of_core_training.py:76-215`) leaks a second SQLite handle, discards T4 curriculum commits into an ephemeral workspace, skips `concept_extractor`, and misaligns `span_refs` on empty spans.
- **Global 1-worker planner bottleneck & write-only multi-agent intents:** `hbllm/hcir/planning/universal.py:90-122` serializes all tenants' VM calls through one module-global `ThreadPoolExecutor(max_workers=1)` (re-entrancy deadlock + SQLite thread hazard); `hbllm/hcir/planning/multi_agent.py:139-166, 460-506` publishes `peer_intent_*` nodes that `collect_peers` never reads.

### H-6. Wheel Packaging Gap, `bench profile --strict` Failure & Benchmark Regression
- **Missing wheel assets:** `pyproject.toml:143-144` omits `hbllm/hcir/language/profiles/*.json` (loaded at runtime by `hbllm/hcir/language/runtime.py:180-190`) and `hbllm/benchmarks/tasks/*.json`. `test_clean_wheel_extract_imports_and_fastapi_app_boot` (`tests/unit/architecture/test_m0_substrate_hygiene.py:183-274`) times out past 300s.
- **Latency regression & uncommitted evidence:** `hbllm bench profile --strict` fails at `HEAD` (`Graph Snapshotting (500 nodes) = 18.20 ms` in Rust -> Combined Cycle p95 `23.14 ms > 10.0 ms`). Latest committed `dev` runs (`reports/dev/dev_handcrafted_20261129_143021.json`) regressed to `0.9000` (`grid_nav = 0.65`, 7 deaths, `one_shot_imitation = 0.00`) and are omitted from `reports/dev/LEDGER.md`. Headline `widened_dev` (`9fbbf52e` / `0.9474`) and Large-IO (`1M+`/`500k+`) metrics in `README.md:94-129` have no committed JSON reports under `reports/`. `widened_dev` remains weak on `long_horizon` (`0.35`) and `stochastic_dynamics` (`0.45`, 20.8% deaths); `heldout` `partial_observability` shows `-27.4pp` negative cross-seed transfer (`80.0% -> 52.6%`).

---

## 6. Medium & Low Gaps (P2–P3 — Maintainability, Tooling, Coverage & Hygiene)

### Medium
1. **New God Objects & Unratcheted Debt:** While `world/` shrunk, new god files emerged outside ratchets: `hbllm/hcir/planning/universal.py` (3,769 LOC), `hbllm/drivers/cognitive_blackbox.py` (3,762 LOC), `hbllm/hcir/sexpr.py` (3,533 LOC), `hbllm/serving/api.py` (3,506 LOC), `hbllm/hcir/planning/adversarial_kinematics.py` (1,925 LOC), `hbllm/hcir/language/core/gateway.py` (1,921 LOC). Ratchets in `tests/unit/architecture/test_structural_debt_ratchet.py` and `tests/unit/architecture/test_homoiconic_invariants.py` only scan `world/` or a hardcoded 10-file producer list (missing metadata-only `SkillNode`s in `adapters/` and `_last_*` attributes in `planning/`).
2. **Dead/Orphan Code & Dual Stacks:** 21 zero-importer modules outside `hcir/` (4,583 LOC), 20/23 SNN modules (~5,800 LOC) unused in production, 3 unused Rust crates (`hbllm_confidence`, `hbllm_policy_eval`, `hbllm_network_utils`), dual memory stacks (`hbllm/memory` 9,960 LOC vs `TieredWorkspace`), dead `HBLLM_BUS_BACKEND=redis` config (`Dockerfile` doesn't install `redis` and `_boot_brain()` ignores it), and broken Studio routes expecting `_state["brain"]`.
3. **CI/CD & Tooling Blind Spots:** `.github/workflows/ci.yml:120-175` runs `bench profile` without `--strict`, tests only 2 of ~30 plugin suites, uses single Python 3.11 / Ubuntu without a lockfile, skips Rust builds in `integration`, only checks `2/13` Rust crates in `tests/unit/architecture/test_rust_abi_version.py`, and disables 12 MyPy error codes globally. `.github/workflows/deploy.yml:6` triggers on `main` while the default branch is `master`.
4. **Concurrency, Lifecycle & Correctness Edge Cases:**
   - `hbllm/hcir/planning/output_compiler.py:817-950`: same-wave sibling contradictions missed; resumed units excluded from contract/contradiction checks; DPO `rejected` truncated at 8,192 chars while `chosen` is untruncated.
   - `hbllm/hcir/validation.py:366-395` (`GraphValidator._check_dependency_cycles`): misses real 2-node cycles when a node has a sibling edge (reproduced).
   - `hbllm/hcir/kernel/transaction_manager.py:305-306` (`_event_queue`) & `hbllm/hcir/kernel/event_bus.py:143-278`: unlocked event queue drain, `wait_for` missing `call_soon_threadsafe`.
   - `hbllm/hcir/world/autonomous_epistemic_engine.py:301-315`: `assimilate_feedback` checks raw `is_success`/`is_failure` instead of `eff_success`/`eff_failure`.
   - `hbllm/hcir/world/option_discovery.py:51-68` still yields unbound `$r0`; `hbllm/hcir/skills/library_learner.py:572-582` mixes tenants in `sleep_consolidation`.
   - `hbllm/serving/api.py:1574-1586, 2710-3158`: fallback reasons unclassified, raw utterances logged at `INFO`, streaming bus subscriptions leak; `hbllm/cli/diagnostics.py:46` & `kernel status` fail on read-only `$HOME`.
   - `plugins/hbllm_telegram/__init__.py:51-82`: unauthenticated public bot; 3 `babyai_adapter` files import missing `hbllm.experiment.statistics`; `CompilerUnitVerifier` self-grants sandbox permissions.
   - **Language & Math Evaluation Rigor:** `benchmarks/suites/language_heldout.yaml` has only 24 English-only cases (`0` Sinhala/Tamil/fuzzy/unknown) graded via loose substring checks; math discovery has only 2 toy unit tests; `ContextNavigatorOperator` in default registry is never bound via `bind_substrates()`.
   - **Horizontal Scale Architecture Gap:** Single-writer local SQLite forces `replicaCount: 1` + `Recreate` downtime deploys in Helm despite Postgres/Redis being provisioned in compose/Helm.

### Low
- **Documentation & Graph Drift:** `AGENTS.md` §2/§7 and `README.md:24, 202` still describe the deleted 5-stage `CorticalPipeline`, 11-faculty roster, and `148 files / 17 subpackages` in `world/` (actual: `40 files / 3 subpackages`). `SECURITY.md` references retired `BrainState`/`WorkspaceNode`. `graphify-out/` is 2 commits behind `HEAD` (`7f0c7741` vs `3d74726d`).
- **Minor Code Hygiene:** `en-core-web-sm` breaks `pip-audit`; `torch 2.2.2` + `numpy 2.3.5` ABI mismatch warning on every test; `AdaptiveDispatcher` (`hbllm/native/registry.py:49-98`) always returns `False` for 9/13 crates; `CircuitBreaker` in `rust/network_utils` never increments `half_open_calls`; `_load_cached_constructions_spec` returns a mutable cached dict; `_synth_html` lacks `html.escape`; `.pre-commit-config.yaml` uses `check-yaml --unsafe`.

---

## 7. Confirmed Strengths (Preserve These)

- **Zero LLM Imports in `hbllm/hcir/**` & Clean Layering:** `0` LLM/plugin imports in core; `hbllm/brain/` and `__path__.append` shims cleanly eliminated (`MAX_PATH_APPEND_SHIMS = 0`); `FuzzyAssertion` keeps `semantic_degree` strictly orthogonal to epistemic `posterior_belief`.
- **Strong Kernel Foundations:** `CommitAuthorityRegistry` opaque tokens, `SyscallAllowlist(strict=True)`, `shell.exec` removal, SSRF redirect/IP-pinning in `web_capabilities.py`, canonical `.hcir` ↔ `.yaml` seed parity (0 mismatches), HMAC-SHA256 federation signing, and `SQLiteEventStore` batch rollback + open-time chain check.
- **Fast Core Execution & Native Sync:** `13/13` Rust crates unified on `pyo3 = 0.25` with zero `unsafe` in 12/13 crates, `32×32` E2E `CPU p95 = 2.51 ms`, and `ruff`/`mkdocs`/ADR links 100% clean.
- **Solid Governance & Protocol Discipline:** Sealed Held-Out v2 anti-tamper `eval-*` tag protocol, per-tenant FIFO executor design in `CognitiveSystemRegistry`, and Tier-2 `subprocess_sandbox.py` (`RLIMIT_*`, `killpg`, stripped secrets, `unshare`/`sandbox-exec`).

---

## 8. Prioritized Improvement Roadmap

### P0 — Stop-Ship Security, Multi-Tenancy & Data-Integrity Fixes (Do Immediately)
1. **Remove `_state["cognitive_system"]` override from `_boot_brain()`** (`hbllm/serving/api.py:296-308`), route all live HTTP endpoints through `CognitiveSystemRegistry` FIFO executors, add a `lifespan` integration test verifying multi-tenant isolation + SQLite persistence, and fix middleware LIFO ordering (`hbllm/serving/api.py:1047-1072`) so `JWTAuthMiddleware` runs *before* `HTTPRateLimitMiddleware` and `CORSMiddleware`/`RequestIDMiddleware` wrap the outside.
2. **Close VM, Sandbox & Event-Store Exploits:**
   - Route `sys_execute()` through `capability_resolver.resolve_and_execute()` (`hbllm/hcir/interpreter.py:236`).
   - Replace `pickle` IPC in `SandboxedExecutor` with JSON/msgpack, fix `os.open()` audit hook (`args[2]` flags + `os.sep` suffix) and switch from `fork` to `spawn` for untrusted code (`hbllm/hcir/kernel/capability_sandboxing.py`).
   - Reject `< 16`-char / empty hashes and fail closed on `chain_scheme` downgrade / missing HMAC key in `hbllm/hcir/stores/sqlite_event_store.py:247-264, 655-666`.
   - Enforce tenant checks on `CALL(skill_id=...)`, `UNIFY`, `WAIT`, `AgentCapabilityExecutor`, `POST /v1/feedback`, `_sync_dedup_cache`, and Studio/device routes; validate `bytecode_stream` on `MODIFY_NODE`; gate `SYSTEM` `UPSERT_EDGE`; remove `params["capability"]` override in `ToolCapabilityExecutor`.
3. **Lock Down Studio Plugins & Edge Bus:** Require admin RBAC + strict basename validation + safe Zip extraction in `hbllm/serving/studio/plugins.py`; allowlist edge topics in `hbllm/serving/synapse_gateway.py`; remove `rg` / fix flag path-confinement in `hbllm_terminal`; route `git-workflow` and `lsp-bridge` through `PermissionEngine` + Tier-2 sandbox.
4. **Fix DoS, `HBZ1` Corruption & Prod Boot:** Bound `pow()`/`fuel`/AST depth in `math_capabilities.py`; move `/v1/large-io/*` onto `registry.run_on_tenant`, bound regex/tokens/proofs, and add a framing byte/column instead of raw `b"HBZ1"` prefix magic + delete trailing spans on doc re-ingest + cap decompression size; align `HBLLM_ENV=production`, secrets, and UID (`1000`) across `Dockerfile`, `docker-compose.prod.yml`, and `helm/hbllm/values-production.yaml`.

### P1 — Kernel Correctness, Rust Safety & Real Out-of-Core Guarantees
1. **Fix Rust UB, FFI Panics & Parity:** Add `#[target_feature]` / runtime AVX-512 checks and copy NumPy arrays before `py.allow_threads` in `compute_kernel`; bounds-check `max_depth < MAX_PLIES`, `root_moves`, `height/width > 0`, `cid`, `Duration`, and `as_slice()` across `simulation_engine`/`semantic_search`/`data_tools`/`perception`; implement true `remove_node`/`remove_edge` and unified BLAKE3 hashing in `rust/hcir_graph` + `NativeGraphAdapter`; diagnose the `18.20 ms` 500-node Rust snapshotting regression so `bench profile --strict` passes.
2. **Fix Core Kernel & Persistence Bugs:** Rebind `forked._query_engine` in `HCIRWorkspaceState.fork()`; pass `grant` on `source_ws` in `TieredWorkspace.demote()`; wrap `compact()` in rollback; freeze `HCIREdge` and nested node fields; stop `object.__setattr__` mutation of `SkillNode`s in `universal.py`; fix `sexpr.py` depth limit & escapes; route `LargeIOService` commits through `self._workspace` and implement `HybridSpanIndex.attach_dense_encoder()`.
3. **Make `HybridSpanIndex` & Planner Persistence Real:** Stop storing full `text_raw`/`text_lower` in `HybridSpanIndex` RAM (keep only postings + doc lengths in RAM, fetch raw text from `SQLiteSpanStore` on demand, and compact removed slots); persist planner/theory/skill state into `tiered_workspace.persistent` with tenant-scoped hydration; fix `OutOfCoreTrainingCorpus` double-DB leak & `span_refs` alignment; fix `compile_operator_skill_stream` `SymTerm` bytecode.
4. **Fix Packaging & CI Gates:** Include `hbllm/hcir/language/profiles/*.json` in `pyproject.toml`; fix the >300s hang in `test_clean_wheel_extract_imports_and_fastapi_app_boot`; add `--strict` to CI `bench profile`, expand `test_rust_abi_version.py` to all 13 crates, add a lockfile, run full plugin test suites, and fix `deploy.yml` branch (`master`).

### P2 — Architecture Debt, Domain Purity & Grounding/Evaluation Integrity
1. **Restore Invariants #7 & #9:** Move chess heuristics/piece values/castling from `adversarial_kinematics.py` & `adversarial_search.rs` into `plugins/chess_adapter` (or learnable priors) and fix `bytes(int(x)+8)` generic-game crash; move new English regex/verb dispatch tables from `command_dispatcher.py`/`discourse.py` into `seed/constructions_*.yaml`; finish 4-step unknown-instruction `QUERY`/`WAIT` wiring; make `hbllm diagnostics` use `memory_dir=None` by default.
2. **Break Up New God Objects & Prune Dead Code:** Decompose `planning/universal.py` (3.8K LOC), `cognitive_blackbox.py` (3.8K LOC), `sexpr.py` (3.5K LOC), and `serving/api.py` (3.5K LOC); expand structural-debt & homoiconic ratchets to all of `hbllm/hcir/**`; replace the global 1-worker `_EXECUTOR` in `universal.py`; retire or wire the 21 orphan modules, unused SNN modules, 3 unused Rust crates, and legacy `hbllm/memory/`.
3. **Decide SGE/Grounding's Fate & Re-Establish Truthful Benchmarks:** Either wire `CorticalGroundingBridge` properly into `UniversalSymbolicPlanner` (fixing `ctx=None` and deleted theory calls) and prove `Δ > 0` on appearance/scale-shifted closed-loop tasks, or default `enable_grounding=False`. Triage the `dev` regression (`0.9000` / `grid_nav=0.65` / `one_shot_imitation=0.00`), commit JSON reports for `widened_dev` and Large-IO, and run a fresh sealed `eval-*` Held-Out v2 milestone after P0/P1.
4. **Update Docs & Sync Graphify:** Rewrite `AGENTS.md` §2/§7, `README.md`, and `SECURITY.md` to reflect the post-PR #96 architecture (`UniversalSymbolicPlanner`, 40 files / 3 subpackages in `world/`), and run `graphify update .`.

### P3 — Capability & Production Scale
1. **Capability Gaps:** Target `widened_dev` `long_horizon` (`0.35`) and `stochastic_dynamics` (`0.45`), eliminate negative cross-seed transfer on `partial_observability` (`-27.4pp`), expand `language_heldout.yaml` to multilingual (`en`/`si`/`ta`) + fuzzy + unknown instructions, and add external baselines (e.g., Stockfish Elo) for chess/math discovery.
2. **Multi-Replica Production Persistence:** Implement a PostgreSQL-backed `EventStore` + `SpanStore` (or single-writer tenant-sharded routing) so Helm deployments can drop `replicaCount: 1` / `Recreate` downtime and actually utilize the Postgres/Redis infrastructure already declared in deployment manifests.
3. **Ratchet MyPy Strictness:** Re-enable the 12 disabled MyPy error codes module-by-module starting with `hbllm/hcir/kernel/` and `hbllm/serving/`.

