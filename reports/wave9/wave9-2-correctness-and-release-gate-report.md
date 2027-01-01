# HBLLM Wave 9.2 — Strict Gate Diagnosis & Correctness Audit Report

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `23276df63acc0051ea2876a599000e78290637b7`
- **Toolchain:** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)` (Homebrew `rustc 1.98.1` unused by Cargo builds), `Python 3.15.3` / `.venv` `3.12`
- **Host:** `x86_64`, `4` CPU cores, `8 GiB` RAM, macOS (APFS)
- **Production Readiness Decision:** **`NOT PRODUCTION-READY / M1–M5 NOT CLOSED`**

Status legend used below: `VERIFIED`, `IMPLEMENTED_NOT_VERIFIED`, `PARTIAL`, `BLOCKED_ENV`, `BLOCKED_EXTERNAL`, `NOT_APPLICABLE`.

---

## 1. CI Run #878 Strict Migration Release Gate Diagnosis

- **Hosted artifact inspection (`53146333387`, `strict-release-evidence`):** **`BLOCKED_ENV`** — `/usr/local/bin/gh` is unauthenticated locally (`You are not logged into any GitHub hosts`). The hosted `strict-release-evidence` archive could **not** be downloaded or read from this machine.
- **Exact local reproduction of `.github/workflows/ci.yml` `strict-release-gate`:** Executed `HBLLM_REQUIRE_FFMPEG_DECODER=1 cargo test --locked --workspace --no-default-features`, `hbllm_hcir_kernel --no-default-features --features failpoints`, all 6 `hbllm_node --no-default-features --features failpoints` targets, `scripts/generate_migration_current.py`, and `scripts/validate_migration_current.py --json --strict-release` against `REF_BASE=88842481e8c49f068f66d53cd32ee47e95a947ca`.
- **Test execution result:** **`VERIFIED`** — **`705` passed, `0` failed, `2` ignored** across **`178` result blocks** (including `HBLLM_REQUIRE_FFMPEG_DECODER=1` FFmpeg decoder checks and `g12_native_migration_check_binary_validates_completed_and_rejects_open_and_tampered`).

### Failing Predicates in Local Strict-Gate Reproduction

| # | Predicate / Error | Classification | Action Taken |
| :--- | :--- | :--- | :--- |
| 1–2 | `count_mismatch: true`, `unparseable_lines: 1`, `ignored_total: 1` (actual `2`) | **Real gate-parser defect** (`validate_migration_current.py:284`) — Rust `#[ignore = "<reason>"]` emits `... ignored, <reason>`, so `split()[0]` returned `"ignored,"` instead of `"ignored"`. | **FIXED** strictly for `"ignored,"` only (`ok,` / `FAILED,` remain rejected) with regression tests in `tests/unit/architecture/test_migration_scripts.py`. Post-fix: `unparseable_lines: 0`, `ignored_total: 2`, `count_mismatch: false`, `observation_count: 707`. |
| 3–5 | `entrypoint_closure_211.tsv` (`211`), `capability_closure_84.tsv` (`84`), `finding_register_current_99.tsv` (`72`) `missing_tests` | **Pre-existing evidence-granularity mismatch** — rows cite `<pkg>::<target>` strings instead of exact `<pkg>::<target>::<fn>` leaf test IDs required by `validate_migration_current.py`. | **PRESERVED RED** (exact leaf matching not weakened). |
| 6 | `finding_register_current_99.tsv`: `53` unresolved/open/blocked rows (`52` `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN`, `1` `BLOCKED_ENV`) | **Legitimate open migration blocker** | **PRESERVED RED**. |
| 7 | `inventory_current_2028.tsv`: `1,118` unresolved/open/blocked rows (`106` `OPEN_NEEDS_CLASSIFICATION`, `699` `TEMPORARY_PYTHON_RUNTIME_OPEN_M6`, `313` `TEMPORARY_PYTHON_PLUGIN_OPEN_M6`) | **Legitimate open M5/M6 blocker** | **PRESERVED RED**. |
| 8 | `test_port_current_3600.tsv`: `3,355` unresolved/open/blocked rows (`1,738` `OPEN_NEEDS_ROW_LEVEL_PORT`, `1,617` `OPEN_NEEDS_ROW_LEVEL_RUST_PORT`) | **Legitimate open test-port blocker** | **PRESERVED RED**. |
| 9 | Missing `--parity-report` artifact | **`BLOCKED_ENV`** (local repro did not download hosted `parity-report` artifact) | **PRESERVED RED**. |
| 10–11 | `retirement_approvals: 0/103` signed; `unsigned retirement_approvals_signed` | **Legitimate human-approval blocker (`M5-02`)** | **PRESERVED RED**. |

*(Note: Because `gh` is unauthenticated, hosted run `53146333387` may additionally contain parity-report or Linux-specific findings inside its archive; verify directly in GitHub Actions once authenticated.)*

---

## 2. iLQR Correctness Audit Findings & Fixes (`VERIFIED`)

Files: `rust/hcir_cognition/src/planning_continuous.rs`, `rust/hcir_cognition/src/lib.rs`, `rust/hcir_cognition/tests/planning_edge_cases_and_stability.rs`.

- **Zero iterations (`prob.iters == 0`):** Previously ran `prob.iters.max(1)` silently executing 1 iteration. **Fixed:** explicitly returns `Err(IlqrError::InvalidDimensions("iters must be > 0"))`.
- **Failed backward pass leaking `f64::INFINITY`:** Previously exited loop with `last_max_proj_step = f64::INFINITY` if every iteration failed backward pass before hitting `mu >= 1e4`. **Fixed:** tracks `had_valid_backward` and returns `Err(IlqrError::NumericalFailure { .. })` if `!had_valid_backward || !last_max_proj_step.is_finite() || !total_cost.is_finite()`.
- **Non-finite projected step / rollout state:** **Fixed:** guards `!step.is_finite()` (`NumericalFailure`) and verifies every `x_cand` entry is finite before accepting a line-search candidate.
- **Floating-point noise vs. quadratic convergence:** Replaced raw `c_cand < total_cost` with `total_cost - c_cand > 8.0 * f64::EPSILON * total_cost.abs().max(1.0)` (rejects 1–8 ULP rounding noise while preserving $O(\delta^2)$ progress near optimum).
- **Scale-aware convergence tolerance:** Uses `step_tol = 1e-6 * (1.0 + u_scale)` where `u_scale = max |u_tj|`. `Converged` is returned only when `!accepted && max_projected_step <= step_tol`; `LineSearchStalled` and `IterationBudgetExhausted` stay `converged: false`.
- **Legacy wrapper & callers:** `solve_ilqr` remains panic-free via `safe_clamp_control` (`0.5 * lo + 0.5 * hi` overflow-safe midpoint, `0.0` on `NaN`/`Inf`/`lo > hi`, row truncation). Only production caller `IterativeLQRPlanner::synthesize_vector` uses `solve_ilqr_checked`; remaining `solve_ilqr` callers are tests/benchmarks only.
- **New regression coverage:** zero iterations, already-optimal initial controls (`iterations_run == 1`), singular `f_u = [0.0]`, intermediate overflow (`NumericalFailure`), ill-conditioned 2D dynamics, constrained boundary optimum across scales (`1e-2` / `1e4`), line-search stall (`max_projected_step > 1e-6`), and exhausted iteration budget after genuine cost reduction.

---

## 3. Hand-Eye Temporal & Safety Audit (`PARTIAL` — `SIMULATED_TRANSPORT_HARDWARE_BLOCKED`)

Files: `rust/hcir_cognition/src/hand_eye.rs`, `rust/hcir_cognition/src/lib.rs`, `rust/hcir_cognition/tests/cognitive_cycle_and_hand_eye_integration.rs`.

| Invariant | Finding & Fix | Status |
| :--- | :--- | :--- |
| Emergency stop override | Checked first at top of `execute_cross_modal_cycle_timed` (as well as inside `execute_cross_modal_cycle`). | `VERIFIED` (sim) |
| Stale / future / low-confidence observations | Rejected before actuation (`timestamp_ms > now_ms`, age `> max_observation_age_ms`, `!finite` or `< min_confidence`). | `VERIFIED` (sim) |
| Clock rollback & timestamp overflow | Added `last_clock_ms` monotonic check (`clock_rollback_detected`) and `u64::MAX` sentinel rejection (`timestamp_overflow_or_sentinel`). | `VERIFIED` (sim) |
| Feedback-to-command identity binding | Previously unchecked. **Fixed:** rejects `fb.idempotency_key != cmd.idempotency_key` (`feedback_command_id_mismatch`), marks `unresolved_keys`, adds zero facts/penalties. | `VERIFIED` (sim) |
| Duplicate feedback rejection | Previously unchecked. **Fixed:** tracks `seen_feedback_keys` (`duplicate_feedback_rejected`), marks `unresolved_keys`, avoids double-applying effects/penalties. | `VERIFIED` (sim) |
| Lost ack / transport error & restart survival | Added `CrossModalCoordinatorState` + `export_state`/`restore_state` (preserving `executed_keys`, `unresolved_keys`, `unresolved_actions`, `seen_feedback_keys`, `last_clock_ms`) and `reconcile_unresolved_key(key, confirmed_failure)`. Unresolved keys fail closed (`unresolved_command_pending_reconciliation`) instead of silently skipping or blindly retrying. | `VERIFIED` (sim) |
| Physical sensorimotor / hardware validation | No physical mic/speaker/camera/sensor/actuator rig available locally. | `BLOCKED_ENV` |

---

## 4. SSRF Implementation Boundary Audit (`PARTIAL` — Policy Gate Only)

- **Rust production code (`rust/`):** **Zero** live outbound HTTP/TLS client exists (`server.rs` is an inbound HTTP server with shutdown self-wakeup; `main.rs` is local `health-probe` CLI). No new speculative live client was added.
- **Reusable Rust boundary added (`rust/hcir_node/src/network_core.rs`):** Added `AuthorizedConnectTarget::{socket_addr, tls_server_name, host_header}`, `PinnedOutboundTransport` trait (requiring `&AuthorizedConnectTarget` — never a raw URL — and documenting zero secondary DNS lookups, SNI/Host preservation, streaming response-size ceilings, and redirect return), and `execute_pinned_request` loop enforcing hop-by-hop re-authorization, downgrade blocking, loop detection, hop limit, and payload size. Tested with injected mock transport and mock DNS resolver in `federation_and_ssrf_security.rs` (`VERIFIED` as policy/interface boundary; live TLS/HTTP transport integration remains `IMPLEMENTED_NOT_VERIFIED` / pending).
- **Legacy Python outbound HTTP clients found in `hbllm/` (`PARTIAL` — not routed through Rust `OutboundHttpPolicy`):** See [python-ssrf-migration-plan.md](python-ssrf-migration-plan.md) for the full risk-ranked inventory and phased migration plan:
  - `hbllm/actions/browser_node.py` (`requests.post`, `requests.get`)
  - `hbllm/perception/audio_in_node.py` (`httpx.AsyncClient`)
  - `hbllm/perception/providers/moonshine_speech_provider.py` (`httpx.AsyncClient`)
  - `hbllm/persistence/backup.py` (`httpx.Client` for S3-compatible PUT)
  - `hbllm/serving/notifications.py` (`httpx.AsyncClient`)

---

## 5. Verification Commands & Exact Outcomes

| Command / Gate | Result |
| :--- | :--- |
| `rustup run stable cargo fmt --all -- --check` | `VERIFIED` — PASS |
| `rustup run stable cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` | `VERIFIED` — PASS (`0` warnings/errors) |
| `rustup run stable cargo build --locked --workspace --no-default-features` | `VERIFIED` — PASS (includes standalone `hbllm-node`) |
| `HBLLM_REQUIRE_FFMPEG_DECODER=1 rustup run stable cargo test --locked --workspace --no-default-features` | `VERIFIED` — `142` blocks, `562` passed, `0` failed, `2` ignored |
| `rustup run stable cargo test --locked -p hbllm_hcir_kernel --no-default-features --features failpoints` (incl. G12 `kernel_storage_authority_gaps`) | `VERIFIED` — `30` blocks, `124` passed, `0` failed, `0` ignored |
| `rustup run stable cargo test --locked -p hbllm_node --no-default-features --features failpoints` (6 acceptance/failpoint targets) | `VERIFIED` — `6` blocks, `19` passed, `0` failed, `0` ignored |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_migration_scripts.py -q` | `VERIFIED` — `12` passed, `1` torch NumPy warning |
| `python3 scripts/validate_migration_current.py --json --strict-release ...` (post-fix against `/tmp/wave92_out/outcomes.log`) | Expected **FAIL** (`9` remaining legitimate/pre-existing errors; `unparseable_lines: 0`, `ignored_total: 2`, `count_mismatch: false`, `observation_count: 707`) |
| `.githooks/pre-commit` (`cargo fmt --check`, default-feature `cargo check --workspace`, `cargo clippy --workspace -- -D warnings`) | Verified at commit time (see final response) |
| Standalone OCI image build/smoke (`M5-04`) | `BLOCKED_ENV` (`docker`, `podman`, `colima`, `orb` absent locally) |
| Hosted CI #878 artifact (`53146333387`) | `BLOCKED_ENV` (`gh` unauthenticated) |

---

## 6. M1–M5 Migration Ledger Status (`reports/m1-m5-finalization/python-rust-coverage.tsv`)

Unchanged (zero promotions without complete parity/external evidence):
`RUST_PARITY_VERIFIED=57`, `RUST_IMPLEMENTED_NOT_VERIFIED=20`, `RUST_PARTIAL=326`, `PYTHON_ONLY=199`, `DEPRECATED=18`, `EXTERNAL_DEPENDENCY=5`, `NOT_APPLICABLE=74` (`699` total rows).

---

## 7. Remaining Blockers & Production-Readiness Decision

1. **Hosted CI artifact & Linux verification (`BLOCKED_ENV`):** Authenticate `gh` and inspect CI #878 (`53146333387`) + new Wave 9.2 CI run (Owner: maintainer / CI).
2. **Evidence-granularity mismatch (`PARTIAL`):** `entrypoint_closure_211.tsv` (`211`), `capability_closure_84.tsv` (`84`), and `finding_register_current_99.tsv` (`72`) cite `<pkg>::<target>` instead of exact leaf test IDs (Owner: migration engineering).
3. **Open migration/test-port rows (`PARTIAL`):** `53` finding rows, `1,118` inventory rows (incl. M6 Python runtime/plugins), `3,355` test-port rows (Owner: migration engineering).
4. **Owner-signed retired routes (`M5-02`, `BLOCKED_EXTERNAL`):** `0/103` signed (`+28` aliases) (Owner: human route owners).
5. **Standalone OCI (`M5-04`, `BLOCKED_ENV` locally):** Verify in Docker-capable CI runner (Owner: CI / infra).
6. **Asymmetric Ed25519 signing (`BLOCKED_EXTERNAL`):** Pending ADR 0012 (`ed25519-dalek` dependency approval) (Owner: architecture/security).
7. **Live outbound HTTP/TLS SSRF transport & Python clients (`PARTIAL`):** Wire `PinnedOutboundTransport` when Rust adds outbound HTTP; audit legacy Python `httpx`/`requests` clients in `hbllm/` (Owner: runtime/security).
8. **OS-level command sandboxing (`PARTIAL`):** `CommandSandboxPolicy` does not replace `seccomp`/namespaces/`seatbelt`/rlimits (Owner: runtime/security).
9. **Hardware, media datasets & WAN WebRTC (`BLOCKED_ENV` / `BLOCKED_EXTERNAL`):** Physical rigs, real-world audio/vision/video datasets, and live ICE/TURN servers (`501 unavailable_provider`) (Owner: QA/hardware).

**Decision:** **`NOT PRODUCTION-READY / M1–M5 NOT CLOSED`**. Do not start M6 or merge to `master`.
