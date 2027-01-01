# HBLLM Wave 9 — Cognitive Runtime Integration, Safety Validation & M1–M5 Closure Report

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `2086b5ab9987ca8f73d9934f5c1df4f8152135dd`
- **Toolchain:** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)`
- **Host:** `x86_64`, `4` CPU cores, `8 GiB` RAM, macOS (APFS)
- **Production Readiness Decision:** **`NOT PRODUCTION-READY / M1–M5 NOT CLOSED`** (all targeted Wave 9 integration and safety validations pass locally; external blockers remain open — see §5). See also [wave9-2-correctness-and-release-gate-report.md](wave9-2-correctness-and-release-gate-report.md) for the Wave 9.2 strict-gate diagnosis, iLQR zero-iter/noise-floor/overflow fixes, hand-eye state/binding/clock-rollback hardening, and `PinnedOutboundTransport` boundary contract.

---

## 1. Wave 9 Priorities Addressed (A–F)

| Item | Priority | Files Changed | Resolution |
| :--- | :--- | :--- | :--- |
| **A** | Single-runtime cognitive-cycle integration | `rust/hcir_cognition/tests/cognitive_cycle_and_hand_eye_integration.rs` | Added `full_single_runtime_multimodal_pipeline_temporal_gates_and_learned_restart_recovery` exercising real vision + audio + sensor + planning + 5-stage `CorticalPipeline` through one durable `IntegratedRuntime` turn. Proves missing `state.write` fails closed with `CorticalVerificationDenied(Denied)` without poisoning the idempotency key, authorized execution succeeds (`vision_tracked_objects=1`, `sensor_delta=Some(2.0)`, `cortical_approved=Some(true)`, `cortical_proposed_ops>=1`), and dropping/reopening `ws.snap` replays the exact `integrated_digest`. |
| **B** | Deeper hand-eye temporal alignment & recovery | `rust/hcir_cognition/src/hand_eye.rs`, `rust/hcir_cognition/src/lib.rs`, `rust/hcir_cognition/tests/cognitive_cycle_and_hand_eye_integration.rs` | Added `TemporalAlignmentPolicy`, `TemporalCycleReport`, `execute_cross_modal_cycle_timed`, and `export_failure_penalties` / `restore_failure_penalties`. Rejects stale, future, and low-confidence observations before actuation; rejects pre-command and excessively delayed feedback before dispatch; proves lost acknowledgement blocks subsequent blind resend on the same coordinator; proves actuator jam learns failure penalty, replans onto `slow_safe`, and restored penalties after restart pick `slow_safe` first. Explicitly labeled `SIMULATED_TRANSPORT_HARDWARE_BLOCKED`. |
| **C** | Available SSRF & connection-boundary policy gate | `rust/hcir_node/src/network_core.rs`, `rust/hcir_node/src/server.rs`, `rust/hcir_node/tests/federation_and_ssrf_security.rs` | Added `DnsResolverFn`, `AuthorizedConnectTarget`, `resolve_and_authorize_connect` (fails closed if any DNS answer is restricted, returning an IP-pinned target), `follow_and_authorize_redirects` (hop-by-hop re-resolution, rejects rebinding, loops, hop overflow, `https -> http` downgrade), and `NodeServerState::authorize_outbound_connect`. Hardened authority port parsing to reject `:0`, out-of-range/non-numeric ports, extra colons, and malformed bracketed IPv6 instead of silently defaulting to `443`/`80`. **Status:** available policy/authorization gate verified with injected mock DNS resolvers — **not** yet wired to a live outbound HTTP/TLS client transport (see §4). |
| **D** | Explicit iLQR invalid-input & convergence contract | `rust/hcir_cognition/src/planning_continuous.rs`, `rust/hcir_cognition/src/lib.rs`, `rust/hcir_cognition/tests/planning_edge_cases_and_stability.rs` | Added `IlqrError` (`InvalidDimensions`, `InvalidBounds`, `NonPositiveControlCost`, `NonFiniteInput`, `NumericalFailure`), `IlqrTerminationReason` (`Converged`, `LineSearchStalled`, `IterationBudgetExhausted`), `IlqrSolution` (with `max_projected_step`, `termination_reason`, and strict `converged`), and `solve_ilqr_checked`. Removed optimistic `converged || total_cost <= initial_cost`, switched line-search acceptance to strict finite `c_cand < total_cost` (so $O(\delta^2)$ quadratic convergence is not prematurely cut off while zero-progress stalls report `LineSearchStalled`), checked `k_t`/`big_k_t` finiteness, and made legacy `solve_ilqr` panic-free on inverted/`NaN`/`Inf`/extreme/empty bounds and mismatched lengths via `safe_clamp_control` (`0.5 * lo + 0.5 * hi` overflow-safe midpoint, `0.0` on malformed bounds). |
| **E** | Federation asymmetric auth honesty | No crypto claim changed | `EnvelopeMacCipher` remains explicitly labeled **symmetric keyed BLAKE3 MAC** (not public-key signing). Ed25519 remains gated on ADR 0012 (`docs/adr/0012-federation-ed25519-cryptography.md`). |
| **F** | Migration closure honesty | `reports/m1-m5-finalization/python-rust-coverage.tsv` unchanged | Zero premature promotions; coverage counts remain `RUST_PARITY_VERIFIED=57`, `RUST_IMPLEMENTED_NOT_VERIFIED=20`, `RUST_PARTIAL=326`, `PYTHON_ONLY=199`, `DEPRECATED=18`, `EXTERNAL_DEPENDENCY=5`, `NOT_APPLICABLE=74`. |

---

## 2. Subtle Bugs Caught During Wave 9 Verification

1. **Test caught lost-ack retry interaction (`hand_eye.rs`):** Reusing the same `CrossModalLoopCoordinator` immediately after `lost_ack_pending_reconciliation` correctly refused to re-dispatch `fast_risky` because `executed_keys` retained the unreconciled key. Test updated to assert that exact retry-blocking safety property on the first coordinator and run the actuator-jam penalty/replan/restart scenario on a fresh `coord_jam`.
2. **Invalid/zero port silent fallback (`network_core.rs`):** `resolve_and_authorize_connect` initially used `parse::<u16>().ok().unwrap_or(default_port)`, which could mask `:0`, `:99999`, `:abc`, or malformed IPv6 authorities as port `443`/`80`. Tightened to fail closed with explicit `Err(...)`.
3. **Follow-up Issue A — Optimistic iLQR convergence (`planning_continuous.rs`):** `solve_ilqr_checked` previously set `converged = true` on `!accepted` and returned `converged || total_cost <= initial_cost`. Fixed by adding `IlqrTerminationReason` + `max_projected_step`, checking `k_t`/`big_k_t` finiteness, and reporting `Converged` only when `!accepted` with `max_projected_step <= 1e-6` (`LineSearchStalled` otherwise; `IterationBudgetExhausted` if `prob.iters` expires while still improving). Also changed line-search acceptance from `total_cost - 1e-9` to strict finite `c_cand < total_cost` after tests showed quadratic $O(\delta^2)$ cost drops near optimum (`~3.8e-12` at $\delta = 1.23 \times 10^{-6}$) prematurely triggered `LineSearchStalled`.
4. **Follow-up Issue B — Legacy `solve_ilqr` panic on malformed bounds (`planning_continuous.rs`):** Replaced direct `v.clamp(lo, hi)` in the fallback path with `safe_clamp_control` (returns `0.0` on `NaN`/`Inf`/inverted bounds, overflow-safe midpoint `0.5 * lo + 0.5 * hi` on valid bounds, safe row/bound truncation).
5. **Follow-up Issue C — SSRF framing accuracy (`network_core.rs`, `server.rs`):** Clarified doc comments and §4 so `resolve_and_authorize_connect` / `authorize_outbound_connect` are described strictly as **available policy/authorization gates**, not completed end-to-end live HTTP/TLS client SSRF enforcement.

---

## 3. Exact Verification Commands & Results

```bash
rustup run stable cargo fmt --all -- --check
rustup run stable cargo clippy --locked --no-default-features -p hbllm_node -p hbllm_hcir_cognition --all-targets -- -D warnings
rustup run stable cargo test --locked --no-default-features -p hbllm_hcir_cognition \
  --test cognitive_cycle_and_hand_eye_integration \
  --test planning_edge_cases_and_stability \
  --test tamp_and_dynamics_parity
rustup run stable cargo test --locked --no-default-features -p hbllm_node \
  --test federation_and_ssrf_security \
  --test network_providers_and_sandbox_parity
```

| Suite | Result |
| :--- | :--- |
| `cargo fmt --all -- --check` | PASS |
| `cargo clippy --locked --no-default-features -p hbllm_node -p hbllm_hcir_cognition --all-targets -- -D warnings` | PASS (`0` warnings/errors) |
| `cognitive_cycle_and_hand_eye_integration` | `3/3` PASS (`0.42s`) |
| `planning_edge_cases_and_stability` | `4/4` PASS (`0.01s`) |
| `tamp_and_dynamics_parity` | `4/4` PASS (`0.03s`) |
| `federation_and_ssrf_security` | `2/2` PASS (`0.08s`) |
| `network_providers_and_sandbox_parity` | `4/4` PASS (`0.04s`) |
| **Wave 9 Targeted Total** | **`17/17` passed, `0` failed** |

Follow-up Issues A–C re-verification: `planning_edge_cases_and_stability` (`4/4` PASS, `0.01s`) and `tamp_and_dynamics_parity` (`4/4` PASS, `0.06s`) re-run under `--no-default-features` covering `IterationBudgetExhausted`, `LineSearchStalled`, true `Converged` (`max_projected_step <= 1e-6`), and panic-free `solve_ilqr` fallbacks (inverted/`NaN`/`Inf`/extreme/empty bounds and mismatched row lengths); `hbllm_node` doc-comment-only edits checked by `.githooks/pre-commit` workspace `cargo check` and `cargo clippy --workspace -- -D warnings`.

Note: Wave 8 full workspace baseline (`683` passed, `0` failed, `2` ignored across `172` result blocks) was recorded at `2086b5ab`; Wave 9 scoped strictly to `hbllm_hcir_cognition` and `hbllm_node` plus `.githooks/pre-commit` workspace `cargo check` and `cargo clippy --workspace -- -D warnings`.

---

## 4. Architecture Notes (Outbound Connection Status — Policy Gate Only)
No live outbound HTTP/TLS client exists in `rust/` production code today (only `server.rs` shutdown self-wakeup and `main.rs` local `health-probe` CLI). Consequently, `resolve_and_authorize_connect`, `follow_and_authorize_redirects`, and `NodeServerState::authorize_outbound_connect` currently represent an **available SSRF authorization gate tested against injected mock DNS resolvers**, **not** completed end-to-end connection-boundary enforcement. Before claiming end-to-end SSRF enforcement, every actual outbound client path must be wired and tested to:
- Dial `SocketAddr::new(target.pinned_ip, target.port)` directly without performing a second uncontrolled DNS lookup.
- Preserve `target.host` for TLS certificate verification, SNI, and the HTTP `Host` header.
- Revalidate every redirect hop via `follow_and_authorize_redirects` / `resolve_and_authorize_connect` before connecting.
- Enforce response-size limits on the wire.

---

## 5. Remaining External Blockers (`BLOCKED_ENV`)
1. **Hosted CI (`53123054583`, `53120005679`, `53109782318`):** `gh` CLI is unauthenticated locally (`NO_GH_AUTH`).
2. **Standalone OCI (`M5-04`):** `docker`, `podman`, `colima`, and `orb` are unavailable locally.
3. **Owner-signed route approvals (`M5-02`):** `103` retired routes (`+28` aliases) pending human sign-off.
4. **Asymmetric Ed25519 federation signing:** Pending dependency approval per [ADR 0012](../../docs/adr/0012-federation-ed25519-cryptography.md).
5. **OS-level command sandboxing:** Policy checks (`CommandSandboxPolicy`) do not replace OS isolation (`seccomp`/namespaces/`seatbelt`/rlimits).
6. **Hardware & real-world datasets:** Physical audio/vision/sensor/actuator rigs, real-world media corpora, and WAN ICE/TURN WebRTC (`501 unavailable_provider`) remain unverified.
