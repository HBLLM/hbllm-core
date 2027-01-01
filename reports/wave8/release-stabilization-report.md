# HBLLM Wave 8 — Integration, Correctness & Release Stabilization Report

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `caa1f428494a14f20a1eafca6414bb0d05be3a0e` (one rename-only commit past `98f27d78b5dd915e3483b569774dcf42f9a0f2c0`)
- **Toolchain:** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)`
- **Host:** `x86_64`, `4` CPU cores, `8 GiB` RAM, macOS (APFS)
- **Production Readiness Decision:** **`NOT PRODUCTION-READY / M1–M5 NOT CLOSED`** (local pure-Rust core passes all executed stability, security, parity, and failpoint gates; external blockers remain open — see §6).

---

## 1. Architecture Integration Diagram

```mermaid
flowchart LR
    Sens["Sensory Input (Text / Audio / Vision / Video / Sensor)"] --> Perc["Perception + SNN Ensembles (snn_core.rs, modalities.rs)"]
    Perc --> Graph["HCIR Mind Graph & Transaction Kernel (mind_graph.rs, hcir_kernel)"]
    Graph --> Reason["Beliefs / Reasoning / Language Profiles (language.rs, reasoning_ops.rs)"]
    Reason --> Plan["Planning & Control (STRIPS, STN, RRT*, TAMP, iLQR/SE3, MPC)"]
    Plan --> Gate["VM Verification & Auth Gate (CognitiveCycleContract, CrossModalLoopCoordinator)"]
    Gate --> Out["Bounded Output / EventBus (MessageClass, FederationMailbox)"]
    Out --> Fb["Feedback Observation & Error Delta"]
    Fb --> Learn["Learning & Consolidation (ExecutiveRuntime, DurableReceiptInbox)"]
    Learn --> Graph
```

`CognitiveCycleContract` wraps the single canonical `IntegratedRuntime` durable lifecycle (zero duplicate execution pipeline).

---

## 2. Defects Found & Fixed in Wave 8

| Phase | File | Defect | Resolution |
| :--- | :--- | :--- | :--- |
| Phase 2 | `rust/compute_kernel/src/snn_core.rs` | `IzhikevichNeuron::step` lacked NaN/Inf input guards, a lower hyperpolarization clamp on `v`, and overflow recovery on extreme `dt` pauses (`NaN`/`Inf` permanent poisoning). | Added finite input checks, `v_min = c - 100.0`, and non-finite reset recovery; verified in `snn_stability_and_bounds.rs`. |
| Phase 3 | `rust/hcir_cognition/src/planning_continuous.rs` | `ContinuousRRTStarPlanner::plan` returned `Some([(gx, gy)])` for zero-length paths inside obstacles and did not immediately reject obstacle-interior goals. `solve_ilqr` did not reject non-finite problem inputs. | Added immediate `point_free` rejection for goal/zero-length start and `all_finite` guard returning clamped finite controls in `solve_ilqr`. |
| Phase 3 | `rust/hcir_cognition/src/planning_alus.rs` | `SimpleTemporalNetwork::solve_windows` did not guard `nd.is_nan()` during Floyd-Warshall relaxation. | Added explicit `if nd.is_nan() { return None; }`. |
| Phase 5 | `rust/hcir_vm/src/executive.rs` | Global unbounded `EventBus::seen_event_ids` allowed cross-tenant/cross-principal event-ID pre-emption and unbounded memory growth; universal drop-oldest overflow could drop safety/command/state-transition/learning events. | Replaced with `(tenant_id, principal_id, topic, event_id)` bounded FIFO dedup (`DEFAULT_MAX_SEEN_EVENTS = 4096`) and added `MessageClass` + `PublishOutcome` + `publish_classified`. |
| Phase 5 | `rust/hcir_vm/src/executive.rs` | `Scheduler` `max_retries` semantics were undocumented and non-idempotent jobs returning `Err` (`UnknownOutcome`) could be retried. | Documented `max_retries` as maximum total attempts; added `enqueue_non_idempotent` + `held_unknown_ids` hold (preserving `ScheduledJob` backward compatibility). |
| Phase 5 | `rust/hcir_vm/src/executive.rs` | `ExecutiveRuntime::persist` used `.tmp.<pid>`, risking same-process concurrent writer collision and leaked temp files on error. | Added monotonic `AtomicU64` sequence (`.tmp.<pid>.<seq>`) and cleanup on write/rename failure. |
| Phase 7 | `rust/hcir_node/src/network_core.rs` | `OutboundHttpPolicy` lacked IPv6 ULA/link-local/IPv4-mapped IPv6, CGNAT (`100.64.0.0/10`), `172.16.0.0/12`, trailing-dot, obfuscated hex/octal/decimal IPv4, control-byte, redirect, and response-size checks. | Hardened URL parser with `std::net::IpAddr` checks plus `authorize_resolved_ip`, `authorize_redirect`, and `validate_response_size`. |

---

## 3. Verification Commands & Exact Results

| Command / Suite | Result |
| :--- | :--- |
| `cargo fmt --all -- --check` | PASS |
| `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` | PASS (`0` warnings/errors) |
| `cargo build --locked --workspace --no-default-features` | PASS |
| `cargo test --locked --workspace --no-default-features` + `hcir_kernel --features failpoints` | **`683` passed**, `0` failed, `2` ignored (`run_release_benchmarks`, `bench_2000_episode_snapshot_and_retrieval`) across `172` result blocks |
| `hbllm_compute`: `snn_stability_and_bounds`, `snn_parity`, `snn_ensembles_parity` | `2/2`, `5/5`, `2/2` PASS |
| `hbllm_hcir_vm`: `eventbus_scheduler_consolidation_security`, `vm_effects_and_executive` | `4/4`, `7/7` PASS |
| `hbllm_hcir_cognition`: `cognitive_cycle_and_hand_eye_integration`, `planning_edge_cases_and_stability` | `2/2`, `4/4` PASS |
| `hbllm_node`: `federation_and_ssrf_security`, `federation_security_parity`, `network_providers_and_sandbox_parity` | `2/2`, `3/3`, `4/4` PASS |
| `hbllm_node --features failpoints`: `collection_document_recovery_failpoints`, `delegation_reward_plugins_failpoints`, `dialogue_stream_failpoints`, `node_crash_recovery_failpoints` | `2/2`, `1/1`, `1/1`, `1/1` PASS |
| `hbllm_node`: `m4_pack05_conversational_parity`, `m5_production_runtime_and_security`, `replay_and_sleep_consolidation` | `2/2` (32/32 YAML cases incl. live Tamil `ta_2`), `2/2`, `3/3` PASS |

---

## 4. Release Benchmarks (`reports/wave8/benchmarks.json`, `--release --no-default-features`, `0.0%` failure rate)

| Workload | Samples | p50 | p95 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| `graph_lookup_ns` | 200 | `457 ns` | `654 ns` | `990 ns` |
| `snn_lif_100steps` | 200 | `3 µs` | `3 µs` | `18 µs` |
| `cortical_5stage_8x8` | 30 | `9 µs` | `10 µs` | `13 µs` |
| `language_profile_and_extract` | 200 | `11 µs` | `18 µs` | `64 µs` |
| `event_bus_10cmd_burst` | 200 | `17 µs` | `32 µs` | `85 µs` |
| `ilqr_riccati_2d_h12` | 50 | `233 µs` | `335 µs` | `532 µs` |
| `mpc_cem_mppi_h8_k64` | 30 | `354 µs` | `606 µs` | `611 µs` |
| `rrt_star_2d_obstacle` | 30 | `604 µs` | `777 µs` | `834 µs` |
| `durable_integrated_turn_apfs` | 10 | `416.6 ms` | `1,228.8 ms` | `1,228.8 ms` |

---

## 5. Coverage Ledger Summary (`reports/m1-m5-finalization/python-rust-coverage.tsv`, `699` rows)
Unchanged honest classifications (zero premature promotions): `RUST_PARITY_VERIFIED=57`, `RUST_IMPLEMENTED_NOT_VERIFIED=20`, `RUST_PARTIAL=326`, `PYTHON_ONLY=199`, `DEPRECATED=18`, `EXTERNAL_DEPENDENCY=5`, `NOT_APPLICABLE=74`.

---

## 6. Outstanding Blockers & External Dependencies (`BLOCKED_ENV`)
1. **Hosted CI runs `53123054583`, `53120005679`, `53109782318`:** `gh` CLI is unauthenticated locally (`NO_GH_AUTH`). Hosted Linux `ext4` CI and strict release gate must be verified from an authenticated environment.
2. **Standalone OCI (`M5-04`):** `docker`, `podman`, `colima`, and `orb` are all absent locally.
3. **Owner-signed route approvals (`M5-02`):** `103` retired routes (`+28` aliases) remain pending human owner sign-off.
4. **Asymmetric Ed25519 federation signing:** Proposed in [ADR 0012](../../docs/adr/0012-federation-ed25519-cryptography.md); pending dependency approval for `ed25519-dalek` (not present in `Cargo.lock` or local cache).
5. **OS-level command sandboxing:** Policy checks (`CommandSandboxPolicy`) do not replace `seccomp`/namespaces/`seatbelt`/rlimits.
6. **Hardware & real-world datasets:** Physical mic/speaker, camera, sensor, actuator rigs, licensed real-world media corpora, and live WAN ICE/TURN WebRTC servers (`501 unavailable_provider`) remain unverified.
