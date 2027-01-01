# HBLLM Wave 8 Stabilization Baseline

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Actual HEAD:** `caa1f428494a14f20a1eafca6414bb0d05be3a0e` (one rename-only commit past the `98f27d78b5dd915e3483b569774dcf42f9a0f2c0` cited in the assignment prompt; matches `origin/feat/rust-hcir-migration`)
- **Toolchain:** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)`
- **Host Hardware:** `x86_64`, `4` CPU cores, `8 GiB` RAM (macOS)
- **Container Runtimes:** `docker`, `podman`, `colima`, `orb` — all **missing** (`M5-04` `BLOCKED_ENV`)
- **GitHub CLI / Hosted CI:** `gh` installed at `/usr/local/bin/gh`, **unauthenticated** (`NO_GH_AUTH`). CI runs `53123054583`, `53120005679`, and `53109782318` could **not** be queried from this session (`BLOCKED_ENV` — no results fabricated).

## Commits Since `a41a562d3c788f7625ed205962c4934c617b7125`

| SHA | Summary |
| :--- | :--- |
| `088e216b` | `feat(rust-wave4)`: SkillInstaller, Chinese Postman, reasoning/language cores, action ports & hybrid span parity |
| `466905f5` | `feat(rust-wave5)`: declarative adposition synonyms, grounding primitives & planning suite |
| `a7e03afc` | `feat(rust-wave6)`: circuit breaker, discovery registry, provider/sandbox ports & drop unused Cargo deps |
| `827216c9` | `feat(rust-wave7)`: deduplicate Waves 1-6, wire live profiles/faculties/network & port TAMP/RLS/federation security |
| `98f27d78` | `feat(rust-wave7b)`: complete BilevelTAMP, Riccati iLQR/SE3, multi-action MPC & EventBus mailbox dispatch |
| `caa1f428` | `refactor(rust)`: remove `w1`–`w7` wave prefixes/suffixes from 19 Rust files, test fns, and ledger refs |

## Diff Scope (`a41a562d..HEAD`)
- `51` files changed (`+6,847 / -223`), zero new Cargo dependencies (`-19` lines in `Cargo.lock`), zero `unsafe`, zero Python/PyO3 runtime deps in `--no-default-features` crates.

## Coverage Snapshot at Baseline (`reports/m1-m5-finalization/python-rust-coverage.tsv`, `699` rows)
- `RUST_PARITY_VERIFIED`: `57`
- `RUST_IMPLEMENTED_NOT_VERIFIED`: `20`
- `RUST_PARTIAL`: `326`
- `PYTHON_ONLY`: `199`
- `DEPRECATED`: `18`
- `EXTERNAL_DEPENDENCY`: `5`
- `NOT_APPLICABLE`: `74`

## Known Baseline Blockers & Unverified Items
1. Hosted CI runs `53123054583`, `53120005679`, `53109782318` unqueried (`gh` unauthenticated).
2. `M5-04` Docker OCI build & Python-free runtime smoke (`docker`/`podman`/`colima`/`orb` missing).
3. `103/103` `RETIRED_NON_CORE_410` owner approvals (`+28` aliases) pending human sign-off.
4. Asymmetric Ed25519 federation signing requires ADR 0012 crate approval (`ed25519-dalek` absent from `Cargo.lock` & cache).
5. OS-level command sandboxing (`seccomp`/`namespaces`/`seatbelt`) separate from `CommandSandboxPolicy`.
6. Physical microphone/speaker/camera/sensor/actuator rigs, real-world recorded media datasets, and live WAN ICE/TURN WebRTC servers unavailable locally.
