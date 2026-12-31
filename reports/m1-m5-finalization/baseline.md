# M1–M5 Finalization Baseline (`feat/rust-hcir-migration`)

- **Date:** 2026-12-31
- **Branch:** `feat/rust-hcir-migration`
- **Baseline HEAD (remote-matched):** `70a53241b535431d942d69c2007c98c6a86662a8` (`origin/feat/rust-hcir-migration`)
- **Latest Reviewed Code Commit:** `79176f58fc276fe6a57a35f7a107df16725a847f`
- **Previous Base Ancestors:** `15412427`, `1fe6e7fc`, `ce86aa87`, `895c3f9e`, `3dc5d6fe`, `914689e3`, `ad934605`, `ca802361`
- **Frozen Reference Baseline:** `HBLLM_Rust_Migration/` (`verify-files.sh` `32/32 OK`, unmodified)
- **Local Toolchains:** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0 (6b5fa4792 2026-12-16)`, `clippy 0.1.98`, `rustfmt 1.12.0-stable (4fe83d837d 2026-12-22)`, Python `3.12.16`

## 1. Existing Verification Baseline (at `79176f58` / `70a53241`)

| Gate | Status | Result | Validation Level |
| :--- | :--- | :--- | :--- |
| `HBLLM_Rust_Migration/verify-files.sh` | PASS | `32/32` checksums OK | Frozen baseline integrity |
| `cargo fmt --all -- --check` | PASS | exit `0` | Static check |
| `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` | PASS | `0` errors (15 crates) | Static check |
| `cargo clippy --locked --workspace -- -D warnings` | PASS | `0` errors | Static check |
| `cargo clippy --locked -p hbllm_hcir_kernel --no-default-features --features failpoints --all-targets -- -D warnings` | PASS | `0` errors | Static check |
| `cargo test --locked --workspace --no-default-features` | PASS | `480` unique ok (`raw=486`, `6` child footers excluded, `1` ignored `bench_2000`) | Unit + Integration tested (macOS APFS) |
| `cargo test --locked -p hbllm_hcir_kernel --no-default-features --features failpoints` | PASS | `124` unique ok (`raw=136`, `12` child footers excluded) | Failpoint tested (macOS APFS) |
| `cargo test --locked -p hbllm_node --no-default-features --features failpoints --test <6 suites>` | PASS | `19/19` ok | Failpoint tested (macOS APFS) |
| `scripts/compare_python_rust_parity.py --self-test` | PASS | `61/61` negative controls (`missed_cases=[]`) | Harness self-test |
| `scripts/compare_python_rust_parity.py --require-oracle` (prior sprint `ad934605` / `af965003`) | PASS (stale SHA) | Needs rerun on final SHA | Parity verified (prior SHA) |
| `scripts/verify_cu_coverage.py` | PASS | `2400/2400` rows, `0` errors | Ledger integrity |
| `hbllm-migration-check --json` | EXIT `1` (expected) | `0` mismatches, `0` missing proofs; unresolved strictly `inventory=1537`, `test-port=3600`, `architecture=1 [G11]` | Audit tracker |
| Python targeted (`hb071`, `hb095`, `test_migration_scripts`, `test_cu_integrated_runtime_acceptance`, `test_cu_{followup,q2,q3,reaudit}`) | PASS | `9+1+12+47+36 = 105/105` | Unit/integration tested |

## 2. Newly Discovered CI Root Cause (Phase 1)

`cargo tree --locked -i native-tls -p hbllm_node --no-default-features` revealed:

```text
native-tls v0.2.18
`-- ureq v3.3.0
    [build-dependencies]
    `-- ort-sys v2.0.0-rc.12
        `-- ort v2.0.0-rc.12
            `-- hbllm_perception_rs v0.1.0
                `-- hbllm_hcir_cognition v0.1.0
                    `-- hbllm_node v0.1.0
```

`rust/perception/Cargo.toml` declared `ort = { version = "2.0.0-rc.9", features = ["load-dynamic", "ndarray"] }` **without** `default-features = false`, pulling `download-binaries` + `tls-native` (`ureq` → `native-tls` → `openssl-sys` on Linux, `security-framework` on macOS). Because `hbllm_perception_rs` uses `load-dynamic` (`ort-sys/disable-linking`), disabling `ort` default features removes `ureq`, `native-tls`, and `openssl-sys` completely with zero TLS or network download needed at build time.

## 3. Environment Blockers & Unavailable Dependencies

- **GitHub Actions hosted CI logs/status:** GitHub plugin and `gh` CLI are unauthenticated locally (`not connected`). Run `52898635107` and subsequent push runs cannot be queried from this session.
- **Docker / OCI daemon:** `docker` binary is not installed locally (`docker=missing`). Container build and runtime smoke tests cannot execute locally and must be marked `BLOCKED_NO_DOCKER_LOCAL` until run in hosted CI (`docker-native-smoke`) or a Docker-capable host.
- **Owner-signed route approvals:** `0/103` `RETIRED_NON_CORE_410` routes have recorded human owner approvals; cannot be fabricated.
- **Real-world media datasets & physical hardware:** No licensed recorded speech/image/video datasets, no physical mic/cam/sensor/actuator hardware rig, and no external ICE/TURN WebRTC server exist locally.
- **Upstream advisory:** `Pillow` CVE-2026-137940 (optional `[vision]` Python extra; fix pending upstream).

## 4. Known Performance & Documentation Discrepancies

- **2,000-episode snapshot latency (debug, `rustc 1.101.0`):** `ops_ext_json_bytes=730,097 B` (`ser=65.3 ms`, `de=39.2 ms`) vs `snap_file_bytes=4,667,550 B` and `single_mut_commit_ms=7,298.8 ms` due to full `GraphState` canonicalization/rewrite of 2,000 inline mirrored `episode_node`s (`CLOS-015`).
- **Unicode NFD/NFC gap:** `normalize_token_preserve_unicode` lowercases without NFC canonicalization (`unicode-normalization` absent from `Cargo.lock`, `CLOS-018`).
- **Synthetic score calibration:** `learning_eval_harness` 5-bin `ECE=0.2602` (`mean_confidence_correct=0.7398`, `mean_confidence_incorrect=0.0`, `CLOS-019`).
- **Documentation reconciliation:** `HBLLM_Rust_Migration/milestone.tsv` remains frozen (`OPEN` per SHA256SUMS). `reports/migration-current/summary.json` captures historical baseline `a8bc2696`. `reports/m1-m5-closure/` reflects `79176f58` / `70a53241`.
- **Healthcheck gap (fixed in Phase 1):** `Dockerfile.native` previously ran `hbllm-node health` (static JSON); updated to `hbllm-node health-probe 127.0.0.1:8080` (real TCP HTTP `GET /health` check).
