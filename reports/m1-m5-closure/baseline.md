# M1–M5 Closure Audit Baseline

- **Repository:** `HBLLM/hbllm-core` (`/Users/Dumith_Salinda/Projects/HBLLM/core`)
- **Branch:** `feat/rust-hcir-migration`
- **Tracking:** `origin/feat/rust-hcir-migration` (up to date prior to this audit)
- **Evaluated HEAD SHA:** `ca80236148defceabb5fd14129a10814082d91d9` (`feat(conformance): add pure-Rust conformance bundle exporter and tests`)
- **Worktree state at baseline:** Clean (`git status --short --branch`, `git diff --stat`, `git diff --check` all empty)
- **Pinned Python reference oracle (`REF_BASE`):** `88842481e8c49f068f66d53cd32ee47e95a947ca`

## Toolchain & Host Environment

| Component | Version / Status |
| :--- | :--- |
| OS / Arch | macOS (`x86_64-apple-darwin`, APFS) |
| `rustc` | `1.98.1 (48a229cea 2026-09-01)` (LLVM `22.1.8`, Homebrew) |
| `cargo` | `1.98.1 (797e8a9bc 2026-08-05)` (Homebrew) |
| Python (`.venv`) | `3.12.16` |
| `ffmpeg` / `ffprobe` | Installed (`/usr/local/bin/ffmpeg`, `/usr/local/bin/ffprobe`) |
| `gh` CLI | Installed (`/usr/local/bin/gh`) |
| `docker` | **Not installed locally** (container image build/runtime validation blocked locally) |

## Reviewed Ancestor Verification

All checked baseline and recent commits are verified ancestors of `ca80236148defceabb5fd14129a10814082d91d9`:

- `88842481` (pinned Python baseline oracle) — ANCESTOR OK
- `a8bc2696` (B0–B7 / Appendix hardening baseline) — ANCESTOR OK
- `ef3ebe6a` (domain-agnostic cognition proposal, verified outcome API, HS256 auth) — ANCESTOR OK
- `5cac1785` (`semantic_search` redb ACID persistence, roaring bitmaps, dense vector index) — ANCESTOR OK
- `447f059b` (`PredictiveRealityModel` action-ID vs. int feature-ID namespace collision fix) — ANCESTOR OK
- `ca802361` (pure-Rust conformance bundle exporter & tests) — HEAD

## Immutable Baseline Checksum Check

- `(cd HBLLM_Rust_Migration && sh verify-files.sh)` → **32/32 OK** (`exit=0`).
- **Frozen directory rule:** `HBLLM_Rust_Migration/` (including `HBLLM_Rust_Migration/milestone.tsv`) is covered by `SHA256SUMS` and MUST NOT be edited.

## Authoritative Tracker Discrepancy Reconciliation

| Artifact | State Reported | Interpretation |
| :--- | :--- | :--- |
| `HBLLM_Rust_Migration/milestone.tsv` | `M01`–`M10` all `OPEN` | Frozen initial audit snapshot checksummed in `SHA256SUMS`. Expected to stay `OPEN`. |
| `reports/migration-progress/milestone.tsv` | `M01`–`M10` mapped to `proof/M01.txt`..`M10.txt` | Live historical progress copy (Sessions 22–29). Proof files reflect earlier SHAs (`ab74fc1c`, `1e1e133a`), **not** `ca802361`. |
| `reports/migration-progress/architecture.tsv` | `G01`–`G10`, `G12`–`G30` mapped to `proof/*.txt`; `G11` (M6) `OPEN` | 29/30 architecture gates have historical proof files; `G11` (zero Python in repo) is explicitly M6 and out of M1–M5 scope. |
| `reports/migration-current/entrypoint_closure_211.tsv` | `80` `REQUIRED_HCIR_CORE`, `28` `CONSOLIDATED_ALIAS`, `103` `RETIRED_NON_CORE_410` (all `OWNER_REVIEW_REQUIRED`) | `0/103` retirements are owner-signed; caller audit shows `61/103` have external repo references (incl. `docs/guides/flutter-app.md` & `docs/api/serving.md`). |
| `reports/migration-current/capability_closure_84.tsv` | `83` `PURE_RUST_HANDLER_CONTRACT_TESTED`, `1` `UNAVAILABLE_FAIL_CLOSED` (`code.python_ast`) | `code.python_ast` intentionally fails closed with no Python execution. |
| `reports/migration-current/finding_register_current_99.tsv` | `46` `VERIFIED_BASELINE_PRESERVED`, `52` `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN`, `1` `BLOCKED_ENV` (`AGKI-R26`) | Row-level deep audit remains open across 52 items; 1 item blocked on environment. |
| `reports/migration-current/inventory_current_2028.tsv` | `699` runtime `.py` (M6), `313` plugin `.py` (M6), `535` oracle, `321` retained, `106` unclassified, `54` Rust source | Reflects coexistence of Python runtime/plugins with 15 pure-Rust crates prior to M6. |
| `reports/migration-current/test_port_current_3600.tsv` | `1,617` `OPEN_NEEDS_ROW_LEVEL_RUST_PORT`, `1,738` `OPEN_NEEDS_ROW_LEVEL_PORT`, `245` `PYTHON_ARCH_GATE_ACTIVE` | Row-level Python-to-Rust test porting remains largely open (partially addressed by golden conformance bundle in `scripts/export_rust_conformance.py`). |
| `reports/migration-current/state_authority_current_16.tsv` | `16/16` mapped (`STATE-001`..`016`) | All 16 stores mapped to Rust owners; `validate_migration_current.py` passes (`0` errors, source-symbol mode). |
| `docs/architecture/native-parity-inventory.md` | Explicitly lists `PARTIAL` / `OPEN` / `BLOCKED` gaps | Documents gaps in OOXML/EPUB/compressed PDF, non-additive STRIPS/SSP planning, recorded datasets, hardware actuators, external WebRTC/web fetch, and Python-free container image. |
| `docs/architecture/m1-proof-packet.md` | Notes latest remediation at `28cc0fc0`, holds on `af965003`, `P0.9`, `mypy 2.4.1`, Pillow CVE, datasets, hardware, container | Historical record predating `ca802361`; current HEAD adds `ef3ebe6a`, `5cac1785`, `447f059b`, and `ca802361`. |

## Workspace Crate Classification (15 Crates Total)

- **5 pure-Rust-only crates (`rlib` / binaries, zero PyO3):** `hcir_kernel`, `hcir_codec`, `hcir_vm`, `hcir_cognition`, `hcir_node`.
- **10 dual-target crates (`rlib` pure-Rust under `--no-default-features` + `cdylib` PyO3 wheels under default features):** `hcir_graph`, `semantic_search`, `compute_kernel`, `concept_extract`, `knowledge_graph`, `perception`, `simulation_engine`, `structure_matcher`, `tokenizer`, `data_tools`.
