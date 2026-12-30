# M1–M5 Closure Audit Report (`feat/rust-hcir-migration`)

- **Baseline HEAD SHA:** `ca80236148defceabb5fd14129a10814082d91d9` (with 1 uncommitted local 1-line clippy fix in `rust/hcir_vm/tests/capability_matrix_84_acceptance.rs:1010`)
- **Final Verdict:** **`M1–M5 NOT CLOSED`**

## Why Not Closed (Honest Assessment vs. Definition of Done)

The pure-Rust core substrate is strong and passes **`458/458`** unique workspace `--no-default-features` tests, **`124/124`** unique `hbllm_hcir_kernel` failpoints, **`19/19`** `hbllm_node` failpoints, **`0`** `pyo3`/`numpy` dependencies in `cargo tree --locked --workspace --no-default-features`, **`0`** baseline mismatches in `hbllm-migration-check --json` (`acceptance_cases` `11/11 ok`), and **`0`** errors in `validate_migration_current.py`.

However, per Section 13 ("Definition of done"), M1–M5 cannot be declared `CLOSED` while required items remain `PARTIAL` or `BLOCKED`:

- **6 `PARTIAL`:** `M1-05` (`af965003` oracle / S3 replay log / `P0.9` release gate), `M2-03` (Python `sexpr.py` edge parity), `M4-02` (discourse pragmatics / 4-step unknown resolution), `M4-04` (non-additive STRIPS / SSP Bellman planning), `M5-02` (`0/103` owner-signed route retirements; `61/103` still referenced in docs/tests), `M5-03` (compressed PDF/OOXML/EPUB `501`, live WebRTC/HTTP fetch).
- **3 `BLOCKED`:** `M4-05` (licensed real-world multimodal datasets & physical mic/cam/sensor/actuator hardware), `M5-04` (Python-free OCI container build/runtime — `docker` absent locally), `M5-05` (hosted Linux `ext4` CI on final candidate SHA).

## Artifacts in This Directory

- [baseline.md](baseline.md) — Git/toolchain baseline, ancestors, checksums, and tracker discrepancy reconciliation
- [requirement-matrix.tsv](requirement-matrix.tsv) — 22-row M1–M5 requirement matrix (`13 PASS`, `6 PARTIAL`, `0 FAIL`, `3 BLOCKED`, `0 NOT_APPLICABLE`)
- [milestone-summary.tsv](milestone-summary.tsv) — Per-milestone counts and decisions
- [findings.tsv](findings.tsv) — 11 tracked findings (`CLOS-001`–`CLOS-011`)
- [test-evidence.tsv](test-evidence.tsv) — Exact commands, HEAD SHAs, exit codes, unique test counts, and log paths
- [route-dispositions.tsv](route-dispositions.tsv) — Complete 211-row route audit with external doc/code/test callers
- [modality-validation.tsv](modality-validation.tsv) — Text, audio, image, video, sensor, and actuator validation levels
- [experiment-evidence.tsv](experiment-evidence.tsv) — `EXP-1`–`EXP-6` synthetic experiment audit (`seeds: 17, 42, 999123`)
- [residual-work.md](residual-work.md) — M1–M5 gaps separated from external blockers, `code.python_ast`, deep-audit/test-port debt, and M6 (`G11`)
- `commands/verification-commands.txt` & `logs/` — Full command logs captured directly from this run

## Note on Frozen & Historical Files

- `HBLLM_Rust_Migration/` (including `HBLLM_Rust_Migration/milestone.tsv`) was **not** modified (`verify-files.sh` `32/32 OK`).
- `reports/migration-progress/` and `reports/migration-current/` historical entries were **not** artificially flipped to PASS where requirements remain partial/blocked/unsigned.
- M6 Python removal (`G11`) was **not** started.
