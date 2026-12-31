# M1–M5 Closure Audit Report (`feat/rust-hcir-migration`)

- **Sprint Base SHA:** `ad934605338f4e7cf0c17bcbcb5493b7e433eebf` (`+ 895c3f9e, ce86aa87, 1fe6e7fc, 15412427, 79176f58`)
- **Latest Code Verification SHA:** `79176f58fc276fe6a57a35f7a107df16725a847f`
- **Final Verdict:** **`M1–M5 NOT CLOSED`**

## Why Not Closed (Honest Assessment vs. Definition of Done)

Stabilization commit `79176f58fc276fe6a57a35f7a107df16725a847f` verified all local Rust CI gates under `rustc 1.101.0` / `cargo 1.101.0` / `clippy 0.1.98` / `rustfmt 1.12.0-stable` (`480` unique workspace tests, `124` unique kernel failpoint tests, `19` node failpoint tests, `0` failures), rebuilt `hbllm_semantic_search` (`test_hb095` `1/1`, `test_migration_scripts` `12/12`, `hb071` `9/9`), hardened `Dockerfile.native` (`rust:1.90-slim-bookworm` matching `redb 5.0.1` / `roaring 0.12.0` MSRV + `/var/lib/hbllm` ownership for `USER hbllm`), fixed the `language_pack.rs` `clear_cache()` epoch race, fixed `general_learner.rs` stopword+typo prefilter drop and redundant `char_ngrams` (`retrieval_p50` `133.6 ms -> 81.2 ms`, `p95` `163.0 ms -> 106.3 ms`), restricted `learning_api.rs` `target_capability` to declarative namespaces (blocking privileged traces), fixed forgotten-concept filtering in `handle_resolve_unknown`, cleaned evicted `episode_node`s, rejected malformed `Content-Length` headers (`400`), and expanded `learning_eval_harness` (synthetic `en`/`si`/`ta`: `precision=1.0`, `recall=0.9474` `18/19`, `fpr=0.0`, `ece_5bin=0.2602`).

However, per Section 1 ("Mission and acceptance standard"), M1–M5 cannot be declared `CLOSED` while required items remain `PARTIAL` or `BLOCKED`:

- **7 `PARTIAL`:** `M1-05` (local S3 + `af965003` closed; hosted `strict-release-gate` CI & `0/103` owner route sign-offs open), `M2-03` (`BigInt` & 28 `_MULTILINE_HEADS` closed; YAML adapter & full Python typed-node byte-level golden suite open), `M4-02` (discourse & 4-step resolution closed locally; full Pack 05 conversational text parity runner open), `M4-04` (STRIPS/SSP/Dirichlet implemented & wired; closed-loop 40-episode Pack 04 Rust runner parity open), `M4-06` (`general_learner` adversarial matrix & expanded synthetic `en`/`si`/`ta` eval pass; real user corpus evaluation, NFD/NFC canonical equivalence without new deps, confidence calibration `ECE=0.2602`, & non-LLM free-form generation ceiling open), `M5-02` (`proposed_disposition` added + doc warnings; `0/103` owner-signed approvals), `M5-03` (FlateDecode PDF/DOCX/XLSX/EPUB closed locally; external two-peer ICE/TURN WebRTC & live HTTP fetch open).
- **3 `BLOCKED`:** `M4-05` (licensed real-world multimodal datasets & physical mic/cam/sensor/actuator hardware), `M5-04` (`docker` absent locally; `Dockerfile.native` updated to `rust:1.90-slim-bookworm` + `/var/lib/hbllm` chown; CI `docker-native-smoke` pending hosted execution), `M5-05` (hosted Linux `ext4` CI on `79176f58` / run `52898635107` logs blocked locally because GitHub plugin/`gh` is unauthenticated).

## Artifacts in This Directory

- [baseline.md](baseline.md) — Git/toolchain baseline, ancestors, checksums, and tracker discrepancy reconciliation
- [requirement-matrix.tsv](requirement-matrix.tsv) — 24-row M1–M5 requirement matrix (`14 PASS`, `7 PARTIAL`, `0 FAIL`, `3 BLOCKED`, `0 NOT_APPLICABLE`)
- [milestone-summary.tsv](milestone-summary.tsv) — Per-milestone counts and decisions
- [findings.tsv](findings.tsv) — 19 tracked findings (`CLOS-001`–`CLOS-019`)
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
