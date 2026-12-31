# HBLLM Rust Migration — M1–M5 Finalization Closure Report

- **Branch:** `feat/rust-hcir-migration`
- **Verified Code Commit SHA:** `238cc07b39996191ca312c3d3cc2af7d47a70a1e` (incorporating Run 1 `c879e5b0`, Run 2 `a01ce22b`, Run 3 `502080a3`, and `238cc07b`)
- **Previous Baseline HEAD:** `51d1687547b7104e9a4457ecad12e7c1f1e5eafb` (code `0e228aa1588f03a4d34b2e90a05e8f6c2e4b3244`)
- **Final Decision:** **`M1–M5 NOT CLOSED — M6 REMAINS UNAUTHORIZED`**

---

## 1. Executive Summary

Across the 4 sequential closure runs plus commit `238cc07b`:
- **Run 1 (`c879e5b0` — M4 reasoning):** Added domain-agnostic taxonomic explanation, cycle-guarded causal backward chains & procedural forward chains, `Forget` tombstones (`RETRACTED` audit history + read-only `403`), and whole-subject multi-entity / unaligned-predicate / prior-turn-bleed abstention (`fz_2`). Unseeded Pack 05 abstained **`7/7` (`100%`, incl. `fz_2`)**; seeded Pack 05 passed **`32/32`** (`rev4_tombstone_verified: true`; honest `ta_2` `மேல்`/`மீது` synonym gap noted).
- **Run 2 (`a01ce22b` — Persistence `CLOS-015`):** Fixed `O(N²)` `type_index` cloning via `GraphState::from_nodes_and_edges` / `insert_nodes_batch`, streamed BLAKE3 digests (`Blake3Writer`), replaced the full DOM `Value` probe with `ReplaySchemaProbe`, switched snapshots to compact JSON, and added a per-`Host` raw-file BLAKE3 cache. `BENCH_2000`: `ingest_4x500_ms` `16.2–17.8s → 5.39s` debug / `4.76s` release; `single_mut_commit_ms` `7.05–7.30s → 2.52s` debug / `1.05s` release (APFS `fsync` floor); `snap_file_bytes` `4.67 MB → 3.36 MB` (`-28%`); `cold_reopen_ms` `327.9 ms` release; `induce_ms` `6.1 ms` release.
- **Run 3 (`502080a3` — Production runtime & security):** Fixed cross-tenant WebRTC signaling collision (injective tenant+workspace scoping + `429`) and unbounded map growth (`MAX_SIGNALING_SESSIONS = 1024`), hardened `server.rs` (`15s` timeouts, `414`/`431` limits, `400` traversal & conflicting `Content-Length`, `501` `Transfer-Encoding`), added `m5_production_runtime_and_security` (`2/2`), and verified live OS-process `hbllm-node serve` + `health-probe` (`HTTP/1.1 200 OK`, exit `0`).
- **Run 4 (Final audit on `238cc07b`):** `fmt`, workspace `clippy -D warnings`, `--no-default-features` build, **`493` unique workspace tests** (`0` failed, `1` ignored), **`124` unique kernel failpoints** (`0` failed), **`19/19` node failpoints**, **`3/3` S3 replay**, fresh `parity_report.json` **`ok=true`** (`61/61` negative controls, `0` diffs), `validate_migration_current.py` `errors=0`, and `hbllm-migration-check` `14` tables (`0` mismatches, `0` missing proofs).

M1–M5 **cannot** be declared `CLOSED` because:
1. `docker`/`colima`/`podman`/`orb` are absent locally (standalone OCI build/runtime verification `BLOCKED_NO_DOCKER_LOCAL`),
2. GitHub plugin/`gh` is unauthenticated locally (hosted Linux `ext4` CI & `strict-release-gate` on `238cc07b` unverified),
3. `103/103` `RETIRED_NON_CORE_410` routes (`28` aliases) still lack human owner sign-off (`0` fabricated), and
4. Physical audio/camera/sensor/actuator rigs, licensed real-world datasets, and live WAN ICE/TURN WebRTC servers are unavailable locally.

## 2. Final Architecture Status

- Pure-Rust core (`15` workspace crates, `#![forbid(unsafe_code)]`, zero Python/PyO3/`libpython`, zero `openssl-sys`/`native-tls`/`ureq`, zero LLM imports).
- Closed-loop perception–action–feedback (`CrossModalLoopCoordinator`) now unifies **every** input modality and **every** output/feedback modality through shared HCIR `GraphState`, `WorldModel`, penalty-weighted `solve_strips_plan`, `CrossModalAuthorizationGate`, `EmergencyStop`, idempotency guard, and lost-ack fail-closed handling.

## 3. M1 Acceptance Results — **`NOT_CLOSED`**

See [m1-closure.md](m1-closure.md) and [route-approval-register.tsv](route-approval-register.tsv).
- Technical persistence, BLAKE3 integrity, atomic commits, crash recovery (`124/124` kernel failpoints, `SIGABRT` node recovery), tenancy, corruption detection: **PASS_LOCAL (macOS APFS)**.
- Administrative blocker: `103` `OWNER_APPROVAL_PENDING`, `28` `ALIAS_CONTRACT_VERIFY_PENDING_OWNER`, `80` `CORE_ACTIVE_NO_RETIRE_APPROVAL_NEEDED`.

## 4. M2 Acceptance Results — **`PASS_LOCAL_PENDING_HOSTED_CI`**

See [m2-parity.md](m2-parity.md).
- Pure-Rust safe-subset YAML adapter (`rust/hcir_codec/src/yaml.rs`, zero new deps) matches PyYAML + `hbllm/hcir/sexpr.py` byte-for-byte across `12/12` typed categories (text, numeric incl. `BigInt`/`-0.0`/`.inf`/`-.inf`, bool/null, lists, maps, nested, inline sequence map, multilingual `en`/`si`/`ta`/`ja`/`ar`, special chars, empty, `250`-item large payload), rejects `6/6` invalid YAML cases + `.nan` + unknown schema keys, parses both real `benchmarks/suites/language_*.yaml` files, and round-trips idempotently.

## 5. M3 Acceptance Results — **`PASS_LOCAL_PENDING_HOSTED_CI`**

See [m3-validation.md](m3-validation.md).
- `12`-opcode ISA v2 VM, `83` active + `1` intentional fail-closed (`code.python_ast`), `124/124` unique kernel failpoints, `19/19` node failpoints, `0` failures.

## 6. M4 Acceptance Results — **`NOT_CLOSED`**

See [m4-learning-validation.md](m4-learning-validation.md).
- **40-episode planning parity (`m4_planning_40_episode_parity`):** **`40/40` PASS** (`37/37` exact-cost feasible, `3/3` infeasible, SSP Bellman Dirichlet risk detour `p=0.8333`).
- **Pack 05 conversational parity (`m4_pack05_conversational_parity`, `32` real YAML cases, `c879e5b0`):** Unseeded 6-claim baseline **`7/7` abstentions (`100%`, incl. `fz_2`)**; seeded ontology + declarative Pattern-F constructions **`32/32` PASS (`failures: []`)** (`spatial_grounding 4/4`, `taxonomic_knowledge 4/4`, `causal_chains 4/4`, `procedural_dependencies 4/4`, `belief_revision 4/4` with `rev4_tombstone_verified: true` + read-only `403`, `epistemic_abstention 4/4`, `fuzzy_hedges 2/2`, `multilingual_si 2/2`, `multilingual_ta 2/2` with honest `ta2_synonym_gap_mel_vs_meethu: true`, `unknown_instruction 2/2`).
- **Calibration & synthetic eval (`learning_eval_harness`, `synthetic_eval_not_real_user_data`):** `precision=1.0`, `recall=gen_acc=0.9474` (`18/19`), `fpr=0.0`, `cross_lang_iso=1.0`, `amb=1.0`, `retention=0.9474`, `brier_before=0.1008 → brier_after=0.0983`, `ece_before=0.2602 → ece_after=0.2833`, `confidence_level_counts={inferred: 8, known: 10, unknown: 1}`.

## 7. M5 Acceptance Results — **`NOT_CLOSED`**

See [m5-production-validation.md](m5-production-validation.md) and [oci-validation.md](oci-validation.md).
- OpenSSL/TLS root cause eliminated (`rust/perception/Cargo.toml` `ort` `default-features = false`, `Cargo.lock` `-612` lines, `0` `openssl-sys`/`native-tls`/`ureq`).
- `Dockerfile.native` updated to `rust:1.90-slim-bookworm`, writable `/var/lib/hbllm` owned by uid `10001`, real HTTP `hbllm-node health-probe 127.0.0.1:8080`.
- Blocked items: `M5-04` (`docker=missing` locally), `M5-05` (hosted CI unverified locally), `M5-02` (`0/103` owner approvals), `M5-03` (external ICE/TURN WebRTC `501 unavailable_provider` & offline-fixture HTTP fetch).

## 8. Python / Rust Parity

- `scripts/compare_python_rust_parity.py --require-oracle` on **`238cc07b39996191ca312c3d3cc2af7d47a70a1e`** ([parity_report.json](parity_report.json)): **`ok=true`**, `behavioral_parity.status="PASS"`, `native_replay_status="VERIFIED_NATIVE_S3_EXECUTED"`, BLAKE3 match `e9981d4ccce0f84e339821737b7ce437d809f8258c321d70118906ea74476255`, `61/61` negative controls caught (`missed_cases=[]`), `diffs=[]`, `dynamic_links_clean=true` (`libiconv.2.dylib`, `libSystem.B.dylib` only).
- **699-module coverage ledger** ([python-rust-coverage.tsv](python-rust-coverage.tsv)): `RUST_PARITY_VERIFIED=8`, `RUST_IMPLEMENTED_NOT_VERIFIED=51`, `RUST_PARTIAL=335`, `PYTHON_ONLY=208`, `DEPRECATED=18`, `EXTERNAL_DEPENDENCY=5`, `NOT_APPLICABLE=74`.

## 9. Multimodal Validation

See [multimodal-validation.md](multimodal-validation.md).
- `CrossModalLoopCoordinator` verified across `6` modality pairs (`Text→Text`, `Audio→Audio`, `Sensor→Actuator/Sensor`, `Video→Text`, `Vision→Audio`, `Text→Actuator/Vision`) plus 3D `HandEyeCoordinator` (`m4_hand_eye_loop` `2/2`, `SIMULATED_TRANSPORT_HARDWARE_BLOCKED`).

## 10. Security Results

- Verified locally: auth sealing (`VerifiedGrant`), live commit-lock token revocation, triple-key tenancy, `language_pack` symlink/traversal/oversize/mutation/epoch-race fail-closed tests, `validate_target_capability` declarative namespace allowlist (`403` on privileged namespaces), malformed `Content-Length` `400`, YAML anchor/alias/tag/tab/duplicate-key rejections, `emergency_stop` & `authorization_denied` gating in `CrossModalLoopCoordinator`, and `lost_ack_pending_reconciliation` non-resend.

## 11. Performance Results

- `CLOS-015` optimization (`a01ce22b`, `2,000` episodes, `rustc 1.101.0`, BEFORE `79176f58` → AFTER `a01ce22b`):
  - `ingest_4x500_ms`: `16,243.6–17,837.3 ms` → **`5,392.7 ms`** debug (`3.0–3.3×` faster) / **`4,760.5 ms`** release
  - `single_mut_commit_ms`: `7,049.8–7,298.8 ms` → **`2,523.6 ms`** debug (`2.8–2.9×` faster) / **`1,053.7 ms`** release (macOS APFS `fsync` floor)
  - `snap_file_bytes`: `4,667,550 B` → **`3,359,329 B`** (`-28.0%`)
  - `cold_reopen_ms`: `3,421.6–5,438.0 ms` → **`3,272.1 ms`** debug / **`327.9 ms`** release
  - `ops_ext_json_bytes`: `730,097 B` (`read=9.6 ms`, `ser=3.5 ms`, `de=9.0 ms` release)
  - `induce_ms`: **`6.1 ms`** release (`50` templates); `retrieval_p50`: **`32.8 ms`**, `p95`: **`56.7 ms`** release

## 12. CI Results

- **Local (`238cc07b`, `rustc 1.101.0` / `clippy 0.1.98` / `rustfmt 1.12.0-stable`):**
  - `cargo fmt --all -- --check`: exit `0`
  - `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings`: exit `0`
  - `cargo build --locked --workspace --no-default-features`: exit `0` (`build_sha=238cc07b39996191ca312c3d3cc2af7d47a70a1e`)
  - `HBLLM_REQUIRE_FFMPEG_DECODER=1 cargo test --locked --workspace --no-default-features`: **`493` unique passed**, `raw=499`, `6` child footers excluded, `0` failed, `1` ignored (`bench_2000`)
  - `cargo test --locked -p hbllm_hcir_kernel --no-default-features --features failpoints`: **`124` unique passed**, `raw=134`, `11` child footers excluded, `0` failed
  - `cargo test --locked -p hbllm_node --no-default-features --features failpoints --test <6 ci.yml suites>`: **`19/19` passed**
  - `cargo test --locked -p hbllm_node --no-default-features --test replay_and_sleep_consolidation`: **`3/3` passed**
  - Live `hbllm-node serve` + `health-probe`: `HTTP/1.1 200 OK` (exit `0`); `otool -L target/release/hbllm-node`: `libiconv.2.dylib`, `libSystem.B.dylib` only
  - `validate_migration_current.py`: `0` errors (`discovery=51680`); `hbllm-migration-check --json`: `14` tables, `0` mismatches, `0` missing proofs (exit `1` strictly from expected M6 rows `inventory=1537`, `test-port=3600`, `architecture=1 [G11]`)
- **Hosted GitHub Actions:** **Unverified locally** (GitHub plugin/`gh` unauthenticated; push triggers hosted run including `docker-native-smoke`).

## 13. Outstanding Hardware Dependencies

- Physical microphone & speaker rig (live VAD/ASR/TTS/echo validation)
- Physical camera rig (real vision/tracking/hand-eye experiments)
- Physical sensor array (calibration/drift/missing-sample rigs)
- Physical actuator / robotic arm with hardware emergency stop

## 14. Outstanding External Dependencies

- Docker daemon / hosted CI runner (`docker-native-smoke` for `Dockerfile.native`)
- GitHub authentication / hosted Linux `ext4` CI & `strict-release-gate`
- Licensed recorded real-world speech, image, video, and conversational user corpora
- External ICE/TURN WebRTC servers & authorized HTTP egress policy
- Upstream `Pillow` fix for CVE-2026-137940 (optional Python `[vision]` extra)

## 15. Known Limitations

- `ta_2` Tamil postposition synonym (`மேல்` vs `மீது`) requires an external Tamil synonym lexicon pack (`ta2_synonym_gap_mel_vs_meethu: true`)
- `single_mut_commit_ms` APFS `fsync` floor (`1.05s` release / `2.52s` debug for `2,000` inline `episode_node`s after `CLOS-015` fix `a01ce22b`)
- Unicode NFD/NFC canonical equivalence absent without new crate (`CLOS-018`)
- Small-val-set Laplace calibrator `ECE=0.2833` (needs real corpus, `CLOS-019`)
- External ICE/TURN WebRTC provider returns `501 unavailable_provider`
- `cargo::unused_dependencies` warnings (non-blocking Cargo manifest warnings across `hbllm-data-tools`, `hbllm-tokenizer`, `hbllm_compute`, `hbllm_hcir_cognition`, `hbllm_hcir_graph`, `hbllm_knowledge_graph`)

## 16. Remaining Blockers

1. Execute hosted CI (incl. `docker-native-smoke` and `strict-release-gate`) on pushed HEAD (`238cc07b`).
2. Complete human owner review & signatures on `103` `OWNER_APPROVAL_PENDING` routes (`28` aliases) in [route-approval-register.tsv](route-approval-register.tsv).
3. Run licensed real-world media/user-corpus & physical hardware validations when available.
4. Connect external ICE/TURN servers if WAN WebRTC is required, and optionally ship Tamil synonym pack entries (`மேல்` ↔ `மீது`).

## 17. Recommended Next Milestone

**Stay on M1–M5 closure (do NOT start M6 Python removal yet).** Immediately sign in to GitHub / check hosted CI + `docker-native-smoke` on the pushed HEAD (`238cc07b`), and obtain human owner signatures on `route-approval-register.tsv`. Only authorize M6 once all required M1–M5 gates carry verified, commit-matched evidence.
