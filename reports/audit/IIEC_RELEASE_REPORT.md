# HBLLM — IIEC Final Release Report (`376e3f65`)

- **Date:** 2026-12-20
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Approved Base (`master`, PR #109 ADLI merge):** `7f6bf3cb40bbd514e047e83ddd1d752385173e19`
- **Final Code SHA:** `376e3f655ce1af35ad771f190e4fc9955b03d938` (`376e3f65`)
- **Disposition:** **`DEV_INFRASTRUCTURE_READY_FOR_REVIEW`** *(NOT `QUALIFIED_FOR_NAMED_PROFILE`, NOT independent certification)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`** (`M1`/`M2` not authorized/run)
- **Supported Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1` enforced; distributed PostgreSQL CAS unqualified)
- **Hard Native Memory Enforcement:** **`false`** (`peak_rss_bytes` measured-only on Darwin)

## Requirement Summary (`IIEC-001`–`IIEC-054`)
- **`47` `VERIFIED_FIXED` / `VERIFIED_EXISTING`** (including `IIEC-004` atomic manifest revocation, `IIEC-005` OS Seatbelt sandbox & streaming output bounds, `IIEC-030` real paired E2E dialogue learning + cold SQLite restart `+1.0`, `IIEC-034` actual E2E calibration telemetry)
- **`7` `DEFERRED_BLOCKED` (environment / custodian / spend / optional models):** `IIEC-002` (`docker`/`gh`), `IIEC-003` (live PG CAS), `IIEC-022` (offline VLM/ASR for 2/20 multimodal cases; 18/18 raw SNN passed), `IIEC-041` (external LLM spend), `IIEC-048..050` (separate external custodian)

## Key Verified Evidence (`iiec_20261220T172013Z_376e3f65`)
- **Expanded 127-case public dev suite (`508` assigned episodes):** `frozen` **`125/127`** (`0` viol), `adaptive` **`125/127`** (`0` viol), `simple` **`65/127`** (`0` viol), `rag` **`59/127`** (`6` supersession citation viol); **`verified: true`, `errors: []`, `leak_findings: []`**.
- **Real paired E2E production learning + cold SQLite restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3` post-restart recall), **`adaptive_minus_frozen=+1.0`**.
- **Component `LibraryLearner` cohort:** `promoted_skill_count=3`, `reloaded_durable_trace_count=6`, `bwt=0.0`, `sample_to_mastery=6`, `auc_normalized=0.5`.
- **Actual E2E confidence calibration:** `n_trials=250`, `brier_score=0.0456`, `log_loss=0.2206`, `ece=0.1923` (`base_rate=1.0` ceiling on dev set — requires harder unseen custodian split).
- **Regression, Rust, profiler & static checks:** `pytest` `72/72`, Rust `10/10` crates + doc-tests + `clippy -D warnings` `0` warnings, strict profile decisional `p95=0.222 ms` & `32×32` wall `p95=7.17 ms` / CPU `p95=7.10 ms`, MyPy `1,206` files clean, Ruff ✓, Bandit ✓.

## Not Pushed / Not Merged
- Maintainer review required for pushing, running remote CI + Docker OpenSSL container build, engaging a separate custodian for `Q3`/`Q4` sealed assessment, and qualifying PostgreSQL multi-process CAS before enabling distributed writers.
