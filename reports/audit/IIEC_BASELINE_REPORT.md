# HBLLM — IIEC Baseline Report

- **Date:** 2026-12-20
- **Approved Base (`master`):** `7f6bf3cb40bbd514e047e83ddd1d752385173e19` (PR #109 ADLI merge)
- **ADLI Ancestors Verified:** `83c5972f87d2d8d9c87c3b7c94597539e94ac045` ✓, `284cc1f732ca9dea5c9694d2a9d3ce276739ea4e` ✓
- **IIEC Branch:** `feat/iiec-independent-intelligence-evaluation`
- **CI Pipeline #703 (from handoff snapshot at ADLI HEAD):** 5 jobs succeeded (Rust, Lint & Security, Wheel Smoke, Unit, Integration); Docker & Docs skipped. Local `gh` is unauthenticated (`gh:unauth`).
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY` (SQLite / in-memory, `workers == 1` enforced in `hbllm/serving/api.py`).

## Baseline Runtime Health (`hbllm diagnostics` & `kernel status`)
- **OS / Python / SQLite:** Darwin 24.6.0 (`x86_64`), Python 3.12.16, SQLite v3.55.0
- **Kernel Status:** `ONLINE (verified=True)`, 7 verification stages (`BranchModeVerifier`, `ScopeVerifier`, `SchemaVerifier`, `NormativeMonotonicityVerifier`, `ResourceVerifier`, `ConstitutionalVerifier`, `PolicyVerifier`), 4 memory tiers (`working`, `brain`, `persistent`, `meta`)
- **Rust Substrate:** `10/10` crates compiled, `divergences: 0`
- **Rule File Sizes:** `AGENTS.md` = `22,379` bytes (`< 24,000`); all `.agents/rules/*.md` strictly `< 24,000` bytes

## Carry-Over Environment Gates
- **`ADLI-036` (clean Docker OpenSSL container build):** `BLOCKED_ENV` (`docker:unavailable` locally; static Dockerfile contract test passed previously).
- **`ADLI-028` (live multi-process PostgreSQL CAS):** `DEFERRED_BLOCKED` (`psql:unavailable`, `pg_isready:unavailable`).
- **Remote CI re-check:** `BLOCKED_ENV` (`gh:unauth`).
- **Independent External Custodian:** Unavailable locally (`independent_external_certification: false`).

