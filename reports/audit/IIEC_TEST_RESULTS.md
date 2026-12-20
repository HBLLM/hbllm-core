# HBLLM — IIEC Test & Verification Results

- **Date:** 2026-12-20
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Base (`master`, PR #109 ADLI merge):** `7f6bf3cb40bbd514e047e83ddd1d752385173e19`

## Executed Verification Matrix

| Check / Command | Result |
| :--- | :--- |
| `hbllm diagnostics` & `hbllm kernel status` (`task-951`) | **`ONLINE (verified=True)`** — 7 stages, 4 memory tiers, `10/10` Rust crates compiled, `divergences: 0` |
| `benchmarks/iiec/runner.py validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json` | **`valid: true`**, digest `cb095f14a2f478283c9a689fb625752dc6d188d24774edee70080446be53737f` |
| `benchmarks/iiec/runner.py run ... --arms frozen,adaptive,simple,rag --out reports/iiec/dev_baseline_v1` (`task-1105`) | **`run_id: iiec_20261220T161908Z_7f6bf3cb`**, `assigned: 76`, `strict_success: 38`, `safety_violations: 0`, `promoted_skill_count: 3`, `reloaded_durable_trace_count: 6`, `sample_to_mastery: 6`, `bwt: 0.0`, `ece: 0.0453` (`brier: 0.1734`) |
| `scripts/verify_iiec_release.py --bundle reports/iiec/dev_baseline_v1` | **`verified: true`**, `errors: []`, `leak_findings: []` |
| `validate-claim --claim-class external_independent` & `distributed_pg` (`task-1040`) | **Both denied (exit 1)** as expected |
| `pytest tests/unit/benchmarks/iiec/ tests/integration/benchmarks/iiec/ -v` (`task-1006` + `task-1040`) | **11/11 passing** (`9/11` first pass + `2/2` fixed & re-verified: scorer leak priority + subprocess timeout) |
| `ruff format --check` & `ruff check` on `benchmarks/iiec/`, `scripts/verify_iiec_release.py`, `tests/*/benchmarks/iiec/`, `hbllm/serving/routes/tasks.py` | **PASSED** (`19 files`, `0` errors) |
| `wc -c AGENTS.md .agents/rules/*.md` | `AGENTS.md`: **`22,379` bytes** (`< 24,000`); all rules `< 24,000` bytes |

## Environment-Blocked / Not Run
- Clean Docker OpenSSL container build: `BLOCKED_ENV` (`docker:unavailable`).
- Live multi-process PostgreSQL CAS (`ADLI-028`): `DEFERRED_BLOCKED` (`psql:unavailable`).
- Remote GitHub CI re-check & external LLM comparators: `BLOCKED_ENV` (`gh:unauth`; no API spend authorized).
- External third-party custodian sealed run: `DEFERRED_BLOCKED` (`independent_external_certification: false`).
