# HBLLM — IIEC Final Release Report (`6b32c305`)

- **Date:** 2026-12-21
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Final Implementation SHA:** `6b32c305` (`git_dirty=false`)
- **Disposition:** **`DEV_INFRASTRUCTURE_READY_FOR_REVIEW`** *(internal intelligence evaluation infrastructure release; **NOT** merged pending external CI & Docker gates; **NOT** independent certification)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`** (`M1`/`M2` not authorized/run)
- **Supported Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1`; live PostgreSQL CAS blocked)
- **Hard Native Memory Enforcement:** **`false`** (`peak_rss_bytes` measured-only on Darwin)

## Final SHA-256 Digest Closure (`6b32c305`)
- **Strict authoritative digest binding ([ephemeral_evidence.py](../../hbllm/hcir/language/core/ephemeral_evidence.py)):** Every authoritative evidence item (`trusted_metadata` path) MUST carry a valid 64-character hexadecimal SHA-256 `content_digest` (`^[0-9a-f]{64}$`). Missing, non-string, blank, malformed (wrong length, non-hex, prefixed), and mismatched digests fail closed via `hmac.compare_digest`.
- **Regression tests ([test_r11_r16_ephemeral_architecture.py](../../tests/unit/hcir/test_r11_r16_ephemeral_architecture.py)):** `test_r17_authoritative_requires_valid_sha256_digest` covers missing (`None`, `""`, `"   "`, absent key), malformed (`"abc123"`, `"z"*64`, `"sha256:..."`, length 63/65, integer), mismatched valid digest, and valid matching authoritative admission (case-insensitive hex).

## IIEC Evaluation Results at `6b32c305` (`git_dirty=false`)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |

- **Bundle & release verification:** All 3 bundles verified (`verified: true, errors: []`); `verify_iiec_release.py` on `dev127_6b32c305`: `verified: true, errors: [], leak_findings: []`.
- **Honest ontology abstention preserved:** `legacy19` `dev_f11_01` (`insufficient_evidence` — prompt says `device`, fact says `Pump`; `LexicalOntologyStore` lacks `pump → device` hypernym; no hardcoded alias added).

## Verification Gates at `6b32c305`
- **Targeted security, architecture, ADLI/HBWEB & IIEC regressions (8 directories/modules):** **`348 passed, 10 warnings, 0 failed`**.
- **Pre-commit at `6b32c305`:** Ruff lint/format ✓ (`2 files`), MyPy ✓ (`1,209 source files`), Bandit ✓.
- **Rust (`10/10` crates, unchanged since `d717759b`):** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `cargo test --workspace --no-default-features` + doc-tests passed.
- **Strict latency profile (uncontended, unchanged since `0c7e71ab`):** decisional `p95=0.317 ms` (`<= 10.0 ms`), `32×32` wall `p95=7.75 ms` / CPU `p95=7.41 ms` (`<= 45.0 ms`).

## Mandatory External Qualification Blockers (Not Run Locally)
- **Clean Docker OpenSSL build:** **`BLOCKED_ENV`** (`docker not found` on local machine).
- **Mandatory remote GitHub CI:** **`BLOCKED_ENV`** (`gh` CLI unauthenticated: `not logged into any GitHub hosts`).
- **Live PostgreSQL multi-process CAS (`ADLI-028`):** **`BLOCKED_ENV`** (`psql` / `pg_isready` not found) — **`LOCAL_SINGLE_WRITER_ONLY`** retained.
- **Offline VLM/ASR (`IIEC-022`):** `2/20` multimodal cases `BLOCKED_ENV` (`18/18` raw SNN passed).
- **External LLM comparators (`IIEC-041`):** Not authorized/run (`llm_parity_claimed=false`).
- **External independent custodian (`IIEC-048`–`IIEC-050`):** Not engaged (`independent_external_certification=false`).

## Merge Preparation Status
- Branch `feat/iiec-independent-intelligence-evaluation` is locally clean and ready for maintainer push, remote CI run, and clean Docker verification prior to merge as an **internal intelligence evaluation infrastructure release**. No automatic push, tag, or merge was executed.
