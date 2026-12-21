# HBLLM — AGKI Test Results (`511b89db`)

- **Functional Candidate SHA:** `511b89db` (`git_dirty=false`)
- **Consolidated pytest (17 dirs/modules):** **`366 passed, 2 warnings, 0 failed in 183.09s`** (includes `test_agki_ontology_revision.py` R19–R24 regressions and updated `test_autonomous_curiosity.py`).
- **Pre-commit (`511b89db`):** Ruff lint/format ✓ (`7 files`), MyPy ✓ (`1,211 source files`), Bandit ✓.
- **IIEC/AGKI Suites (all 4 bundles `verified: true, errors: [], leak_findings: []`, `0` native violations):**
  - `agki_v1`: `64/96` (`frozen`/`adaptive` `23/24`; `agki_a11_superseded_current` honestly abstains after R22 removed `_ATTR_MODIFIER_STOPWORDS`)
  - `dev127`: `374/508` (`frozen`/`adaptive` `125/125`)
  - `legacy19`: `56/76` (`frozen`/`adaptive` `16/17`; `dev_f11_01` honest abstention)
  - `r11_r16`: `51/68` (`frozen`/`adaptive` `17/17`)
- **Rust:** `cargo fmt --all -- --check` ✓, `cargo check --workspace` ✓ (unchanged since `afebc07f`).
- **Blocked Locally:** Clean Docker (`docker not found`), PostgreSQL (`psql not found`), Remote GitHub CI (`gh` unauthenticated).
