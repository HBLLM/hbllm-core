---
name: hcir-architecture-verification
description: >-
  Use this skill before completing any task in `HBLLM/core` to run
  architectural invariant gates, structural-debt ratchets, rule-size
  checks, PyO3 parity checks, and `graphify` knowledge-graph synchronization.
---

# Skill: HCIR Architecture & Invariant Verification

## Scope
Run this verification workflow before finishing any code, configuration, or documentation change in `/Users/Dumith_Salinda/Projects/HBLLM/core`.

## Verification Checklist

1. **Runtime Environment & Anti-Tamper Rules:**
   - Always invoke `.venv/bin/python` and `.venv/bin/pytest` (system `python3` lacks project extras).
   - Set `HBLLM_DATABASE_URL=""` for local SQLite-backed tests and held-out language evals when `.env` configures PostgreSQL and `psycopg` is unavailable.
   - Run latency-sensitive checks (`bench profile --strict`, `test_symspell_normalizer_speed_and_precision_guards`) **sequentially on an idle CPU** — never concurrently with heavy benchmark suites.
   - **Held-Out Anti-Tamper Gate:** Never edit `reports/heldout/` or run `benchmarks/suites/heldout.yaml` without an explicit `eval-*` git tag.

2. **Run Full Architecture & Strict-Typing Invariants:**
   ```bash
   HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q
   ```
   Verifies:
   - Zero LLM imports in `hbllm/hcir/**`, zero `__path__.append` shadow-tree shims, and `MAX_NEW_MODULE_LINES = 2600` LOC ceilings (`test_loc_budget.py`).
   - Layering boundaries (`hcir ↛ brain`, `core ↛ plugins`, `test_layering.py`) and single composition root (`test_single_composition_root.py`).
   - Fail-closed `TransactionManager`, raw graph mutation ratchets (`test_state_ownership_invariants.py`), and `hasattr`/`getattr`/`except: pass`/`sqlite3.connect`/blacklisted-attr ratchets (`test_structural_debt_ratchet.py`).
   - Rust ABI crate parity (`test_rust_abi_version.py`, 10 crates) and no duplicate faculties (`test_no_duplicate_faculties.py`).
   - Keep strict `mypy` overrides green (`hbllm.hcir.stores.*`, `hbllm.hcir.kernel.*`, `hbllm.runtime.bootstrap`, `hbllm.runtime.store_wiring`, `hbllm.serving.cognitive_registry`).

3. **Check Workspace Rule Byte Limits, Skill Frontmatter & Docs Build:**
   - `AGENTS.md` and every `.agents/rules/*.md` file **must stay strictly under 24,000 bytes** (`wc -c AGENTS.md .agents/rules/*.md`) to avoid silent truncation.
   - Every `.agents/skills/<name>/SKILL.md` must start with valid YAML frontmatter with `name: <name>` and non-empty `description`.
   - Every path in `mkdocs.yml` and `docs/adr/README.md` must exist; after doc edits run `mkdocs build --strict -d /tmp/hbllm_mkdocs_check`.

4. **Run Targeted Functional Tests & Runtime Smoke Checks (after code edits):**
   ```bash
   HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/ -q
   .venv/bin/python -m hbllm diagnostics
   ```

5. **Synchronize Knowledge Graph (after `.py` code edits):**
   ```bash
   graphify update .
   ```
   *(Skip `graphify update .` when only Markdown/YAML docs were modified.)*

