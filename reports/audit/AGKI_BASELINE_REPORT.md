# HBLLM — AGKI Baseline Report (`a72d0296`)

- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b` (PR #110 IIEC merge)
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Environment:** Darwin x86_64, Python `3.12.16`, SQLite `3.55.0`, `10/10` Rust crates (`divergences: 0`), `bootstrap.py=376 LOC`, `AGENTS.md=22,379 bytes`.
- **Environment Blockers Observed:** `docker not found`, `psql not found`, `gh` CLI unauthenticated (cannot query CI runs `50723790123` / `50730135045` locally).

## Defects Reproduced on `a72d0296` Before Edits
- **S03.1 (`shallow→deep` cache pollution):** `is_a("a","d",max_depth=1)` returned `False`, then `is_a("a","d",max_depth=8)` returned stale `False`!
- **S03.2 (`deep→shallow` cache pollution):** `is_a("a","d",max_depth=8)` returned `True`, then `is_a("a","d",max_depth=1)` returned stale `True`!
- **S03.3 (`depth>16` cycle bypass):** 18-hop chain allowed inserting cycle-closing edge `n18 -> n0` (returned `1`)!
- **S03.4 (intra-batch cycle bypass):** `[("x","y"), ("y","x")]` inserted both edges (returned `2`)!
- **S05 (missing revision increment):** `upsert_semantic_relations` left `store.revision` unchanged (`1 → 1`)!
