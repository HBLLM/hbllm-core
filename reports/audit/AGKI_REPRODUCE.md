# HBLLM — AGKI Reproduction Commands (`3546df57`)

```bash
# 1. Consolidated pytest (17 dirs/modules; 376 passed at 3546df57)
HBLLM_DATABASE_URL="" .venv/bin/pytest \
  tests/unit/hcir/test_agki_ontology_revision.py \
  tests/unit/hcir/test_autonomous_curiosity.py \
  tests/unit/hcir/test_r11_r16_ephemeral_architecture.py \
  tests/unit/hcir/test_pure_hcir_graduation_gate.py \
  tests/unit/benchmarks/iiec/ tests/integration/benchmarks/iiec/ \
  tests/unit/architecture/test_state_ownership_invariants.py \
  tests/unit/architecture/test_bootstrap_dialogue_service.py \
  tests/unit/governance/ tests/unit/hcir/grounding/ \
  tests/unit/language/test_t1_ontology_bootstrap.py \
  tests/unit/language/test_reading_ontology_ingest_e2.py \
  tests/unit/language/test_vocab_lifecycle_b3.py \
  tests/unit/language/test_composition_grounding_b2.py \
  tests/unit/language/test_dialogue_lifecycle_c1.py \
  tests/unit/language/test_causal_query_program.py \
  plugins/developmental_adapter/tests/ -q --timeout=120

# 2. Multi-seed agki_v2 + 4 regression suites (SCORER_VERSION=1.1.0)
PROTO=benchmarks/iiec/protocols/iiec_dev_v1.json
for SEED in 101 202 303; do
  OUT="reports/iiec/repro_agki_v2_s${SEED}"
  HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.iiec.runner run \
    --protocol "$PROTO" --suite agki_v2 --seed "$SEED" --arms frozen,adaptive,simple,rag --out "$OUT"
  HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.iiec.runner verify --run "$OUT"
  .venv/bin/python scripts/verify_iiec_release.py --bundle "$OUT"
done
for SUITE in agki_v1 dev127 legacy19 r11_r16; do
  OUT="reports/iiec/repro_${SUITE}"
  HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.iiec.runner run \
    --protocol "$PROTO" --suite "$SUITE" --arms frozen,adaptive,simple,rag --out "$OUT"
  HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.iiec.runner verify --run "$OUT"
  .venv/bin/python scripts/verify_iiec_release.py --bundle "$OUT"
done

# 3. Uncontended strict latency profile
.venv/bin/python -m hbllm diagnostics
.venv/bin/python -m hbllm kernel status
.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict

# 4. Rust workspace verification (all 10 crates; unchanged since 0273379d)
cargo fmt --all -- --check
PYO3_PYTHON="$PWD/.venv/bin/python" cargo check --workspace
PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings
PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features
```
