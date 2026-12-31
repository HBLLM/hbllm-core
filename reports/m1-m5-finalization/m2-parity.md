# M2 — HCIR Codec, Native YAML Adapter & Serialization Parity (`PHASE 3`)

- **Milestone Decision:** **`PASS_LOCAL_PENDING_HOSTED_CI`**
- **Scope:** `hbllm_hcir_codec` (`#![forbid(unsafe_code)]`, zero Python/PyO3, zero new Cargo dependencies).

## 1. Deliverables Added in Finalization

1. **Native safe-subset YAML-to-HCIR adapter:** [yaml.rs](../../rust/hcir_codec/src/yaml.rs)
   - Supports block mappings & sequences (incl. inline mapping after `- `, e.g. `- id: sp_1`), flow sequences/mappings (`[...]`, `{...}`), double-quoted (with `\uXXXX`) & single-quoted (`''`) strings, block scalars (`|`, `>`), `null`/`~`, booleans, `i64` & arbitrary-precision `BigInt`, finite floats (`-0.0 -> 0.0`, YAML 1.2 `.inf`/`-.inf`), comments, and full Unicode UTF-8 (`en`, `si`, `ta`, CJK, Arabic).
   - Fails closed on tab indentation, duplicate mapping keys, anchors (`&`), aliases (`*`), custom tags (`!`), multi-document streams, unclosed quotes/brackets, depth/node/byte ceilings (`MAX_YAML_DEPTH=64`, `MAX_YAML_NODES=50_000`, `MAX_YAML_BYTES=16 MiB`), `.nan` on canonical HCIR encode, and unknown schema fields (`validate_allowed_keys`).
   - Deterministic canonical emitter (`emit_yaml_canonical`) with sorted map keys and byte-level idempotent round-trip.
2. **Shared Python oracle fixture generator:** [generate_yaml_golden.py](../../rust/hcir_codec/scripts/generate_yaml_golden.py) → [m2_yaml_and_typed_nodes_golden.json](../../rust/hcir_codec/tests/fixtures/m2_yaml_and_typed_nodes_golden.json) (`12` vectors + `6` invalid YAML cases + `.nan` rejection generated directly from PyYAML + `hbllm/hcir/sexpr.py`).
3. **Rust parity test:** [m2_yaml_and_typed_nodes_parity.rs](../../rust/hcir_codec/tests/m2_yaml_and_typed_nodes_parity.rs) — **`PASS`** (`1/1`, `0.02s`).

## 2. Typed-Node & Compatibility Coverage

| Category | Verified Against Python Oracle? | Notes |
| :--- | :--- | :--- |
| Text nodes & special chars (`\n`, `\"`, `\\`, `\t`, `'`) | YES (byte-for-byte) | `text_simple`, `text_special_chars`, `single_quoted_escape`, `block_scalar_literal` |
| Numeric nodes (`0`, `-42`, `i64::MAX/MIN`, `BigInt`, `1.5`, `-0.0`, `.inf`, `-.inf`) | YES (byte-for-byte) | Fixed `.inf`/`-.inf` emitter round-trip during finalization |
| Boolean & null nodes (`true`, `false`, `null`, `~`, empty key) | YES (byte-for-byte) | `booleans_and_null`, `empty_values` |
| Lists, maps, nested, inline map in sequence | YES (byte-for-byte) | `list_block_and_flow`, `map_nested`, `inline_map_in_sequence` |
| Multilingual UTF-8 (`en`, `si`, `ta`, `ja`, `ar`, combining marks) | YES (byte-for-byte) | `multilingual_utf8` + `m2_cross_lang_golden.json` |
| Empty values & large payloads (`250`-item UTF-8 list) | YES (byte-for-byte) | `empty_values`, `large_payload` |
| Malformed / disallowed YAML (`\t`, `&`/`*`, `!!python/...`, unclosed `[`, unterminated `"`, dup key, `.nan`) | YES (fail-closed) | All `6` + `.nan` rejected |
| Unknown-field schema validation | YES | `validate_allowed_keys` |
| Real repo benchmark YAML suites | YES | `benchmarks/suites/language_heldout.yaml` & `language_multilingual_heldout.yaml` |
| All 28 `_MULTILINE_HEADS` & `.hcir` S-expr codec | YES (`18/18`) | `codec_acceptance` + `codec_roundtrip_and_limits` |
| Full `sexpr.py` BLAKE3 oracle script | Pending rerun on final SHA | `scripts/compare_python_rust_parity.py` |
