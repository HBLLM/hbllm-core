# Rule: Rust-First Core & Pure-Rust Migration

HBLLM's Cognitive Core (`hbllm/hcir/**`, `hbllm/runtime/**`, out-of-core stores, and Layer-0 ALUs) is actively migrating toward a **standalone Pure-Rust engine** under `core/rust/`, with Python retained strictly as an outer control/plugin layer during transition (CLI, FastAPI, Hugging Face datasets, PyTorch CUDA/MPS GPU encoders).

## 1. Rust-First Directive for New Core Updates
- **Build Core Hot Paths in Rust First:** Whenever adding or substantially optimizing Layer-0 ALUs, storage/indexing backends, event-log compaction/replay, binary snapshotting, text/proposition/construction parsers, graph traversal, unification, VM opcodes, or cortical operators, implement the primary engine in `core/rust/` and expose thin PyO3 bindings rather than adding heavy pure-Python loops.
- **Shrink Python Core Over Time:** Prefer moving ownership from Python into Rust crates cleanly along stable ABI boundaries instead of piling new pure-Python state machinery onto `hbllm/hcir/`. Existing pure-Python paths remain parity fallbacks only until full Rust cutover.
- **Multi-Target Readiness:** Design `core/rust/` core libraries without Python/GIL assumptions inside pure-Rust crates (`cdylib` PyO3 wrappers separate from pure-Rust `rlib` core crates), enabling standalone Rust binaries/daemons and C/UniFFI embedding (mobile Flutter / server backends).

## 2. Target Pure-Rust Migration Sequence (`R0`–`R4`)
1. **`R0` Storage, Snapshots & Search (`hcir_graph`, `semantic_search`):** Zero-copy binary graph snapshots (`serde`/`bincode`/`rkyv`), streaming event compaction without Pydantic deserialization overhead, native disk-backed full-text/symbol search (Tantivy/embedded KV) removing row-per-token SQLite bottlenecks.
2. **`R1` Parsing & Reading Acquisition (`concept_extract`, `tokenizer`):** Multi-threaded `rayon` discourse segmentation, coreference, proposition extraction, and construction pattern matching inside a single GIL-free Rust process.
3. **`R2` Kernel & ISA v2 VM:** Native `HCIRInterpreter` (`$r0..$r7`, `UNIFY`, `CALL`/`RETURN`, `FORK`/`MERGE`), `TransactionManager`, `ConstitutionalVerifier`, and ADR 009 taint firewall in Rust.
4. **`R3` Cortical Loop & Reasoning (`simulation_engine`, `structure_matcher`, `compute_kernel`):** Move `CorticalPipeline` stages, active inference scheduling, planning, and reasoning operators into pure Rust.
5. **`R4` Standalone Runtime & Thin Outer ML Shell:** Ship `hbllm-core` standalone Rust server/CLI/FFI runtime while keeping PyTorch CUDA/MPS GPU encoders and Hugging Face data connectors as optional external adapters.

## 3. Rust Engineering & Parity Gates
- Keep pure-Rust logic free of `unsafe` unless strictly justified and isolated behind safe APIs; pass `cargo test` and `cargo clippy --all-targets -- -D warnings`.
- Every PyO3-exposed crate must keep ABI/parity checks green (`tests/unit/architecture/test_rust_abi_version.py`, parity tests) and avoid breaking `maturin develop --release` builds.

