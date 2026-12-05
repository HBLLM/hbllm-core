# Rule: Governance, Out-of-Core I/O & Quality Ratchets (ADR 008 & ADR 009)

Every change touching `hbllm/hcir/**`, `hbllm/serving/**`, `hbllm/runtime/**`, or `hbllm/security/**` must preserve ADR 008 out-of-core I/O invariants, ADR 009 normative governance, and static-analysis ratchets.

## 1. Epistemic Usage Firewall & Normative Hierarchy (ADR 009)
- **Taint Isolation:** Inputs marked `EpistemicModality.FICTIONAL` / `KnowledgeUsage.non_executable` may inform prose or stylistic constructions only. They must **never** commit world `BeliefNode`s, causal laws, or executable `SkillNode`s.
- **Normative Precedence (`Tier 0 > 1 > 2 > 3`):** Never bypass `NormativeEvaluator` (`hbllm/hcir/kernel/normative.py`), `NormativeMonotonicityVerifier` in `create_default_pipeline()`, or `CommandDispatcher` pre-execution gating.
- **Principal & Privacy Safety:** Enforce `PrincipalContext` anti-spoofing, `DelegationGrant` scope checks, and read-privacy filters on all multi-tenant kernel and serving entry points.

## 2. Out-of-Core Large-Scale I/O (ADR 008)
- **Zero Unbounded RAM Growth:** Never load multi-document raw payloads or global inverted posting lists into process RAM. Stream, store, and query large corpora through `ISpanStore` (`SQLiteSpanStore` / `PostgresSpanStore`), disk-backed `HybridSpanIndex`, and `HierarchicalCorpusIndex`.
- **Bounded Context & Verified DAG Synthesis:** Keep synthesis inputs bounded (`<= 8k` `SynthesisContext` tokens in `OutputCompiler`, `<= 16,384` hard ceiling for optional bounded transducers) and validate cross-unit contracts via `ContractRegistry` + `ContradictionOperator`.

## 3. Module Size & Static Analysis Ratchets
- **LOC Budget:** Keep newly created or refactored modules strictly `<= 2,600` LOC (`MAX_NEW_MODULE_LINES = 2600`, enforced by `tests/unit/architecture/test_loc_budget.py`; `hbllm/hcir/world/**` trending `<= 1,200` LOC).
- **Strict `mypy` Overrides:** Keep strict type safety green across `hbllm.hcir.stores.*`, `hbllm.hcir.kernel.*`, `hbllm.runtime.bootstrap`, `hbllm.runtime.store_wiring`, and `hbllm.serving.cognitive_registry`.

