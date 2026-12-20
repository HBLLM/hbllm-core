# HBLLM — Native Cognitive Intelligence Optimization (NCIO) Architecture & Runtime Wiring

- **Baseline Revision:** `89c04d739b9e5b8e4294927e827c17aafb82aa36`
- **Design Principle:** Extend existing canonical HCIR contracts (`MeaningIR`, `ReasoningProblem`, `CognitiveResult`, `FrozenGraphView`, `WorldBeliefNode`, `TransactionManager`, `ExecutiveRuntime`, `LibraryLearner`, `BeliefTreePlanner`); introduce zero parallel cognitive engines, zero external LLM calls in `hbllm/hcir/**`, and preserve Pure-HCIR state ownership.

---

## 1. End-to-End Runtime Topology & Production Wiring

```mermaid
flowchart TD
    subgraph Ingress["Public Ingress & Outer Shell"]
        API["api.py / mcp_server.py / cli"] --> DS["DialogueService (hbllm/runtime/dialogue_service.py)"]
        OBS["Multimodal Sensors / LiveMultimodalStream"] --> BUS["ObservationBus / GroundingBridge"]
    end

    subgraph Language["LICC Language Path (Pure-HCIR)"]
        DS -->|"TurnContext (tenant, principal, session)"| MLR["MultilingualLanguageRuntime"]
        MLR -->|"tokenize_lossless + English/SI/TA"| MIR["MeaningIR (v1)"]
        MIR -->|"lower_meaning_ir / Bridge"| MRB["MeaningReasoningBridge & meaning_reasoning.py"]
        MIR -->|"Preflight (Command)"| CD["CommandDispatcher + NormativeEvaluator"]
        MRB --> RP["ResponsePlanner + ClaimVerifier"]
    end

    subgraph Cognition["Formal Reasoning, World & Executive Loop"]
        BOOT["build_cognitive_system (bootstrap.py)"] --> ER["ExecutiveRuntime / KernelExecutiveController"]
        ER -->|"reason_for_cycle"| URR["UnifiedReasoningRuntime"]
        URR -->|"FrozenGraphView (Target: Scoped/Lifecycle-Filtered)"| REG["OperatorRegistry (16+ Operators)"]
        REG -->|"CognitiveResult -> HCIRTransaction"| TM["TransactionManager (7-Stage Pipeline)"]
        BUS -->|"ObservationEnvelope"| AEE["AutonomousEpistemicEngine"]
        AEE -->|"5-Stage CorticalPipeline"| PLAN["UniversalSymbolicPlanner / BeliefTreePlanner"]
    end

    subgraph Knowledge["Memory, Skills & Substrate"]
        TM -->|"Atomic Commit + WAL"| TW["TieredWorkspace (working/brain/persistent/meta)"]
        ER -->|"ExecutionReceipt + source_stream"| LL["LearningLoopEngine & LibraryLearner"]
        LL -->|"Verified SkillNode"| TW
        TW <-->|"PyO3 Parity"| RUST["10 Rust Crates (hcir_graph, simulation_engine, ...)"]
    end
```

---

## 2. Canonical Dataflow Traces (Actual Runtime at `89c04d73`)

### Flow A: Natural Language → MeaningIR → Grounding → Reasoning → ResponsePlan
1. **Ingress (`DialogueService.process_dialogue`):** Wraps request in signed `TurnContext` (`tenant_id`, `speaker_id`, `session_id`, `principal`). *Gap (`NCIO-013`/`NCIO-032`):* `ObservationEnvelope` path bypasses `TurnContext`, and `_is_natural_question` scans `CONSTRUCTION` nodes across tenants.
2. **Parsing (`MultilingualLanguageRuntime`):** Produces `ParseResult` + versioned `MeaningIR` (`meaning_ir/v1`).
3. **Preflight & Grounding (`GroundingResolver` + `ReferenceResolver.fork_overlay`):** Purely stages entity/mention bindings (`commit_staged=False`), checking `CommandDispatcher.preflight_check` before execution.
4. **Reasoning (`meaning_reasoning.py` / `meaning_lowering.py` vs `UnifiedReasoningRuntime`):**
   - Currently split: `DialogueService` routes language queries through `meaning_reasoning.py` + `gateway.py` (4-valued `TruthState`), while `KernelExecutiveController` invokes `UnifiedReasoningRuntime` over `FrozenGraphView`.
   - *NCIO-1 Target:* Unify via a canonical typed adapter from `MeaningIR` + scoped evidence bundle into `ReasoningProblem` -> `UnifiedReasoningRuntime` (fast-pathing simple queries, invoking formal operators for multi-hop/causal/quantitative/plan problems) and mapping proof-backed `ClaimIdentity` / `TruthState` back to `ResponsePlanner`.
5. **Realization & Verification (`ResponsePlanner` -> `ClaimVerifier` -> `ResponseVerifier`):** Extracts typed `ClaimRecord`s (`relation`, `spatial_rel`, `temporal_cues`, `quantifier`, `modality_strength`). *Gap (`NCIO-034`):* `ClaimVerifier` falls through on `TABLE` when `auto_repair=False` and `ResponseVerifier` returns pre-repair metrics.

### Flow B: ObservationEnvelope → World State / Evidence → Inference → Planning → Governance → Execution → Receipt → Learning
1. **Perception (`ObservationEnvelope` / `CorticalGroundingBridge`):** Validates sensor payload and lifts observations into `Percept`s. *Gap (`NCIO-021`/`NCIO-031`/`NCIO-035`):* `ObservationEnvelope` allows `NaN` timestamps/scales, `Calibration` promotes `NaN` to `0.999`, and `LiveMultimodalStream` mixes `time.monotonic()` with `frame_count * 0.1`.
2. **World Belief & Causal Model (`WorldBeliefGraph`, `TransitionKnowledgeBase`, `BaseCausalDiscoveryEngine`):**
   - *Gap (`NCIO-008`–`010`, `032`):* `WorldBeliefGraph` uses additive uncalibrated updates; `BaseCausalDiscoveryEngine` falsifies on missing `did_move`; `SpikingEligibilityTracker` promotes 2 coincidences straight to `TransitionKnowledgeBase.record_causal_rule`; `TransitionKB` shallow-copies cached `TransactionOperation`s mutated across tenants.
3. **Planning (`UniversalSymbolicPlanner` / `BeliefTreePlanner` / `ActiveInferenceEngine`):**
   - *Gap (`NCIO-015`, `016`, `033`):* `BeliefTreePlanner` overrides low budgets with `max(16, num_simulations)`; `ActiveInferenceEngine` invents `info_gain=0.4`, `future_val=0.8`; `UniversalSymbolicPlanner` `exhausted_fallback` returns `candidates[0]` without safety vetting.
4. **Governance & Commit (`TransactionManager` + 7-Stage Pipeline + `CommandDispatcher`):**
   - Enforces `ConstitutionalVerifier`, `NormativeMonotonicityVerifier`, `CommitAuthorityRegistry`.
   - *Gap (`NCIO-025`–`027`):* `NormativeEvaluator.verify_constraint_mutation` ignores `MODIFY_NODE`; `TransactionManager.rollback` passes `context=None` failing strict mode; sandbox audit hook allows `open(int_fd)`.
5. **Execution & Learning (`HCIRInterpreter` -> `ExecutionReceipt` v4 -> `LearningLoopEngine` / `LibraryLearner`):**
   - *Gap (`NCIO-013`, `014`, `023`, `030`):* `Opcode.UNIFY` in `execute()` omits tenant filtering; `ExecutiveController` passes unconditional `user_reward=1.0`; `SkillCompiler` marks skills `ACTIVE` on static verification alone; `LibraryLearner` SQLite inbox uses a global `receipt_key` unique index across tenants.

---

## 3. Target Extension Strategy (No Parallel Architecture)

| Package    | Canonical Contracts Extended                                                                                                 | Existing Subsystems Reused (Not Duplicated)                                                                               |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **NCIO-1** | `CognitiveResult`, `FrozenGraphView`, `ProvenanceChain`, `DeductionOperator`, `MeaningReasoningBridge`                       | `UnifiedReasoningRuntime`, `OperatorRegistry`, `term_algebra.py`, `TruthState`                                            |
| **NCIO-2** | `EvidenceRecord`, `WorldBeliefNode` (log-space posterior + dependence groups), `CausalHypothesis`, `TransitionKnowledgeBase` | `WorldBeliefGraph`, `BaseCausalDiscoveryEngine`, `EpistemicExperimentSelector`, `TransactionManager`                      |
| **NCIO-3** | `ReasoningBudget`, `OperatorSelectionScore`, `KernelExecutiveController` cycle receipt correlation                           | `KernelExecutiveController`, `ExecutiveRuntime`, `KernelInstructionScheduler`, `CognitiveBudget`, `ActiveInferenceEngine` |
| **NCIO-4** | `SkillNode` lifecycle (`OBSERVED->VALIDATED->ACTIVE`), `SkillCompiler`, `LibraryLearner`                                     | `LibraryLearner` (Plotkin LGG + MDL + inbox), `BaseCausalDiscoveryEngine`, `OptionDiscovery`                              |
| **NCIO-5** | `BeliefTreePlanner`, `HierarchicalPlanDecision`, `SimulationOperator`, `UniversalSymbolicPlanner`                            | `planning/` (`universal`, `belief_tree`, `hierarchical`, `plan_composer`, `tamp_rrt`, `contract_registry`)                |
| **NCIO-6** | `ObservationEnvelope`, `ActionValidationGateway`, `DialogueService`, `MeaningReasoningBridge`                                | `grounding/contracts/*`, `grounding/actions/*`, `grounding/tracking/*`, `language/*`                                      |
| **NCIO-7** | `hbllm/benchmarks/`, disjoint evaluation manifests, mutation harnesses                                                       | `hbllm.benchmarks.*`, `final_release_eval.py`, `benchmarks/suites/*.yaml`                                                 |

