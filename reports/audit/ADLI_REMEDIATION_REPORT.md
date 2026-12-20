# HBLLM — ADLI Remediation Report (Core Closure Batch)

- **Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Code SHA:** `09e9d236c0cab806dfd334cb42e563ff06bec330` (`09e9d236`)
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Assessment Class:** Internal engineering remediation (`independent_external_certification: false`)
- **Supported Storage Profile:** Local single-writer SQLite / in-memory (`multi-process distributed CAS` and `live PostgreSQL` are **`NOT_VERIFIED`**).

## Implemented Changes by Finding

| Package | Findings Addressed | Files Modified / Added | Summary |
| :--- | :--- | :--- | :--- |
| **ADLI-0** | Baseline & inventory | `reports/audit/ADLI_BASELINE_REPORT.md`, `ADLI_FILE_COVERAGE_LEDGER.csv`, `ADLI_FINDING_REGISTER.csv`, `ADLI_ARCHITECTURE.md` | Verified `bd95770b` diagnostics, `kernel status`, and `tests/unit/architecture/` (`67/67`). Inventoried 1,925 tracked files and registered 36 + 3 discovered findings (`ADLI-037..039`). |
| **ADLI-1** | `001`, `002`, `039` | `hbllm/hcir/stores/learner_inbox_store.py`, `hbllm/hcir/learning_loop.py`, `hbllm/hcir/kernel/executive_controller.py`, `hbllm/hcir/skills/library_learner.py` | Added `verify_experience_admission`, wired `receipt_lookup` & `strict_mode` in `KernelExecutiveController`, moved SQLite into `LearnerInboxStore`, enforced `(tenant, principal, world)` scope across inbox/hydration/consolidation, and removed cross-tenant existence leaks. |
| **ADLI-2** | `003`, `006`, `007`, `008`, `038` | `hbllm/hcir/skills/library_learner.py`, `learning_loop.py`, `skills/curriculum.py`, `skills/skill_store.py`, `feedback.py` | Added behavioral validation gate + honest Beta posterior on `LibraryLearner`, marked missing-source compiled skills `non_executable`, added cycle/scope checks + executable bytecode export + `select_next_learning_goal` on `CurricularSkillGraph`, gated `HCIRSkillStore` on `tx.is_committed`, and changed feedback-compiled correction skills to `OBSERVED` pending validation. |
| **ADLI-3** | `004`, `005`, `009`, `010`, `011`, `012`, `037` | `hbllm/hcir/stores/learner_inbox_store.py`, `skills/library_learner.py`, `kernel/executive_runtime.py` | Added durable publication saga intents and `require_durable_commit` guard, independence-group support counting, ack-gated trajectory cursor, `revoke_receipt` tombstone cascade, bounded `max_wake_traces`/`max_pair_comparisons`/`deadline_s`, stopped `terminal_reward=1.0` replay on arbitrary `past_episodes`, and added commit-gated typed per-stage consolidation status. |
| **ADLI-4** | `014`, `015`, `023` | `hbllm/hcir/capabilities/epistemic_curiosity.py`, `plugins/developmental_adapter/self_directed_learner.py` | Enforced hard session query quota separate from dedup deque, commit-ack check, `REPORTED`/`EXTERNAL_DATA` testimony modality (`0.45`), removed ingestion reward; removed canned fallback text & forced `0.95`/zero entropy/confirmed flags; fixed `teach_from_textbook()` wiping prior causal hypotheses. |
| **ADLI-6** | `013`, `021` | `hbllm/hcir/grounding/active_multimodal_learner.py`, `hbllm/hcir/feedback.py`, `hbllm/hcir/snn/plasticity.py` | Staged cross-modal hypotheses (`0.55`) and consolidated skills as `OBSERVED` pending validation, checked commit acks, removed baked `tenant_id` from skill streams, and added finite/bounds guards on feedback ratings and STDP updates. |
| **ADLI-7** | `016`, `017` | `plugins/developmental_adapter/cross_transfer.py`, `plugins/developmental_adapter/blank_brain.py` | Removed hidden-truth `obj.rollable` credit and hardcoded `4.5`/`5.2` ratios; enforced fresh fork-isolated `KernelServices` inside `HCIRMentalSandbox.simulate_stream`. |
| **ADLI-8** | `020`, `034` | `hbllm/serving/studio/learning.py` | Gated synthetic trigger and weight reset behind explicit opt-in flags (`403` by default), enforced finite `[0,1]` score validation, moved synthetic events to `system.evaluation.synthetic`, and replaced fake default synaptic weights with `synaptic_weights_status: "unavailable"`. |

## Discovered Findings During Remediation
1. **`ADLI-037` (P1):** Direct `open_connection` calls in `skills/library_learner.py` (fixed via `LearnerInboxStore`), `world/option_discovery.py` (remaining), and `kernel/governance/policies/owner_rules.py` (remaining).
2. **`ADLI-038` (P0):** `FeedbackAssimilator._build_correction_skill` promoted human corrections straight to `NodeLifecycle.ACTIVE` (fixed).
3. **`ADLI-039` (P0):** `LibraryLearner.query_receipt_status` leaked cross-tenant record existence via `tenant_mismatch_for_receipt` (fixed).
4. **Additional bug fixed in `self_directed_learner.py`:** `teach_from_textbook()` replaced `student.causal_engine.hypotheses`, wiping previously tracked uncertain hypotheses during autonomous reading.

## Honest Remaining Open Scope (Before Full ADLI Certification)
- Full 10-family frozen continual-learning benchmark harness (`benchmarks/adli/`, `ADLI_BENCHMARK_RESULTS.json`) — **OPEN (`ADLI-035`)**
- Empirical evaluator-bound retention/transfer matrix & hidden-truth sentinel (`ADLI-018`, `ADLI-030`, `ADLI-031`) — **OPEN**
- Full control descriptors, causal segmentation, L2→L3→L4 composition verification, ABI dependency pinning (`ADLI-019`, `ADLI-024..027`) — **OPEN**
- Full LICC multilingual/large-scale `ISpanStore` ingestion audit (`ADLI-022`, `ADLI-033`) — **OPEN**
- Moving `open_connection` out of `world/option_discovery.py` and `owner_rules.py` (`ADLI-037` remainder) — **OPEN**
- Multi-process distributed CAS & live PostgreSQL server tests (`ADLI-028`) — **NOT_VERIFIED**
- Full repository 3,600+ test run, `plugins/` full run, and remote CI on pushed final SHA (`ADLI-036`) — **OPEN**
- **Current Merge Recommendation:** **`VERIFIED_INTERNAL_LIMITED`** (core P0 integrity fixes verified locally; full ADLI capability benchmark & remaining packages remain open — do not claim full ADLI completion or external intelligence certification).

