# HBLLM — ADLI Architecture & Existing-Subsystem Mapping

This cycle implements **Autonomous Developmental Learning Intelligence (ADLI)** strictly as an upgrade of the existing **HCIR Cognitive OS** without creating any competing cognitive engine, memory store, skill library, ontology, or authority.

## Unified Data Flow
```mermaid
flowchart TD
    A[ExecutionReceipt / Observation / Feedback] --> B[verify_experience_admission & Scope Check]
    B -->|Unissued, tampered, mismatched, non-finite, goal_verified=False| R[Reject / Unknown / Non-executable]
    B -->|Admitted| C[LearnerInboxStore / TieredWorkspace]
    C --> D[LibraryLearner Wake Buffer & Support Ledger]
    D --> E[Bounded Anti-Unification & Static verify_stream]
    E --> F[Behavioral Validation Gate]
    F -->|Failed or Strict Unvalidated| Q[OBSERVED Candidate / Quarantined]
    F -->|Passed| G[Publication Saga Intent & Multi-Tier Commit]
    G -->|Rejected or Partial| Q
    G -->|All ACK Durable| H[ACTIVE Versioned SkillNode]
    H --> I[CurricularSkillGraph DAG Index & CALL]
    H --> J[Revoke / Tombstone Cascade]
```

## Subsystem Mapping
| ADLI Contract Surface | Existing HBLLM Module Extended | Key Invariants Added |
| :--- | :--- | :--- |
| Experience & receipt admission | `hbllm/hcir/learning_loop.py`, `hbllm/hcir/kernel/executive_controller.py` | `verify_experience_admission`, issued `ExecutionReceiptLookup`, `goal_verified`, finite reward, non-executable missing-source tagging |
| Durable wake inbox & support ledger | `hbllm/hcir/stores/learner_inbox_store.py` (new sanctioned store) | Moves SQLite out of `skills/library_learner.py`; `(tenant, principal, world)` isolation, no existence leaks, revocation tombstones, saga intents |
| Wake–sleep library learning | `hbllm/hcir/skills/library_learner.py` | Fail-closed hydration/consolidation scope, bounded quotas/pair budgets, ack-gated trajectory cursor, behavioral validation gate, honest Beta posterior, `revoke_receipt` |
| Curricular skill DAG | `hbllm/hcir/skills/curriculum.py` | Cycle detection, scope fields, Beta(1,1) outcome posterior, executable bytecode export, `select_next_learning_goal` |
| Skill store commit safety | `hbllm/hcir/skills/skill_store.py` | Verify `tx.is_committed` before populating `_records` or returning motor nodes |
| Offline consolidation & replay | `hbllm/hcir/kernel/executive_runtime.py` | Never replay `past_episodes` with `terminal_reward=1.0`; typed stage outcomes; commit-gated marker & completion journal |
| Curiosity & testimony | `hbllm/hcir/capabilities/epistemic_curiosity.py` | Hard session query quota separate from dedup deque; commit-ack check; reported testimony modality (confidence `0.45`); no ingestion reward |
| Multimodal & feedback | `hbllm/hcir/grounding/active_multimodal_learner.py`, `hbllm/hcir/feedback.py`, `hbllm/hcir/snn/plasticity.py` | Candidate `OBSERVED` staging pending validation; no baked `tenant_id` in streams; finite rating/reward/timestamp guards |
| Serving controls | `hbllm/serving/studio/learning.py` | Fail-closed `403` without opt-in flags on synthetic trigger & weight reset; finite `[0,1]` score validation; no fabricated default weights |
| Developmental plugin | `plugins/developmental_adapter/{self_directed_learner,cross_transfer,blank_brain}.py` | No canned fallback text or forced `0.95`/zero entropy; preserves prior hypotheses; no oracle `obj.rollable` credit or hardcoded `4.5`/`5.2`; fork-isolated services |

