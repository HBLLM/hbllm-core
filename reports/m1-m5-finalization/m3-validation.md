# M3 — VM Execution & Failpoint Validation (`PHASE 4`)

- **Milestone Decision:** **`PASS_LOCAL_PENDING_HOSTED_CI`**
- **Scope:** Pure-Rust ISA v2 register-unification VM (`hbllm_hcir_vm`, `#![forbid(unsafe_code)]`, zero Python/PyO3).

## 1. Instruction-Set & Execution Audit Matrix

| Requirement | Implementation | Evidence | Status |
| :--- | :--- | :--- | :--- |
| 12-opcode ISA v2 completeness | `rust/hcir_codec/src/bytecode.rs`, `rust/hcir_vm/src/vm.rs` | `hbllm_hcir_vm` unit/integration tests + `codec_acceptance` | PASS_LOCAL |
| Register semantics (`$r0..$r7`) | `rust/hcir_vm/src/vm.rs` | `capability_matrix_84_acceptance` & VM unit suites | PASS_LOCAL |
| Bounded call stack & resource limits | `StreamLimits`, `MAX_CALL_DEPTH`, step budgets | `codec_roundtrip_and_limits` + VM resource exhaustion tests | PASS_LOCAL |
| Syscall routing & 84-capability matrix | `rust/hcir_vm/src/capability_handlers.rs` | `capability_matrix_84_acceptance`: `83` active + `1` intentional fail-closed (`code.python_ast`) | PASS_LOCAL |
| Deterministic execution traces | `rust/hcir_vm/src/turn.rs` | `replay_and_sleep_consolidation` (`3/3`) | PASS_LOCAL |
| Idempotent turn execution | `EffectOperationLedger`, `VM_TURN_RECEIPT_KIND` | `vm_effects_and_executive`, `replay_and_sleep_consolidation` | PASS_LOCAL |
| Capability enforcement | `hbllm_hcir_kernel::authority::Host` + `auth.rs` | `scoped_capability_isolation`, `learning_lifecycle_and_security` | PASS_LOCAL |
| Cancellation & failure recovery | `ExecutiveRuntime`, `DeviceDispatchOwner` | `delegation_reward_plugins_failpoints`, `dialogue_stream_failpoints` | PASS_LOCAL |

## 2. Failpoint Matrix (`--features failpoints`, macOS APFS)

| Scenario | Test Suite | Result |
| :--- | :--- | :--- |
| Interrupted execution (`SIGABRT` post-commit) | `node_crash_recovery_failpoints` | PASS (included in `19/19`) |
| Duplicate execution requests / replay | `replay_and_sleep_consolidation`, `multimodal_replay_noop` | PASS |
| Lost acknowledgements (non-resend) | `delegation_reward_plugins_failpoints`, `m4_hand_eye_loop` | PASS |
| Partial state updates / rollback | `collection_document_recovery_failpoints`, `learning_lifecycle_and_security` | PASS |
| Resource exhaustion & bounds | `hbllm_hcir_kernel` failpoints (`124` unique) | PASS |
| Invalid instructions / Rule-0 / NaN | `hbllm_hcir_codec` (`18/18`) | PASS |
| Unauthorized effects | `multimodal_ingress_and_auth`, `scoped_capability_isolation`, `m4_hand_eye_loop` | PASS |
| Process interruption & recovery | `standalone_node_full_acceptance`, `node_crash_recovery_failpoints` | PASS |

**Residual gate:** Hosted Linux `ext4` CI rerun of `rust` and `strict-release-gate` on the final pushed SHA.
