//! Pure-Rust M3/R2 ISA v2 register-unification VM, 16-status ABI & capability
//! compiler, 7-stage verification pipeline, single-owner effect dispatch ledger
//! (`G04`/`A08`), `EventBus`/`Scheduler`/`ExecutiveRuntime` (`G06`), verified
//! `ResponsePlan` streaming (`A11`), and durable workspace-scoped `TurnEngine`
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod abi;
pub mod capabilities;
pub mod capability_handlers;
pub mod effects;
pub mod executive;
pub mod registers;
pub mod turn;
pub mod verification;
pub mod vm;

pub use abi::{
    intersect_modes, BranchMode, CapabilityClass, CapabilityCompiler, CapabilityManifest,
    CognitiveMode, CognitiveStatus, CompiledCapabilityRoute, ProviderRegistry,
    ScopedBudgetEnforcer,
};
pub use capabilities::{
    CapabilityOutcome, CapabilitySyscallRouter, NativeCapabilityRegistry, ALL_84_CAPABILITY_NAMES,
};
pub use effects::{
    ActionDispatchHandle, ActionValidationGateway, AfterReserveHook, DeviceDispatchOwner,
    EffectIntent, EffectLifecycleState, EffectOperationLedger, EffectRecord,
    IndependentOutcomeEvidence, ObservationIngestorHandle, ReconciliationHandle,
    RewardIssuanceHandle, RewardOutboxState, SourceAdminHandle, TransportOutcome,
    TrustedObservationRecord,
};
pub use executive::{
    BusEvent, ConsolidationBatch, ConsolidationRun, ConsolidationState, EpistemicSupport, EventBus,
    ExecutiveRuntime, ResponseClaim, ResponsePlan, ResponseStreamChunk, ScheduledJob, Scheduler,
    StreamSession,
};
pub use registers::{CallFrame, CallStack, RegisterFile};
pub use turn::{
    build_turn_response, compute_combined_digest, map_kernel_error, stage_turn_nodes, ActionStatus,
    MemoryUpdate, SensorObservation, TurnEngine, TurnError, TurnRequest, TurnResponse,
    TurnStageHook, SENSOR_NODE_PREFIX, VM_TURN_RECEIPT_KIND,
};
pub use verification::{
    VerificationContext, VerificationPipeline, VerificationStageKind, VerificationVerdict,
};
pub use vm::{DenyAllSyscalls, HcirVm, SyscallRouter, TraceStep, VmConfig, VmError, VmResult};
