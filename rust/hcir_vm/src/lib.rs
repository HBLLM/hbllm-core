//! Pure-Rust M3/R2 ISA v2 register-unification VM, 16-status ABI & capability
//! compiler, 7-stage verification pipeline, single-owner effect dispatch ledger
//! (`G04`/`A08`), `EventBus`/`Scheduler`/`ExecutiveRuntime` (`G06`), verified
//! `ResponsePlan` streaming (`A11`), and durable workspace-scoped `TurnEngine`
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod abi;
pub mod action_ports;
pub mod capabilities;
pub mod capability_context;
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
pub use action_ports::{
    ActionPort, ActionRequest, ActionRiskClassifier, ConfirmationDecision, ConfirmationGate,
    MockActionTransport, RiskAssessment, ToolHandler, ToolRegistry, ToolResult,
};
pub use capabilities::{
    CapabilityOutcome, CapabilitySyscallRouter, NativeCapabilityRegistry, ALL_84_CAPABILITY_NAMES,
};
pub use capability_context::{
    capability_payload_digest, estimate_requested_steps, extract_idem_key, validate_capability_key,
    validate_capability_node_type, CapabilityAuthoritySnapshot, CapabilityIdemRecord,
    InMemoryScopedPort, ScopedCapabilityPort, CAP_KB_PREFIX, CAP_MEM_PREFIX, MAX_CAP_IDEM_ENTRIES,
    MAX_CAP_KEY_BYTES, RESERVED_CAPABILITY_PREFIXES, RESERVED_NODE_TYPES,
};
pub use effects::{
    ActionDispatchHandle, ActionValidationGateway, AfterReserveHook, DeviceDispatchOwner,
    EffectIntent, EffectLifecycleState, EffectOperationLedger, EffectRecord,
    IndependentOutcomeEvidence, ObservationIngestorHandle, ReconciliationHandle,
    RewardIssuanceHandle, RewardOutboxState, SourceAdminHandle, TransportOutcome,
    TrustedObservationRecord, REWARD_POLICY_VERSION_V1, VERIFIED_SUCCESS_REWARD_MILLI,
};
pub use executive::{
    BusEvent, ConsolidationBatch, ConsolidationRun, ConsolidationState, EpistemicSupport, EventBus,
    ExecutiveRuntime, MessageClass, PublishOutcome, ResponseClaim, ResponsePlan,
    ResponseStreamChunk, ScheduledJob, Scheduler, StreamSession, DEFAULT_MAX_SEEN_EVENTS,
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
