//! Pure-Rust M1 scoped workspace kernel for HBLLM.
//!
//! Zero PyO3, zero Python, zero `unsafe`. Builds directly on `hbllm_hcir_graph`
//! to enforce:
//! - **G13–G16**: Scoped workspace authority, compile-time read/write split,
//!   identical-local-ID isolation, and permanent revocation across regrants.
//! - **G20**: Generation-checked derived-state publication & durable pending work.
//! - **G21–G24**: Language-neutral identity/epistemic kinds, R20A revision
//!   rejection, truth maintenance with cycle protection, versioned envelopes,
//!   and deterministic replay receipts.

#![forbid(unsafe_code)]

pub mod authority;
pub mod contracts;
pub mod delegation;
pub mod ontology;
pub mod publication;
pub mod receipt;
pub mod runtime;
pub mod store;
pub mod tiers;

pub use authority::{
    compute_response_digest, infer_historical_receipt_kind, is_recognized_receipt_kind,
    validate_extension_key, CommitPort, DurableReplayRecord, GrantEpoch, Host, KernelError,
    NodeContribution, NodeOwner, Partition, ReadView, RecoveryCapability, RecoveryContext,
    RecoveryOp, RecoveryReceipt, WorkspaceHandle, INTEGRATED_TURN_RECEIPT_KIND, MAX_REPLAY_RECORDS,
    RECEIPT_SCHEMA_VERSION, RESERVED_REPLAY_EXT_PREFIX, VM_TURN_RECEIPT_KIND,
};
pub use contracts::{
    scan_bootstrap_manifest, select_metacognitive_action, validate_bootstrap_asset,
    validate_promotion, BootstrapAsset, BootstrapManifest, BootstrapProfile, CandidatePromotion,
    ComputeProvider, CpuReferenceProvider, EpistemicCondition, ErasureFence, ExecutionBudget,
    ExpirationAction, MetacognitiveAction, OriginTag, ProviderError, RetentionClass,
    RetentionPolicy, RetentionRegistry,
};
pub use delegation::{
    verify_legacy_tenant_matches, DelegatedScope, DelegationAuthority, DelegationToken,
    DeploymentProfile, IdentityAuthority, IdentitySelector, LegacyAliasMap, PrincipalMembership,
};
pub use ontology::{
    ClaimKind, Envelope, EvidenceId, RelationId, ReplayEvent, ReplayOutcome, ReplayPackage,
    ReplayReceipt, RoleId, SupportEntry, SupportSnapshot, SymbolId, TruthMaintenance,
    CAPABILITY_ABI_VERSION, CODEC_VERSION, SCHEMA_VERSION, STORAGE_VERSION,
};
pub use publication::{
    DerivedWorkTicket, DocumentState, DurableDeletionReceipt, DurableIndexReceipt, ProjectionKind,
    PublicationLedger, PublishOutcome, TicketOperation,
};
pub use receipt::{
    validate_typed_receipt_payload, IntegratedTurnReceiptPayload, ReceiptActionStatus,
    ReceiptFusedSummary, ReceiptMeaning, ReceiptScriptTag, ReceiptToken, VmTurnReceiptPayload,
    LEGACY_TURN_V0_RECEIPT_KIND,
};
pub use runtime::{AbsenceVerifier, ProjectionTransformer, TxOutcome, WorkspaceRuntime};
pub use store::{
    acquire_file_lock, DurablePublicationStore, DurableWorkspaceStore, PreparedRecoveryChoice,
};
pub use tiers::{
    BrainView, DocumentManifest, DurableEventJournal, ImportAuditRecord, JournalEntry,
    MetadataView, NativeOntologyStore, NativeSpanStore, PersistentGraph, PreferenceEntry,
    RedirectEntry, RedirectResolution, ScopedPreferenceStore, SplitMergeEvent, SplitMergeKind,
    SymbolLifecycle, SymbolRecord, TierKind, TieredWorkspaceStore, VerbatimSpan, WorkingView,
    RESERVED_PREFERENCE_METADATA_KEYS,
};
