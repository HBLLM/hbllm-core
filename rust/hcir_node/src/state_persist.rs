//! Scoped single-authority persistence for `hbllm-node` (`G14`, `G15`, `AGENTS.md` §1.1/1.5/1.9).
//!
//! Replaces the parallel global `node_state.json` store with:
//! - [`ScopedWorkspacePort`]: wraps a caller-scoped [`WorkspaceRuntime`] where
//!   - **cognitive knowledge** (skills, claims, tracked objects, affordances, causal laws,
//!     preferences) lives as homoiconic `FastNode`s inside `GraphState`, and
//!   - **operational state** (`feedback_gate`, `receipt_inbox`, `emotion`, `scheduler`,
//!     `devices`, `collections`, `interventions`, `mailboxes`, `proactive_alerts`,
//!     `consolidation_runs`) lives inside `optional_extensions[WORKSPACE_STATE_EXT_KEY]`.
//!   - **Zero `tenant_id` or `SessionKey` arguments** appear on any port method!
//! - [`AdminDirectory`]: non-cognitive partition registry (`admin_directory.json`) solely
//!   for admin tenant/intervention enumeration.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hbllm_hcir_cognition::{
    claim_to_graph_ops, hydrate_promotion_governor, hydrate_reasoning_engine,
    inactive_claims_from_graph, node_to_preference, preference_node_id, preference_to_node,
    retract_claim_in_graph, skill_to_graph_ops, supersede_claim_in_graph, ClaimEntry,
    DurableReceiptInbox, FeedbackDisposition, FeedbackOutcome, InducedSkill, LearningFeedbackGate,
    PendingIntent, PromotedSkill, PromotionGovernor, ReasoningEngine,
};
use hbllm_hcir_kernel::{
    CandidatePromotion, KernelError, Partition, PreferenceEntry, ReadView, WorkspaceHandle,
    WorkspaceRuntime, RESERVED_PREFERENCE_METADATA_KEYS,
};
use hbllm_hcir_vm::Scheduler;
use serde::{Deserialize, Serialize};

use crate::auth::{SessionKey, VerifiedGrant};
use crate::hcir_handlers::InterventionRecord;
use crate::server::EmotionEntry;

/// Reserved `optional_extensions` key holding per-partition operational state inside
/// the partition's own `WorkspaceRuntime` snapshot.
pub const WORKSPACE_STATE_EXT_KEY: &str = "hcir.workspace_state.v1";

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Unambiguous, collision-free snapshot path bound to all three components of `Partition`
/// (`tenant_id`, `workspace_id`, `principal_id`) via `partition.canonical_id()`.
/// Matches `SnapshotBody::owner_partition` 1:1 so two principals never collide.
pub fn partition_snapshot_path(data_dir: &Path, partition: &Partition) -> PathBuf {
    let digest = blake3::hash(partition.canonical_id().as_bytes()).to_hex();
    data_dir.join(format!("ws_{}.snap", &digest[..32]))
}

/// Durable scoped agent delegation job persisted inside `WorkspaceOperationalState` (`W03`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentDelegationJob {
    pub job_id: String,
    pub agent_id: String,
    pub task: String,
    pub status: String,
    pub narrowed_scopes: Vec<String>,
    pub deadline_ms: u64,
    pub step_budget: u64,
    pub idempotency_key: Option<String>,
    pub payload_digest: String,
    pub receipt_digest: String,
    pub worker_claim_token: Option<String>,
    pub result: Option<serde_json::Value>,
    pub created_at_ms: u64,
    #[serde(default)]
    pub agent_generation: u64,
    #[serde(default)]
    pub claimed_by_principal: Option<String>,
    #[serde(default)]
    pub claim_expires_at_ms: Option<u64>,
}

/// Non-cognitive partition index persisted to `<data_dir>/admin_directory.json`
/// solely for admin enumeration (`GET /v1/admin/tenants`, `/v1/admin/interventions`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AdminDirectory {
    pub partitions: BTreeSet<SessionKey>,
}

/// Per-partition operational state persisted atomically inside the partition's own
/// `WorkspaceRuntime` snapshot under [`WORKSPACE_STATE_EXT_KEY`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkspaceOperationalState {
    pub emotion: Option<EmotionEntry>,
    pub devices: BTreeMap<String, serde_json::Value>,
    pub scheduler: Scheduler,
    pub mailboxes: Vec<serde_json::Value>,
    pub proactive_alerts: Vec<serde_json::Value>,
    pub consolidation_runs: u64,
    pub collections: BTreeMap<String, BTreeSet<String>>,
    pub interventions: BTreeMap<String, InterventionRecord>,
    pub feedback_gate: LearningFeedbackGate,
    pub receipt_inbox: DurableReceiptInbox,
    #[serde(default)]
    pub agents: BTreeMap<String, serde_json::Value>,
    /// Monotonic incarnation counter surviving agent unregister/re-register (`S4`).
    #[serde(default)]
    pub agent_generations: BTreeMap<String, u64>,
    #[serde(default)]
    pub agent_jobs: BTreeMap<String, AgentDelegationJob>,
    #[serde(default)]
    pub modality_buffers: BTreeMap<String, Vec<serde_json::Value>>,
    #[serde(default)]
    pub prototypes: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub twin_state: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub capability_idem: BTreeMap<String, hbllm_hcir_vm::CapabilityIdemRecord>,
    #[serde(default)]
    pub capability_idem_seq: u64,
    #[serde(default)]
    pub capability_idem_floor_seq: u64,
    #[serde(default)]
    pub capability_idem_window_ms: u64,
    #[serde(default)]
    pub evicted_idem_digests: BTreeSet<String>,
    #[serde(default)]
    pub replay_window_requires_reconciliation: bool,
    #[serde(default)]
    pub device_presence: BTreeMap<String, crate::presence_registry::DevicePresenceRecord>,
    #[serde(default)]
    pub applied_reward_ops: BTreeSet<String>,
    #[serde(default)]
    pub applied_reward_evidence: BTreeMap<String, (f64, String)>,
    #[serde(default)]
    pub applied_reward_policy_versions: BTreeMap<String, String>,
    #[serde(default)]
    pub reward_policy_version: String,
    #[serde(default)]
    pub cumulative_verified_reward: f64,
    #[serde(default)]
    pub last_consolidation: Option<ConsolidationSummary>,
    #[serde(default)]
    pub completed_consolidation_runs: BTreeSet<String>,
    #[serde(default)]
    pub consolidation_history: BTreeMap<String, ConsolidationSummary>,
    #[serde(default)]
    pub pending_collection_uploads: BTreeMap<String, PendingCollectionUpload>,
    #[serde(default)]
    pub collection_memberships: BTreeMap<String, BTreeMap<String, CollectionMembershipEntry>>,
    #[serde(default)]
    pub deleted_collections: BTreeSet<String>,
    #[serde(default)]
    pub session_history: BTreeMap<String, Vec<serde_json::Value>>,
    #[serde(default, alias = "task_observations")]
    pub verified_outcomes: BTreeMap<String, VerifiedOutcomeRecord>,
    /// Persistent multilingual `hcir_cognition::DialogueState` per `session_id` (bounded LRU).
    #[serde(default)]
    pub dialogue_states: BTreeMap<String, hbllm_hcir_cognition::DialogueState>,
    /// True LRU recency order for `dialogue_states` / `pending_actions` (oldest at front, MRU at back).
    #[serde(default)]
    pub dialogue_session_order: Vec<String>,
    /// Active slot-filling action drafts per `session_id`.
    #[serde(default)]
    pub pending_actions: BTreeMap<String, PendingActionDraft>,
    /// Workspace-trained `hcir_cognition::ConstructionGrammar` (anti-unified & Pattern F),
    /// dual-synced atomically with typed `hcir.mind.v2` `construction_node`s inside `GraphState`.
    #[serde(default)]
    pub construction_grammar: hbllm_hcir_cognition::ConstructionGrammar,
    /// Optional metadata per learned `ConstructionTemplate::id`.
    #[serde(default)]
    pub construction_meta: BTreeMap<String, LearnedConstructionMeta>,
    /// Zero-hardcoding non-self-reinforcing `(utterance <-> verified_response)` memory
    /// with unsupervised IDF/BM25 stopword discovery and LCS variable template induction.
    #[serde(default)]
    pub experience_memory: hbllm_hcir_cognition::ExperienceMemory,
    /// Persistent per-partition telemetry from SNN visual/audio perception gate ensembles.
    #[serde(default)]
    pub snn_media_gate: SnnMediaGateTelemetry,
}

/// Persistent per-partition telemetry emitted by `VisualPerceptionEnsemble` and
/// `AudioPerceptionEnsemble` on live `/v1/multimodal/observe` and `/v1/video/submit` ingress.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SnnMediaGateTelemetry {
    pub visual_frames_gated: u64,
    pub visual_frames_fired: u64,
    pub audio_chunks_gated: u64,
    pub audio_chunks_fired: u64,
    pub urgent_events: u64,
    pub last_visual_event: Option<String>,
    pub last_audio_event: Option<String>,
    pub last_visual_urgency: f64,
    pub last_audio_urgency: f64,
}

/// Language-blind active action draft tracking required/optional slots across turns.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PendingActionDraft {
    pub action_id: String,
    pub template_id: String,
    pub intent: String,
    pub capability: String,
    pub language_tag: String,
    #[serde(default)]
    pub slots: BTreeMap<String, String>,
    #[serde(default)]
    pub required_slots: Vec<String>,
    #[serde(default)]
    pub optional_slots: Vec<String>,
    #[serde(default)]
    pub awaiting_confirmation: bool,
    #[serde(default)]
    pub status: String,
}

/// Metadata attached to a workspace-trained `hbllm_hcir_cognition::ConstructionTemplate`,
/// shared 1:1 with homoiconic `hcir.mind.v2` `construction_node` records.
pub type LearnedConstructionMeta = hbllm_hcir_cognition::ConstructionNodeMeta;

/// Receipt-verified external outcome ingested via `POST /v1/cognition/outcomes`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifiedOutcomeRecord {
    pub outcome_id: String,
    pub request_id: String,
    pub workspace_id: String,
    pub disposition: String,
    #[serde(default)]
    pub utility: Option<f64>,
    #[serde(default)]
    pub domain_tag: Option<String>,
    pub receipt_digest: String,
    pub recorded_at: String,
    #[serde(default)]
    pub annotation_count: usize,
}

/// Collection generation pinning policy (`S2`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectionPinPolicy {
    /// Pin the collection membership to its committed immutable generation (default).
    #[default]
    PinGeneration,
    /// Allow explicitly approved replacements to advance the collection membership pointer.
    FollowApprovedReplacement,
}

/// Lifecycle phase of a durable collection upload prepare record (`S2`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectionUploadPhase {
    #[default]
    Prepared,
    ContentPublished,
    UnresolvedLegacy,
    ConflictUnresolved,
    Committed,
}

/// Committed collection membership binding one collection slot to an exact immutable
/// document generation and content digest (`S2`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CollectionMembershipEntry {
    pub doc_id: String,
    pub pinned_generation: u64,
    pub upload_id: String,
    pub canonical_digest: String,
    pub content_digest: String,
    #[serde(default)]
    pub policy: CollectionPinPolicy,
}

/// Length-prefixed canonical BLAKE3 digest for collection uploads binding identity,
/// target generation, policy, spans, claims, and normalized metadata (`S2`).
pub fn canonical_upload_digest(
    doc_id: &str,
    collection_id: &str,
    intended_generation: u64,
    spans: &[String],
    claims: &[String],
    policy: CollectionPinPolicy,
    meta_canonical: &str,
) -> String {
    let mut h = blake3::Hasher::new();
    let tag = b"hbllm.col_upload.v2";
    h.update(&(tag.len() as u64).to_le_bytes());
    h.update(tag);
    for field in [
        collection_id,
        doc_id,
        match policy {
            CollectionPinPolicy::PinGeneration => "pin_generation",
            CollectionPinPolicy::FollowApprovedReplacement => "follow_approved_replacement",
        },
        meta_canonical,
    ] {
        h.update(&(field.len() as u64).to_le_bytes());
        h.update(field.as_bytes());
    }
    h.update(&intended_generation.to_le_bytes());
    h.update(&(spans.len() as u64).to_le_bytes());
    for s in spans {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    h.update(&(claims.len() as u64).to_le_bytes());
    for c in claims {
        h.update(&(c.len() as u64).to_le_bytes());
        h.update(c.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Durable prepare record linking a staged document upload to its target collection,
/// intended immutable generation, expected predecessor, and exact content digest (`P0.2`/`S2`).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PendingCollectionUpload {
    #[serde(default)]
    pub upload_id: String,
    pub doc_id: String,
    pub collection_id: String,
    #[serde(default)]
    pub expected_predecessor_gen: Option<u64>,
    #[serde(default)]
    pub intended_generation: u64,
    pub span_digest: String,
    #[serde(default)]
    pub content_digest: String,
    #[serde(default)]
    pub phase: CollectionUploadPhase,
    #[serde(default)]
    pub policy: CollectionPinPolicy,
    #[serde(default)]
    pub last_error: Option<String>,
    pub prepared_at_ms: u64,
}

/// Durable summary of a real `ExecutiveRuntime` + `induce_repeated_skills` consolidation run (`W05`/`P0.2`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationSummary {
    pub run_id: String,
    pub input_trace_count: usize,
    pub rejected_trace_count: usize,
    pub induced_skill_count: usize,
    pub induced_skill_ids: Vec<String>,
    pub tx_digest: String,
    pub state: String,
    #[serde(default)]
    pub input_digest: String,
    #[serde(default)]
    pub rejection_reasons: Vec<String>,
    #[serde(default)]
    pub provisional: bool,
}

/// Non-optional final-publication authority verifier invoked inside the M1 transaction lock
/// on every production write through [`ScopedWorkspacePort`] (`A4`).
pub type CommitAuthVerifier = std::sync::Arc<
    dyn Fn(&VerifiedGrant, crate::auth::OperationPermission) -> Result<(), KernelError>
        + Send
        + Sync,
>;

/// Zero-`tenant_id` sealed scoped handle bundling a verified [`VerifiedGrant`],
/// [`WorkspaceRuntime`], homoiconic graph mind reads/writes, and atomic per-partition
/// operational state transactions (`B1`, `A4`).
pub struct ScopedWorkspacePort {
    grant: VerifiedGrant,
    rt: WorkspaceRuntime,
    auth_verifier: CommitAuthVerifier,
}

impl ScopedWorkspacePort {
    pub(crate) fn new(
        grant: VerifiedGrant,
        rt: WorkspaceRuntime,
        auth_verifier: CommitAuthVerifier,
    ) -> Self {
        Self {
            grant,
            rt,
            auth_verifier,
        }
    }

    pub fn grant(&self) -> &VerifiedGrant {
        &self.grant
    }

    pub fn verify_disk_healthy(&self) -> Result<(), String> {
        self.rt.verify_disk_healthy().map_err(|e| format!("{e:?}"))
    }

    pub fn workspace(&self) -> &WorkspaceHandle {
        self.rt.workspace()
    }

    pub fn read_view(&self) -> ReadView {
        self.rt.workspace().read_view()
    }

    pub fn runtime(&self) -> &WorkspaceRuntime {
        &self.rt
    }

    /// Permission-checked SQLite migration import bound to this port's sealed `VerifiedGrant`.
    pub fn import_sqlite_database(
        &mut self,
        db_path: &Path,
        docs: &mut crate::large_io::AtomicDocumentStore,
        aliases: &mut hbllm_hcir_kernel::LegacyAliasMap,
        watermark_rev: u64,
    ) -> Result<crate::migration::SqliteMigrationReport, String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::DocsWrite)?;
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        crate::migration::DataMigrationEngine::new().migrate_sqlite_into_workspace(
            db_path,
            &mut self.rt,
            docs,
            aliases,
            watermark_rev,
        )
    }

    pub(crate) fn runtime_mut(&mut self) -> &mut WorkspaceRuntime {
        &mut self.rt
    }

    pub(crate) fn auth_verifier(&self) -> CommitAuthVerifier {
        self.auth_verifier.clone()
    }

    pub fn durable_replay_count(&self) -> Result<usize, KernelError> {
        self.rt.durable_replay_count()
    }

    pub fn current_revision(&self) -> Result<u64, KernelError> {
        self.rt.tx_revision()
    }

    /// Decode per-partition operational state fail-closed on corrupt JSON.
    pub fn read_operational(&self) -> Result<WorkspaceOperationalState, String> {
        let exts = self
            .rt
            .optional_extensions()
            .map_err(|e| format!("{e:?}"))?;
        let Some(raw) = exts.get(WORKSPACE_STATE_EXT_KEY) else {
            return Ok(WorkspaceOperationalState::default());
        };
        serde_json::from_str(raw)
            .map_err(|e| format!("corrupt workspace operational state extension: {e}"))
    }

    /// Atomically mutate per-partition operational state, or return
    /// [`hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit`] on exact idempotent replay / no-op
    /// without bumping `tx_revision` or writing disk (`P0.1`).
    pub fn mutate_operational_or_noop<F, R>(&mut self, f: F) -> Result<R, String>
    where
        F: FnOnce(
            &mut WorkspaceOperationalState,
        ) -> Result<hbllm_hcir_kernel::TxOutcome<R>, String>,
    {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        self.rt
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                |_rev, _graph, prev_ext| {
                    verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                    let mut ops: WorkspaceOperationalState = match prev_ext {
                        Some(raw) => serde_json::from_str(raw).map_err(|e| {
                            KernelError::Codec(format!("corrupt operational state: {e}"))
                        })?,
                        None => WorkspaceOperationalState::default(),
                    };
                    match f(&mut ops).map_err(KernelError::Codec)? {
                        hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(out) => Ok(
                            hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((None, out)),
                        ),
                        hbllm_hcir_kernel::TxOutcome::Commit(out) => {
                            let encoded = serde_json::to_string(&ops)
                                .map_err(|e| KernelError::Codec(e.to_string()))?;
                            Ok(hbllm_hcir_kernel::TxOutcome::Commit((Some(encoded), out)))
                        }
                    }
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Atomically mutate per-partition operational state via M1 write-ahead commit.
    /// Enforces `GraphWrite` permission at ingress and inside the M1 commit lock (`R03`, `A4`).
    pub fn mutate_operational<F, R>(&mut self, f: F) -> Result<R, String>
    where
        F: FnOnce(&mut WorkspaceOperationalState) -> Result<R, String>,
    {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        self.mutate_operational_checked(crate::auth::OperationPermission::GraphWrite, f)
    }

    /// Atomically mutate both homoiconic `GraphState` and per-partition operational state
    /// inside ONE M1 transaction lock with live authority verification (`A4`, `AGENTS.md` §1.9).
    pub fn mutate_graph_and_operational_checked<F, R>(
        &mut self,
        perm: crate::auth::OperationPermission,
        f: F,
    ) -> Result<R, String>
    where
        F: FnOnce(
            u64,
            &mut hbllm_hcir_cognition::hbllm_hcir_graph::GraphState,
            &mut WorkspaceOperationalState,
        ) -> Result<R, String>,
    {
        crate::auth::require_permission(&self.grant, perm)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        self.rt
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                |rev, graph, prev_ext| {
                    verifier(&grant, perm)?;
                    let mut ops: WorkspaceOperationalState = match prev_ext {
                        Some(raw) => serde_json::from_str(raw).map_err(|e| {
                            KernelError::Codec(format!("corrupt operational state: {e}"))
                        })?,
                        None => WorkspaceOperationalState::default(),
                    };
                    let out = f(rev, graph, &mut ops).map_err(KernelError::Codec)?;
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok((Some(encoded), out))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    fn mutate_operational_checked<F, R>(
        &mut self,
        perm: crate::auth::OperationPermission,
        f: F,
    ) -> Result<R, String>
    where
        F: FnOnce(&mut WorkspaceOperationalState) -> Result<R, String>,
    {
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        self.rt
            .transact_graph_and_extension(WORKSPACE_STATE_EXT_KEY, |_graph, prev_ext| {
                verifier(&grant, perm)?;
                let mut ops: WorkspaceOperationalState = match prev_ext {
                    Some(raw) => serde_json::from_str(raw).map_err(|e| {
                        KernelError::Codec(format!("corrupt operational state: {e}"))
                    })?,
                    None => WorkspaceOperationalState::default(),
                };
                let out = f(&mut ops).map_err(KernelError::Codec)?;
                let encoded =
                    serde_json::to_string(&ops).map_err(|e| KernelError::Codec(e.to_string()))?;
                Ok((Some(encoded), out))
            })
            .map_err(|e| format!("{e:?}"))
    }

    /// Atomically persist updated per-partition SNN media-gate telemetry inside the
    /// workspace snapshot with live M1 commit-lock authority verification.
    pub fn update_snn_media_gate(
        &mut self,
        perm: crate::auth::OperationPermission,
        telemetry: SnnMediaGateTelemetry,
    ) -> Result<(), String> {
        self.mutate_operational_checked(perm, |ops| {
            ops.snn_media_gate = telemetry;
            Ok(())
        })
    }

    /// Promote a verified executable skill as a typed v2 `skill_node` + `DEPENDS_ON` edges.
    /// Resolves `live_generation` strictly from the authoritative transaction `base_rev`
    /// INSIDE the snapshot + partition lock (`B3` — never trusts a caller-supplied generation!).
    /// Enforces `LearningWrite` permission at the final write boundary (`R03`, `A4`).
    pub fn promote_skill(
        &mut self,
        candidate: &InducedSkill,
        candidate_meta: &CandidatePromotion,
        dependencies: BTreeSet<String>,
    ) -> Result<PromotedSkill, String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        self.rt
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                |live_generation, graph, _prev_ext| {
                    verifier(&grant, crate::auth::OperationPermission::LearningWrite)?;
                    let mut gov =
                        hbllm_hcir_cognition::hydrate_promotion_governor_from_graph(graph)?;
                    gov.promote(candidate, candidate_meta, live_generation, dependencies)?;
                    let promoted = gov
                        .active_skill(&candidate.skill_id)
                        .cloned()
                        .ok_or(KernelError::Conflict)?;
                    let (node, edges) =
                        skill_to_graph_ops(&promoted).map_err(KernelError::Codec)?;
                    let mut next = graph.with_node_added(node);
                    for edge in edges {
                        next = next.with_edge_added(edge);
                    }
                    *graph = next;
                    Ok((None, promoted))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// List active promoted skills strictly from this workspace's graph (`G15`).
    pub fn active_skills(&self) -> Result<Vec<PromotedSkill>, String> {
        let gov: PromotionGovernor =
            hydrate_promotion_governor(&self.read_view()).map_err(|e| format!("{e:?}"))?;
        Ok(gov.active_skills().into_iter().cloned().collect())
    }

    /// Add a [`ClaimEntry`] as a typed v2 `claim_node` with `CLAIM_RELATES`/`DERIVED_FROM` edges.
    /// Enforces `GraphWrite` permission at the final write boundary (`R03`, `A4`).
    pub fn add_claim(&mut self, claim: ClaimEntry) -> Result<(), String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let (node, edges) = claim_to_graph_ops(&claim)?;
        self.rt
            .transact_graph_and_extension(WORKSPACE_STATE_EXT_KEY, |graph, _prev_ext| {
                verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                let mut next = graph.with_node_added(node);
                for edge in edges {
                    next = next.with_edge_added(edge);
                }
                *graph = next;
                Ok((None, ()))
            })
            .map_err(|e| format!("{e:?}"))
    }

    /// Retract an existing claim while retaining its historical provenance on the graph (`B3`).
    /// Enforces `GraphWrite` permission at the final write boundary (`R03`, `A4`).
    pub fn retract_claim(&mut self, claim_id: &str, reason: &str) -> Result<(), String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let cid = claim_id.to_string();
        let reason_s = reason.to_string();
        self.rt
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                |rev, graph, _prev_ext| {
                    verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                    *graph = retract_claim_in_graph(graph, &cid, &reason_s, rev)
                        .map_err(KernelError::Codec)?;
                    Ok((None, ()))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Supersede an existing claim with a new evidenced claim, preserving the prior
    /// claim as `SUPERSEDED` linked via a typed `SUPERSEDES` edge (`B3`, `E3`).
    /// Enforces `GraphWrite` permission at the final write boundary (`R03`, `A4`).
    pub fn supersede_claim(
        &mut self,
        old_claim_id: &str,
        new_claim: ClaimEntry,
    ) -> Result<(), String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let old_id = old_claim_id.to_string();
        self.rt
            .transact_graph_and_extension_with_rev(
                WORKSPACE_STATE_EXT_KEY,
                |rev, graph, _prev_ext| {
                    verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                    *graph = supersede_claim_in_graph(graph, &old_id, &new_claim, rev)
                        .map_err(KernelError::Codec)?;
                    Ok((None, ()))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Query historical `RETRACTED` / `SUPERSEDED` claims preserved for provenance audit.
    pub fn inactive_claims(&self) -> Result<Vec<(ClaimEntry, String)>, String> {
        let snap = self.read_view().snapshot().map_err(|e| format!("{e:?}"))?;
        inactive_claims_from_graph(&snap).map_err(|e| format!("{e:?}"))
    }

    /// Hydrate [`ReasoningEngine`] strictly from this workspace's graph `claim_node`s.
    pub fn reasoning_engine(&self) -> Result<ReasoningEngine, String> {
        hydrate_reasoning_engine(&self.read_view()).map_err(|e| format!("{e:?}"))
    }

    /// Persist a scoped preference as a homoiconic `value_node` inside this workspace's graph.
    pub fn set_preference(
        &mut self,
        key: &str,
        value: &str,
        metadata: BTreeMap<String, String>,
    ) -> Result<PreferenceEntry, KernelError> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)
            .map_err(|_| KernelError::Denied)?;
        if key.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        for reserved in RESERVED_PREFERENCE_METADATA_KEYS {
            if metadata.contains_key(*reserved) {
                return Err(KernelError::Denied);
            }
        }
        let partition = self.rt.partition().clone();
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let key_s = key.to_string();
        let val_s = value.to_string();
        self.rt
            .transact_graph_and_extension(WORKSPACE_STATE_EXT_KEY, |graph, _prev_ext| {
                verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                let nid = preference_node_id(&key_s);
                let next_rev = match graph.get_node(&nid) {
                    Some(existing) => {
                        let prev =
                            node_to_preference(existing, &partition).map_err(KernelError::Codec)?;
                        prev.revision.checked_add(1).ok_or(KernelError::Exhausted)?
                    }
                    None => 1,
                };
                let entry = PreferenceEntry {
                    partition,
                    key: key_s,
                    value: val_s,
                    metadata,
                    revision: next_rev,
                };
                let node = preference_to_node(&entry).map_err(KernelError::Codec)?;
                *graph = graph.with_node_added(node);
                Ok((None, entry))
            })
    }

    pub fn get_preference(&self, key: &str) -> Result<Option<PreferenceEntry>, String> {
        let nid = preference_node_id(key);
        let node = self
            .read_view()
            .get_node(&nid)
            .map_err(|e| format!("{e:?}"))?;
        let Some(n) = node else {
            return Ok(None);
        };
        if n.lifecycle != "ACTIVE" {
            return Ok(None);
        }
        node_to_preference(&n, self.rt.partition()).map(Some)
    }

    /// List all active scoped preferences stored in this workspace's graph (`W02`).
    pub fn list_preferences(&self) -> Result<Vec<PreferenceEntry>, String> {
        let snap = self.read_view().snapshot().map_err(|e| format!("{e:?}"))?;
        let mut out = Vec::new();
        for node in snap.nodes.values() {
            if node.id.starts_with("pref:") && node.lifecycle == "ACTIVE" {
                if let Ok(entry) = node_to_preference(node, self.rt.partition()) {
                    out.push(entry);
                }
            }
        }
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }

    /// Reset scoped preference node(s) atomically with optional revision CAS (`W02`).
    /// Never removes unrelated graph nodes, claims, skills, or emotion state.
    pub fn reset_preferences(
        &mut self,
        dimension: Option<&str>,
        expected_revision: Option<u64>,
    ) -> Result<(usize, u64), KernelError> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)
            .map_err(|_| KernelError::Denied)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let dim = dimension.map(str::to_string);
        self.rt.transact_graph_and_extension_with_rev(
            WORKSPACE_STATE_EXT_KEY,
            move |base_rev, graph, _prev_ext| {
                verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                if let Some(exp) = expected_revision {
                    if base_rev != exp {
                        return Err(KernelError::StaleRevision);
                    }
                }
                let targets: Vec<String> = match &dim {
                    Some(k) => {
                        let nid = preference_node_id(k);
                        if graph
                            .nodes
                            .get(&nid)
                            .is_some_and(|n| n.lifecycle == "ACTIVE")
                        {
                            vec![nid]
                        } else {
                            Vec::new()
                        }
                    }
                    None => graph
                        .nodes
                        .iter()
                        .filter(|(id, n)| id.starts_with("pref:") && n.lifecycle == "ACTIVE")
                        .map(|(id, _)| id.clone())
                        .collect(),
                };
                let mut next = graph.clone();
                let removed = targets.len();
                for nid in targets {
                    if let Some(mut node) = next.nodes.get(&nid).cloned() {
                        node.lifecycle = "RETRACTED".to_string();
                        next = next.with_node_added(node);
                    }
                }
                let rev_after = if removed > 0 {
                    *graph = next;
                    base_rev.saturating_add(1)
                } else {
                    base_rev
                };
                Ok((None, (removed, rev_after)))
            },
        )
    }

    pub fn set_emotion(
        &mut self,
        label: &str,
        valence: f64,
        arousal: f64,
    ) -> Result<EmotionEntry, String> {
        if !valence.is_finite() || !arousal.is_finite() {
            return Err("valence and arousal must be finite".to_string());
        }
        let entry = EmotionEntry {
            label: label.to_string(),
            valence: valence.clamp(-1.0, 1.0),
            arousal: arousal.clamp(0.0, 1.0),
        };
        let cloned = entry.clone();
        self.mutate_operational(|ops| {
            ops.emotion = Some(cloned);
            Ok(())
        })?;
        Ok(entry)
    }

    pub fn get_emotion(&self) -> Result<Option<EmotionEntry>, String> {
        Ok(self.read_operational()?.emotion)
    }

    /// Owner-issued opaque CSPRNG worker lease claim using the owner clock (`S4`).
    /// Never accepts caller-supplied claim tokens or timestamps in production APIs.
    pub fn claim_agent_job(&mut self, job_id: &str) -> Result<AgentDelegationJob, String> {
        self.claim_agent_job_with_owner_lease(job_id)
    }

    /// Owner-issued opaque CSPRNG worker lease claim using the owner clock (`P0.3`/`S4`).
    pub fn claim_agent_job_with_owner_lease(
        &mut self,
        job_id: &str,
    ) -> Result<AgentDelegationJob, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_millis() as u64);
        self.claim_agent_job_inner(job_id, now_ms)
    }

    /// Deterministic clock-injection wrapper compiled strictly under `--features failpoints` (`S4`).
    #[cfg(feature = "failpoints")]
    pub fn claim_agent_job_at_ms_for_test(
        &mut self,
        job_id: &str,
        now_ms: u64,
    ) -> Result<AgentDelegationJob, String> {
        self.claim_agent_job_inner(job_id, now_ms)
    }

    #[cfg(unix)]
    fn generate_opaque_lease_token() -> Result<String, String> {
        use std::io::Read;
        let mut buf = [0u8; 24];
        let mut f =
            File::open("/dev/urandom").map_err(|e| format!("open csprng /dev/urandom: {e}"))?;
        f.read_exact(&mut buf)
            .map_err(|e| format!("read csprng bytes: {e}"))?;
        let mut hex = String::with_capacity(6 + buf.len() * 2);
        hex.push_str("lease_");
        for b in buf {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    }

    #[cfg(not(unix))]
    fn generate_opaque_lease_token() -> Result<String, String> {
        Err("csprng_unavailable: secure random lease generator unavailable on this platform".into())
    }

    fn claim_agent_job_inner(
        &mut self,
        job_id: &str,
        now_ms: u64,
    ) -> Result<AgentDelegationJob, String> {
        let jid = job_id.to_string();
        let worker_principal = self.grant.key().principal_id.clone();
        let lease_tok = Self::generate_opaque_lease_token()?;
        self.mutate_operational_or_noop(move |ops| {
            let Some(job) = ops.agent_jobs.get_mut(&jid) else {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    format!("unknown job_id {jid:?}"),
                )));
            };
            if matches!(job.status.as_str(), "completed" | "cancelled" | "timed_out") {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    format!("job in terminal state {:?}", job.status),
                )));
            }
            if job.agent_generation == 0 {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    "legacy_zero_generation_job_rejected: migrate before claiming".to_string(),
                )));
            }
            if now_ms >= job.deadline_ms {
                job.status = "timed_out".to_string();
                // Commit timed_out durably BEFORE returning Err!
                return Ok(hbllm_hcir_kernel::TxOutcome::Commit(Err(
                    "job deadline exceeded".to_string(),
                )));
            }
            if job.status != "accepted" {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    format!("job in state {:?} cannot be claimed", job.status),
                )));
            }
            let Some(agent_rec) = ops.agents.get(&job.agent_id) else {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    "agent unregistered before claim".to_string(),
                )));
            };
            if agent_rec.get("status").and_then(|v| v.as_str()) == Some("offline") {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    "agent offline".to_string(),
                )));
            }
            let cur_gen = agent_rec
                .get("generation")
                .and_then(|g| g.as_u64())
                .unwrap_or(0);
            if cur_gen != job.agent_generation {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    "agent generation changed before claim".to_string(),
                )));
            }
            let claim_exp = now_ms.saturating_add(30_000).min(job.deadline_ms);
            job.status = "claimed".to_string();
            job.worker_claim_token = Some(lease_tok);
            job.claimed_by_principal = Some(worker_principal);
            job.claim_expires_at_ms = Some(claim_exp);
            Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok(job.clone())))
        })?
    }

    /// Complete a claimed agent delegation job using the owner clock and full revalidation (`S4`).
    pub fn complete_agent_job(
        &mut self,
        job_id: &str,
        worker_claim_token: &str,
        output: serde_json::Value,
    ) -> Result<AgentDelegationJob, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_millis() as u64);
        self.complete_agent_job_inner(job_id, worker_claim_token, output, now_ms)
    }

    /// Deterministic clock-injection wrapper compiled strictly under `--features failpoints` (`S4`).
    #[cfg(feature = "failpoints")]
    pub fn complete_agent_job_at_ms_for_test(
        &mut self,
        job_id: &str,
        worker_claim_token: &str,
        output: serde_json::Value,
        now_ms: u64,
    ) -> Result<AgentDelegationJob, String> {
        self.complete_agent_job_inner(job_id, worker_claim_token, output, now_ms)
    }

    fn complete_agent_job_inner(
        &mut self,
        job_id: &str,
        worker_claim_token: &str,
        output: serde_json::Value,
        now_ms: u64,
    ) -> Result<AgentDelegationJob, String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        if !output.is_object() {
            return Err("invalid_result_schema: completion result must be a JSON object".into());
        }
        let encoded_len = serde_json::to_vec(&output)
            .map_err(|e| format!("result serialization failed: {e}"))?
            .len();
        if encoded_len > 65_536 {
            return Err("result_too_large: completion result exceeds 65536 bytes".into());
        }
        let evidence_refs: Vec<String> = match output.get("evidence_refs") {
            None => Vec::new(),
            Some(v) => {
                let Some(arr) = v.as_array() else {
                    return Err(
                        "invalid_result_schema: evidence_refs must be an array of node IDs".into(),
                    );
                };
                let mut refs = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(s) = item.as_str().filter(|s| !s.trim().is_empty()) else {
                        return Err(
                            "invalid_result_schema: evidence_refs entries must be non-empty strings"
                                .into(),
                        );
                    };
                    refs.push(s.to_string());
                }
                refs
            }
        };
        let jid = job_id.to_string();
        let tok = worker_claim_token.to_string();
        let worker_principal = self.grant.key().principal_id.clone();
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        self.rt
            .transact_graph_and_extension_or_noop(
                WORKSPACE_STATE_EXT_KEY,
                move |_rev, graph, prev_ext| {
                    verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                    let mut ops: WorkspaceOperationalState = match prev_ext {
                        Some(raw) => serde_json::from_str(raw).map_err(|e| {
                            KernelError::Codec(format!("corrupt operational state: {e}"))
                        })?,
                        None => WorkspaceOperationalState::default(),
                    };
                    let Some(job) = ops.agent_jobs.get(&jid).cloned() else {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err(format!("unknown job_id {jid:?}")),
                        )));
                    };
                    if matches!(job.status.as_str(), "completed" | "cancelled" | "timed_out") {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err(format!("job in terminal state {:?}", job.status)),
                        )));
                    }
                    if job.status != "claimed"
                        || job.worker_claim_token.as_deref() != Some(tok.as_str())
                    {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err("invalid claim token or job state".to_string()),
                        )));
                    }
                    if job
                        .claimed_by_principal
                        .as_deref()
                        .is_some_and(|p| p != worker_principal)
                    {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err("worker principal mismatch".to_string()),
                        )));
                    }
                    if job.agent_generation == 0 {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err(
                                "legacy_zero_generation_job_rejected: migrate before completion"
                                    .to_string(),
                            ),
                        )));
                    }
                    let lease_expired = job.claim_expires_at_ms.is_some_and(|exp| now_ms >= exp);
                    if now_ms >= job.deadline_ms || lease_expired {
                        if let Some(jmut) = ops.agent_jobs.get_mut(&jid) {
                            jmut.status = "timed_out".to_string();
                        }
                        let encoded = serde_json::to_string(&ops)
                            .map_err(|e| KernelError::Codec(e.to_string()))?;
                        return Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                            Some(encoded),
                            Err("job deadline or worker lease expired".to_string()),
                        )));
                    }
                    let Some(agent_rec) = ops.agents.get(&job.agent_id) else {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err("agent generation changed or agent removed".to_string()),
                        )));
                    };
                    let agent_gen = agent_rec
                        .get("generation")
                        .and_then(|g| g.as_u64())
                        .unwrap_or(0);
                    if agent_gen != job.agent_generation {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            Err("agent generation changed or agent removed".to_string()),
                        )));
                    }
                    for eref in &evidence_refs {
                        if graph
                            .nodes
                            .get(eref)
                            .is_none_or(|n| n.lifecycle != "ACTIVE")
                        {
                            return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                                None,
                                Err(format!(
                                    "invalid_evidence_ref: node {eref:?} missing or inactive"
                                )),
                            )));
                        }
                    }
                    let jmut = ops.agent_jobs.get_mut(&jid).unwrap();
                    jmut.status = "completed".to_string();
                    jmut.result = Some(output);
                    let done = jmut.clone();
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        Ok(done),
                    )))
                },
            )
            .map_err(|e| format!("{e:?}"))?
    }

    /// Cancel a pending or claimed agent delegation job (`W03`/`S4`).
    /// Never overwrites an already-terminal state (`completed`, `timed_out`, `cancelled`).
    pub fn cancel_agent_job(&mut self, job_id: &str) -> Result<AgentDelegationJob, String> {
        let jid = job_id.to_string();
        self.mutate_operational_or_noop(move |ops| {
            let Some(job) = ops.agent_jobs.get_mut(&jid) else {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    format!("unknown job_id {jid:?}"),
                )));
            };
            if matches!(job.status.as_str(), "completed" | "timed_out" | "cancelled") {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    format!("job in terminal state {:?} cannot be cancelled", job.status),
                )));
            }
            job.status = "cancelled".to_string();
            Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok(job.clone())))
        })?
    }

    /// Durably record an `instruction_trace` node for `ExecutiveRuntime` sleep consolidation (`W05`).
    pub fn record_instruction_trace(
        &mut self,
        trace_id: &str,
        stream_json: &str,
    ) -> Result<(), String> {
        crate::auth::require_permission(&self.grant, crate::auth::OperationPermission::GraphWrite)?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let nid = format!("trace:{trace_id}");
        let raw = stream_json.to_string();
        self.rt
            .transact_graph_and_extension(WORKSPACE_STATE_EXT_KEY, move |graph, _prev_ext| {
                verifier(&grant, crate::auth::OperationPermission::GraphWrite)?;
                let node = hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
                    id: nid,
                    node_type: "instruction_trace".to_string(),
                    lifecycle: "ACTIVE".to_string(),
                    properties: std::collections::HashMap::from([("stream_json".to_string(), raw)]),
                    created_at: 1.0,
                };
                *graph = graph.with_node_added(node);
                Ok((None, ()))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn submit_training_receipt(
        &mut self,
        receipt_digest: &str,
        sequence: u64,
        source_id: &str,
    ) -> Result<bool, String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        self.mutate_operational_checked(crate::auth::OperationPermission::LearningWrite, |ops| {
            ops.receipt_inbox
                .submit(receipt_digest, sequence, source_id)
                .map_err(str::to_string)
        })
    }

    pub fn admit_feedback(
        &mut self,
        intent: Option<PendingIntent>,
        outcome: &FeedbackOutcome,
    ) -> Result<(FeedbackDisposition, i64), String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        self.mutate_operational_checked(crate::auth::OperationPermission::LearningWrite, |ops| {
            if let Some(i) = intent {
                ops.feedback_gate.register_intent(i);
            }
            let disp = ops.feedback_gate.admit(outcome);
            Ok((disp, ops.feedback_gate.total_reward))
        })
    }

    /// Permission-checked multimodal observation bound to this port's sealed grant,
    /// with mandatory in-transaction live authority verification (`A4`).
    pub fn observe_multimodal_batch(
        &mut self,
        batch: &hbllm_hcir_cognition::MultimodalBatch,
        cfg: &hbllm_hcir_cognition::MultimodalLearnerConfig,
    ) -> Result<hbllm_hcir_cognition::FusionOutcome, String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let guard = move || verifier(&grant, crate::auth::OperationPermission::LearningWrite);
        hbllm_hcir_cognition::MultimodalCycleLearner::observe_batch_fused(
            &mut self.rt,
            batch,
            cfg,
            Some(&guard),
        )
    }

    /// Permission-checked delayed concept attachment bound to this port's sealed grant,
    /// with mandatory in-transaction live authority verification (`A4`).
    #[allow(clippy::too_many_arguments)]
    pub fn attach_multimodal_to_concept(
        &mut self,
        event_id: &str,
        concept_id: &str,
        vision: Option<&hbllm_hcir_cognition::RawVisionStimulus>,
        written_form: Option<&str>,
        spoken_wav: Option<&hbllm_hcir_cognition::RawAudioStimulus>,
        language_tag: &str,
        context_key: Option<&str>,
        provenance: &str,
        meta: &hbllm_hcir_cognition::AttachmentMeta<'_>,
    ) -> Result<(String, bool), String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let guard = move || verifier(&grant, crate::auth::OperationPermission::LearningWrite);
        hbllm_hcir_cognition::MultimodalCycleLearner::attach_to_concept_guarded(
            &mut self.rt,
            event_id,
            concept_id,
            vision,
            written_form,
            spoken_wav,
            language_tag,
            context_key,
            provenance,
            meta,
            Some(&guard),
        )
    }

    /// Permission-checked superseding correction bound to this port's sealed grant,
    /// with mandatory in-transaction live authority verification (`A4`).
    #[allow(clippy::too_many_arguments)]
    pub fn correct_multimodal_binding(
        &mut self,
        form_surface: &str,
        old_concept_id: &str,
        new_concept_id: &str,
        context_key: Option<&str>,
        reason: &str,
        provenance: &str,
        dependent_skill_id: Option<&str>,
    ) -> Result<(), String> {
        crate::auth::require_permission(
            &self.grant,
            crate::auth::OperationPermission::LearningWrite,
        )?;
        let grant = self.grant.clone();
        let verifier = self.auth_verifier.clone();
        let guard = move || verifier(&grant, crate::auth::OperationPermission::LearningWrite);
        hbllm_hcir_cognition::MultimodalCycleLearner::correct_name_binding_guarded(
            &mut self.rt,
            form_surface,
            old_concept_id,
            new_concept_id,
            context_key,
            reason,
            provenance,
            dependent_skill_id,
            Some(&guard),
        )
    }
}

pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    {
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&bytes).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let dir = File::open(parent).map_err(|e| format!("open parent dir: {e}"))?;
            dir.sync_all()
                .map_err(|e| format!("sync parent dir: {e}"))?;
        }
    }
    Ok(())
}

pub fn read_json_optional<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val: T = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    Ok(Some(val))
}
