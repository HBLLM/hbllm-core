//! M5/R4 quarantine-enforced plugin host, single-owner driver host (`G04`),
//! and machine-readable adapter disposition manifest (zero Python subprocesses).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use hbllm_hcir_codec::{HBPkgBundle, PackageStore, QuarantineLimits, SemVer, UndoManifest};
use hbllm_hcir_vm::{DeviceDispatchOwner, EffectIntent, EffectRecord, TransportOutcome};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterDisposition {
    NativeRust,
    ExternalOptional,
    BenchmarkFixture,
    Retired,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AdapterEntry {
    pub name: String,
    pub disposition: AdapterDisposition,
    pub python_required: bool,
    pub notes: String,
}

/// Machine-readable disposition manifest covering core adapter families.
pub fn adapter_disposition_manifest() -> Vec<AdapterEntry> {
    vec![
        AdapterEntry {
            name: "hcir_core_runtime".into(),
            disposition: AdapterDisposition::NativeRust,
            python_required: false,
            notes: "Pure-Rust kernel/codec/vm/cognition/node".into(),
        },
        AdapterEntry {
            name: "hybrid_span_search".into(),
            disposition: AdapterDisposition::NativeRust,
            python_required: false,
            notes: "NativeHybridSpanIndex + AtomicDocumentStore (G03)".into(),
        },
        AdapterEntry {
            name: "device_drivers".into(),
            disposition: AdapterDisposition::NativeRust,
            python_required: false,
            notes: "Single-owner DeviceDispatchOwner (G04)".into(),
        },
        AdapterEntry {
            name: "llm_scaffold".into(),
            disposition: AdapterDisposition::ExternalOptional,
            python_required: false,
            notes: "Strictly outside core cognition and serving".into(),
        },
        AdapterEntry {
            name: "python_simulator_bridges".into(),
            disposition: AdapterDisposition::ExternalOptional,
            python_required: false,
            notes: "Optional external test harness only; zero runtime delegation".into(),
        },
    ]
}

/// Complete honest disposition inventory for all 41 plugin groups in `plugin_groups.tsv` (`W09`).
pub fn all_41_plugin_groups() -> Vec<AdapterEntry> {
    use AdapterDisposition::*;
    let rows: &[(&str, AdapterDisposition, &str)] = &[
        (
            "adapter/__init__.py",
            Retired,
            "Legacy Python package marker",
        ),
        (
            "adapter/ai2thor_adapter",
            BenchmarkFixture,
            "External benchmark simulator only",
        ),
        (
            "adapter/alfworld_adapter",
            BenchmarkFixture,
            "External benchmark simulator only",
        ),
        (
            "adapter/arc_agi_adapter",
            BenchmarkFixture,
            "External ARC-AGI harness only",
        ),
        (
            "adapter/babyai_adapter",
            BenchmarkFixture,
            "External BabyAI harness only",
        ),
        (
            "adapter/chess_adapter",
            BenchmarkFixture,
            "External game harness only",
        ),
        (
            "adapter/compiler-verification",
            ExternalOptional,
            "Optional dev tool plugin",
        ),
        (
            "adapter/crafter_adapter",
            BenchmarkFixture,
            "External benchmark simulator only",
        ),
        (
            "adapter/developmental_adapter",
            BenchmarkFixture,
            "External developmental curriculum harness",
        ),
        (
            "adapter/digital_agent_adapter",
            ExternalOptional,
            "Optional external sandboxed connector",
        ),
        (
            "adapter/flight_3d_adapter",
            BenchmarkFixture,
            "External 3D simulator harness",
        ),
        (
            "adapter/git-workflow",
            ExternalOptional,
            "Optional dev tool plugin; core has read-only git.status",
        ),
        (
            "adapter/hbllm_doc_ingestor",
            NativeRust,
            "Core covered by doc_extract.rs; OOXML/EPUB codec pending",
        ),
        (
            "adapter/hbllm_emotion",
            NativeRust,
            "Scoped emotion state in WorkspaceOperationalState",
        ),
        (
            "adapter/hbllm_evidence_aec",
            ExternalOptional,
            "Domain evidence pack plugin",
        ),
        (
            "adapter/hbllm_evidence_sw",
            ExternalOptional,
            "Domain evidence pack plugin",
        ),
        (
            "adapter/hbllm_governance_packs",
            ExternalOptional,
            "Domain governance policy pack plugin",
        ),
        (
            "adapter/hbllm_hf_trainer",
            ExternalOptional,
            "Offline Python ML trainer outside runtime",
        ),
        (
            "adapter/hbllm_home_assistant",
            ExternalOptional,
            "External IoT connector via DeviceDispatchOwner",
        ),
        (
            "adapter/hbllm_local_audio",
            NativeRust,
            "Pure-Rust cochlear/WAV in hbllm_perception_rs",
        ),
        (
            "adapter/hbllm_role_trainer",
            ExternalOptional,
            "Offline role curriculum plugin",
        ),
        (
            "adapter/hbllm_swarm",
            ExternalOptional,
            "Multi-agent orchestration outside core runtime",
        ),
        (
            "adapter/hbllm_telegram",
            ExternalOptional,
            "External messaging connector outside core",
        ),
        (
            "adapter/hbllm_temporal",
            NativeRust,
            "Temporal intervals/patterns in video_pattern.rs",
        ),
        (
            "adapter/hbllm_terminal",
            ExternalOptional,
            "External sandboxed terminal connector",
        ),
        (
            "adapter/highway_env_adapter",
            BenchmarkFixture,
            "External simulator harness",
        ),
        (
            "adapter/llm_scaffold",
            ExternalOptional,
            "Optional external LLM scaffold outside core",
        ),
        (
            "adapter/lsp-bridge",
            ExternalOptional,
            "Optional IDE dev tool plugin",
        ),
        (
            "adapter/metadrive_adapter",
            BenchmarkFixture,
            "External simulator harness",
        ),
        (
            "adapter/minedojo_adapter",
            BenchmarkFixture,
            "External simulator harness",
        ),
        (
            "adapter/mujoco_adapter",
            BenchmarkFixture,
            "External robotics simulator harness",
        ),
        (
            "adapter/multiagent_pomdp_adapter",
            BenchmarkFixture,
            "External multi-agent harness",
        ),
        (
            "adapter/nethack_adapter",
            BenchmarkFixture,
            "External game harness",
        ),
        (
            "adapter/overcooked_adapter",
            BenchmarkFixture,
            "External multi-agent game harness",
        ),
        (
            "adapter/resource_scheduler_adapter",
            NativeRust,
            "Pure-Rust Scheduler in hcir_vm",
        ),
        (
            "adapter/safety_gym_adapter",
            BenchmarkFixture,
            "External safety benchmark harness",
        ),
        (
            "adapter/semantic_adapter",
            ExternalOptional,
            "Optional semantic connector plugin",
        ),
        (
            "adapter/sokoban_adapter",
            BenchmarkFixture,
            "External puzzle harness",
        ),
        (
            "adapter/stochastic_adapter",
            BenchmarkFixture,
            "External stochastic simulator harness",
        ),
        (
            "adapter/tamp_robotics_adapter",
            BenchmarkFixture,
            "External robotics planning harness",
        ),
        (
            "adapter/weather-plugin",
            ExternalOptional,
            "Optional external API plugin",
        ),
    ];
    rows.iter()
        .map(|(name, disposition, notes)| AdapterEntry {
            name: (*name).to_string(),
            disposition: *disposition,
            python_required: false,
            notes: (*notes).to_string(),
        })
        .collect()
}

/// Persisted owner-bound `.hbpkg` installation record + undo manifest (`W09`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstalledPluginRecord {
    pub package_name: String,
    pub namespace: String,
    pub import_id: String,
    pub version: String,
    pub bundle_digest: String,
    pub bundle: HBPkgBundle,
    pub undo: UndoManifest,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct InstalledPluginSummary {
    pub package_name: String,
    pub namespace: String,
    pub import_id: String,
    pub version: String,
    pub bundle_digest: String,
}

/// Error variants for owner-bound plugin uninstall (`W09`, `S4`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PluginUninstallError {
    NotFound(String),
    CrossOwner(String),
    StaleImport(String),
    Persistence(PluginPersistError),
    Unavailable(PluginPersistError),
    Internal(String),
}

/// Last completed persistence stage when a `PluginHost` mutation fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginPersistStage {
    BeforeRename,
    ReplacedUnsynced,
    DurableSwapPending,
}

/// Typed persistence error carrying the last completed stage and original I/O cause.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PluginPersistError {
    pub stage: PluginPersistStage,
    pub cause: String,
}

impl std::fmt::Display for PluginPersistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "plugin persist failed at {:?}: {}",
            self.stage, self.cause
        )
    }
}

impl std::error::Error for PluginPersistError {}

impl PluginPersistError {
    fn from_io(stage: PluginPersistStage, err: std::io::Error) -> Self {
        Self {
            stage,
            cause: err.to_string(),
        }
    }

    pub fn requires_reconcile(&self) -> bool {
        matches!(
            self.stage,
            PluginPersistStage::ReplacedUnsynced | PluginPersistStage::DurableSwapPending
        )
    }
}

/// Typed errors for `PluginHost` install and execution checks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PluginHostError {
    Retired(String),
    Validation(String),
    Persistence(PluginPersistError),
    Unavailable(PluginPersistError),
}

impl std::fmt::Display for PluginHostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Retired(m) => write!(f, "retired: {m}"),
            Self::Validation(m) => write!(f, "validation: {m}"),
            Self::Persistence(e) => write!(f, "{e}"),
            Self::Unavailable(e) => write!(f, "plugin host unavailable: {e}"),
        }
    }
}

impl std::error::Error for PluginHostError {}

/// Injected persistence fault points strictly compiled under `failpoints` (`S4`).
#[cfg(feature = "failpoints")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginPersistFault {
    Write,
    Sync,
    Rename,
    PostRenameDirOpen,
    PostRenameDirSync,
    PostDurableBeforeSwap,
}

/// Pure-Rust plugin host enforcing `.hbpkg` quarantine, persistent owner-bound
/// undo manifests, serialized single-writer locking, restart reconciliation,
/// fail-closed fencing on post-rename or unreadable errors, and zero Python execution.
pub struct PluginHost {
    stores: BTreeMap<String, PackageStore>,
    host_abi: SemVer,
    limits: QuarantineLimits,
    dispositions: BTreeMap<String, AdapterDisposition>,
    persist_path: Option<PathBuf>,
    installed_records: BTreeMap<(String, String), InstalledPluginRecord>,
    next_install_seq: BTreeMap<String, u64>,
    needs_reconcile: bool,
    unavailable_reason: Option<PluginPersistError>,
}

type LoadedPluginState = (
    BTreeMap<String, PackageStore>,
    BTreeMap<(String, String), InstalledPluginRecord>,
    BTreeMap<String, u64>,
);

impl PluginHost {
    pub fn new(host_abi: SemVer) -> Self {
        let dispositions = adapter_disposition_manifest()
            .into_iter()
            .map(|a| (a.name, a.disposition))
            .collect();
        Self {
            stores: BTreeMap::new(),
            host_abi,
            limits: QuarantineLimits::default(),
            dispositions,
            persist_path: None,
            installed_records: BTreeMap::new(),
            next_install_seq: BTreeMap::new(),
            needs_reconcile: false,
            unavailable_reason: None,
        }
    }

    fn load_state_from_path(
        path: &PathBuf,
        host_abi: SemVer,
        limits: &QuarantineLimits,
    ) -> Result<LoadedPluginState, String> {
        let mut stores: BTreeMap<String, PackageStore> = BTreeMap::new();
        let mut installed_records = BTreeMap::new();
        let mut next_install_seq: BTreeMap<String, u64> = BTreeMap::new();
        if path.exists() {
            let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
            let records: Vec<InstalledPluginRecord> =
                serde_json::from_str(&raw).map_err(|e| format!("corrupt plugins_state: {e}"))?;
            for rec in records {
                let mut replayed = rec.clone();
                let store = stores.entry(rec.namespace.clone()).or_default();
                let undo = store
                    .commit_import(&rec.bundle, &rec.namespace, host_abi, &[], limits)
                    .map_err(|e| {
                        format!(
                            "failed to replay plugin {:?} in namespace {:?}: {e}",
                            rec.package_name, rec.namespace
                        )
                    })?;
                replayed.undo = undo;
                let parsed_seq = replayed
                    .import_id
                    .rsplit('-')
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let next = next_install_seq
                    .entry(replayed.namespace.clone())
                    .or_insert(0);
                *next = (*next).max(parsed_seq);
                installed_records.insert(
                    (replayed.namespace.clone(), replayed.package_name.clone()),
                    replayed,
                );
            }
        }
        Ok((stores, installed_records, next_install_seq))
    }

    /// Open a persistent plugin host backed by `path` (replaying active installations
    /// into namespace-isolated `PackageStore`s while preserving each record's original
    /// owner-bound `import_id` across restarts; `W09`).
    pub fn open_or_create(path: impl Into<PathBuf>, host_abi: SemVer) -> Result<Self, String> {
        let path = path.into();
        let mut host = Self::new(host_abi);
        let _lock = hbllm_hcir_kernel::acquire_file_lock(&path)
            .map_err(|e| format!("lock plugins_state: {e:?}"))?;
        let (stores, installed_records, next_install_seq) =
            Self::load_state_from_path(&path, host.host_abi, &host.limits)?;
        host.stores = stores;
        host.installed_records = installed_records;
        host.next_install_seq = next_install_seq;
        host.persist_path = Some(path);
        Ok(host)
    }

    /// Reconcile live in-memory stores, registry, active handlers, undo records, and
    /// `next_install_seq` together from persisted `plugins_state.json` under writer lock.
    /// If disk cannot be read or decoded, preserves `needs_reconcile = true` and the typed
    /// unavailable cause so no stale handler or record can be observed.
    pub fn reconcile_from_disk(&mut self) -> Result<(), PluginPersistError> {
        let Some(ref path) = self.persist_path else {
            self.needs_reconcile = false;
            self.unavailable_reason = None;
            return Ok(());
        };
        let _lock = hbllm_hcir_kernel::acquire_file_lock(path).map_err(|e| {
            let pe = PluginPersistError {
                stage: PluginPersistStage::ReplacedUnsynced,
                cause: format!("lock plugins_state: {e:?}"),
            };
            self.needs_reconcile = true;
            self.unavailable_reason = Some(pe.clone());
            pe
        })?;
        match Self::load_state_from_path(path, self.host_abi, &self.limits) {
            Ok((stores, installed_records, next_install_seq)) => {
                self.stores = stores;
                self.installed_records = installed_records;
                self.next_install_seq = next_install_seq;
                self.needs_reconcile = false;
                self.unavailable_reason = None;
                Ok(())
            }
            Err(cause) => {
                let pe = PluginPersistError {
                    stage: self
                        .unavailable_reason
                        .as_ref()
                        .map_or(PluginPersistStage::ReplacedUnsynced, |r| r.stage),
                    cause,
                };
                self.needs_reconcile = true;
                self.unavailable_reason = Some(pe.clone());
                Err(pe)
            }
        }
    }

    pub fn reconcile_if_needed(&mut self) -> Result<(), PluginPersistError> {
        if self.needs_reconcile {
            self.reconcile_from_disk()
        } else {
            Ok(())
        }
    }

    pub fn needs_reconcile(&self) -> bool {
        self.needs_reconcile
    }

    pub fn unavailable_reason(&self) -> Option<&PluginPersistError> {
        self.unavailable_reason.as_ref()
    }

    fn ensure_not_fenced(&self) -> Result<(), PluginPersistError> {
        if self.needs_reconcile {
            return Err(self
                .unavailable_reason
                .clone()
                .unwrap_or(PluginPersistError {
                    stage: PluginPersistStage::ReplacedUnsynced,
                    cause: "plugin host fenced pending disk reconciliation".to_string(),
                }));
        }
        Ok(())
    }

    #[cfg(unix)]
    fn sync_parent_dir(
        parent: &std::path::Path,
        #[cfg(feature = "failpoints")] fault: Option<PluginPersistFault>,
        #[cfg(any(test, feature = "failpoints"))] custom_open_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] custom_sync_err: Option<fn() -> std::io::Error>,
    ) -> Result<(), PluginPersistError> {
        let open_res = {
            #[cfg(feature = "failpoints")]
            if fault == Some(PluginPersistFault::PostRenameDirOpen) {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "open parent dir failed",
                ))
            } else {
                #[cfg(any(test, feature = "failpoints"))]
                if let Some(f) = custom_open_err {
                    Err(f())
                } else {
                    std::fs::File::open(parent)
                }
                #[cfg(not(any(test, feature = "failpoints")))]
                std::fs::File::open(parent)
            }
            #[cfg(not(feature = "failpoints"))]
            {
                #[cfg(test)]
                if let Some(f) = custom_open_err {
                    Err(f())
                } else {
                    std::fs::File::open(parent)
                }
                #[cfg(not(test))]
                std::fs::File::open(parent)
            }
        };
        let dir = open_res
            .map_err(|e| PluginPersistError::from_io(PluginPersistStage::ReplacedUnsynced, e))?;
        let sync_res = {
            #[cfg(feature = "failpoints")]
            if fault == Some(PluginPersistFault::PostRenameDirSync) {
                Err(std::io::Error::other("sync parent dir failed"))
            } else {
                #[cfg(any(test, feature = "failpoints"))]
                if let Some(f) = custom_sync_err {
                    Err(f())
                } else {
                    dir.sync_all()
                }
                #[cfg(not(any(test, feature = "failpoints")))]
                dir.sync_all()
            }
            #[cfg(not(feature = "failpoints"))]
            {
                #[cfg(test)]
                if let Some(f) = custom_sync_err {
                    Err(f())
                } else {
                    dir.sync_all()
                }
                #[cfg(not(test))]
                dir.sync_all()
            }
        };
        sync_res.map_err(|e| PluginPersistError::from_io(PluginPersistStage::ReplacedUnsynced, e))
    }

    #[allow(clippy::too_many_arguments)]
    fn persist_records(
        persist_path: Option<&PathBuf>,
        records: &BTreeMap<(String, String), InstalledPluginRecord>,
        #[cfg(feature = "failpoints")] fault: Option<PluginPersistFault>,
        #[cfg(any(test, feature = "failpoints"))] custom_open_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] custom_sync_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] after_durable_hook: Option<
            fn() -> Result<(), std::io::Error>,
        >,
    ) -> Result<bool, PluginPersistError> {
        let Some(path) = persist_path else {
            return Ok(false);
        };
        use std::io::Write;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    PluginPersistError::from_io(PluginPersistStage::BeforeRename, e)
                })?;
            }
        }
        let list: Vec<&InstalledPluginRecord> = records.values().collect();
        let bytes = serde_json::to_vec(&list).map_err(|e| PluginPersistError {
            stage: PluginPersistStage::BeforeRename,
            cause: e.to_string(),
        })?;
        let tmp = path.with_extension(format!(
            "tmp.{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        #[cfg(feature = "failpoints")]
        if fault == Some(PluginPersistFault::Write) {
            return Err(PluginPersistError::from_io(
                PluginPersistStage::BeforeRename,
                std::io::Error::other("write failed"),
            ));
        }
        {
            let mut f = std::fs::File::create(&tmp)
                .map_err(|e| PluginPersistError::from_io(PluginPersistStage::BeforeRename, e))?;
            f.write_all(&bytes).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                PluginPersistError::from_io(PluginPersistStage::BeforeRename, e)
            })?;
            #[cfg(feature = "failpoints")]
            if fault == Some(PluginPersistFault::Sync) {
                let _ = std::fs::remove_file(&tmp);
                return Err(PluginPersistError::from_io(
                    PluginPersistStage::BeforeRename,
                    std::io::Error::other("sync failed"),
                ));
            }
            f.sync_all().map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                PluginPersistError::from_io(PluginPersistStage::BeforeRename, e)
            })?;
        }
        #[cfg(feature = "failpoints")]
        if fault == Some(PluginPersistFault::Rename) {
            let _ = std::fs::remove_file(&tmp);
            return Err(PluginPersistError::from_io(
                PluginPersistStage::BeforeRename,
                std::io::Error::other("rename failed"),
            ));
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            PluginPersistError::from_io(PluginPersistStage::BeforeRename, e)
        })?;
        #[cfg(unix)]
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                Self::sync_parent_dir(
                    parent,
                    #[cfg(feature = "failpoints")]
                    fault,
                    #[cfg(any(test, feature = "failpoints"))]
                    custom_open_err,
                    #[cfg(any(test, feature = "failpoints"))]
                    custom_sync_err,
                )?;
            }
        }
        #[cfg(feature = "failpoints")]
        if fault == Some(PluginPersistFault::PostDurableBeforeSwap) {
            return Err(PluginPersistError::from_io(
                PluginPersistStage::DurableSwapPending,
                std::io::Error::other("interrupted before live swap"),
            ));
        }
        #[cfg(any(test, feature = "failpoints"))]
        if let Some(hook) = after_durable_hook {
            hook().map_err(|e| {
                PluginPersistError::from_io(PluginPersistStage::DurableSwapPending, e)
            })?;
        }
        Ok(true)
    }

    fn rebuild_namespace_store(
        &self,
        namespace: &str,
        records: &BTreeMap<(String, String), InstalledPluginRecord>,
    ) -> Result<PackageStore, String> {
        let mut store = PackageStore::new();
        for rec in records.values().filter(|r| r.namespace == namespace) {
            store
                .commit_import(
                    &rec.bundle,
                    &rec.namespace,
                    self.host_abi,
                    &[],
                    &self.limits,
                )
                .map_err(|e| format!("candidate store rebuild failed: {e}"))?;
        }
        Ok(store)
    }

    /// Transactional plugin install (`P0.5`/`S4`): acquires writer lock, reloads disk state
    /// if another writer updated it, stages on a private candidate store, persists
    /// `plugins_state.json` atomically FIRST, and swaps live state ONLY after durable
    /// persistence succeeds!
    pub fn install_bundle(
        &mut self,
        bundle: &HBPkgBundle,
        namespace: &str,
    ) -> Result<String, PluginHostError> {
        self.install_bundle_inner(
            bundle,
            namespace,
            #[cfg(feature = "failpoints")]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
        )
    }

    /// Fault-injection wrapper compiled strictly under `--features failpoints` (`S4`).
    #[cfg(feature = "failpoints")]
    pub fn install_bundle_with_fault_for_test(
        &mut self,
        bundle: &HBPkgBundle,
        namespace: &str,
        fault: PluginPersistFault,
    ) -> Result<String, PluginHostError> {
        self.install_bundle_inner(bundle, namespace, Some(fault), None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn install_bundle_inner(
        &mut self,
        bundle: &HBPkgBundle,
        namespace: &str,
        #[cfg(feature = "failpoints")] fault: Option<PluginPersistFault>,
        #[cfg(any(test, feature = "failpoints"))] custom_open_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] custom_sync_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] after_durable_hook: Option<
            fn() -> Result<(), std::io::Error>,
        >,
    ) -> Result<String, PluginHostError> {
        if self.dispositions.get(&bundle.manifest.name) == Some(&AdapterDisposition::Retired) {
            return Err(PluginHostError::Retired(format!(
                "plugin {:?} is retired",
                bundle.manifest.name
            )));
        }
        let _lock = if let Some(ref path) = self.persist_path {
            Some(hbllm_hcir_kernel::acquire_file_lock(path).map_err(|e| {
                let pe = PluginPersistError {
                    stage: PluginPersistStage::BeforeRename,
                    cause: format!("lock plugins_state: {e:?}"),
                };
                if self.needs_reconcile {
                    PluginHostError::Unavailable(pe)
                } else {
                    PluginHostError::Persistence(pe)
                }
            })?)
        } else {
            None
        };
        if let Some(ref path) = self.persist_path {
            let (stores, installed_records, next_install_seq) =
                Self::load_state_from_path(path, self.host_abi, &self.limits).map_err(|cause| {
                    let pe = PluginPersistError {
                        stage: self
                            .unavailable_reason
                            .as_ref()
                            .map_or(PluginPersistStage::ReplacedUnsynced, |r| r.stage),
                        cause,
                    };
                    self.needs_reconcile = true;
                    self.unavailable_reason = Some(pe.clone());
                    PluginHostError::Unavailable(pe)
                })?;
            self.stores = stores;
            self.installed_records = installed_records;
            self.next_install_seq = next_install_seq;
            self.needs_reconcile = false;
            self.unavailable_reason = None;
        }
        let mut cand_store = self
            .rebuild_namespace_store(namespace, &self.installed_records)
            .map_err(PluginHostError::Validation)?;
        let undo = cand_store
            .commit_import(bundle, namespace, self.host_abi, &[], &self.limits)
            .map_err(|e| PluginHostError::Validation(e.to_string()))?;
        let digest = blake3::hash(&serde_json::to_vec(bundle).unwrap_or_default())
            .to_hex()
            .to_string();
        let ver = bundle.manifest.version.clone();
        let next_seq = self
            .next_install_seq
            .get(namespace)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        let import_id = format!("import-{}-{}", bundle.manifest.name, next_seq);
        let rec = InstalledPluginRecord {
            package_name: bundle.manifest.name.clone(),
            namespace: namespace.to_string(),
            import_id: import_id.clone(),
            version: ver,
            bundle_digest: digest,
            bundle: bundle.clone(),
            undo,
        };
        let mut next_records = self.installed_records.clone();
        next_records.insert((namespace.to_string(), bundle.manifest.name.clone()), rec);
        if let Err(pe) = Self::persist_records(
            self.persist_path.as_ref(),
            &next_records,
            #[cfg(feature = "failpoints")]
            fault,
            #[cfg(any(test, feature = "failpoints"))]
            custom_open_err,
            #[cfg(any(test, feature = "failpoints"))]
            custom_sync_err,
            #[cfg(any(test, feature = "failpoints"))]
            after_durable_hook,
        ) {
            if pe.requires_reconcile() {
                self.needs_reconcile = true;
                self.unavailable_reason = Some(pe.clone());
            }
            return Err(PluginHostError::Persistence(pe));
        }
        // Only swap visible live state after durable persistence succeeds!
        self.stores.insert(namespace.to_string(), cand_store);
        self.installed_records = next_records;
        self.next_install_seq
            .insert(namespace.to_string(), next_seq);
        Ok(import_id)
    }

    /// Owner-bound atomic uninstall (`W09`/`P0.5`/`S4`): acquires writer lock, reloads disk
    /// state, persists remaining records on a private candidate store FIRST before mutating
    /// live maps or stores.
    pub fn uninstall_by_owner(
        &mut self,
        package_name: &str,
        namespace: &str,
        expected_import_id: Option<&str>,
    ) -> Result<InstalledPluginSummary, PluginUninstallError> {
        self.uninstall_by_owner_inner(
            package_name,
            namespace,
            expected_import_id,
            #[cfg(feature = "failpoints")]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
            #[cfg(any(test, feature = "failpoints"))]
            None,
        )
    }

    /// Fault-injection wrapper compiled strictly under `--features failpoints` (`S4`).
    #[cfg(feature = "failpoints")]
    pub fn uninstall_by_owner_with_fault_for_test(
        &mut self,
        package_name: &str,
        namespace: &str,
        expected_import_id: Option<&str>,
        fault: PluginPersistFault,
    ) -> Result<InstalledPluginSummary, PluginUninstallError> {
        self.uninstall_by_owner_inner(
            package_name,
            namespace,
            expected_import_id,
            Some(fault),
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn uninstall_by_owner_inner(
        &mut self,
        package_name: &str,
        namespace: &str,
        expected_import_id: Option<&str>,
        #[cfg(feature = "failpoints")] fault: Option<PluginPersistFault>,
        #[cfg(any(test, feature = "failpoints"))] custom_open_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] custom_sync_err: Option<fn() -> std::io::Error>,
        #[cfg(any(test, feature = "failpoints"))] after_durable_hook: Option<
            fn() -> Result<(), std::io::Error>,
        >,
    ) -> Result<InstalledPluginSummary, PluginUninstallError> {
        let _lock = if let Some(ref path) = self.persist_path {
            Some(hbllm_hcir_kernel::acquire_file_lock(path).map_err(|e| {
                let pe = PluginPersistError {
                    stage: PluginPersistStage::BeforeRename,
                    cause: format!("lock plugins_state: {e:?}"),
                };
                if self.needs_reconcile {
                    PluginUninstallError::Unavailable(pe)
                } else {
                    PluginUninstallError::Persistence(pe)
                }
            })?)
        } else {
            None
        };
        if let Some(ref path) = self.persist_path {
            let (stores, installed_records, next_install_seq) =
                Self::load_state_from_path(path, self.host_abi, &self.limits).map_err(|cause| {
                    let pe = PluginPersistError {
                        stage: self
                            .unavailable_reason
                            .as_ref()
                            .map_or(PluginPersistStage::ReplacedUnsynced, |r| r.stage),
                        cause,
                    };
                    self.needs_reconcile = true;
                    self.unavailable_reason = Some(pe.clone());
                    PluginUninstallError::Unavailable(pe)
                })?;
            self.stores = stores;
            self.installed_records = installed_records;
            self.next_install_seq = next_install_seq;
            self.needs_reconcile = false;
            self.unavailable_reason = None;
        }
        let key = (namespace.to_string(), package_name.to_string());
        let Some(rec) = self.installed_records.get(&key).cloned() else {
            if self
                .installed_records
                .keys()
                .any(|(ns, pkg)| pkg == package_name && ns != namespace)
            {
                return Err(PluginUninstallError::CrossOwner(format!(
                    "plugin {package_name:?} is owned by another namespace"
                )));
            }
            return Err(PluginUninstallError::NotFound(format!(
                "plugin {package_name:?} is not installed in namespace {namespace:?}"
            )));
        };
        if let Some(exp) = expected_import_id {
            if rec.import_id != exp {
                return Err(PluginUninstallError::StaleImport(format!(
                    "stale import_id {exp:?}; active is {:?}",
                    rec.import_id
                )));
            }
        }
        let mut next_records = self.installed_records.clone();
        next_records.remove(&key);
        let cand_store = self
            .rebuild_namespace_store(namespace, &next_records)
            .map_err(PluginUninstallError::Internal)?;
        if let Err(pe) = Self::persist_records(
            self.persist_path.as_ref(),
            &next_records,
            #[cfg(feature = "failpoints")]
            fault,
            #[cfg(any(test, feature = "failpoints"))]
            custom_open_err,
            #[cfg(any(test, feature = "failpoints"))]
            custom_sync_err,
            #[cfg(any(test, feature = "failpoints"))]
            after_durable_hook,
        ) {
            if pe.requires_reconcile() {
                self.needs_reconcile = true;
                self.unavailable_reason = Some(pe.clone());
            }
            return Err(PluginUninstallError::Persistence(pe));
        }
        self.stores.insert(namespace.to_string(), cand_store);
        self.installed_records = next_records;
        Ok(InstalledPluginSummary {
            package_name: rec.package_name,
            namespace: rec.namespace,
            import_id: rec.import_id,
            version: rec.version,
            bundle_digest: rec.bundle_digest,
        })
    }

    pub fn list_installed_for_namespace(
        &self,
        namespace: &str,
    ) -> Result<Vec<InstalledPluginSummary>, PluginPersistError> {
        self.ensure_not_fenced()?;
        Ok(self
            .installed_records
            .values()
            .filter(|r| r.namespace == namespace)
            .map(|r| InstalledPluginSummary {
                package_name: r.package_name.clone(),
                namespace: r.namespace.clone(),
                import_id: r.import_id.clone(),
                version: r.version.clone(),
                bundle_digest: r.bundle_digest.clone(),
            })
            .collect())
    }

    /// Reconcile automatically if fenced, then list installed plugins for `namespace`.
    pub fn list_installed_for_namespace_checked(
        &mut self,
        namespace: &str,
    ) -> Result<Vec<InstalledPluginSummary>, PluginPersistError> {
        self.reconcile_if_needed()?;
        self.list_installed_for_namespace(namespace)
    }

    pub fn is_installed(&self, package_name: &str) -> Result<bool, PluginPersistError> {
        self.ensure_not_fenced()?;
        Ok(self
            .stores
            .values()
            .any(|s| s.installed_packages().contains_key(package_name)))
    }

    pub fn is_installed_in_namespace(
        &self,
        package_name: &str,
        namespace: &str,
    ) -> Result<bool, PluginPersistError> {
        self.ensure_not_fenced()?;
        let in_registry = self
            .installed_records
            .contains_key(&(namespace.to_string(), package_name.to_string()));
        let in_store = self
            .stores
            .get(namespace)
            .is_some_and(|s| s.installed_packages().contains_key(package_name));
        Ok(in_registry && in_store)
    }

    pub fn active_handler_summary(
        &mut self,
        package_name: &str,
        namespace: &str,
    ) -> Result<Option<InstalledPluginSummary>, PluginPersistError> {
        self.reconcile_if_needed()?;
        let Some(rec) = self
            .installed_records
            .get(&(namespace.to_string(), package_name.to_string()))
        else {
            return Ok(None);
        };
        if !self
            .stores
            .get(namespace)
            .is_some_and(|s| s.installed_packages().contains_key(package_name))
        {
            return Err(PluginPersistError {
                stage: PluginPersistStage::DurableSwapPending,
                cause: format!("registry/store divergence for {package_name:?}"),
            });
        }
        Ok(Some(InstalledPluginSummary {
            package_name: rec.package_name.clone(),
            namespace: rec.namespace.clone(),
            import_id: rec.import_id.clone(),
            version: rec.version.clone(),
            bundle_digest: rec.bundle_digest.clone(),
        }))
    }

    pub fn active_undo_manifest(
        &self,
        package_name: &str,
        namespace: &str,
    ) -> Result<Option<UndoManifest>, PluginPersistError> {
        self.ensure_not_fenced()?;
        Ok(self
            .installed_records
            .get(&(namespace.to_string(), package_name.to_string()))
            .map(|r| r.undo.clone()))
    }

    pub fn next_install_seq(&self, namespace: &str) -> Result<u64, PluginPersistError> {
        self.ensure_not_fenced()?;
        Ok(self.next_install_seq.get(namespace).copied().unwrap_or(0))
    }

    /// Execute a namespace-scoped plugin handler resolution (auto-reconciling when fenced so
    /// no stale handler can ever run after a post-rename failure).
    pub fn resolve_for_execution(
        &mut self,
        package_name: &str,
        namespace: &str,
    ) -> Result<InstalledPluginSummary, PluginHostError> {
        self.reconcile_if_needed()
            .map_err(PluginHostError::Unavailable)?;
        match self.active_handler_summary(package_name, namespace) {
            Ok(Some(sum)) => Ok(sum),
            Ok(None) => Err(PluginHostError::Validation(format!(
                "plugin {package_name:?} not active in namespace {namespace:?}"
            ))),
            Err(pe) => Err(PluginHostError::Unavailable(pe)),
        }
    }
}

/// Driver host delegating EVERY actuator send strictly through [`DeviceDispatchOwner`].
pub struct DriverHost {
    owner: Arc<DeviceDispatchOwner>,
}

impl DriverHost {
    pub fn new(owner: Arc<DeviceDispatchOwner>) -> Self {
        Self { owner }
    }

    pub fn dispatch(
        &self,
        intent: &EffectIntent,
        now_ms: u64,
        transport: &dyn Fn(&EffectIntent) -> TransportOutcome,
    ) -> Result<EffectRecord, String> {
        self.owner.dispatch(intent, now_ms, None, transport)
    }

    /// Dispatch a framed JSON-line device command strictly through [`DeviceDispatchOwner`],
    /// returning the serialized [`DeviceWireFrame`] and verified [`EffectRecord`].
    pub fn dispatch_json_line(
        &self,
        intent: &EffectIntent,
        sequence: u64,
        now_ms: u64,
        transport: &dyn Fn(&str) -> Result<String, String>,
    ) -> Result<(EffectRecord, DeviceWireFrame), String> {
        let frame = DeviceWireFrame::from_intent(intent, sequence)?;
        let encoded = frame.encode_line()?;
        let rec = self
            .owner
            .dispatch(intent, now_ms, None, &|_| match transport(&encoded) {
                Ok(ack_line) => match DeviceWireAck::decode_line(&ack_line) {
                    Ok(ack)
                        if ack.sequence == sequence
                            && ack.payload_digest == frame.payload_digest =>
                    {
                        if ack.accepted {
                            TransportOutcome::VerifiedEffect(ack.device_receipt)
                        } else {
                            TransportOutcome::Failed(
                                ack.error.unwrap_or_else(|| "device rejected frame".into()),
                            )
                        }
                    }
                    Ok(_) | Err(_) => TransportOutcome::LostAck,
                },
                Err(reason) => TransportOutcome::Failed(reason),
            })?;
        Ok((rec, frame))
    }
}

/// Integrity-checked JSON-line wire frame for external hardware/IoT transports (`R4`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DeviceWireFrame {
    pub sequence: u64,
    pub operation_id: String,
    pub actuator_id: String,
    pub partition_key: String,
    pub principal_id: String,
    pub payload_digest: String,
    pub payload_json: String,
}

impl DeviceWireFrame {
    pub fn from_intent(intent: &EffectIntent, sequence: u64) -> Result<Self, String> {
        let actual = EffectIntent::compute_payload_digest(&intent.payload_json);
        if actual != intent.payload_digest {
            return Err("intent payload digest mismatch".to_string());
        }
        Ok(Self {
            sequence,
            operation_id: intent.operation_id.clone(),
            actuator_id: intent.actuator_id.clone(),
            partition_key: intent.partition_key.clone(),
            principal_id: intent.principal_id.clone(),
            payload_digest: intent.payload_digest.clone(),
            payload_json: intent.payload_json.clone(),
        })
    }

    pub fn encode_line(&self) -> Result<String, String> {
        let mut s = serde_json::to_string(self).map_err(|e| e.to_string())?;
        s.push('\n');
        Ok(s)
    }

    pub fn decode_line(line: &str) -> Result<Self, String> {
        let frame: Self = serde_json::from_str(line.trim()).map_err(|e| e.to_string())?;
        let actual = EffectIntent::compute_payload_digest(&frame.payload_json);
        if actual != frame.payload_digest {
            return Err("device wire frame payload digest mismatch".to_string());
        }
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hbllm_hcir_codec::{HBPkgManifest, PermissionScope};

    fn test_abi() -> SemVer {
        SemVer {
            major: 1,
            minor: 0,
            patch: 0,
        }
    }

    fn test_bundle(name: &str, ver: &str) -> HBPkgBundle {
        HBPkgBundle {
            manifest: HBPkgManifest {
                name: name.into(),
                version: ver.into(),
                min_abi_version: "1.0.0".into(),
                description: format!("plugin {name}"),
                capabilities: vec![],
                permissions: vec![PermissionScope::ReadMemory],
                dependencies: BTreeMap::new(),
                asset_dirs: vec![],
                optional_extensions: BTreeMap::new(),
                required_features: vec![],
                extra_fields: BTreeMap::new(),
            },
            files: BTreeMap::from([(format!("{name}.txt"), format!("{name}@{ver}"))]),
            symbol_map: BTreeMap::new(),
            optional_extensions: BTreeMap::new(),
        }
    }

    fn ordinary_open_denied() -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied")
    }

    fn ordinary_sync_io_err() -> std::io::Error {
        std::io::Error::from_raw_os_error(5) // EIO — no special marker string!
    }

    fn ordinary_swap_exit() -> Result<(), std::io::Error> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "process interrupted before live swap",
        ))
    }

    fn child_exit_after_durable() -> Result<(), std::io::Error> {
        std::process::exit(99);
    }

    #[test]
    fn ordinary_os_errors_post_rename_fence_reads_and_reconcile_across_restarts() {
        let dir = std::env::temp_dir().join(format!(
            "hbllm_plugin_oserr_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plugins_state.json");
        let abi = test_abi();

        let mut h1 = PluginHost::open_or_create(&path, abi).unwrap();
        let id_v1 = h1
            .install_bundle(&test_bundle("sensor_pkg", "1.0.0"), "ns_a")
            .unwrap();
        assert_eq!(h1.next_install_seq("ns_a").unwrap(), 1);
        assert!(h1
            .active_undo_manifest("sensor_pkg", "ns_a")
            .unwrap()
            .is_some());

        // Ordinary PermissionDenied at parent dir open AFTER install rename (no special string!).
        let err_open = h1
            .install_bundle_inner(
                &test_bundle("sensor_pkg_v2", "2.0.0"),
                "ns_a",
                #[cfg(feature = "failpoints")]
                None,
                Some(ordinary_open_denied),
                None,
                None,
            )
            .unwrap_err();
        match err_open {
            PluginHostError::Persistence(pe) => {
                assert_eq!(pe.stage, PluginPersistStage::ReplacedUnsynced);
                assert!(pe.cause.to_lowercase().contains("permission denied"));
            }
            other => panic!("expected Persistence(ReplacedUnsynced), got {other:?}"),
        }
        // Fenced reads refuse to serve stale pre-rename snapshot!
        assert!(h1.needs_reconcile());
        assert!(h1.list_installed_for_namespace("ns_a").is_err());
        assert!(h1.is_installed("sensor_pkg").is_err());
        assert!(h1
            .is_installed_in_namespace("sensor_pkg_v2", "ns_a")
            .is_err());
        assert!(h1.active_undo_manifest("sensor_pkg", "ns_a").is_err());
        assert!(h1.next_install_seq("ns_a").is_err());

        // Second host immediately sees sensor_pkg + sensor_pkg_v2 and seq 2.
        let h2 = PluginHost::open_or_create(&path, abi).unwrap();
        let h2_list = h2.list_installed_for_namespace("ns_a").unwrap();
        assert_eq!(h2_list.len(), 2);
        assert!(h2
            .is_installed_in_namespace("sensor_pkg_v2", "ns_a")
            .unwrap());
        assert_eq!(h2.next_install_seq("ns_a").unwrap(), 2);

        // Immediate execution resolution auto-reconciles without manual repair!
        let resolved = h1.resolve_for_execution("sensor_pkg_v2", "ns_a").unwrap();
        assert_eq!(resolved.version, "2.0.0");
        assert_ne!(resolved.import_id, id_v1);
        assert!(!h1.needs_reconcile());
        assert_eq!(h1.next_install_seq("ns_a").unwrap(), 2);
        assert!(h1
            .active_undo_manifest("sensor_pkg_v2", "ns_a")
            .unwrap()
            .is_some());

        // Ordinary EIO at parent dir sync AFTER uninstall rename!
        let u_err = h1
            .uninstall_by_owner_inner(
                "sensor_pkg_v2",
                "ns_a",
                Some(&resolved.import_id),
                #[cfg(feature = "failpoints")]
                None,
                None,
                Some(ordinary_sync_io_err),
                None,
            )
            .unwrap_err();
        assert!(matches!(
            u_err,
            PluginUninstallError::Persistence(ref pe)
                if pe.stage == PluginPersistStage::ReplacedUnsynced
        ));
        assert!(h1.needs_reconcile());
        // Stale handler CANNOT run after post-rename uninstall failure!
        let exec_err = h1
            .resolve_for_execution("sensor_pkg_v2", "ns_a")
            .unwrap_err();
        assert!(matches!(exec_err, PluginHostError::Validation(_)));
        assert!(!h1.needs_reconcile());
        assert!(!h1
            .is_installed_in_namespace("sensor_pkg_v2", "ns_a")
            .unwrap());
        assert!(h1
            .active_undo_manifest("sensor_pkg_v2", "ns_a")
            .unwrap()
            .is_none());

        // Install v3, then fail v4 at DurableSwapPending, make disk unreadable -> stays Unavailable!
        let id_v3 = h1
            .install_bundle(&test_bundle("sensor_pkg_v3", "3.0.0"), "ns_a")
            .unwrap();
        let swap_err = h1
            .install_bundle_inner(
                &test_bundle("sensor_pkg_v4", "4.0.0"),
                "ns_a",
                #[cfg(feature = "failpoints")]
                None,
                None,
                None,
                Some(ordinary_swap_exit),
            )
            .unwrap_err();
        assert!(matches!(
            swap_err,
            PluginHostError::Persistence(ref pe)
                if pe.stage == PluginPersistStage::DurableSwapPending
        ));
        let good_bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, b"{corrupt").unwrap();
        assert!(h1.reconcile_from_disk().is_err());
        assert!(h1.needs_reconcile());
        assert!(h1.unavailable_reason().is_some());
        assert!(h1.list_installed_for_namespace_checked("ns_a").is_err());
        // Restore valid disk bytes -> retry & two restarts all agree on sensor_pkg_v4!
        std::fs::write(&path, good_bytes).unwrap();
        assert!(h1.list_installed_for_namespace_checked("ns_a").is_ok());
        assert!(!h1.needs_reconcile());
        let r1 = PluginHost::open_or_create(&path, abi).unwrap();
        let r2 = PluginHost::open_or_create(&path, abi).unwrap();
        let s1 = r1.list_installed_for_namespace("ns_a").unwrap();
        let s2 = r2.list_installed_for_namespace("ns_a").unwrap();
        assert_eq!(s1, s2);
        let v4_entry = s1
            .iter()
            .find(|p| p.package_name == "sensor_pkg_v4")
            .expect("sensor_pkg_v4 must survive two restarts");
        assert_eq!(v4_entry.version, "4.0.0");
        assert_ne!(v4_entry.import_id, id_v3);
        assert_eq!(
            r1.next_install_seq("ns_a").unwrap(),
            r2.next_install_seq("ns_a").unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_child_exit_after_durable_rename_before_live_swap_recovers_cleanly() {
        const ENV_DIR: &str = "HBLLM_PLUGIN_CRASH_TEST_DIR";
        if let Ok(raw_dir) = std::env::var(ENV_DIR) {
            let path = PathBuf::from(raw_dir).join("plugins_state.json");
            let mut h = PluginHost::open_or_create(&path, test_abi()).unwrap();
            let _ = h.install_bundle_inner(
                &test_bundle("crash_pkg", "1.0.0"),
                "ns_c",
                #[cfg(feature = "failpoints")]
                None,
                None,
                None,
                Some(child_exit_after_durable),
            );
            panic!("child must have exited at after_durable_hook");
        }
        let dir = std::env::temp_dir().join(format!(
            "hbllm_plugin_crash_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = std::env::current_exe().unwrap();
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "plugins::tests::real_child_exit_after_durable_rename_before_live_swap_recovers_cleanly",
            ])
            .env(ENV_DIR, &dir)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(99), "expected child exit 99");
        let path = dir.join("plugins_state.json");
        let mut r1 = PluginHost::open_or_create(&path, test_abi()).unwrap();
        assert_eq!(
            r1.resolve_for_execution("crash_pkg", "ns_c")
                .unwrap()
                .version,
            "1.0.0"
        );
        let r2 = PluginHost::open_or_create(&path, test_abi()).unwrap();
        assert_eq!(
            r1.list_installed_for_namespace("ns_c").unwrap(),
            r2.list_installed_for_namespace("ns_c").unwrap()
        );
        assert_eq!(r1.next_install_seq("ns_c").unwrap(), 1);
        assert_eq!(r2.next_install_seq("ns_c").unwrap(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Verified acknowledgement frame paired with a [`DeviceWireFrame`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DeviceWireAck {
    pub sequence: u64,
    pub payload_digest: String,
    pub accepted: bool,
    pub device_receipt: String,
    #[serde(default)]
    pub error: Option<String>,
}

impl DeviceWireAck {
    pub fn encode_line(&self) -> Result<String, String> {
        let mut s = serde_json::to_string(self).map_err(|e| e.to_string())?;
        s.push('\n');
        Ok(s)
    }

    pub fn decode_line(line: &str) -> Result<Self, String> {
        serde_json::from_str(line.trim()).map_err(|e| e.to_string())
    }
}
