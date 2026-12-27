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

/// Error variants for owner-bound plugin uninstall (`W09`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PluginUninstallError {
    NotFound(String),
    CrossOwner(String),
    StaleImport(String),
    Internal(String),
}

/// Pure-Rust plugin host enforcing `.hbpkg` quarantine, persistent owner-bound
/// undo manifests, and zero Python execution.
pub struct PluginHost {
    stores: BTreeMap<String, PackageStore>,
    host_abi: SemVer,
    limits: QuarantineLimits,
    dispositions: BTreeMap<String, AdapterDisposition>,
    persist_path: Option<PathBuf>,
    installed_records: BTreeMap<(String, String), InstalledPluginRecord>,
    next_install_seq: BTreeMap<String, u64>,
}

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
        }
    }

    /// Open a persistent plugin host backed by `path` (replaying active installations
    /// into namespace-isolated `PackageStore`s while preserving each record's original
    /// owner-bound `import_id` across restarts; `W09`).
    pub fn open_or_create(path: impl Into<PathBuf>, host_abi: SemVer) -> Result<Self, String> {
        let path = path.into();
        let mut host = Self::new(host_abi);
        if path.exists() {
            let raw = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let records: Vec<InstalledPluginRecord> =
                serde_json::from_str(&raw).map_err(|e| format!("corrupt plugins_state: {e}"))?;
            for rec in records {
                let mut replayed = rec.clone();
                let store = host.stores.entry(rec.namespace.clone()).or_default();
                let undo = store
                    .commit_import(
                        &rec.bundle,
                        &rec.namespace,
                        host.host_abi,
                        &[],
                        &host.limits,
                    )
                    .map_err(|e| {
                        format!(
                            "failed to replay plugin {:?} in namespace {:?}: {e}",
                            rec.package_name, rec.namespace
                        )
                    })?;
                // Keep internal `undo` synchronized with the replayed PackageStore,
                // but NEVER overwrite the caller-visible persisted `import_id`!
                replayed.undo = undo;
                let parsed_seq = replayed
                    .import_id
                    .rsplit('-')
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let next = host
                    .next_install_seq
                    .entry(replayed.namespace.clone())
                    .or_insert(0);
                *next = (*next).max(parsed_seq);
                host.installed_records.insert(
                    (replayed.namespace.clone(), replayed.package_name.clone()),
                    replayed,
                );
            }
        }
        host.persist_path = Some(path);
        Ok(host)
    }

    fn persist_records(
        persist_path: Option<&PathBuf>,
        records: &BTreeMap<(String, String), InstalledPluginRecord>,
    ) -> Result<(), String> {
        let Some(path) = persist_path else {
            return Ok(());
        };
        let list: Vec<&InstalledPluginRecord> = records.values().collect();
        crate::state_persist::write_json_atomic(path, &list)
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

    /// Transactional plugin install (`P0.5`): stages on a private candidate store,
    /// persists `plugins_state.json` atomically FIRST, and swaps live state ONLY after
    /// durable persistence succeeds!
    pub fn install_bundle(
        &mut self,
        bundle: &HBPkgBundle,
        namespace: &str,
    ) -> Result<String, String> {
        if self.dispositions.get(&bundle.manifest.name) == Some(&AdapterDisposition::Retired) {
            return Err(format!("plugin {:?} is retired", bundle.manifest.name));
        }
        let mut cand_store = self.rebuild_namespace_store(namespace, &self.installed_records)?;
        let undo = cand_store
            .commit_import(bundle, namespace, self.host_abi, &[], &self.limits)
            .map_err(|e| e.to_string())?;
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
        Self::persist_records(self.persist_path.as_ref(), &next_records)?;
        // Only swap visible live state after durable persistence succeeds!
        self.stores.insert(namespace.to_string(), cand_store);
        self.installed_records = next_records;
        self.next_install_seq
            .insert(namespace.to_string(), next_seq);
        Ok(import_id)
    }

    /// Owner-bound atomic uninstall (`W09`/`P0.5`): persists remaining records on a private
    /// candidate store FIRST before mutating live maps or stores.
    pub fn uninstall_by_owner(
        &mut self,
        package_name: &str,
        namespace: &str,
        expected_import_id: Option<&str>,
    ) -> Result<InstalledPluginSummary, PluginUninstallError> {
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
        Self::persist_records(self.persist_path.as_ref(), &next_records)
            .map_err(PluginUninstallError::Internal)?;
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

    pub fn list_installed_for_namespace(&self, namespace: &str) -> Vec<InstalledPluginSummary> {
        self.installed_records
            .values()
            .filter(|r| r.namespace == namespace)
            .map(|r| InstalledPluginSummary {
                package_name: r.package_name.clone(),
                namespace: r.namespace.clone(),
                import_id: r.import_id.clone(),
                version: r.version.clone(),
                bundle_digest: r.bundle_digest.clone(),
            })
            .collect()
    }

    pub fn is_installed(&self, package_name: &str) -> bool {
        self.stores
            .values()
            .any(|s| s.installed_packages().contains_key(package_name))
    }

    pub fn is_installed_in_namespace(&self, package_name: &str, namespace: &str) -> bool {
        self.installed_records
            .contains_key(&(namespace.to_string(), package_name.to_string()))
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
