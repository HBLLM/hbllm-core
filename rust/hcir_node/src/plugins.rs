//! M5/R4 quarantine-enforced plugin host, single-owner driver host (`G04`),
//! and machine-readable adapter disposition manifest (zero Python subprocesses).

use std::collections::BTreeMap;
use std::sync::Arc;

use hbllm_hcir_codec::{HBPkgBundle, PackageStore, QuarantineLimits, SemVer};
use hbllm_hcir_vm::{DeviceDispatchOwner, EffectIntent, EffectRecord, TransportOutcome};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterDisposition {
    NativeRust,
    ExternalOptional,
    Retired,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AdapterEntry {
    pub name: String,
    pub disposition: AdapterDisposition,
    pub python_required: bool,
    pub notes: String,
}

/// Machine-readable disposition manifest covering all plugin/adapter families.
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

/// Pure-Rust plugin host enforcing `.hbpkg` quarantine and zero Python execution.
pub struct PluginHost {
    store: PackageStore,
    host_abi: SemVer,
    limits: QuarantineLimits,
    dispositions: BTreeMap<String, AdapterDisposition>,
}

impl PluginHost {
    pub fn new(host_abi: SemVer) -> Self {
        let dispositions = adapter_disposition_manifest()
            .into_iter()
            .map(|a| (a.name, a.disposition))
            .collect();
        Self {
            store: PackageStore::new(),
            host_abi,
            limits: QuarantineLimits::default(),
            dispositions,
        }
    }

    pub fn install_bundle(
        &mut self,
        bundle: &HBPkgBundle,
        namespace: &str,
    ) -> Result<String, String> {
        if self.dispositions.get(&bundle.manifest.name) == Some(&AdapterDisposition::Retired) {
            return Err(format!("plugin {:?} is retired", bundle.manifest.name));
        }
        let undo = self
            .store
            .commit_import(bundle, namespace, self.host_abi, &[], &self.limits)
            .map_err(|e| e.to_string())?;
        Ok(undo.import_id)
    }

    pub fn is_installed(&self, package_name: &str) -> bool {
        self.store.installed_packages().contains_key(package_name)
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
}
