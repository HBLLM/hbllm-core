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

/// Verified acknowledgement frame returned by a [`JsonLineDeviceTransport`].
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

/// Pure-Rust JSON-line device transport codec enforcing frame digest verification.
#[derive(Default)]
pub struct JsonLineDeviceTransport;

impl JsonLineDeviceTransport {
    pub fn new() -> Self {
        Self
    }

    pub fn loopback_exchange(&self, line: &str) -> Result<String, String> {
        let frame = DeviceWireFrame::decode_line(line)?;
        let ack = DeviceWireAck {
            sequence: frame.sequence,
            payload_digest: frame.payload_digest,
            accepted: true,
            device_receipt: format!("dev-rcpt:{}:{}", frame.actuator_id, frame.sequence),
            error: None,
        };
        ack.encode_line()
    }
}
