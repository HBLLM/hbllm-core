//! Authoritative, strongly typed, versioned replay receipt contract (`R31-03`).
//!
//! Lives in `hbllm_hcir_kernel` to preserve the strict crate DAG (zero dependency on
//! `hbllm_hcir_codec`, `hbllm_hcir_vm`, or `hbllm_hcir_cognition`). Every receipt
//! accepted by the kernel is guaranteed to deserialize cleanly into its matching
//! production consumer (`TurnResponse` / `IntegratedReceipt`) with identical semantics.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::authority::KernelError;

/// Legacy Session 29 receipt kind identifier accepted ONLY during historical
/// snapshot migration (`R31-01`), never for new modern production receipts.
pub const LEGACY_TURN_V0_RECEIPT_KIND: &str = "legacy_turn_v0";

/// Recognized modern receipt kinds validated strictly by the kernel (`R30-05`, `R31-03`).
pub const VM_TURN_RECEIPT_KIND: &str = "vm_turn";
pub const INTEGRATED_TURN_RECEIPT_KIND: &str = "integrated_turn";

/// Returns `true` for recognized modern receipt kind identifiers.
pub fn is_recognized_receipt_kind(kind: &str) -> bool {
    matches!(kind, VM_TURN_RECEIPT_KIND | INTEGRATED_TURN_RECEIPT_KIND)
}

/// Supported terminal actuator decisions (reused directly by `hbllm_hcir_vm::turn`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptActionStatus {
    None,
    Denied,
}

/// Coarse Unicode script classification matching `hbllm_hcir_codec::ScriptTag`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptScriptTag {
    Latin,
    Sinhala,
    Tamil,
    Numeric,
    Punctuation,
    Symbol,
    Other,
}

/// Token span record matching `hbllm_hcir_codec::TextSpanToken` (`deny_unknown_fields`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptToken {
    pub surface: String,
    pub normalized: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub is_word: bool,
    pub script: ReceiptScriptTag,
}

impl ReceiptToken {
    pub fn validate(&self) -> Result<(), KernelError> {
        if self.byte_start > self.byte_end {
            return Err(KernelError::InvalidReceipt(format!(
                "token byte_start ({}) exceeds byte_end ({})",
                self.byte_start, self.byte_end
            )));
        }
        Ok(())
    }
}

/// Language-neutral intermediate representation matching `hbllm_hcir_codec::MeaningIr`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptMeaning {
    pub language_tag: String,
    pub original_text_digest: String,
    pub tokens: Vec<ReceiptToken>,
    pub slots: BTreeMap<String, ReceiptToken>,
    pub dominant_script: ReceiptScriptTag,
}

impl ReceiptMeaning {
    pub fn validate(&self) -> Result<(), KernelError> {
        if self.language_tag.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "meaning.language_tag must be non-empty".to_string(),
            ));
        }
        if self.original_text_digest.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "meaning.original_text_digest must be non-empty".to_string(),
            ));
        }
        for tok in &self.tokens {
            tok.validate()?;
        }
        for tok in self.slots.values() {
            tok.validate()?;
        }
        Ok(())
    }
}

/// Typed `vm_turn` response contract matching `hbllm_hcir_vm::TurnResponse` 1:1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VmTurnReceiptPayload {
    pub idempotency_key: String,
    pub payload_digest: String,
    pub meaning: ReceiptMeaning,
    pub retrieved_node_count: usize,
    pub memory_committed: bool,
    pub sensor_recorded: bool,
    pub action_status: ReceiptActionStatus,
    pub revision_after: u64,
    pub receipt_digest: String,
    pub replayed: bool,
}

impl VmTurnReceiptPayload {
    pub fn validate_against(
        &self,
        expected_key: &str,
        expected_payload_digest: &str,
        expected_revision: u64,
    ) -> Result<(), KernelError> {
        if self.idempotency_key != expected_key {
            return Err(KernelError::InvalidReceipt(
                "embedded idempotency_key mismatch".to_string(),
            ));
        }
        if self.payload_digest.is_empty() || self.payload_digest != expected_payload_digest {
            return Err(KernelError::InvalidReceipt(
                "embedded payload_digest mismatch".to_string(),
            ));
        }
        if self.revision_after != expected_revision {
            return Err(KernelError::InvalidReceipt(format!(
                "embedded revision_after {} does not match record revision {}",
                self.revision_after, expected_revision
            )));
        }
        if self.receipt_digest.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "receipt_digest must be non-empty".to_string(),
            ));
        }
        self.meaning.validate()?;
        Ok(())
    }
}

/// Optional fused M4 subsystem receipt summary validated alongside `integrated_turn`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptFusedSummary {
    pub vision_tracked_objects: usize,
    pub audio_transcript_corroborated: Option<bool>,
    pub sensor_delta: Option<f64>,
    pub sensor_rate_per_sec: Option<f64>,
    pub quantitative_conflict: Option<bool>,
    pub response_plan_digest: Option<String>,
    pub cortical_approved: Option<bool>,
    pub cortical_proposed_ops: usize,
}

impl ReceiptFusedSummary {
    pub fn validate(&self) -> Result<(), KernelError> {
        if let Some(d) = self.sensor_delta {
            if !d.is_finite() {
                return Err(KernelError::InvalidReceipt(
                    "fused.sensor_delta must be finite".to_string(),
                ));
            }
        }
        if let Some(r) = self.sensor_rate_per_sec {
            if !r.is_finite() {
                return Err(KernelError::InvalidReceipt(
                    "fused.sensor_rate_per_sec must be finite".to_string(),
                ));
            }
        }
        if let Some(ref dig) = self.response_plan_digest {
            if dig.is_empty() {
                return Err(KernelError::InvalidReceipt(
                    "fused.response_plan_digest must be non-empty when present".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Typed `integrated_turn` response contract matching `hbllm_hcir_cognition::IntegratedReceipt` 1:1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegratedTurnReceiptPayload {
    pub turn: VmTurnReceiptPayload,
    pub snn_spike_count: Option<usize>,
    pub fuzzy_combined_grade: Option<f64>,
    pub plan_order: Vec<String>,
    pub plan_total_cost: u64,
    pub integrated_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fused: Option<ReceiptFusedSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snn_topk_indices: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stn_windows: Option<BTreeMap<String, (f64, f64)>>,
}

impl IntegratedTurnReceiptPayload {
    pub fn validate_against(
        &self,
        expected_key: &str,
        expected_payload_digest: &str,
        expected_revision: u64,
    ) -> Result<(), KernelError> {
        self.turn
            .validate_against(expected_key, expected_payload_digest, expected_revision)?;
        if let Some(grade) = self.fuzzy_combined_grade {
            if !grade.is_finite() || !(0.0..=1.0).contains(&grade) {
                return Err(KernelError::InvalidReceipt(format!(
                    "fuzzy_combined_grade {grade} must be finite within [0.0, 1.0]"
                )));
            }
        }
        if self.integrated_digest.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "integrated_digest must be non-empty".to_string(),
            ));
        }
        if let Some(ref fused) = self.fused {
            fused.validate()?;
        }
        if let Some(ref windows) = self.stn_windows {
            for (node, &(earliest, latest)) in windows {
                if !earliest.is_finite() || !latest.is_finite() || earliest > latest + 1e-9 {
                    return Err(KernelError::InvalidReceipt(format!(
                        "stn_windows[{node:?}] = ({earliest}, {latest}) is invalid"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Decode and strictly validate a modern receipt payload using the single authoritative
/// typed contract (`R31-03`). Rejects unknown fields, invalid enums, incomplete `MeaningIr`,
/// invalid token spans, non-string `plan_order`, out-of-range fuzzy grades, and kind mismatches.
pub fn validate_typed_receipt_payload(
    receipt_kind: &str,
    response_json: &str,
    expected_key: &str,
    expected_payload_digest: &str,
    expected_revision: u64,
) -> Result<(), KernelError> {
    match receipt_kind {
        VM_TURN_RECEIPT_KIND => {
            let payload: VmTurnReceiptPayload =
                serde_json::from_str(response_json).map_err(|e| {
                    KernelError::InvalidReceipt(format!("invalid vm_turn payload: {e}"))
                })?;
            payload.validate_against(expected_key, expected_payload_digest, expected_revision)
        }
        INTEGRATED_TURN_RECEIPT_KIND => {
            let payload: IntegratedTurnReceiptPayload = serde_json::from_str(response_json)
                .map_err(|e| {
                    KernelError::InvalidReceipt(format!("invalid integrated_turn payload: {e}"))
                })?;
            payload.validate_against(expected_key, expected_payload_digest, expected_revision)
        }
        other => Err(KernelError::InvalidReceipt(format!(
            "unrecognized receipt_kind: {other:?}"
        ))),
    }
}

/// Infer the modern `receipt_kind` strictly from a validated historical response JSON object
/// without fabricating any missing fields (`R30-01`, `R30-02`, `R31-01`).
pub fn infer_historical_receipt_kind(response_json: &str) -> Result<&'static str, KernelError> {
    if serde_json::from_str::<IntegratedTurnReceiptPayload>(response_json).is_ok() {
        return Ok(INTEGRATED_TURN_RECEIPT_KIND);
    }
    if serde_json::from_str::<VmTurnReceiptPayload>(response_json).is_ok() {
        return Ok(VM_TURN_RECEIPT_KIND);
    }
    Err(KernelError::UnsupportedSchema(
        "historical receipt lacks complete valid vm_turn or integrated_turn structure".into(),
    ))
}
