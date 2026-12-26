//! Pure-Rust ISA v2 bytecode model, canonical BLAKE3 digests, and static stream verifier
//! matching `hbllm/hcir/bytecode.py` and `hbllm/hcir/stream_verifier.py`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ast::{ParseError, REGISTER_NAMES};
use crate::value::HcirValue;

/// The 12 canonical HCIR ISA v2 opcodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Opcode {
    Assert,
    Retract,
    Query,
    Execute,
    Wait,
    Fork,
    Merge,
    Rollback,
    Unify,
    Branch,
    Call,
    Return,
}

impl Opcode {
    pub const ALL: [Opcode; 12] = [
        Opcode::Assert,
        Opcode::Retract,
        Opcode::Query,
        Opcode::Execute,
        Opcode::Wait,
        Opcode::Fork,
        Opcode::Merge,
        Opcode::Rollback,
        Opcode::Unify,
        Opcode::Branch,
        Opcode::Call,
        Opcode::Return,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Opcode::Assert => "ASSERT",
            Opcode::Retract => "RETRACT",
            Opcode::Query => "QUERY",
            Opcode::Execute => "EXECUTE",
            Opcode::Wait => "WAIT",
            Opcode::Fork => "FORK",
            Opcode::Merge => "MERGE",
            Opcode::Rollback => "ROLLBACK",
            Opcode::Unify => "UNIFY",
            Opcode::Branch => "BRANCH",
            Opcode::Call => "CALL",
            Opcode::Return => "RETURN",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_uppercase().as_str() {
            "ASSERT" => Some(Opcode::Assert),
            "RETRACT" => Some(Opcode::Retract),
            "QUERY" => Some(Opcode::Query),
            "EXECUTE" => Some(Opcode::Execute),
            "WAIT" => Some(Opcode::Wait),
            "FORK" => Some(Opcode::Fork),
            "MERGE" => Some(Opcode::Merge),
            "ROLLBACK" => Some(Opcode::Rollback),
            "UNIFY" => Some(Opcode::Unify),
            "BRANCH" => Some(Opcode::Branch),
            "CALL" => Some(Opcode::Call),
            "RETURN" => Some(Opcode::Return),
            _ => None,
        }
    }
}

/// A single ISA v2 instruction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instruction {
    pub id: String,
    pub opcode: Opcode,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub cost_estimate: u64,
}

/// An ordered sequence of ISA v2 instructions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstructionStream {
    pub id: String,
    #[serde(default)]
    pub instructions: Vec<Instruction>,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
}

/// Verification error returned by [`verify_stream`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerifyError {
    pub index: usize,
    pub message: String,
}

/// Bounds enforced during static bytecode verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamLimits {
    pub max_instructions: usize,
    pub max_total_cost: u64,
    pub max_nesting_depth: usize,
}

impl Default for StreamLimits {
    fn default() -> Self {
        Self {
            max_instructions: 4_096,
            max_total_cost: 1_000_000,
            max_nesting_depth: 64,
        }
    }
}

fn check_json_value(
    val: &serde_json::Value,
    idx: usize,
    depth: usize,
    max_depth: usize,
    errors: &mut Vec<VerifyError>,
) {
    if depth > max_depth {
        errors.push(VerifyError {
            index: idx,
            message: format!("JSON nesting depth exceeds {max_depth}"),
        });
        return;
    }
    match val {
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    errors.push(VerifyError {
                        index: idx,
                        message: "Non-finite float forbidden in InstructionStream".to_string(),
                    });
                }
            }
        }
        serde_json::Value::String(s)
            if s.starts_with("$r") && !REGISTER_NAMES.contains(&s.as_str()) =>
        {
            errors.push(VerifyError {
                index: idx,
                message: format!("Invalid register {s:?}; expected $r0..$r7"),
            });
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                check_json_value(item, idx, depth + 1, max_depth, errors);
            }
        }
        serde_json::Value::Object(map) => {
            for v in map.values() {
                check_json_value(v, idx, depth + 1, max_depth, errors);
            }
        }
        _ => {}
    }
}

/// Statically verify an [`InstructionStream`] (register bounds, jump targets,
/// finite floats, duplicate labels, instruction count, and total cost budget).
pub fn verify_stream(
    stream: &InstructionStream,
    limits: StreamLimits,
) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    if stream.instructions.len() > limits.max_instructions {
        errors.push(VerifyError {
            index: 0,
            message: format!(
                "Instruction count {} exceeds limit {}",
                stream.instructions.len(),
                limits.max_instructions
            ),
        });
    }

    let mut labels = BTreeSet::new();
    let mut total_cost = 0u64;
    for (idx, ins) in stream.instructions.iter().enumerate() {
        total_cost = match total_cost.checked_add(ins.cost_estimate) {
            Some(v) => v,
            None => {
                errors.push(VerifyError {
                    index: idx,
                    message: "Total cost overflow".to_string(),
                });
                u64::MAX
            }
        };
        if let Some(ref lbl) = ins.label {
            if lbl.is_empty() {
                errors.push(VerifyError {
                    index: idx,
                    message: "Empty instruction label".to_string(),
                });
            } else if !labels.insert(lbl.as_str()) {
                errors.push(VerifyError {
                    index: idx,
                    message: format!("Duplicate instruction label {lbl:?}"),
                });
            }
        }
        for (k, v) in &ins.params {
            if k == "bind" || k == "register" || k == "reg" {
                if let Some(r) = v.as_str() {
                    if !REGISTER_NAMES.contains(&r) {
                        errors.push(VerifyError {
                            index: idx,
                            message: format!("Invalid target register {r:?}; expected $r0..$r7"),
                        });
                    }
                }
            }
            check_json_value(v, idx, 0, limits.max_nesting_depth, &mut errors);
        }
        if ins.opcode == Opcode::Execute {
            match ins.params.get("capability").and_then(|v| v.as_str()) {
                Some(cap) if !cap.is_empty() => {}
                _ => errors.push(VerifyError {
                    index: idx,
                    message: "EXECUTE requires non-empty string 'capability' param".to_string(),
                }),
            }
        }
    }

    if total_cost > limits.max_total_cost {
        errors.push(VerifyError {
            index: 0,
            message: format!(
                "Total cost {total_cost} exceeds max_total_cost {}",
                limits.max_total_cost
            ),
        });
    }

    // Validate BRANCH target labels.
    for (idx, ins) in stream.instructions.iter().enumerate() {
        if ins.opcode == Opcode::Branch {
            for key in ["target", "then_label", "else_label"] {
                if let Some(lbl) = ins.params.get(key).and_then(|v| v.as_str()) {
                    if !labels.contains(lbl) {
                        errors.push(VerifyError {
                            index: idx,
                            message: format!("BRANCH {key} references unknown label {lbl:?}"),
                        });
                    }
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn json_to_hcir_value(v: &serde_json::Value) -> Result<HcirValue, ParseError> {
    match v {
        serde_json::Value::Null => Ok(HcirValue::Nil),
        serde_json::Value::Bool(b) => Ok(HcirValue::Bool(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(HcirValue::Int(i))
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(ParseError::new("Non-finite float forbidden", 0, 0));
                }
                Ok(HcirValue::Float(if f == 0.0 { 0.0 } else { f }))
            } else {
                Err(ParseError::new("Unsupported number representation", 0, 0))
            }
        }
        serde_json::Value::String(s) => Ok(HcirValue::Str(s.clone())),
        serde_json::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_to_hcir_value(item)?);
            }
            Ok(HcirValue::List(out))
        }
        serde_json::Value::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, val) in map {
                out.insert(k.clone(), json_to_hcir_value(val)?);
            }
            Ok(HcirValue::Map(out))
        }
    }
}

impl InstructionStream {
    pub fn total_cost_estimate(&self) -> u64 {
        self.instructions
            .iter()
            .fold(0u64, |acc, i| acc.saturating_add(i.cost_estimate))
    }

    /// Canonical BLAKE3 semantic digest (independent of stream/instruction `id` and `author`).
    pub fn semantic_digest(&self) -> Result<String, ParseError> {
        let mut ins_list = Vec::with_capacity(self.instructions.len());
        for ins in &self.instructions {
            let mut m = BTreeMap::new();
            m.insert(
                "opcode".to_string(),
                HcirValue::Str(ins.opcode.as_str().to_string()),
            );
            m.insert(
                "label".to_string(),
                match &ins.label {
                    Some(l) => HcirValue::Str(l.clone()),
                    None => HcirValue::Nil,
                },
            );
            let cost_i64 = i64::try_from(ins.cost_estimate).map_err(|_| {
                ParseError::new(
                    format!(
                        "cost_estimate {} exceeds canonical i64 domain",
                        ins.cost_estimate
                    ),
                    0,
                    0,
                )
            })?;
            m.insert("cost_estimate".to_string(), HcirValue::Int(cost_i64));
            let mut pm = BTreeMap::new();
            for (k, v) in &ins.params {
                pm.insert(k.clone(), json_to_hcir_value(v)?);
            }
            m.insert("params".to_string(), HcirValue::Map(pm));
            ins_list.push(HcirValue::Map(m));
        }
        let mut root = BTreeMap::new();
        root.insert("instructions".to_string(), HcirValue::List(ins_list));
        // Match Python `hbllm.hcir.sexpr_digest.semantic_digest`:
        // prepend `HCIR_SEMANTIC_V1\n` and wrap the canonical map in `["stream", <tagged>]`.
        let inner = HcirValue::Map(root).to_digest_json()?;
        let wrapped = serde_json::json!(["stream", inner]);
        let mut payload = Vec::from(b"HCIR_SEMANTIC_V1\n".as_slice());
        serde_json::to_writer(&mut payload, &wrapped)
            .map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        Ok(blake3::hash(&payload).to_hex().to_string())
    }

    /// Exact BLAKE3 digest preserving stream/instruction IDs, author, and description.
    pub fn exact_digest(&self) -> Result<String, ParseError> {
        let bytes = serde_json::to_vec(self).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}
