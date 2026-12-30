//! Unified Symbolic Cognitive Representation (USCR) canonical record types (`G01`).
//!
//! Pure-Rust, language-neutral, schema-validated representations for the 9 core
//! cognitive record families:
//! 1. `UscrSymbol`
//! 2. `UscrSense`
//! 3. `SurfaceForm`
//! 4. `RelationDef`
//! 5. `Proposition`
//! 6. `ContinuousValue`
//! 7. `EpisodeRecord`
//! 8. `RuleOrProcedure`
//! 9. `GoalAndPlan`
//!
//! Also includes `EvidenceDerivation`, with strict cardinality, finite-numeric,
//! temporal, and privilege-downgrade invariants.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ast::ParseError;
use crate::value::HcirValue;

/// Three-valued epistemic polarity (unknown is distinct from false).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    True,
    False,
    Unknown,
}

/// Role cardinality specification for a `RelationDef`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RoleSpec {
    pub name: String,
    pub min_cardinality: usize,
    pub max_cardinality: Option<usize>,
    #[serde(default)]
    pub value_kind: Option<String>,
}

/// 1. Language-neutral opaque symbol record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UscrSymbol {
    pub symbol_id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 2. Disambiguated sense attached to a symbol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UscrSense {
    pub sense_id: String,
    pub symbol_id: String,
    #[serde(default)]
    pub gloss: String,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 3. Language-specific surface realization referencing a sense/symbol.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceForm {
    pub form_id: String,
    pub sense_id: String,
    pub language_tag: String,
    pub surface: String,
    #[serde(default)]
    pub script: Option<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 4. Typed n-ary relation definition with role cardinality constraints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationDef {
    pub relation_id: String,
    #[serde(default)]
    pub roles: Vec<RoleSpec>,
    #[serde(default)]
    pub symmetric: bool,
    #[serde(default)]
    pub transitive: bool,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 5. Structured proposition preserving repeated role argument order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proposition {
    pub proposition_id: String,
    pub relation_id: String,
    /// Ordered `(role_name, value)` pairs; repeated roles are preserved verbatim.
    pub role_args: Vec<(String, HcirValue)>,
    pub polarity: Polarity,
    #[serde(default)]
    pub uncertainty: Option<f64>,
    #[serde(default)]
    pub valid_from_ms: Option<i64>,
    #[serde(default)]
    pub valid_until_ms: Option<i64>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 6. Continuous / physical / fuzzy quantity (`scalar: None` is distinct from `Some(0.0)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousValue {
    pub value_id: String,
    pub dimension: String,
    pub scalar: Option<f64>,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub variance: Option<f64>,
    #[serde(default)]
    pub interval: Option<(f64, f64)>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

impl ContinuousValue {
    /// Validate that all present numeric values are finite and intervals are ordered.
    pub fn validate(&self) -> Result<(), ParseError> {
        if self.value_id.is_empty() || self.dimension.is_empty() {
            return Err(ParseError::new(
                "ContinuousValue requires non-empty value_id and dimension",
                0,
                0,
            ));
        }
        if let Some(s) = self.scalar {
            if !s.is_finite() {
                return Err(ParseError::new(
                    "ContinuousValue.scalar must be finite (NaN/Inf rejected)",
                    0,
                    0,
                ));
            }
        }
        if let Some(v) = self.variance {
            if !v.is_finite() || v < 0.0 {
                return Err(ParseError::new(
                    "ContinuousValue.variance must be finite and non-negative",
                    0,
                    0,
                ));
            }
        }
        if let Some((lo, hi)) = self.interval {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(ParseError::new(
                    "ContinuousValue.interval must be finite with lo <= hi",
                    0,
                    0,
                ));
            }
        }
        Ok(())
    }
}

/// 7. Timestamped episodic observation record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub episode_id: String,
    pub timestamp_ms: i64,
    pub modality: String,
    #[serde(default)]
    pub participant_symbols: Vec<String>,
    #[serde(default)]
    pub proposition_ids: Vec<String>,
    #[serde(default)]
    pub continuous_values: Vec<ContinuousValue>,
    #[serde(default)]
    pub source_span_digest: Option<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// 8. Declarative rule or executable procedure with explicit authority flags.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuleOrProcedure {
    pub rule_id: String,
    pub name: String,
    #[serde(default)]
    pub descriptive_only: bool,
    #[serde(default)]
    pub revoked: bool,
    #[serde(default)]
    pub preconditions: Vec<String>,
    #[serde(default)]
    pub effects: Vec<String>,
    #[serde(default)]
    pub bytecode_digest: Option<String>,
    #[serde(default)]
    pub required_scopes: Vec<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

impl RuleOrProcedure {
    /// Returns `true` only when the rule is executable (neither descriptive-only nor revoked).
    pub fn can_authorize_privileged_execution(&self) -> bool {
        !self.descriptive_only && !self.revoked
    }
}

/// 9. Goal and associated plan steps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoalAndPlan {
    pub goal_id: String,
    pub objective_symbol: String,
    #[serde(default)]
    pub priority: f64,
    #[serde(default)]
    pub plan_steps: Vec<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// Supporting evidence derivation linking conclusions to premises & provenance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvidenceDerivation {
    pub evidence_id: String,
    pub conclusion_id: String,
    #[serde(default)]
    pub premise_ids: Vec<String>,
    #[serde(default)]
    pub rule_id: Option<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// Validate a `Proposition` against its `RelationDef` BEFORE constructing any role map.
///
/// Rejects:
/// - Relation ID mismatch
/// - Unknown roles not declared in `rel.roles`
/// - Duplicate roles when `max_cardinality == Some(1)` (checked prior to map collapse)
/// - Cardinality outside `min_cardinality..=max_cardinality`
/// - Non-finite uncertainty or uncertainty outside `[0.0, 1.0]`
/// - Inverted temporal bounds (`valid_from_ms > valid_until_ms`)
pub fn validate_proposition_against_relation(
    prop: &Proposition,
    rel: &RelationDef,
) -> Result<(), ParseError> {
    if prop.relation_id != rel.relation_id {
        return Err(ParseError::new(
            format!(
                "Proposition relation {:?} does not match RelationDef {:?}",
                prop.relation_id, rel.relation_id
            ),
            0,
            0,
        ));
    }

    if let Some(u) = prop.uncertainty {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(ParseError::new(
                "Proposition uncertainty must be finite within [0.0, 1.0]",
                0,
                0,
            ));
        }
    }

    if let (Some(from), Some(until)) = (prop.valid_from_ms, prop.valid_until_ms) {
        if from > until {
            return Err(ParseError::new(
                format!(
                    "Inverted temporal interval: valid_from_ms ({from}) > valid_until_ms ({until})"
                ),
                0,
                0,
            ));
        }
    }

    let mut role_specs: BTreeMap<&str, &RoleSpec> = BTreeMap::new();
    for spec in &rel.roles {
        if role_specs.insert(spec.name.as_str(), spec).is_some() {
            return Err(ParseError::new(
                format!(
                    "Duplicate RoleSpec {:?} declared on relation {:?}",
                    spec.name, rel.relation_id
                ),
                0,
                0,
            ));
        }
    }

    // Count occurrences and validate declared value_kind directly on the ordered Vec.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut seen_single: BTreeSet<&str> = BTreeSet::new();
    for (role_name, role_val) in &prop.role_args {
        let Some(spec) = role_specs.get(role_name.as_str()) else {
            return Err(ParseError::new(
                format!(
                    "Unknown role {role_name:?} for relation {:?}",
                    rel.relation_id
                ),
                0,
                0,
            ));
        };
        if let Some(ref expected_kind) = spec.value_kind {
            let kind_ok = match expected_kind.to_ascii_lowercase().as_str() {
                "str" | "string" => matches!(role_val, HcirValue::Str(_)),
                "symbol" => matches!(role_val, HcirValue::Sym(_) | HcirValue::Str(_)),
                "int" | "integer" => matches!(role_val, HcirValue::Int(_) | HcirValue::BigInt(_)),
                "float" | "number" => {
                    matches!(
                        role_val,
                        HcirValue::Float(_) | HcirValue::Int(_) | HcirValue::BigInt(_)
                    )
                }
                "bool" | "boolean" => matches!(role_val, HcirValue::Bool(_)),
                "list" | "array" => matches!(role_val, HcirValue::List(_)),
                "dict" | "map" | "record" => matches!(role_val, HcirValue::Map(_)),
                "null" | "none" | "nil" => matches!(role_val, HcirValue::Nil),
                "any" => true,
                _ => false,
            };
            if !kind_ok {
                return Err(ParseError::new(
                    format!(
                        "Role {role_name:?} expected value_kind {expected_kind:?} on relation {:?}",
                        rel.relation_id
                    ),
                    0,
                    0,
                ));
            }
        }
        if spec.max_cardinality == Some(1) && !seen_single.insert(role_name.as_str()) {
            return Err(ParseError::new(
                format!(
                    "Duplicate role {role_name:?} violates max_cardinality=1 on relation {:?}",
                    rel.relation_id
                ),
                0,
                0,
            ));
        }
        *counts.entry(role_name.as_str()).or_insert(0) += 1;
    }

    for spec in &rel.roles {
        let n = counts.get(spec.name.as_str()).copied().unwrap_or(0);
        if n < spec.min_cardinality {
            return Err(ParseError::new(
                format!(
                    "Role {:?} has {n} argument(s), below min_cardinality {} on relation {:?}",
                    spec.name, spec.min_cardinality, rel.relation_id
                ),
                0,
                0,
            ));
        }
        if let Some(max_c) = spec.max_cardinality {
            if n > max_c {
                return Err(ParseError::new(
                    format!(
                        "Role {:?} has {n} argument(s), exceeding max_cardinality {max_c} on relation {:?}",
                        spec.name, rel.relation_id
                    ),
                    0,
                    0,
                ));
            }
        }
    }

    Ok(())
}

/// Deterministic canonical BLAKE3 digest for any serializable USCR record.
///
/// Recursively sorts JSON object keys and rejects non-finite floats via `serde_json`.
pub fn uscr_canonical_digest<T: Serialize>(record: &T) -> Result<String, ParseError> {
    let val = serde_json::to_value(record).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
    let canon = canonicalize_json(&val);
    let bytes = serde_json::to_vec(&canon).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn canonicalize_json(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let out: serde_json::Map<String, serde_json::Value> = sorted.into_iter().collect();
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}
