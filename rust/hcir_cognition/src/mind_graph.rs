//! Homoiconic graph codecs & hydration helpers storing cognitive mind state
//! (`SkillNode`, `ClaimNode`, `TrackedObject`, `Affordance`, `CausalLaw`, `ValueNode`)
//! directly as typed, versioned `FastNode`s and `FastEdge`s inside a scoped
//! `WorkspaceRuntime` `GraphState` (`B3`).
//!
//! Domain semantics live as explicit typed graph properties and edges with
//! `schema_version = "hcir.mind.v2"`, content digests (`blake3`), validity intervals,
//! and contradiction/retraction history. Opaque JSON is retained ONLY for the
//! executable ISA v2 `InstructionStream` bytecode attachment on `skill_node`
//! (re-verified via `verify_stream` on every decode), with read-only fallback
//! compatibility for legacy v1 `*_json` properties.
//!
//! Zero `tenant_id` parameters anywhere: authority comes strictly from the caller's
//! scoped `&ReadView` / `&GraphState` (`G14`, `AGENTS.md` §1.5 & §1.9).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_codec::InstructionStream;
use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use hbllm_hcir_kernel::{
    KernelError, Partition, PreferenceEntry, ReadView, RESERVED_PREFERENCE_METADATA_KEYS,
};

use crate::learning::{PromotedSkill, PromotionGovernor, DEFAULT_NEGATIVE_EVIDENCE_SUSPEND};
use crate::modalities::{TrackedObject, VisionPipeline};
use crate::world::{CausalLaw, ClaimEntry, ReasoningEngine, WorldModel};

pub const MIND_SCHEMA_VERSION: &str = "hcir.mind.v2";

pub const NODE_TYPE_SKILL: &str = "skill_node";
pub const NODE_TYPE_CLAIM: &str = "claim_node";
pub const NODE_TYPE_TRACKED_OBJECT: &str = "tracked_object";
pub const NODE_TYPE_AFFORDANCE: &str = "affordance_node";
pub const NODE_TYPE_CAUSAL_LAW: &str = "causal_law";
pub const NODE_TYPE_PREFERENCE: &str = "value_node";

pub const EDGE_TYPE_DEPENDS_ON: &str = "DEPENDS_ON";
pub const EDGE_TYPE_DERIVED_FROM: &str = "DERIVED_FROM";
pub const EDGE_TYPE_SUPERSEDES: &str = "SUPERSEDES";
pub const EDGE_TYPE_CLAIM_RELATES: &str = "CLAIM_RELATES";
pub const EDGE_TYPE_AFFORDS: &str = "AFFORDS";

pub const VALIDITY_ACTIVE: &str = "ACTIVE";
pub const VALIDITY_RETRACTED: &str = "RETRACTED";
pub const VALIDITY_SUPERSEDED: &str = "SUPERSEDED";

const PREF_META_PREFIX: &str = "meta.";
const ACTION_PROP_PREFIX: &str = "action.";
const DEP_PROP_PREFIX: &str = "dep.";

fn digest_hex(parts: &[&str]) -> String {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn check_schema_version_or_legacy(node: &FastNode, legacy_key: &str) -> Result<bool, String> {
    match node.properties.get("schema_version").map(String::as_str) {
        Some(MIND_SCHEMA_VERSION) => Ok(true),
        Some(other) => Err(format!(
            "unsupported mind schema_version {other:?} on node {:?}",
            node.id
        )),
        None => {
            if node.properties.contains_key(legacy_key) {
                Ok(false)
            } else {
                Err(format!(
                    "node {:?} missing schema_version and legacy {legacy_key}",
                    node.id
                ))
            }
        }
    }
}

fn req_prop<'a>(node: &'a FastNode, key: &str) -> Result<&'a str, String> {
    node.properties
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("node {:?} missing required property {key:?}", node.id))
}

fn req_bool(node: &FastNode, key: &str) -> Result<bool, String> {
    match req_prop(node, key)? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!(
            "invalid bool {other:?} for {key:?} on {:?}",
            node.id
        )),
    }
}

fn req_u64(node: &FastNode, key: &str) -> Result<u64, String> {
    req_prop(node, key)?
        .parse::<u64>()
        .map_err(|e| format!("invalid u64 for {key:?} on {:?}: {e}", node.id))
}

fn req_finite_f64(node: &FastNode, key: &str) -> Result<f64, String> {
    let v: f64 = req_prop(node, key)?
        .parse()
        .map_err(|e| format!("invalid f64 for {key:?} on {:?}: {e}", node.id))?;
    if !v.is_finite() {
        return Err(format!("non-finite f64 for {key:?} on {:?}", node.id));
    }
    Ok(v)
}

fn req_finite_f32(node: &FastNode, key: &str) -> Result<f32, String> {
    let v: f32 = req_prop(node, key)?
        .parse()
        .map_err(|e| format!("invalid f32 for {key:?} on {:?}: {e}", node.id))?;
    if !v.is_finite() {
        return Err(format!("non-finite f32 for {key:?} on {:?}", node.id));
    }
    Ok(v)
}

pub fn skill_node_id(skill_id: &str) -> String {
    format!("skill:{skill_id}")
}

pub fn claim_node_id(claim_id: &str) -> String {
    format!("claim:{claim_id}")
}

pub fn tracked_object_node_id(object_id: &str) -> String {
    format!("track:{object_id}")
}

pub fn affordance_node_id(object_kind: &str) -> String {
    format!("affordance:{object_kind}")
}

pub fn causal_law_node_id(law_id: &str) -> String {
    format!("law:{law_id}")
}

pub fn preference_node_id(key: &str) -> String {
    format!("pref:{key}")
}

/// Encode an executable [`PromotedSkill`] as a typed v2 homoiconic `skill_node`.
/// Metadata lives as typed properties; only the verified ISA v2 `InstructionStream`
/// is attached as a content-hashed bytecode attachment.
pub fn skill_to_node(skill: &PromotedSkill) -> Result<FastNode, String> {
    let stream_json = serde_json::to_string(&skill.stream).map_err(|e| e.to_string())?;
    let stream_digest = skill
        .stream
        .semantic_digest()
        .map_err(|e| format!("failed to digest skill stream: {e:?}"))?;
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("skill_id".to_string(), skill.skill_id.clone());
    properties.insert(
        "base_generation".to_string(),
        skill.base_generation.to_string(),
    );
    properties.insert("active".to_string(), skill.active.to_string());
    properties.insert(
        "negative_evidence_count".to_string(),
        skill.negative_evidence_count.to_string(),
    );
    properties.insert(
        "negative_evidence_threshold".to_string(),
        skill.negative_evidence_threshold.to_string(),
    );
    properties.insert("stream_digest".to_string(), stream_digest);
    properties.insert(
        "instruction_count".to_string(),
        skill.stream.instructions.len().to_string(),
    );
    for (i, dep) in skill.dependencies.iter().enumerate() {
        properties.insert(format!("{DEP_PROP_PREFIX}{i}"), dep.clone());
    }
    properties.insert("bytecode_stream_json".to_string(), stream_json);
    Ok(FastNode {
        id: skill_node_id(&skill.skill_id),
        node_type: NODE_TYPE_SKILL.to_string(),
        lifecycle: if skill.active { "ACTIVE" } else { "SUSPENDED" }.to_string(),
        properties,
        created_at: skill.base_generation as f64,
    })
}

/// Produce typed graph node + `DEPENDS_ON` edges for a [`PromotedSkill`].
pub fn skill_to_graph_ops(skill: &PromotedSkill) -> Result<(FastNode, Vec<FastEdge>), String> {
    let node = skill_to_node(skill)?;
    let mut edges = Vec::new();
    for dep in &skill.dependencies {
        let eid = format!("edge:dep:{}:{}", skill.skill_id, dep);
        edges.push(FastEdge {
            id: eid,
            edge_type: EDGE_TYPE_DEPENDS_ON.to_string(),
            sources: vec![node.id.clone()],
            targets: vec![dep.clone()],
            weight: 1.0,
            properties: HashMap::from([(
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            )]),
            created_at: skill.base_generation as f64,
        });
    }
    Ok((node, edges))
}

pub fn node_to_skill(node: &FastNode) -> Result<PromotedSkill, String> {
    let is_v2 = check_schema_version_or_legacy(node, "bytecode_stream_json")?;
    if !is_v2 {
        let raw = req_prop(node, "bytecode_stream_json")?;
        let mut skill: PromotedSkill = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if node.lifecycle == "SUSPENDED" || node.lifecycle == "RETIRED" {
            skill.active = false;
        }
        return Ok(skill);
    }
    let skill_id = req_prop(node, "skill_id")?.to_string();
    let base_generation = req_u64(node, "base_generation")?;
    let mut active = req_bool(node, "active")?;
    if node.lifecycle == "SUSPENDED" || node.lifecycle == "RETIRED" {
        active = false;
    }
    let negative_evidence_count = req_u64(node, "negative_evidence_count")?;
    let negative_evidence_threshold = node
        .properties
        .get("negative_evidence_threshold")
        .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(DEFAULT_NEGATIVE_EVIDENCE_SUSPEND);
    let expected_digest = req_prop(node, "stream_digest")?;
    let stream_json = req_prop(node, "bytecode_stream_json")?;
    let stream: InstructionStream = serde_json::from_str(stream_json).map_err(|e| e.to_string())?;
    let actual_digest = stream
        .semantic_digest()
        .map_err(|e| format!("failed to digest stored stream: {e:?}"))?;
    if actual_digest != expected_digest {
        return Err(format!(
            "skill_node {:?} stream_digest mismatch ({actual_digest} != {expected_digest})",
            node.id
        ));
    }
    let mut dependencies = BTreeSet::new();
    for (k, v) in &node.properties {
        if k.starts_with(DEP_PROP_PREFIX) {
            dependencies.insert(v.clone());
        }
    }
    Ok(PromotedSkill {
        skill_id,
        stream,
        base_generation,
        dependencies,
        active,
        negative_evidence_count,
        negative_evidence_threshold,
    })
}

/// Encode a [`ClaimEntry`] as a typed v2 homoiconic `claim_node` (zero opaque JSON blob).
pub fn claim_to_node(claim: &ClaimEntry) -> Result<FastNode, String> {
    if !claim.epistemic_confidence.is_finite() || !(0.0..=1.0).contains(&claim.epistemic_confidence)
    {
        return Err("claim epistemic_confidence must be finite in [0.0, 1.0]".to_string());
    }
    let neg_s = claim.negated.to_string();
    let conf_s = claim.epistemic_confidence.to_string();
    let prov_digest = digest_hex(&[
        &claim.claim_id,
        &claim.subject,
        &claim.predicate,
        &claim.object,
        &neg_s,
        &claim.source_id,
    ]);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("claim_id".to_string(), claim.claim_id.clone());
    properties.insert("subject".to_string(), claim.subject.clone());
    properties.insert("predicate".to_string(), claim.predicate.clone());
    properties.insert("object".to_string(), claim.object.clone());
    properties.insert("negated".to_string(), neg_s);
    properties.insert("epistemic_confidence".to_string(), conf_s);
    properties.insert("source_id".to_string(), claim.source_id.clone());
    properties.insert("provenance_digest".to_string(), prov_digest);
    properties.insert("validity_state".to_string(), VALIDITY_ACTIVE.to_string());
    Ok(FastNode {
        id: claim_node_id(&claim.claim_id),
        node_type: NODE_TYPE_CLAIM.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: claim.epistemic_confidence,
    })
}

/// Produce typed `claim_node` plus `CLAIM_RELATES` and `DERIVED_FROM` edges.
pub fn claim_to_graph_ops(claim: &ClaimEntry) -> Result<(FastNode, Vec<FastEdge>), String> {
    let node = claim_to_node(claim)?;
    let rel_edge = FastEdge {
        id: format!("edge:claim_rel:{}", claim.claim_id),
        edge_type: EDGE_TYPE_CLAIM_RELATES.to_string(),
        sources: vec![format!("entity:{}", claim.subject)],
        targets: vec![format!("entity:{}", claim.object)],
        weight: claim.epistemic_confidence,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("predicate".to_string(), claim.predicate.clone()),
            ("negated".to_string(), claim.negated.to_string()),
            ("claim_node_id".to_string(), node.id.clone()),
        ]),
        created_at: claim.epistemic_confidence,
    };
    let src_edge = FastEdge {
        id: format!("edge:claim_src:{}", claim.claim_id),
        edge_type: EDGE_TYPE_DERIVED_FROM.to_string(),
        sources: vec![node.id.clone()],
        targets: vec![format!("source:{}", claim.source_id)],
        weight: claim.epistemic_confidence,
        properties: HashMap::from([(
            "schema_version".to_string(),
            MIND_SCHEMA_VERSION.to_string(),
        )]),
        created_at: claim.epistemic_confidence,
    };
    Ok((node, vec![rel_edge, src_edge]))
}

pub fn node_to_claim(node: &FastNode) -> Result<ClaimEntry, String> {
    let is_v2 = check_schema_version_or_legacy(node, "claim_json")?;
    if !is_v2 {
        let raw = req_prop(node, "claim_json")?;
        return serde_json::from_str(raw).map_err(|e| e.to_string());
    }
    let claim_id = req_prop(node, "claim_id")?.to_string();
    let subject = req_prop(node, "subject")?.to_string();
    let predicate = req_prop(node, "predicate")?.to_string();
    let object = req_prop(node, "object")?.to_string();
    let negated = req_bool(node, "negated")?;
    let epistemic_confidence = req_finite_f64(node, "epistemic_confidence")?;
    if !(0.0..=1.0).contains(&epistemic_confidence) {
        return Err(format!(
            "claim_node {:?} epistemic_confidence out of [0.0, 1.0]",
            node.id
        ));
    }
    let source_id = req_prop(node, "source_id")?.to_string();
    Ok(ClaimEntry {
        claim_id,
        subject,
        predicate,
        object,
        negated,
        epistemic_confidence,
        source_id,
    })
}

/// Retract an existing claim while keeping full history and provenance on the graph.
pub fn retract_claim_in_graph(
    graph: &GraphState,
    claim_id: &str,
    reason: &str,
    rev: u64,
) -> Result<GraphState, String> {
    let nid = claim_node_id(claim_id);
    let existing = graph
        .get_node(&nid)
        .ok_or_else(|| format!("claim {claim_id:?} not found"))?;
    let mut updated = existing.clone();
    updated.lifecycle = VALIDITY_RETRACTED.to_string();
    updated
        .properties
        .insert("validity_state".to_string(), VALIDITY_RETRACTED.to_string());
    updated
        .properties
        .insert("retraction_reason".to_string(), reason.to_string());
    updated
        .properties
        .insert("valid_until_rev".to_string(), rev.to_string());
    Ok(graph.with_node_added(updated))
}

/// Supersede an existing claim with a new evidenced claim, preserving the old claim
/// as `SUPERSEDED` and linking them via a typed `SUPERSEDES` edge (`B3`, `E3`).
pub fn supersede_claim_in_graph(
    graph: &GraphState,
    old_claim_id: &str,
    new_claim: &ClaimEntry,
    rev: u64,
) -> Result<GraphState, String> {
    if old_claim_id == new_claim.claim_id {
        return Err("new_claim cannot supersede itself".to_string());
    }
    let old_nid = claim_node_id(old_claim_id);
    let existing = graph
        .get_node(&old_nid)
        .ok_or_else(|| format!("claim {old_claim_id:?} not found"))?;
    let mut old_updated = existing.clone();
    old_updated.lifecycle = VALIDITY_SUPERSEDED.to_string();
    old_updated.properties.insert(
        "validity_state".to_string(),
        VALIDITY_SUPERSEDED.to_string(),
    );
    old_updated
        .properties
        .insert("superseded_by".to_string(), new_claim.claim_id.clone());
    old_updated
        .properties
        .insert("valid_until_rev".to_string(), rev.to_string());

    let (mut new_node, new_edges) = claim_to_graph_ops(new_claim)?;
    new_node
        .properties
        .insert("supersedes_claim_id".to_string(), old_claim_id.to_string());
    new_node
        .properties
        .insert("valid_from_rev".to_string(), rev.to_string());

    let mut next = graph.with_node_added(old_updated).with_node_added(new_node);
    for e in new_edges {
        next = next.with_edge_added(e);
    }
    next = next.with_edge_added(FastEdge {
        id: format!("edge:supersedes:{}:{}", new_claim.claim_id, old_claim_id),
        edge_type: EDGE_TYPE_SUPERSEDES.to_string(),
        sources: vec![claim_node_id(&new_claim.claim_id)],
        targets: vec![old_nid],
        weight: 1.0,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("revision".to_string(), rev.to_string()),
        ]),
        created_at: rev as f64,
    });
    Ok(next)
}

/// Encode a [`TrackedObject`] as a typed v2 homoiconic `tracked_object` node.
pub fn tracked_object_to_node(obj: &TrackedObject) -> Result<FastNode, String> {
    if obj.bbox.iter().any(|v| !v.is_finite()) {
        return Err("tracked_object bbox must be finite".to_string());
    }
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("object_id".to_string(), obj.object_id.clone());
    properties.insert("bbox_x0".to_string(), obj.bbox[0].to_string());
    properties.insert("bbox_y0".to_string(), obj.bbox[1].to_string());
    properties.insert("bbox_x1".to_string(), obj.bbox[2].to_string());
    properties.insert("bbox_y1".to_string(), obj.bbox[3].to_string());
    properties.insert("occluded".to_string(), obj.occluded.to_string());
    properties.insert(
        "last_seen_frame".to_string(),
        obj.last_seen_frame.to_string(),
    );
    properties.insert(
        "rendering_lineage_digest".to_string(),
        obj.rendering_lineage_digest.clone(),
    );
    Ok(FastNode {
        id: tracked_object_node_id(&obj.object_id),
        node_type: NODE_TYPE_TRACKED_OBJECT.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: obj.last_seen_frame as f64,
    })
}

pub fn node_to_tracked_object(node: &FastNode) -> Result<TrackedObject, String> {
    let is_v2 = check_schema_version_or_legacy(node, "track_json")?;
    if !is_v2 {
        let raw = req_prop(node, "track_json")?;
        return serde_json::from_str(raw).map_err(|e| e.to_string());
    }
    Ok(TrackedObject {
        object_id: req_prop(node, "object_id")?.to_string(),
        bbox: [
            req_finite_f32(node, "bbox_x0")?,
            req_finite_f32(node, "bbox_y0")?,
            req_finite_f32(node, "bbox_x1")?,
            req_finite_f32(node, "bbox_y1")?,
        ],
        occluded: req_bool(node, "occluded")?,
        last_seen_frame: req_u64(node, "last_seen_frame")?,
        rendering_lineage_digest: req_prop(node, "rendering_lineage_digest")?.to_string(),
    })
}

/// Encode an object kind's learned affordances as a typed v2 homoiconic `affordance_node`.
pub fn affordance_to_node(
    object_kind: &str,
    actions: &BTreeSet<String>,
) -> Result<FastNode, String> {
    let joined: Vec<&str> = actions.iter().map(String::as_str).collect();
    let digest = digest_hex(&joined);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("object_kind".to_string(), object_kind.to_string());
    properties.insert("action_count".to_string(), actions.len().to_string());
    properties.insert("actions_digest".to_string(), digest);
    for (i, act) in actions.iter().enumerate() {
        properties.insert(format!("{ACTION_PROP_PREFIX}{i}"), act.clone());
    }
    Ok(FastNode {
        id: affordance_node_id(object_kind),
        node_type: NODE_TYPE_AFFORDANCE.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: 0.0,
    })
}

pub fn node_to_affordances(node: &FastNode) -> Result<(String, BTreeSet<String>), String> {
    let is_v2 = check_schema_version_or_legacy(node, "actions_json")?;
    let kind = req_prop(node, "object_kind")?.to_string();
    if !is_v2 {
        let raw = req_prop(node, "actions_json")?;
        let actions: BTreeSet<String> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        return Ok((kind, actions));
    }
    let mut actions = BTreeSet::new();
    for (k, v) in &node.properties {
        if k.starts_with(ACTION_PROP_PREFIX) {
            actions.insert(v.clone());
        }
    }
    Ok((kind, actions))
}

/// Encode a [`CausalLaw`] as a typed v2 homoiconic `causal_law` node.
pub fn causal_law_to_node(law: &CausalLaw) -> Result<FastNode, String> {
    let obs_s = law.observations.to_string();
    let succ_s = law.successes.to_string();
    let interv_s = law.interventional.to_string();
    let digest = digest_hex(&[
        &law.law_id,
        &law.action,
        &law.precondition,
        &law.predicted_effect,
        &interv_s,
    ]);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("law_id".to_string(), law.law_id.clone());
    properties.insert("action".to_string(), law.action.clone());
    properties.insert("precondition".to_string(), law.precondition.clone());
    properties.insert("predicted_effect".to_string(), law.predicted_effect.clone());
    properties.insert("interventional".to_string(), interv_s);
    properties.insert("observations".to_string(), obs_s);
    properties.insert("successes".to_string(), succ_s);
    properties.insert(
        "observational_count".to_string(),
        law.observational_count.to_string(),
    );
    properties.insert(
        "interventional_count".to_string(),
        law.interventional_count.to_string(),
    );
    properties.insert("law_digest".to_string(), digest);
    Ok(FastNode {
        id: causal_law_node_id(&law.law_id),
        node_type: NODE_TYPE_CAUSAL_LAW.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: law.observations as f64,
    })
}

pub fn node_to_causal_law(node: &FastNode) -> Result<CausalLaw, String> {
    let is_v2 = check_schema_version_or_legacy(node, "law_json")?;
    if !is_v2 {
        let raw = req_prop(node, "law_json")?;
        return serde_json::from_str(raw).map_err(|e| e.to_string());
    }
    let observations = req_u64(node, "observations")?;
    let interventional = req_bool(node, "interventional")?;
    Ok(CausalLaw {
        law_id: req_prop(node, "law_id")?.to_string(),
        action: req_prop(node, "action")?.to_string(),
        precondition: req_prop(node, "precondition")?.to_string(),
        predicted_effect: req_prop(node, "predicted_effect")?.to_string(),
        interventional,
        observations,
        successes: req_u64(node, "successes")?,
        observational_count: node
            .properties
            .get("observational_count")
            .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
            .transpose()?
            .unwrap_or(if interventional { 0 } else { observations }),
        interventional_count: node
            .properties
            .get("interventional_count")
            .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
            .transpose()?
            .unwrap_or(if interventional { observations } else { 0 }),
    })
}

/// Encode a scoped [`PreferenceEntry`] as a typed v2 homoiconic `value_node`.
pub fn preference_to_node(entry: &PreferenceEntry) -> Result<FastNode, String> {
    for reserved in RESERVED_PREFERENCE_METADATA_KEYS {
        if entry.metadata.contains_key(*reserved) {
            return Err(format!("reserved preference metadata key: {reserved}"));
        }
    }
    let part_id = entry.partition.canonical_id();
    let rev_s = entry.revision.to_string();
    let digest = digest_hex(&[&part_id, &entry.key, &entry.value, &rev_s]);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("partition_canonical_id".to_string(), part_id);
    properties.insert("pref_key".to_string(), entry.key.clone());
    properties.insert("pref_value".to_string(), entry.value.clone());
    properties.insert("pref_revision".to_string(), rev_s);
    properties.insert("pref_digest".to_string(), digest);
    for (k, v) in &entry.metadata {
        properties.insert(format!("{PREF_META_PREFIX}{k}"), v.clone());
    }
    Ok(FastNode {
        id: preference_node_id(&entry.key),
        node_type: NODE_TYPE_PREFERENCE.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: entry.revision as f64,
    })
}

/// Decode a [`PreferenceEntry`] verifying it belongs to the expected `Partition`.
pub fn node_to_preference(
    node: &FastNode,
    expected_partition: &Partition,
) -> Result<PreferenceEntry, String> {
    let is_v2 = check_schema_version_or_legacy(node, "pref_json")?;
    if !is_v2 {
        let raw = req_prop(node, "pref_json")?;
        let entry: PreferenceEntry = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if &entry.partition != expected_partition {
            return Err("preference node partition mismatch".to_string());
        }
        return Ok(entry);
    }
    let part_id = req_prop(node, "partition_canonical_id")?;
    if part_id != expected_partition.canonical_id() {
        return Err("preference node partition mismatch".to_string());
    }
    let mut metadata = BTreeMap::new();
    for (k, v) in &node.properties {
        if let Some(mk) = k.strip_prefix(PREF_META_PREFIX) {
            metadata.insert(mk.to_string(), v.clone());
        }
    }
    Ok(PreferenceEntry {
        partition: expected_partition.clone(),
        key: req_prop(node, "pref_key")?.to_string(),
        value: req_prop(node, "pref_value")?.to_string(),
        metadata,
        revision: req_u64(node, "pref_revision")?,
    })
}

/// Hydrate a [`PromotionGovernor`] directly from graph `skill_node`s (re-verifying bytecode).
pub fn hydrate_promotion_governor_from_graph(
    graph: &GraphState,
) -> Result<PromotionGovernor, KernelError> {
    let mut skills = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_SKILL) {
        let skill = node_to_skill(node).map_err(KernelError::Codec)?;
        skills.push(skill);
    }
    PromotionGovernor::from_validated_skills(skills)
}

pub fn hydrate_promotion_governor(view: &ReadView) -> Result<PromotionGovernor, KernelError> {
    let snap = view.snapshot()?;
    hydrate_promotion_governor_from_graph(&snap)
}

/// Hydrate a [`ReasoningEngine`] directly from `ACTIVE` graph `claim_node`s.
/// Retracted and superseded claims stay on the graph for provenance/audit history.
pub fn hydrate_reasoning_engine_from_graph(
    graph: &GraphState,
) -> Result<ReasoningEngine, KernelError> {
    let mut re = ReasoningEngine::new();
    for node in graph.nodes_of_type(NODE_TYPE_CLAIM) {
        let state = node
            .properties
            .get("validity_state")
            .map(String::as_str)
            .unwrap_or(node.lifecycle.as_str());
        if state == VALIDITY_RETRACTED || state == VALIDITY_SUPERSEDED {
            continue;
        }
        let claim = node_to_claim(node).map_err(KernelError::Codec)?;
        re.add_claim(claim);
    }
    Ok(re)
}

/// Return historical `RETRACTED` / `SUPERSEDED` claims alongside their status & reason.
pub fn inactive_claims_from_graph(
    graph: &GraphState,
) -> Result<Vec<(ClaimEntry, String)>, KernelError> {
    let mut out = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_CLAIM) {
        let state = node
            .properties
            .get("validity_state")
            .map(String::as_str)
            .unwrap_or(node.lifecycle.as_str());
        if state == VALIDITY_RETRACTED || state == VALIDITY_SUPERSEDED {
            let claim = node_to_claim(node).map_err(KernelError::Codec)?;
            out.push((claim, state.to_string()));
        }
    }
    Ok(out)
}

pub fn hydrate_reasoning_engine(view: &ReadView) -> Result<ReasoningEngine, KernelError> {
    let snap = view.snapshot()?;
    hydrate_reasoning_engine_from_graph(&snap)
}

/// Hydrate a [`VisionPipeline`] directly from graph `tracked_object` nodes.
pub fn hydrate_vision_pipeline_from_graph(
    graph: &GraphState,
    max_w: usize,
    max_h: usize,
) -> Result<VisionPipeline, KernelError> {
    let mut vp = VisionPipeline::new(max_w, max_h);
    for node in graph.nodes_of_type(NODE_TYPE_TRACKED_OBJECT) {
        let obj = node_to_tracked_object(node).map_err(KernelError::Codec)?;
        vp.restore_track(obj);
    }
    Ok(vp)
}

pub fn hydrate_vision_pipeline(
    view: &ReadView,
    max_w: usize,
    max_h: usize,
) -> Result<VisionPipeline, KernelError> {
    let snap = view.snapshot()?;
    hydrate_vision_pipeline_from_graph(&snap, max_w, max_h)
}

/// Hydrate a [`WorldModel`] directly from graph `affordance_node` and `causal_law` nodes.
pub fn hydrate_world_model_from_graph(graph: &GraphState) -> Result<WorldModel, KernelError> {
    let mut wm = WorldModel::new();
    for node in graph.nodes_of_type(NODE_TYPE_AFFORDANCE) {
        let (kind, actions) = node_to_affordances(node).map_err(KernelError::Codec)?;
        for act in actions {
            wm.register_affordance(&kind, &act);
        }
    }
    for node in graph.nodes_of_type(NODE_TYPE_CAUSAL_LAW) {
        let law = node_to_causal_law(node).map_err(KernelError::Codec)?;
        wm.insert_law(law);
    }
    Ok(wm)
}

pub fn hydrate_world_model(view: &ReadView) -> Result<WorldModel, KernelError> {
    let snap = view.snapshot()?;
    hydrate_world_model_from_graph(&snap)
}
