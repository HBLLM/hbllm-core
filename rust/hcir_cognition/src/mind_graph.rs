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
use serde::{Deserialize, Serialize};

use crate::general_learner::{ExperienceEpisode, ExperienceMemory};
use crate::language::{ConstructionGrammar, ConstructionTemplate, TemplatePart};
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
pub const NODE_TYPE_OBSERVATION: &str = "observation_node";
pub const NODE_TYPE_CONCEPT: &str = "concept_node";
pub const NODE_TYPE_FORM: &str = "form_node";
pub const NODE_TYPE_CONSTRUCTION: &str = "construction_node";
pub const NODE_TYPE_EPISODE: &str = "episode_node";

pub const EDGE_TYPE_DEPENDS_ON: &str = "DEPENDS_ON";
pub const EDGE_TYPE_DERIVED_FROM: &str = "DERIVED_FROM";
pub const EDGE_TYPE_SUPERSEDES: &str = "SUPERSEDES";
pub const EDGE_TYPE_CLAIM_RELATES: &str = "CLAIM_RELATES";
pub const EDGE_TYPE_AFFORDS: &str = "AFFORDS";
pub const EDGE_TYPE_OBSERVED_AS: &str = "OBSERVED_AS";
pub const EDGE_TYPE_CO_OCCURS_WITH: &str = "CO_OCCURS_WITH";
pub const EDGE_TYPE_NAMED_BY: &str = "NAMED_BY";
pub const EDGE_TYPE_MERGED_INTO: &str = "MERGED_INTO";
pub const EDGE_TYPE_SPLIT_FROM: &str = "SPLIT_FROM";
pub const EDGE_TYPE_COMPOSED_OF: &str = "COMPOSED_OF";
pub const EDGE_TYPE_HAS_PRONUNCIATION: &str = "HAS_PRONUNCIATION";

pub const VALIDITY_ACTIVE: &str = "ACTIVE";
pub const VALIDITY_RETRACTED: &str = "RETRACTED";
pub const VALIDITY_SUPERSEDED: &str = "SUPERSEDED";
pub const VALIDITY_MERGED: &str = "MERGED";
pub const VALIDITY_FORGOTTEN: &str = "FORGOTTEN";
pub const VALIDITY_ERASED: &str = "ERASED";

pub const MAX_VISUAL_PROTOTYPES: usize = 6;
pub const MAX_AUDIO_PROTOTYPES: usize = 6;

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

/// Retract all `ACTIVE` `claim_node`s matching `subject` (case-insensitive) while preserving
/// complete provenance and `RETRACTED` tombstone audit history (`B3`).
pub fn retract_claims_for_subject_in_graph(
    graph: &GraphState,
    subject: &str,
    reason: &str,
    rev: u64,
) -> Result<(GraphState, Vec<String>), String> {
    let needle = subject.trim().to_lowercase();
    if needle.is_empty() {
        return Err("subject must be non-empty".to_string());
    }
    let mut to_retract: Vec<String> = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_CLAIM) {
        let state = node
            .properties
            .get("validity_state")
            .map(String::as_str)
            .unwrap_or(node.lifecycle.as_str());
        if state == VALIDITY_RETRACTED || state == VALIDITY_SUPERSEDED {
            continue;
        }
        let claim = node_to_claim(node)?;
        if claim.subject.trim().to_lowercase() == needle {
            to_retract.push(claim.claim_id);
        }
    }
    to_retract.sort();
    let mut next = graph.clone();
    for cid in &to_retract {
        next = retract_claim_in_graph(&next, cid, reason, rev)?;
    }
    Ok((next, to_retract))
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

// ── MM7: Bidirectional Multimodal Bindings (`observation`, `concept`, `form`) ─

pub fn observation_node_id(obs_id: &str) -> String {
    if obs_id.starts_with("obs:") {
        obs_id.to_string()
    } else {
        format!("obs:{obs_id}")
    }
}

pub fn concept_node_id(concept_id: &str) -> String {
    if concept_id.starts_with("concept:") {
        concept_id.to_string()
    } else {
        format!("concept:{concept_id}")
    }
}

pub fn form_node_id(modality: &str, key: &str) -> String {
    let digest = digest_hex(&[modality, key]);
    format!("form:{modality}:{}", &digest[..16])
}

/// Typed `hcir.mind.v2` sensory observation record carrying zero labels or answer keys.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MultimodalObservationRecord {
    pub obs_id: String,
    pub source_id: String,
    pub modality: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub unit: Option<String>,
    pub uncertainty: Option<f64>,
    pub sensor_value: Option<f64>,
    pub payload_digest: String,
    pub allowed_use: String,
    pub vector: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_frame: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_rev: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio_frames: Vec<Vec<f32>>,
}

/// Opaque auto-discovered concept cluster decoupled from surface forms & symbol sets.
/// Carries bounded multi-prototype visual/acoustic variation, per-modality sample counts,
/// source-diversity tracking, prediction calibration, and reversible merge/split metadata.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConceptRecord {
    pub concept_id: String,
    pub member_count: u64,
    #[serde(default)]
    pub visual_count: u64,
    #[serde(default)]
    pub audio_count: u64,
    #[serde(default)]
    pub sensor_count: u64,
    pub confidence: f64,
    pub visual_prototype: Vec<f32>,
    #[serde(default)]
    pub visual_prototypes: Vec<Vec<f32>>,
    pub audio_prototype: Vec<Vec<f32>>,
    #[serde(default)]
    pub audio_prototypes: Vec<Vec<Vec<f32>>>,
    pub sensor_unit: Option<String>,
    pub sensor_mean: Option<f64>,
    pub sensor_uncertainty: Option<f64>,
    #[serde(default)]
    pub context_tags: BTreeSet<String>,
    #[serde(default)]
    pub independent_sources: BTreeSet<String>,
    #[serde(default)]
    pub contradiction_count: u64,
    #[serde(default)]
    pub prediction_hits: u64,
    #[serde(default)]
    pub prediction_total: u64,
    #[serde(default)]
    pub provisional: bool,
    #[serde(default)]
    pub merged_into: Option<String>,
    #[serde(default)]
    pub split_from: Option<String>,
    pub created_ms: i64,
    pub last_observed_ms: i64,
}

/// Calibrated evidence-based confidence (`Phase 3`).
/// Duplicate observations from the SAME source never inflate `independent_sources.len()`;
/// reliable contradictions strictly decrease confidence.
pub fn compute_calibrated_confidence(rec: &ConceptRecord) -> f64 {
    let indep = rec
        .independent_sources
        .len()
        .max(usize::from(rec.member_count > 0)) as i32;
    let source_term = 1.0 - 0.55_f64.powi(indep.min(16));
    let modalities = u8::from(rec.visual_count > 0 || !rec.visual_prototype.is_empty())
        + u8::from(rec.audio_count > 0 || !rec.audio_prototype.is_empty())
        + u8::from(rec.sensor_count > 0 || rec.sensor_mean.is_some());
    let diversity_bonus = 0.08 * f64::from(modalities.saturating_sub(1));
    let acc_factor = if rec.prediction_total > 0 {
        0.5 + 0.5 * ((rec.prediction_hits as f64 + 1.0) / (rec.prediction_total as f64 + 2.0))
    } else {
        0.92
    };
    let contra_penalty = 0.72_f64.powi(rec.contradiction_count.min(20) as i32);
    let prov_cap = if rec.provisional { 0.45 } else { 0.99 };
    ((source_term + diversity_bonus) * acc_factor * contra_penalty).clamp(0.01, prov_cap)
}

/// Surface form (written text span or acoustic MFCC prototype) independent of concept ID.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FormRecord {
    pub form_id: String,
    pub modality: String,
    pub surface: String,
    pub language_tag: String,
    pub script_tag: String,
    pub mfcc_frames: Vec<Vec<f32>>,
}

fn encode_f32_vec(v: &[f32]) -> String {
    v.iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn decode_f32_vec(s: &str) -> Result<Vec<f32>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let val: f32 = part
            .parse()
            .map_err(|e| format!("invalid f32 element {part:?}: {e}"))?;
        if !val.is_finite() {
            return Err("non-finite descriptor element".to_string());
        }
        out.push(val);
    }
    Ok(out)
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

pub fn observation_to_node(rec: &MultimodalObservationRecord) -> Result<FastNode, String> {
    if rec.obs_id.trim().is_empty() || rec.payload_digest.trim().is_empty() {
        return Err("observation requires non-empty obs_id and payload_digest".to_string());
    }
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("obs_id".to_string(), rec.obs_id.clone());
    properties.insert("source_id".to_string(), rec.source_id.clone());
    properties.insert("modality".to_string(), rec.modality.clone());
    properties.insert("acquisition_ms".to_string(), rec.acquisition_ms.to_string());
    properties.insert("clock_domain".to_string(), rec.clock_domain.clone());
    properties.insert("payload_digest".to_string(), rec.payload_digest.clone());
    properties.insert("allowed_use".to_string(), rec.allowed_use.clone());
    if let Some(ref u) = rec.unit {
        properties.insert("unit".to_string(), u.clone());
    }
    if let Some(unc) = rec.uncertainty {
        if !unc.is_finite() || unc < 0.0 {
            return Err("observation uncertainty must be finite and non-negative".to_string());
        }
        properties.insert("uncertainty".to_string(), unc.to_string());
    }
    if let Some(val) = rec.sensor_value {
        if !val.is_finite() {
            return Err("observation sensor_value must be finite".to_string());
        }
        properties.insert("sensor_value".to_string(), val.to_string());
    }
    if !rec.vector.is_empty() {
        properties.insert("descriptor_f32".to_string(), encode_f32_vec(&rec.vector));
    }
    if let Some(ref rf) = rec.reference_frame {
        properties.insert("reference_frame".to_string(), rf.clone());
    }
    if let Some(cal) = rec.calibration_rev {
        properties.insert("calibration_rev".to_string(), cal.to_string());
    }
    if !rec.audio_frames.is_empty() {
        properties.insert(
            "audio_frames_json".to_string(),
            serde_json::to_string(&rec.audio_frames).map_err(|e| e.to_string())?,
        );
    }
    Ok(FastNode {
        id: observation_node_id(&rec.obs_id),
        node_type: NODE_TYPE_OBSERVATION.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: rec.acquisition_ms as f64,
    })
}

pub fn node_to_observation(node: &FastNode) -> Result<MultimodalObservationRecord, String> {
    if node.properties.get("schema_version").map(String::as_str) != Some(MIND_SCHEMA_VERSION) {
        return Err(format!("observation node {:?} unsupported schema", node.id));
    }
    let vector = match node.properties.get("descriptor_f32") {
        Some(raw) => decode_f32_vec(raw)?,
        None => Vec::new(),
    };
    let uncertainty = node
        .properties
        .get("uncertainty")
        .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?;
    let sensor_value = node
        .properties
        .get("sensor_value")
        .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?;
    let calibration_rev = node
        .properties
        .get("calibration_rev")
        .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
        .transpose()?;
    let audio_frames = match node.properties.get("audio_frames_json") {
        Some(raw) => serde_json::from_str::<Vec<Vec<f32>>>(raw).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    Ok(MultimodalObservationRecord {
        obs_id: req_prop(node, "obs_id")?.to_string(),
        source_id: req_prop(node, "source_id")?.to_string(),
        modality: req_prop(node, "modality")?.to_string(),
        acquisition_ms: req_prop(node, "acquisition_ms")?
            .parse::<i64>()
            .map_err(|e| e.to_string())?,
        clock_domain: req_prop(node, "clock_domain")?.to_string(),
        unit: node.properties.get("unit").cloned(),
        uncertainty,
        sensor_value,
        payload_digest: req_prop(node, "payload_digest")?.to_string(),
        allowed_use: req_prop(node, "allowed_use")?.to_string(),
        vector,
        reference_frame: node.properties.get("reference_frame").cloned(),
        calibration_rev,
        audio_frames,
    })
}

pub fn concept_to_node(rec: &ConceptRecord) -> Result<FastNode, String> {
    if !rec.confidence.is_finite() || !(0.0..=1.0).contains(&rec.confidence) {
        return Err("concept confidence must be finite in [0.0, 1.0]".to_string());
    }
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("concept_id".to_string(), rec.concept_id.clone());
    properties.insert("member_count".to_string(), rec.member_count.to_string());
    properties.insert("visual_count".to_string(), rec.visual_count.to_string());
    properties.insert("audio_count".to_string(), rec.audio_count.to_string());
    properties.insert("sensor_count".to_string(), rec.sensor_count.to_string());
    properties.insert("confidence".to_string(), rec.confidence.to_string());
    properties.insert("created_ms".to_string(), rec.created_ms.to_string());
    properties.insert(
        "last_observed_ms".to_string(),
        rec.last_observed_ms.to_string(),
    );
    if !rec.visual_prototype.is_empty() {
        properties.insert(
            "visual_prototype_f32".to_string(),
            encode_f32_vec(&rec.visual_prototype),
        );
    }
    if !rec.visual_prototypes.is_empty() {
        properties.insert(
            "visual_prototypes_json".to_string(),
            serde_json::to_string(&rec.visual_prototypes).map_err(|e| e.to_string())?,
        );
    }
    if !rec.audio_prototype.is_empty() {
        properties.insert(
            "audio_prototype_json".to_string(),
            serde_json::to_string(&rec.audio_prototype).map_err(|e| e.to_string())?,
        );
    }
    if !rec.audio_prototypes.is_empty() {
        properties.insert(
            "audio_prototypes_json".to_string(),
            serde_json::to_string(&rec.audio_prototypes).map_err(|e| e.to_string())?,
        );
    }
    if !rec.context_tags.is_empty() {
        properties.insert(
            "context_tags_json".to_string(),
            serde_json::to_string(&rec.context_tags).map_err(|e| e.to_string())?,
        );
    }
    if !rec.independent_sources.is_empty() {
        properties.insert(
            "independent_sources_json".to_string(),
            serde_json::to_string(&rec.independent_sources).map_err(|e| e.to_string())?,
        );
    }
    properties.insert(
        "contradiction_count".to_string(),
        rec.contradiction_count.to_string(),
    );
    properties.insert(
        "prediction_hits".to_string(),
        rec.prediction_hits.to_string(),
    );
    properties.insert(
        "prediction_total".to_string(),
        rec.prediction_total.to_string(),
    );
    properties.insert("provisional".to_string(), rec.provisional.to_string());
    if let Some(ref m) = rec.merged_into {
        properties.insert("merged_into".to_string(), m.clone());
    }
    if let Some(ref s) = rec.split_from {
        properties.insert("split_from".to_string(), s.clone());
    }
    let lifecycle = if rec.merged_into.is_some() {
        VALIDITY_MERGED
    } else {
        VALIDITY_ACTIVE
    };
    if let Some(ref u) = rec.sensor_unit {
        properties.insert("sensor_unit".to_string(), u.clone());
    }
    if let Some(m) = rec.sensor_mean {
        if !m.is_finite() {
            return Err("concept sensor_mean must be finite".to_string());
        }
        properties.insert("sensor_mean".to_string(), m.to_string());
    }
    if let Some(unc) = rec.sensor_uncertainty {
        if !unc.is_finite() || unc < 0.0 {
            return Err("concept sensor_uncertainty must be finite non-negative".to_string());
        }
        properties.insert("sensor_uncertainty".to_string(), unc.to_string());
    }
    Ok(FastNode {
        id: concept_node_id(&rec.concept_id),
        node_type: NODE_TYPE_CONCEPT.to_string(),
        lifecycle: lifecycle.to_string(),
        properties,
        created_at: rec.created_ms as f64,
    })
}

pub fn node_to_concept(node: &FastNode) -> Result<ConceptRecord, String> {
    if node.properties.get("schema_version").map(String::as_str) != Some(MIND_SCHEMA_VERSION) {
        return Err(format!("concept node {:?} unsupported schema", node.id));
    }
    let visual_prototype = match node.properties.get("visual_prototype_f32") {
        Some(raw) => decode_f32_vec(raw)?,
        None => Vec::new(),
    };
    let audio_prototype = match node.properties.get("audio_prototype_json") {
        Some(raw) => serde_json::from_str::<Vec<Vec<f32>>>(raw).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let member_count = req_u64(node, "member_count")?;
    let opt_u64 = |k: &str| -> Result<u64, String> {
        node.properties
            .get(k)
            .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
            .transpose()
            .map(|v| v.unwrap_or(0))
    };
    let visual_count = node
        .properties
        .get("visual_count")
        .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(if visual_prototype.is_empty() {
            0
        } else {
            member_count
        });
    let audio_count = opt_u64("audio_count")?;
    let sensor_count = opt_u64("sensor_count")?;
    let visual_prototypes = match node.properties.get("visual_prototypes_json") {
        Some(raw) => serde_json::from_str::<Vec<Vec<f32>>>(raw).map_err(|e| e.to_string())?,
        None if !visual_prototype.is_empty() => vec![visual_prototype.clone()],
        None => Vec::new(),
    };
    let audio_prototypes = match node.properties.get("audio_prototypes_json") {
        Some(raw) => serde_json::from_str::<Vec<Vec<Vec<f32>>>>(raw).map_err(|e| e.to_string())?,
        None if !audio_prototype.is_empty() => vec![audio_prototype.clone()],
        None => Vec::new(),
    };
    let context_tags = match node.properties.get("context_tags_json") {
        Some(raw) => serde_json::from_str::<BTreeSet<String>>(raw).map_err(|e| e.to_string())?,
        None => BTreeSet::new(),
    };
    let independent_sources = match node.properties.get("independent_sources_json") {
        Some(raw) => serde_json::from_str::<BTreeSet<String>>(raw).map_err(|e| e.to_string())?,
        None => BTreeSet::new(),
    };
    let provisional = node
        .properties
        .get("provisional")
        .is_some_and(|s| s == "true");
    Ok(ConceptRecord {
        concept_id: req_prop(node, "concept_id")?.to_string(),
        member_count,
        visual_count,
        audio_count,
        sensor_count,
        confidence: req_finite_f64(node, "confidence")?,
        visual_prototype,
        visual_prototypes,
        audio_prototype,
        audio_prototypes,
        sensor_unit: node.properties.get("sensor_unit").cloned(),
        sensor_mean: node
            .properties
            .get("sensor_mean")
            .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
            .transpose()?,
        sensor_uncertainty: node
            .properties
            .get("sensor_uncertainty")
            .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
            .transpose()?,
        context_tags,
        independent_sources,
        contradiction_count: opt_u64("contradiction_count")?,
        prediction_hits: opt_u64("prediction_hits")?,
        prediction_total: opt_u64("prediction_total")?,
        provisional,
        merged_into: node.properties.get("merged_into").cloned(),
        split_from: node.properties.get("split_from").cloned(),
        created_ms: req_prop(node, "created_ms")?
            .parse::<i64>()
            .map_err(|e| e.to_string())?,
        last_observed_ms: req_prop(node, "last_observed_ms")?
            .parse::<i64>()
            .map_err(|e| e.to_string())?,
    })
}

pub fn form_to_node(rec: &FormRecord) -> Result<FastNode, String> {
    if rec.form_id.trim().is_empty() || rec.modality.trim().is_empty() {
        return Err("form requires non-empty form_id and modality".to_string());
    }
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("form_id".to_string(), rec.form_id.clone());
    properties.insert("modality".to_string(), rec.modality.clone());
    properties.insert("surface".to_string(), rec.surface.clone());
    properties.insert("language_tag".to_string(), rec.language_tag.clone());
    properties.insert("script_tag".to_string(), rec.script_tag.clone());
    if !rec.mfcc_frames.is_empty() {
        properties.insert(
            "mfcc_frames_json".to_string(),
            serde_json::to_string(&rec.mfcc_frames).map_err(|e| e.to_string())?,
        );
    }
    Ok(FastNode {
        id: rec.form_id.clone(),
        node_type: NODE_TYPE_FORM.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: 0.0,
    })
}

pub fn node_to_form(node: &FastNode) -> Result<FormRecord, String> {
    if node.properties.get("schema_version").map(String::as_str) != Some(MIND_SCHEMA_VERSION) {
        return Err(format!("form node {:?} unsupported schema", node.id));
    }
    let mfcc_frames = match node.properties.get("mfcc_frames_json") {
        Some(raw) => serde_json::from_str::<Vec<Vec<f32>>>(raw).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    Ok(FormRecord {
        form_id: req_prop(node, "form_id")?.to_string(),
        modality: req_prop(node, "modality")?.to_string(),
        surface: req_prop(node, "surface")?.to_string(),
        language_tag: req_prop(node, "language_tag")?.to_string(),
        script_tag: req_prop(node, "script_tag")?.to_string(),
        mfcc_frames,
    })
}

pub fn observed_as_edge(obs_id: &str, concept_id: &str, similarity: f64, rev: u64) -> FastEdge {
    let oid = observation_node_id(obs_id);
    let cid = concept_node_id(concept_id);
    FastEdge {
        id: format!("edge:obs_as:{obs_id}:{concept_id}"),
        edge_type: EDGE_TYPE_OBSERVED_AS.to_string(),
        sources: vec![oid],
        targets: vec![cid],
        weight: similarity,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("rev".to_string(), rev.to_string()),
        ]),
        created_at: rev as f64,
    }
}

pub fn co_occurs_edge(obs_a: &str, obs_b: &str, dt_ms: i64, rev: u64) -> FastEdge {
    let (x, y) = if obs_a <= obs_b {
        (obs_a, obs_b)
    } else {
        (obs_b, obs_a)
    };
    FastEdge {
        id: format!("edge:co_occ:{x}:{y}"),
        edge_type: EDGE_TYPE_CO_OCCURS_WITH.to_string(),
        sources: vec![observation_node_id(x)],
        targets: vec![observation_node_id(y)],
        weight: 1.0,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("dt_ms".to_string(), dt_ms.to_string()),
            ("rev".to_string(), rev.to_string()),
        ]),
        created_at: rev as f64,
    }
}

pub fn named_by_edge(
    concept_id: &str,
    form_id: &str,
    context_key: Option<&str>,
    confidence: f64,
    provenance: &str,
    rev: u64,
) -> FastEdge {
    let cid = concept_node_id(concept_id);
    let ctx = context_key.unwrap_or("");
    let eid = format!(
        "edge:named:{}:{}",
        &digest_hex(&[&cid, form_id, ctx])[..16],
        rev
    );
    let mut properties = HashMap::from([
        (
            "schema_version".to_string(),
            MIND_SCHEMA_VERSION.to_string(),
        ),
        ("validity_state".to_string(), VALIDITY_ACTIVE.to_string()),
        ("provenance".to_string(), provenance.to_string()),
        ("rev".to_string(), rev.to_string()),
    ]);
    if let Some(c) = context_key {
        properties.insert("context_key".to_string(), c.to_string());
    }
    FastEdge {
        id: eid,
        edge_type: EDGE_TYPE_NAMED_BY.to_string(),
        sources: vec![cid],
        targets: vec![form_id.to_string()],
        weight: confidence,
        properties,
        created_at: rev as f64,
    }
}

/// Centralized canonical concept lifecycle resolver (`A1`):
/// - `ACTIVE` returns `Some(canonical_id)`.
/// - `MERGED` follows acyclic `merged_into` chains to the canonical `ACTIVE` concept.
/// - `FORGOTTEN`, `SUPERSEDED`, `RETRACTED`, `ERASED`, missing nodes, and cycles return `None`.
pub fn resolve_active_concept_id(graph: &GraphState, concept_id: &str) -> Option<String> {
    let mut cur = concept_node_id(concept_id);
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(cur.clone()) {
            return None;
        }
        let node = graph.get_node(&cur)?;
        match node.lifecycle.as_str() {
            VALIDITY_ACTIVE => return Some(cur),
            VALIDITY_MERGED => {
                let target = node.properties.get("merged_into")?;
                cur = concept_node_id(target);
            }
            _ => return None,
        }
    }
}

/// Forward lookup: written surface form -> active `(concept_id, weight, context_key)` candidates.
/// Resolves homonyms when `context_hint` matches; otherwise preserves ALL active candidates.
pub fn lookup_concepts_for_form(
    graph: &GraphState,
    surface: &str,
    context_hint: Option<&str>,
) -> Vec<(String, f64, Option<String>)> {
    let form_ids: BTreeSet<String> = graph
        .nodes_of_type(NODE_TYPE_FORM)
        .into_iter()
        .filter(|n| {
            n.lifecycle == VALIDITY_ACTIVE
                && n.properties.get("modality").map(String::as_str) == Some("text")
                && n.properties.get("surface").map(String::as_str) == Some(surface)
        })
        .map(|n| n.id.clone())
        .collect();
    if form_ids.is_empty() {
        return Vec::new();
    }
    let mut best_by_concept_ctx: BTreeMap<(String, Option<String>), f64> = BTreeMap::new();
    for edge in graph.edges.values() {
        if edge.edge_type != EDGE_TYPE_NAMED_BY {
            continue;
        }
        if edge.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ACTIVE) {
            continue;
        }
        let Some(fid) = edge.targets.first() else {
            continue;
        };
        if !form_ids.contains(fid) {
            continue;
        }
        let Some(raw_cid) = edge.sources.first() else {
            continue;
        };
        let Some(cid) = resolve_active_concept_id(graph, raw_cid) else {
            continue;
        };
        let edge_ctx = edge.properties.get("context_key").cloned();
        if let Some(want_ctx) = context_hint {
            if edge_ctx.as_deref() != Some(want_ctx) {
                continue;
            }
        }
        best_by_concept_ctx
            .entry((cid, edge_ctx))
            .and_modify(|cur| {
                if edge.weight > *cur {
                    *cur = edge.weight;
                }
            })
            .or_insert(edge.weight);
    }
    let mut matches: Vec<(String, f64, Option<String>)> = best_by_concept_ctx
        .into_iter()
        .map(|((cid, ctx), w)| (cid, w, ctx))
        .collect();
    matches.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    matches
}

/// Reverse lookup: concept ID -> all active associated written/acoustic forms (synonyms!).
pub fn lookup_forms_for_concept(graph: &GraphState, concept_id: &str) -> Vec<FormRecord> {
    let Some(cid) = resolve_active_concept_id(graph, concept_id) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for edge in graph.edges.values() {
        if edge.edge_type != EDGE_TYPE_NAMED_BY {
            continue;
        }
        if edge.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ACTIVE) {
            continue;
        }
        if edge.sources.first().map(String::as_str) != Some(cid.as_str()) {
            continue;
        }
        if let Some(fid) = edge.targets.first() {
            if seen.insert(fid.clone()) {
                if let Some(node) = graph.get_node(fid) {
                    if node.lifecycle == VALIDITY_ACTIVE {
                        if let Ok(rec) = node_to_form(node) {
                            out.push(rec);
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.form_id.cmp(&b.form_id));
    out
}

/// Visual query: cosine match against stored `concept_node` visual prototypes.
pub fn lookup_concepts_for_visual(
    graph: &GraphState,
    desc: &[f32],
    min_cosine: f32,
) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        if let Ok(concept) = node_to_concept(node) {
            let mut best_sim: Option<f32> = None;
            let iter_protos = if concept.visual_prototypes.is_empty() {
                std::slice::from_ref(&concept.visual_prototype)
            } else {
                concept.visual_prototypes.as_slice()
            };
            for vp in iter_protos {
                if !vp.is_empty() {
                    let sim = cosine_sim_f32(desc, vp);
                    if best_sim.is_none_or(|b| sim > b) {
                        best_sim = Some(sim);
                    }
                }
            }
            if let Some(sim) = best_sim {
                if sim >= min_cosine {
                    out.push((concept_node_id(&concept.concept_id), sim));
                }
            }
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Audio-only query: banded DTW match against active speech `form_node` prototypes.
pub fn lookup_concepts_for_audio(
    graph: &GraphState,
    mfcc_frames: &[Vec<f32>],
    max_dtw: f32,
) -> Result<Vec<(String, f32)>, String> {
    let core = hbllm_perception_rs::ffi::NativePerceptionCore;
    let mut best_by_concept: BTreeMap<String, f32> = BTreeMap::new();
    for edge in graph.edges.values() {
        if edge.edge_type != EDGE_TYPE_NAMED_BY {
            continue;
        }
        if edge.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ACTIVE) {
            continue;
        }
        let (Some(raw_cid), Some(fid)) = (edge.sources.first(), edge.targets.first()) else {
            continue;
        };
        let Some(cid) = resolve_active_concept_id(graph, raw_cid) else {
            continue;
        };
        let Some(fnode) = graph.get_node(fid) else {
            continue;
        };
        if fnode.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let Ok(form) = node_to_form(fnode) else {
            continue;
        };
        if form.modality != "speech" || form.mfcc_frames.is_empty() {
            continue;
        }
        let dist = core.speech_dtw_distance(mfcc_frames, &form.mfcc_frames, 0.35)?;
        if dist <= max_dtw {
            best_by_concept
                .entry(cid)
                .and_modify(|cur| {
                    if dist < *cur {
                        *cur = dist;
                    }
                })
                .or_insert(dist);
        }
    }
    let mut out: Vec<(String, f32)> = best_by_concept.into_iter().collect();
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    Ok(out)
}

/// Normalize physically equivalent units into a canonical `(quantity_kind, si_value, si_uncertainty)`
/// tuple so `"C"`, `"K"`, and `"F"` (or `"m"`, `"cm"`, `"mm"`, `"Pa"`, `"kPa"`) compare equivalently (`R06`).
pub fn normalize_sensor_unit_value(
    unit: &str,
    value: f64,
    uncertainty: f64,
) -> (&'static str, f64, f64) {
    match unit {
        "K" => ("temperature", value, uncertainty),
        "C" => ("temperature", value + 273.15, uncertainty),
        "F" => (
            "temperature",
            (value - 32.0) * (5.0 / 9.0) + 273.15,
            uncertainty * (5.0 / 9.0),
        ),
        "m" => ("length", value, uncertainty),
        "cm" => ("length", value * 0.01, uncertainty * 0.01),
        "mm" => ("length", value * 0.001, uncertainty * 0.001),
        "Pa" => ("pressure", value, uncertainty),
        "kPa" => ("pressure", value * 1_000.0, uncertainty * 1_000.0),
        _ => ("custom", value, uncertainty),
    }
}

/// Unnamed audio-only query: banded DTW match directly against `concept_node.audio_prototype`
/// so unfamiliar sounds match BEFORE any linguistic name exists (`R07`).
pub fn lookup_concepts_for_unnamed_audio(
    graph: &GraphState,
    mfcc_frames: &[Vec<f32>],
    max_dtw: f32,
) -> Result<Vec<(String, f32)>, String> {
    if mfcc_frames.is_empty() {
        return Ok(Vec::new());
    }
    let core = hbllm_perception_rs::ffi::NativePerceptionCore;
    let mut out = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let Ok(concept) = node_to_concept(node) else {
            continue;
        };
        let protos = if concept.audio_prototypes.is_empty() {
            if concept.audio_prototype.is_empty() {
                continue;
            }
            std::slice::from_ref(&concept.audio_prototype)
        } else {
            concept.audio_prototypes.as_slice()
        };
        let mut best_dist: Option<f32> = None;
        for ap in protos {
            if ap.is_empty() {
                continue;
            }
            let dist = core.speech_dtw_distance(mfcc_frames, ap, 0.35)?;
            if best_dist.is_none_or(|b| dist < b) {
                best_dist = Some(dist);
            }
        }
        if let Some(dist) = best_dist {
            if dist <= max_dtw {
                out.push((concept_node_id(&concept.concept_id), dist));
            }
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    Ok(out)
}

/// Transitively discover every `skill_node` depending on any invalidated target ID via `DEPENDS_ON` (`R05`).
pub fn traverse_dependent_skills(
    graph: &GraphState,
    invalidated_ids: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut affected = BTreeSet::new();
    let mut frontier: Vec<String> = invalidated_ids.iter().cloned().collect();
    let mut visited = invalidated_ids.clone();
    while let Some(target) = frontier.pop() {
        for edge in graph.edges.values() {
            if edge.edge_type != EDGE_TYPE_DEPENDS_ON {
                continue;
            }
            if !edge.targets.iter().any(|t| t == &target) {
                continue;
            }
            for src in &edge.sources {
                if let Some(node) = graph.get_node(src) {
                    if node.node_type == NODE_TYPE_SKILL {
                        affected.insert(src.clone());
                    }
                }
                if visited.insert(src.clone()) {
                    frontier.push(src.clone());
                }
            }
        }
    }
    affected
}

/// Sensor query: matches strictly within physically equivalent quantities/units and
/// calibrated combined uncertainty (no universal minimum band of `1.0`; `R06`).
pub fn lookup_concepts_for_sensor(
    graph: &GraphState,
    unit: &str,
    value: f64,
    uncertainty: f64,
) -> Vec<(String, f64)> {
    if !value.is_finite() || !uncertainty.is_finite() || uncertainty < 0.0 {
        return Vec::new();
    }
    let (q_kind, q_si, q_unc) = normalize_sensor_unit_value(unit, value, uncertainty);
    let mut out = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let Ok(concept) = node_to_concept(node) else {
            continue;
        };
        let (Some(cu), Some(cm)) = (concept.sensor_unit.as_deref(), concept.sensor_mean) else {
            continue;
        };
        let c_unc = concept.sensor_uncertainty.unwrap_or(0.0);
        let (c_kind, c_si, c_si_unc) = normalize_sensor_unit_value(cu, cm, c_unc);
        if q_kind != c_kind || (q_kind == "custom" && cu != unit) {
            continue;
        }
        let band = q_unc.hypot(c_si_unc).max(1e-9);
        let z = (q_si - c_si).abs() / band;
        if z <= 2.5 {
            out.push((concept_node_id(&concept.concept_id), z));
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Supersede an existing `NAMED_BY` edge with a corrected binding, preserving full history
/// via `validity_state = SUPERSEDED` and a typed `SUPERSEDES` edge.
#[allow(clippy::too_many_arguments)]
pub fn supersede_named_by_edge(
    graph: &GraphState,
    old_edge_id: &str,
    new_concept_id: &str,
    form_id: &str,
    context_key: Option<&str>,
    reason: &str,
    provenance: &str,
    rev: u64,
) -> Result<GraphState, String> {
    let old = graph
        .edges
        .get(old_edge_id)
        .ok_or_else(|| format!("edge {old_edge_id:?} not found"))?;
    let mut old_updated = old.clone();
    old_updated.properties.insert(
        "validity_state".to_string(),
        VALIDITY_SUPERSEDED.to_string(),
    );
    old_updated
        .properties
        .insert("superseded_reason".to_string(), reason.to_string());
    old_updated
        .properties
        .insert("valid_until_rev".to_string(), rev.to_string());
    let replacement = named_by_edge(new_concept_id, form_id, context_key, 1.0, provenance, rev);
    old_updated
        .properties
        .insert("superseded_by".to_string(), replacement.id.clone());
    let sup_edge = FastEdge {
        id: format!("edge:supersedes_bind:{}:{}", replacement.id, old_edge_id),
        edge_type: EDGE_TYPE_SUPERSEDES.to_string(),
        sources: vec![replacement.id.clone()],
        targets: vec![old_edge_id.to_string()],
        weight: 1.0,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("reason".to_string(), reason.to_string()),
            ("rev".to_string(), rev.to_string()),
        ]),
        created_at: rev as f64,
    };
    Ok(graph
        .with_edge_added(old_updated)
        .with_edge_added(replacement)
        .with_edge_added(sup_edge))
}

fn collect_active_observations_for_concept(
    graph: &GraphState,
    concept_nid: &str,
) -> Result<Vec<MultimodalObservationRecord>, String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for edge in graph.edges.values() {
        if edge.edge_type != EDGE_TYPE_OBSERVED_AS {
            continue;
        }
        if edge
            .properties
            .get("validity_state")
            .is_some_and(|s| s != VALIDITY_ACTIVE)
        {
            continue;
        }
        if edge.targets.first().map(String::as_str) != Some(concept_nid) {
            continue;
        }
        let Some(onid) = edge.sources.first() else {
            continue;
        };
        let Some(onode) = graph.get_node(onid) else {
            continue;
        };
        if onode.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let rec = node_to_observation(onode)?;
        if seen.insert(rec.obs_id.clone()) {
            out.push(rec);
        }
    }
    out.sort_by(|a, b| a.obs_id.cmp(&b.obs_id));
    Ok(out)
}

fn check_sensor_obs_compat(obs_list: &[MultimodalObservationRecord]) -> Result<(), String> {
    let mut ref_kind: Option<(&'static str, String)> = None;
    let mut ref_frame: Option<&str> = None;
    let mut ref_cal: Option<u64> = None;
    for obs in obs_list {
        if obs.modality != "sensor" {
            continue;
        }
        let (Some(u), Some(val)) = (obs.unit.as_deref(), obs.sensor_value) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let (k, _, _) = normalize_sensor_unit_value(u, val, obs.uncertainty.unwrap_or(0.0));
        match &ref_kind {
            None => ref_kind = Some((k, u.to_string())),
            Some((ek, eu)) if *ek != k || (k == "custom" && eu != u) => {
                return Err(format!("incompatible sensor units {eu:?} vs {u:?}"));
            }
            _ => {}
        }
        if let Some(rf) = obs.reference_frame.as_deref() {
            match ref_frame {
                None => ref_frame = Some(rf),
                Some(erf) if erf != rf => {
                    return Err(format!(
                        "incompatible sensor reference_frame {erf:?} vs {rf:?}"
                    ));
                }
                _ => {}
            }
        }
        if let Some(cal) = obs.calibration_rev {
            match ref_cal {
                None => ref_cal = Some(cal),
                Some(ecal) if ecal != cal => {
                    return Err(format!(
                        "incompatible sensor calibration_rev {ecal} vs {cal}"
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn recompute_concept_from_obs(
    base: &ConceptRecord,
    obs_list: &[MultimodalObservationRecord],
    fallback_visual: &[Vec<f32>],
    fallback_audio: &[Vec<Vec<f32>>],
) -> Result<ConceptRecord, String> {
    check_sensor_obs_compat(obs_list)?;
    let mut visual_prototypes: Vec<Vec<f32>> = Vec::new();
    let mut audio_prototypes: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut visual_count = 0u64;
    let mut audio_count = 0u64;
    let mut sensor_count = 0u64;
    let mut sensor_unit: Option<String> = None;
    let mut sensor_si_sum = 0.0f64;
    let mut sensor_si_var_sum = 0.0f64;
    let mut sources = BTreeSet::new();
    let mut created_ms = base.created_ms;
    let mut last_ms = base.last_observed_ms;
    let mut first_t = true;

    for obs in obs_list {
        sources.insert(obs.source_id.clone());
        if first_t {
            created_ms = obs.acquisition_ms;
            last_ms = obs.acquisition_ms;
            first_t = false;
        } else {
            created_ms = created_ms.min(obs.acquisition_ms);
            last_ms = last_ms.max(obs.acquisition_ms);
        }
        match obs.modality.as_str() {
            "visual" => {
                visual_count += 1;
                if !obs.vector.is_empty() && visual_prototypes.len() < MAX_VISUAL_PROTOTYPES {
                    visual_prototypes.push(obs.vector.clone());
                }
            }
            "audio" => {
                audio_count += 1;
                if !obs.audio_frames.is_empty() && audio_prototypes.len() < MAX_AUDIO_PROTOTYPES {
                    audio_prototypes.push(obs.audio_frames.clone());
                }
            }
            "sensor" => {
                if let (Some(u), Some(val)) = (obs.unit.as_deref(), obs.sensor_value) {
                    if val.is_finite() {
                        let unc = obs.uncertainty.unwrap_or(0.0);
                        let (_, si_v, si_u) = normalize_sensor_unit_value(u, val, unc);
                        if sensor_unit.is_none() {
                            sensor_unit = Some(u.to_string());
                        }
                        sensor_si_sum += si_v;
                        sensor_si_var_sum += si_u * si_u;
                        sensor_count += 1;
                    }
                }
            }
            _ => {}
        }
    }
    if visual_prototypes.is_empty() {
        for p in fallback_visual {
            if !p.is_empty() && visual_prototypes.len() < MAX_VISUAL_PROTOTYPES {
                visual_prototypes.push(p.clone());
            }
        }
    }
    if audio_prototypes.is_empty() {
        for p in fallback_audio {
            if !p.is_empty() && audio_prototypes.len() < MAX_AUDIO_PROTOTYPES {
                audio_prototypes.push(p.clone());
            }
        }
    }
    let (sensor_mean, sensor_uncertainty) = if sensor_count > 0 {
        let n = sensor_count as f64;
        let mean_si = sensor_si_sum / n;
        // Standard error of the mean for independent samples (decreases as 1/sqrt(N); B2 #5).
        let sem_si = sensor_si_var_sum.sqrt() / n;
        let u = sensor_unit.as_deref().unwrap_or("K");
        let (mean_val, unc_val) = match u {
            "C" => (mean_si - 273.15, sem_si),
            "F" => (
                (mean_si - 273.15) * (9.0 / 5.0) + 32.0,
                sem_si * (9.0 / 5.0),
            ),
            "cm" => (mean_si * 100.0, sem_si * 100.0),
            "mm" => (mean_si * 1_000.0, sem_si * 1_000.0),
            "kPa" => (mean_si * 0.001, sem_si * 0.001),
            _ => (mean_si, sem_si),
        };
        (Some(mean_val), Some(unc_val))
    } else {
        (None, None)
    };
    let mut rec = base.clone();
    rec.member_count = obs_list.len() as u64;
    rec.visual_count = visual_count;
    rec.audio_count = audio_count;
    rec.sensor_count = sensor_count;
    rec.visual_prototype = visual_prototypes.first().cloned().unwrap_or_default();
    rec.visual_prototypes = visual_prototypes;
    rec.audio_prototype = audio_prototypes.first().cloned().unwrap_or_default();
    rec.audio_prototypes = audio_prototypes;
    rec.sensor_unit = sensor_unit;
    rec.sensor_mean = sensor_mean;
    rec.sensor_uncertainty = sensor_uncertainty;
    rec.independent_sources = sources;
    rec.created_ms = created_ms;
    rec.last_observed_ms = last_ms;
    rec.confidence = compute_calibrated_confidence(&rec);
    Ok(rec)
}

/// Combined sensor sufficient statistics `(unit, mean, uncertainty, count)`.
pub type CombinedSensorStats = (Option<String>, Option<f64>, Option<f64>, u64);

/// Combine sensor sufficient statistics `(unit, mean, uncertainty, count)` symmetrically
/// when raw `OBSERVED_AS` observation records are unavailable (`Phase 4 #14`, `V29`).
/// Uses exact count-weighted SI mean and pooled standard error of the mean.
pub fn combine_sensor_sufficient_stats(
    rec_a: &ConceptRecord,
    rec_b: &ConceptRecord,
) -> Result<CombinedSensorStats, String> {
    match (rec_a.sensor_mean, rec_b.sensor_mean) {
        (Some(ma), Some(mb)) => {
            let ua = rec_a
                .sensor_unit
                .as_deref()
                .ok_or_else(|| "sensor merge rejected: operand A missing unit".to_string())?;
            let ub = rec_b
                .sensor_unit
                .as_deref()
                .ok_or_else(|| "sensor merge rejected: operand B missing unit".to_string())?;
            let ca = rec_a.sensor_count;
            let cb = rec_b.sensor_count;
            if ca == 0 || cb == 0 {
                return Err(
                    "sensor merge rejected: non-zero sample count required with sensor mean"
                        .to_string(),
                );
            }
            let (Some(unc_a), Some(unc_b)) = (rec_a.sensor_uncertainty, rec_b.sensor_uncertainty)
            else {
                return Err(
                    "sensor merge rejected: missing uncertainty on sufficient statistics"
                        .to_string(),
                );
            };
            if !ma.is_finite()
                || !mb.is_finite()
                || !unc_a.is_finite()
                || !unc_b.is_finite()
                || unc_a < 0.0
                || unc_b < 0.0
            {
                return Err("sensor merge rejected: non-finite or negative statistics".to_string());
            }
            let (ka, ma_si, ua_si) = normalize_sensor_unit_value(ua, ma, unc_a);
            let (kb, mb_si, ub_si) = normalize_sensor_unit_value(ub, mb, unc_b);
            if ka != kb || (ka == "custom" && ua != ub) {
                return Err(format!("incompatible sensor units {ua:?} vs {ub:?}"));
            }
            let caf = ca as f64;
            let cbf = cb as f64;
            let tot_f = caf + cbf;
            let mean_si = (caf * ma_si + cbf * mb_si) / tot_f;
            let unc_si = (caf * ua_si).hypot(cbf * ub_si) / tot_f;
            let out_unit = if ua == ub {
                ua
            } else {
                match ka {
                    "temperature" => "K",
                    "length" => "m",
                    "pressure" => "Pa",
                    _ => ua,
                }
            };
            let (out_mean, out_unc) = if out_unit == ua && ua == ub {
                match ua {
                    "C" => (mean_si - 273.15, unc_si),
                    "F" => (
                        (mean_si - 273.15) * (9.0 / 5.0) + 32.0,
                        unc_si * (9.0 / 5.0),
                    ),
                    "cm" => (mean_si * 100.0, unc_si * 100.0),
                    "mm" => (mean_si * 1_000.0, unc_si * 1_000.0),
                    "kPa" => (mean_si * 0.001, unc_si * 0.001),
                    _ => (mean_si, unc_si),
                }
            } else {
                (mean_si, unc_si)
            };
            Ok((
                Some(out_unit.to_string()),
                Some(out_mean),
                Some(out_unc),
                ca.saturating_add(cb),
            ))
        }
        (Some(ma), None) => Ok((
            rec_a.sensor_unit.clone(),
            Some(ma),
            rec_a.sensor_uncertainty,
            rec_a.sensor_count,
        )),
        (None, Some(mb)) => Ok((
            rec_b.sensor_unit.clone(),
            Some(mb),
            rec_b.sensor_uncertainty,
            rec_b.sensor_count,
        )),
        (None, None) => Ok((None, None, None, 0)),
    }
}

/// Reversible, evidence-preserving concept merge (`A2`):
/// - Requires both concepts to be `ACTIVE` and distinct.
/// - Deduplicates shared `OBSERVED_AS` observations by `obs_id` (zero double counting!).
/// - Rejects incompatible sensor units, reference frames, or calibration revisions.
/// - Computes order-independent SI mean and standard error of the mean across all admitted evidence.
/// - Copies active `OBSERVED_AS` and `NAMED_BY` edges to the merged node so lookups stay intact.
pub fn merge_concepts_in_graph(
    graph: &GraphState,
    cid_a: &str,
    cid_b: &str,
    reason: &str,
    rev: u64,
) -> Result<(GraphState, String), String> {
    let na = concept_node_id(cid_a);
    let nb = concept_node_id(cid_b);
    if na == nb {
        return Err("cannot merge a concept with itself".to_string());
    }
    let node_a = graph
        .get_node(&na)
        .ok_or_else(|| format!("concept {na} not found"))?;
    let node_b = graph
        .get_node(&nb)
        .ok_or_else(|| format!("concept {nb} not found"))?;
    if node_a.lifecycle != VALIDITY_ACTIVE || node_b.lifecycle != VALIDITY_ACTIVE {
        return Err(format!(
            "cannot merge inactive concepts ({}={}, {}={})",
            na, node_a.lifecycle, nb, node_b.lifecycle
        ));
    }
    let rec_a = node_to_concept(node_a)?;
    let rec_b = node_to_concept(node_b)?;

    let obs_a = collect_active_observations_for_concept(graph, &na)?;
    let obs_b = collect_active_observations_for_concept(graph, &nb)?;
    let mut dedup: BTreeMap<String, MultimodalObservationRecord> = BTreeMap::new();
    for o in obs_a.into_iter().chain(obs_b) {
        if let Some(prev) = dedup.get(&o.obs_id) {
            if prev.payload_digest != o.payload_digest {
                return Err(format!(
                    "conflicting duplicate obs_id {:?} across merge operands",
                    o.obs_id
                ));
            }
        } else {
            dedup.insert(o.obs_id.clone(), o);
        }
    }
    let all_obs: Vec<MultimodalObservationRecord> = dedup.into_values().collect();
    // Validate unit/frame/calibration compatibility on legacy sensor-only records lacking obs nodes.
    if all_obs.iter().all(|o| o.modality != "sensor") {
        if let (Some(ua), Some(ub)) = (rec_a.sensor_unit.as_deref(), rec_b.sensor_unit.as_deref()) {
            let (ka, _, _) = normalize_sensor_unit_value(ua, rec_a.sensor_mean.unwrap_or(0.0), 0.0);
            let (kb, _, _) = normalize_sensor_unit_value(ub, rec_b.sensor_mean.unwrap_or(0.0), 0.0);
            if ka != kb || (ka == "custom" && ua != ub) {
                return Err(format!("incompatible sensor units {ua:?} vs {ub:?}"));
            }
        }
    } else {
        check_sensor_obs_compat(&all_obs)?;
    }

    let mut fallback_vis: Vec<Vec<f32>> = Vec::new();
    for r in [&rec_a, &rec_b] {
        if r.visual_prototypes.is_empty() && !r.visual_prototype.is_empty() {
            fallback_vis.push(r.visual_prototype.clone());
        } else {
            fallback_vis.extend(r.visual_prototypes.iter().cloned());
        }
    }
    let mut fallback_aud: Vec<Vec<Vec<f32>>> = Vec::new();
    for r in [&rec_a, &rec_b] {
        if r.audio_prototypes.is_empty() && !r.audio_prototype.is_empty() {
            fallback_aud.push(r.audio_prototype.clone());
        } else {
            fallback_aud.extend(r.audio_prototypes.iter().cloned());
        }
    }

    let merge_id = format!("c_m_{}", &digest_hex(&[&na, &nb, &rev.to_string()])[..12]);
    let merged_nid = concept_node_id(&merge_id);
    let mut ctxs = rec_a.context_tags.clone();
    ctxs.extend(rec_b.context_tags.iter().cloned());
    let base = ConceptRecord {
        concept_id: merge_id,
        member_count: 0,
        visual_count: 0,
        audio_count: 0,
        sensor_count: 0,
        confidence: 0.5,
        visual_prototype: Vec::new(),
        visual_prototypes: Vec::new(),
        audio_prototype: Vec::new(),
        audio_prototypes: Vec::new(),
        sensor_unit: None,
        sensor_mean: None,
        sensor_uncertainty: None,
        context_tags: ctxs,
        independent_sources: BTreeSet::new(),
        contradiction_count: rec_a
            .contradiction_count
            .saturating_add(rec_b.contradiction_count),
        prediction_hits: rec_a.prediction_hits.saturating_add(rec_b.prediction_hits),
        prediction_total: rec_a
            .prediction_total
            .saturating_add(rec_b.prediction_total),
        provisional: false,
        merged_into: None,
        split_from: None,
        created_ms: rec_a.created_ms.min(rec_b.created_ms),
        last_observed_ms: rec_a.last_observed_ms.max(rec_b.last_observed_ms),
    };
    let mut merged = if all_obs.is_empty() {
        let mut r = base;
        r.member_count = rec_a.member_count.saturating_add(rec_b.member_count);
        r.visual_count = rec_a.visual_count.saturating_add(rec_b.visual_count);
        r.audio_count = rec_a.audio_count.saturating_add(rec_b.audio_count);
        r.sensor_count = rec_a.sensor_count.saturating_add(rec_b.sensor_count);
        r.visual_prototypes = fallback_vis
            .into_iter()
            .take(MAX_VISUAL_PROTOTYPES)
            .collect();
        r.visual_prototype = r.visual_prototypes.first().cloned().unwrap_or_default();
        r.audio_prototypes = fallback_aud
            .into_iter()
            .take(MAX_AUDIO_PROTOTYPES)
            .collect();
        r.audio_prototype = r.audio_prototypes.first().cloned().unwrap_or_default();
        let (su, sm, sunc, scnt) = combine_sensor_sufficient_stats(&rec_a, &rec_b)?;
        r.sensor_unit = su;
        r.sensor_mean = sm;
        r.sensor_uncertainty = sunc;
        r.sensor_count = scnt;
        r.independent_sources = rec_a
            .independent_sources
            .union(&rec_b.independent_sources)
            .cloned()
            .collect();
        r.confidence = compute_calibrated_confidence(&r);
        r
    } else {
        recompute_concept_from_obs(&base, &all_obs, &fallback_vis, &fallback_aud)?
    };
    if all_obs.iter().all(|o| o.modality != "sensor")
        && (rec_a.sensor_mean.is_some() || rec_b.sensor_mean.is_some())
    {
        let (su, sm, sunc, scnt) = combine_sensor_sufficient_stats(&rec_a, &rec_b)?;
        merged.sensor_unit = su;
        merged.sensor_mean = sm;
        merged.sensor_uncertainty = sunc;
        merged.sensor_count = scnt;
    }

    let mut merged_node = concept_to_node(&merged)?;
    merged_node
        .properties
        .insert("merged_at_rev".to_string(), rev.to_string());
    let mut upd_a = rec_a;
    upd_a.merged_into = Some(merged_nid.clone());
    let mut upd_b = rec_b;
    upd_b.merged_into = Some(merged_nid.clone());

    let mut next = graph
        .with_node_added(merged_node)
        .with_node_added(concept_to_node(&upd_a)?)
        .with_node_added(concept_to_node(&upd_b)?);
    // Attach deduplicated active OBSERVED_AS edges to merged concept.
    for obs in &all_obs {
        next = next.with_edge_added(observed_as_edge(&obs.obs_id, &merged_nid, 1.0, rev));
    }
    // Copy active NAMED_BY edges from both originals to merged concept so reverse/form queries work cleanly.
    let mut copied_forms = BTreeSet::new();
    let existing_named: Vec<FastEdge> = graph
        .edges
        .values()
        .filter(|e| e.edge_type == EDGE_TYPE_NAMED_BY)
        .filter(|e| e.properties.get("validity_state").map(String::as_str) == Some(VALIDITY_ACTIVE))
        .filter(|e| e.sources.first().is_some_and(|s| s == &na || s == &nb))
        .cloned()
        .collect();
    for e in existing_named {
        if let Some(fid) = e.targets.first() {
            let ctx = e.properties.get("context_key").map(String::as_str);
            if copied_forms.insert((fid.clone(), ctx.map(str::to_string))) {
                let prov = e
                    .properties
                    .get("provenance")
                    .map(String::as_str)
                    .unwrap_or("merge");
                next = next.with_edge_added(named_by_edge(
                    &merged_nid,
                    fid,
                    ctx,
                    merged.confidence,
                    prov,
                    rev,
                ));
            }
        }
    }
    for orig in [&na, &nb] {
        next = next.with_edge_added(FastEdge {
            id: format!("edge:merged:{orig}:{merged_nid}:{rev}"),
            edge_type: EDGE_TYPE_MERGED_INTO.to_string(),
            sources: vec![orig.clone()],
            targets: vec![merged_nid.clone()],
            weight: 1.0,
            properties: HashMap::from([
                (
                    "schema_version".to_string(),
                    MIND_SCHEMA_VERSION.to_string(),
                ),
                ("reason".to_string(), reason.to_string()),
                ("rev".to_string(), rev.to_string()),
            ]),
            created_at: rev as f64,
        });
    }
    Ok((next, merged_nid))
}

/// Reverse a prior concept merge losslessly (`A2`).
/// Rejects stale undo when post-merge observations, bindings, or predictions arrived on the merged node.
pub fn unmerge_concept_in_graph(
    graph: &GraphState,
    merged_cid: &str,
    rev: u64,
) -> Result<GraphState, String> {
    let mid = concept_node_id(merged_cid);
    let mnode = graph
        .get_node(&mid)
        .ok_or_else(|| format!("merged concept {mid} not found"))?;
    if mnode.lifecycle != VALIDITY_ACTIVE {
        return Err(format!(
            "cannot unmerge concept {mid} with lifecycle {}",
            mnode.lifecycle
        ));
    }
    let merged_at_rev = mnode
        .properties
        .get("merged_at_rev")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    // Reject stale undo if any new evidence/naming arrived AFTER the merge rev.
    for edge in graph.edges.values() {
        if (edge.edge_type == EDGE_TYPE_OBSERVED_AS
            && edge.targets.first().map(String::as_str) == Some(mid.as_str()))
            || (edge.edge_type == EDGE_TYPE_NAMED_BY
                && edge.sources.first().map(String::as_str) == Some(mid.as_str()))
        {
            if edge
                .properties
                .get("validity_state")
                .is_some_and(|s| s != VALIDITY_ACTIVE)
            {
                continue;
            }
            let erev = edge
                .properties
                .get("rev")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(edge.created_at as u64);
            if erev > merged_at_rev {
                return Err(format!(
                    "stale_unmerge_rejected: post-merge edge {} arrived at rev {erev} > {merged_at_rev}",
                    edge.id
                ));
            }
        }
    }
    let orig_ids: Vec<String> = graph
        .edges
        .values()
        .filter(|e| e.edge_type == EDGE_TYPE_MERGED_INTO)
        .filter(|e| e.targets.first().map(String::as_str) == Some(mid.as_str()))
        .filter_map(|e| e.sources.first().cloned())
        .collect();
    if orig_ids.is_empty() {
        return Err(format!("concept {mid} has no MERGED_INTO originals"));
    }

    let mut m_updated = mnode.clone();
    m_updated.lifecycle = VALIDITY_SUPERSEDED.to_string();
    m_updated
        .properties
        .insert("unmerged_at_rev".to_string(), rev.to_string());
    let mut next = graph.with_node_added(m_updated);
    // Supersede merged node's copied active edges so zero double-counting persists.
    let to_supersede: Vec<FastEdge> = graph
        .edges
        .values()
        .filter(|e| {
            (e.edge_type == EDGE_TYPE_OBSERVED_AS
                && e.targets.first().map(String::as_str) == Some(mid.as_str()))
                || (e.edge_type == EDGE_TYPE_NAMED_BY
                    && e.sources.first().map(String::as_str) == Some(mid.as_str()))
        })
        .cloned()
        .collect();
    for mut e in to_supersede {
        e.properties.insert(
            "validity_state".to_string(),
            VALIDITY_SUPERSEDED.to_string(),
        );
        next = next.with_edge_added(e);
    }
    for oid in orig_ids {
        if let Some(onode) = next.get_node(&oid) {
            let mut rec = node_to_concept(onode)?;
            rec.merged_into = None;
            next = next.with_node_added(concept_to_node(&rec)?);
        }
    }
    Ok(next)
}

/// Atomic, evidence-preserving concept split (`A2`):
/// - Pre-validates EVERY requested `obs_id` exists, is active, and belongs to `parent_cid`.
/// - Rejects invalid/missing/foreign/empty-remainder splits with zero mutation.
/// - Supersedes moved `OBSERVED_AS` edges on parent (zero double counting!).
/// - Recomputes BOTH parent AND child from their admitted observation sets.
pub fn split_concept_in_graph(
    graph: &GraphState,
    parent_cid: &str,
    obs_ids_for_child: &BTreeSet<String>,
    reason: &str,
    rev: u64,
) -> Result<(GraphState, String), String> {
    let pid = concept_node_id(parent_cid);
    let pnode = graph
        .get_node(&pid)
        .ok_or_else(|| format!("concept {pid} not found"))?;
    if pnode.lifecycle != VALIDITY_ACTIVE {
        return Err(format!(
            "cannot split inactive concept {pid} (lifecycle={})",
            pnode.lifecycle
        ));
    }
    let parent = node_to_concept(pnode)?;
    if obs_ids_for_child.is_empty() {
        return Err("split requires at least one observation ID".to_string());
    }

    let parent_obs = collect_active_observations_for_concept(graph, &pid)?;
    let parent_obs_map: BTreeMap<String, MultimodalObservationRecord> = parent_obs
        .iter()
        .map(|o| (observation_node_id(&o.obs_id), o.clone()))
        .collect();
    // Strict atomic pre-validation before any mutation!
    let mut moved_obs = Vec::new();
    let mut moved_nids = BTreeSet::new();
    for oid in obs_ids_for_child {
        let onid = observation_node_id(oid);
        if !moved_nids.insert(onid.clone()) {
            return Err(format!("split rejected: duplicate observation {oid:?}"));
        }
        let Some(onode) = graph.get_node(&onid) else {
            return Err(format!("split rejected: missing observation {oid:?}"));
        };
        if onode.lifecycle != VALIDITY_ACTIVE {
            return Err(format!("split rejected: inactive observation {oid:?}"));
        }
        let Some(obs) = parent_obs_map.get(&onid) else {
            return Err(format!(
                "split rejected: observation {oid:?} is not actively linked to parent {pid}"
            ));
        };
        moved_obs.push(obs.clone());
    }
    let remaining_obs: Vec<MultimodalObservationRecord> = parent_obs
        .into_iter()
        .filter(|o| !moved_nids.contains(&observation_node_id(&o.obs_id)))
        .collect();
    if remaining_obs.is_empty() {
        return Err(format!(
            "split rejected: cannot move all observations off parent {pid}"
        ));
    }

    let child_id = format!(
        "c_s_{}",
        &digest_hex(&[&pid, &rev.to_string(), reason])[..12]
    );
    let child_nid = concept_node_id(&child_id);
    let child_base = ConceptRecord {
        concept_id: child_id,
        member_count: 0,
        visual_count: 0,
        audio_count: 0,
        sensor_count: 0,
        confidence: 0.4,
        visual_prototype: Vec::new(),
        visual_prototypes: Vec::new(),
        audio_prototype: Vec::new(),
        audio_prototypes: Vec::new(),
        sensor_unit: None,
        sensor_mean: None,
        sensor_uncertainty: None,
        context_tags: parent.context_tags.clone(),
        independent_sources: BTreeSet::new(),
        contradiction_count: 0,
        prediction_hits: 0,
        prediction_total: 0,
        provisional: true,
        merged_into: None,
        split_from: Some(pid.clone()),
        created_ms: parent.last_observed_ms,
        last_observed_ms: parent.last_observed_ms,
    };
    let child = recompute_concept_from_obs(&child_base, &moved_obs, &[], &[])?;
    let updated_parent = recompute_concept_from_obs(&parent, &remaining_obs, &[], &[])?;

    let mut next = graph
        .with_node_added(concept_to_node(&updated_parent)?)
        .with_node_added(concept_to_node(&child)?);

    // Supersede moved OBSERVED_AS edges on parent and attach active edges to child.
    let to_supersede: Vec<FastEdge> = graph
        .edges
        .values()
        .filter(|e| e.edge_type == EDGE_TYPE_OBSERVED_AS)
        .filter(|e| e.targets.first().map(String::as_str) == Some(pid.as_str()))
        .filter(|e| e.sources.first().is_some_and(|s| moved_nids.contains(s)))
        .cloned()
        .collect();
    for mut e in to_supersede {
        e.properties.insert(
            "validity_state".to_string(),
            VALIDITY_SUPERSEDED.to_string(),
        );
        e.properties.insert(
            "superseded_reason".to_string(),
            format!("split_to:{child_nid}"),
        );
        next = next.with_edge_added(e);
    }
    for obs in &moved_obs {
        next = next.with_edge_added(observed_as_edge(&obs.obs_id, &child_nid, 1.0, rev));
    }
    next = next.with_edge_added(FastEdge {
        id: format!("edge:split:{child_nid}:{pid}:{rev}"),
        edge_type: EDGE_TYPE_SPLIT_FROM.to_string(),
        sources: vec![child_nid.clone()],
        targets: vec![pid],
        weight: 1.0,
        properties: HashMap::from([
            (
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            ),
            ("reason".to_string(), reason.to_string()),
            ("rev".to_string(), rev.to_string()),
        ]),
        created_at: rev as f64,
    });
    Ok((next, child_nid))
}

/// Controlled forgetting (`Phase 3 #25`): marks a concept `FORGOTTEN` and transitively
/// suspends dependent `skill_node`s while retaining audit provenance.
pub fn forget_concept_in_graph(
    graph: &GraphState,
    concept_id: &str,
    reason: &str,
    rev: u64,
) -> Result<GraphState, String> {
    let cid = concept_node_id(concept_id);
    let node = graph
        .get_node(&cid)
        .ok_or_else(|| format!("concept {cid} not found"))?;
    if node.lifecycle == VALIDITY_ERASED {
        return Err(format!("concept {cid} is already ERASED"));
    }
    let mut updated = node.clone();
    updated.lifecycle = VALIDITY_FORGOTTEN.to_string();
    updated
        .properties
        .insert("forgotten_reason".to_string(), reason.to_string());
    updated
        .properties
        .insert("forgotten_at_rev".to_string(), rev.to_string());
    let mut next = graph.with_node_added(updated);
    let affected = traverse_dependent_skills(&next, &BTreeSet::from([cid.clone()]));
    for snid in affected {
        if let Some(snode) = next.get_node(&snid).cloned() {
            let mut s_upd = snode;
            s_upd.lifecycle = "SUSPENDED".to_string();
            s_upd
                .properties
                .insert("active".to_string(), "false".to_string());
            s_upd
                .properties
                .insert("suspended_reason".to_string(), reason.to_string());
            next = next.with_node_added(s_upd);
        }
    }
    // Also suspend any construction_node depending directly on this forgotten concept.
    let dep_cxns: Vec<String> = next
        .edges
        .values()
        .filter(|e| e.edge_type == EDGE_TYPE_DEPENDS_ON)
        .filter(|e| e.targets.iter().any(|t| t == &cid))
        .flat_map(|e| e.sources.iter().cloned())
        .filter(|src| {
            next.get_node(src)
                .is_some_and(|n| n.node_type == NODE_TYPE_CONSTRUCTION)
        })
        .collect();
    for cnid in dep_cxns {
        if let Some(cnode) = next.get_node(&cnid).cloned() {
            let mut c_upd = cnode;
            c_upd.lifecycle = "SUSPENDED".to_string();
            c_upd
                .properties
                .insert("suspended_reason".to_string(), reason.to_string());
            next = next.with_node_added(c_upd);
        }
    }
    Ok(next)
}

/// Unsupervised language-independent acoustic segment code extraction (`Phase 6 #47`):
/// quantizes MFCC delta transitions without any hardcoded phoneme table or alphabet.
pub fn extract_acoustic_segment_codes(mfcc_frames: &[Vec<f32>]) -> Vec<u8> {
    let mut codes = Vec::new();
    for win in mfcc_frames.windows(2) {
        let mut bits = 0u8;
        for (i, (a, b)) in win[0].iter().zip(win[1].iter()).take(4).enumerate() {
            if b > a {
                bits |= 1u8 << i;
            }
        }
        if codes.last().copied() != Some(bits) {
            codes.push(bits);
        }
    }
    codes
}

/// Distinct Unicode text representations kept strictly separate (`Phase 4 #15`, `V30`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnicodeTextViews {
    pub byte_len: usize,
    pub scalar_values: Vec<char>,
    pub grapheme_clusters: Vec<Vec<String>>,
    pub grapheme_bigrams: Vec<String>,
    pub codepoint_bigrams: Vec<String>,
}

/// Segment text into whitespace-delimited words of UAX #29 extended grapheme clusters
/// via the maintained `unicode-segmentation` crate (`Phase 4 #15`, `V30`).
/// Zero hardcoded language lexicon or character table.
pub fn segment_grapheme_clusters(text: &str) -> Vec<Vec<String>> {
    use unicode_segmentation::UnicodeSegmentation;
    let mut words = Vec::new();
    for raw_word in text.split_whitespace() {
        let clusters: Vec<String> = raw_word.graphemes(true).map(str::to_string).collect();
        if !clusters.is_empty() {
            words.push(clusters);
        }
    }
    words
}

/// Expose distinct byte, Unicode scalar, extended grapheme, and bigram views (`Phase 4 #15`).
pub fn segment_unicode_views(text: &str) -> UnicodeTextViews {
    UnicodeTextViews {
        byte_len: text.len(),
        scalar_values: text.chars().collect(),
        grapheme_clusters: segment_grapheme_clusters(text),
        grapheme_bigrams: discover_grapheme_bigrams(text),
        codepoint_bigrams: discover_codepoint_bigrams(text),
    }
}

/// Explicit code-point bigram feature extractor (does not cross word boundaries; `B2 #6`).
pub fn discover_codepoint_bigrams(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for w in text.split_whitespace() {
        let chars: Vec<char> = w.chars().collect();
        if chars.len() < 2 {
            out.push(w.to_string());
        } else {
            for win in chars.windows(2) {
                out.push(win.iter().collect::<String>());
            }
        }
    }
    out
}

/// Language-independent grapheme-cluster bigram discovery preserving word boundaries (`B2 #6`).
pub fn discover_grapheme_bigrams(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for clusters in segment_grapheme_clusters(text) {
        if clusters.len() < 2 {
            out.push(clusters.join(""));
        } else {
            for win in clusters.windows(2) {
                out.push(format!("{}{}", win[0], win[1]));
            }
        }
    }
    out
}

/// Lookup contextual pronunciations for a written form (`Phase 6 #49`).
pub fn lookup_pronunciations_for_form(
    graph: &GraphState,
    surface: &str,
    context_hint: Option<&str>,
) -> Vec<(String, Option<String>, f64)> {
    let form_ids: BTreeSet<String> = graph
        .nodes_of_type(NODE_TYPE_FORM)
        .into_iter()
        .filter(|n| {
            n.properties.get("modality").map(String::as_str) == Some("text")
                && n.properties.get("surface").map(String::as_str) == Some(surface)
        })
        .map(|n| n.id.clone())
        .collect();
    let mut out = Vec::new();
    for edge in graph.edges.values() {
        if edge.edge_type != EDGE_TYPE_HAS_PRONUNCIATION {
            continue;
        }
        if edge.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ACTIVE) {
            continue;
        }
        let Some(src) = edge.sources.first() else {
            continue;
        };
        if !form_ids.contains(src) {
            continue;
        }
        let ctx = edge.properties.get("context_key").cloned();
        if let Some(want) = context_hint {
            if ctx.as_deref() != Some(want) {
                continue;
            }
        }
        if let Some(tgt) = edge.targets.first() {
            if graph
                .get_node(tgt)
                .is_some_and(|n| n.lifecycle == VALIDITY_ACTIVE)
            {
                out.push((tgt.clone(), ctx, edge.weight));
            }
        }
    }
    out.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    out
}

// ── Homoiconic `construction_node` & `episode_node` codecs (`hcir.mind.v2`) ─

/// Metadata stored alongside a `ConstructionTemplate` on its homoiconic `construction_node`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConstructionNodeMeta {
    #[serde(default)]
    pub intent: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub exact_full_match: bool,
    #[serde(default)]
    pub example_count: u64,
    #[serde(default)]
    pub anti_unified_pattern: Vec<String>,
}

pub fn construction_node_id(template_id: &str) -> String {
    if template_id.starts_with("construction:") {
        template_id.to_string()
    } else {
        format!("construction:{template_id}")
    }
}

pub fn episode_node_id(episode_id: &str) -> String {
    if episode_id.starts_with("episode:") {
        episode_id.to_string()
    } else {
        format!("episode:{episode_id}")
    }
}

/// Encode a learned [`ConstructionTemplate`] + metadata as a typed `hcir.mind.v2` `construction_node`.
pub fn construction_to_node(
    tmpl: &ConstructionTemplate,
    meta: &ConstructionNodeMeta,
    rev: u64,
) -> Result<FastNode, String> {
    if tmpl.id.trim().is_empty() || tmpl.target_capability.trim().is_empty() {
        return Err("construction requires non-empty id and target_capability".to_string());
    }
    let parts_json = serde_json::to_string(&tmpl.parts).map_err(|e| e.to_string())?;
    let anti_json = serde_json::to_string(&meta.anti_unified_pattern).map_err(|e| e.to_string())?;
    let digest = digest_hex(&[
        &tmpl.id,
        &tmpl.language_tag,
        &parts_json,
        &tmpl.target_capability,
    ]);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("template_id".to_string(), tmpl.id.clone());
    properties.insert("language_tag".to_string(), tmpl.language_tag.clone());
    properties.insert(
        "target_capability".to_string(),
        tmpl.target_capability.clone(),
    );
    properties.insert("intent".to_string(), meta.intent.clone());
    properties.insert("domain".to_string(), meta.domain.clone());
    properties.insert("source".to_string(), meta.source.clone());
    properties.insert(
        "exact_full_match".to_string(),
        meta.exact_full_match.to_string(),
    );
    properties.insert("example_count".to_string(), meta.example_count.to_string());
    properties.insert("parts_json".to_string(), parts_json);
    properties.insert("anti_unified_pattern_json".to_string(), anti_json);
    properties.insert("construction_digest".to_string(), digest);
    Ok(FastNode {
        id: construction_node_id(&tmpl.id),
        node_type: NODE_TYPE_CONSTRUCTION.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: rev as f64,
    })
}

/// Produce a typed `construction_node` plus `DEPENDS_ON` edge when bound to a `concept:*` node.
pub fn construction_to_graph_ops(
    tmpl: &ConstructionTemplate,
    meta: &ConstructionNodeMeta,
    rev: u64,
) -> Result<(FastNode, Vec<FastEdge>), String> {
    let node = construction_to_node(tmpl, meta, rev)?;
    let mut edges = Vec::new();
    if tmpl.target_capability.starts_with("concept:") {
        let cid = concept_node_id(&tmpl.target_capability);
        edges.push(FastEdge {
            id: format!("edge:dep:cxn:{}:{cid}", tmpl.id),
            edge_type: EDGE_TYPE_DEPENDS_ON.to_string(),
            sources: vec![node.id.clone()],
            targets: vec![cid],
            weight: 1.0,
            properties: HashMap::from([(
                "schema_version".to_string(),
                MIND_SCHEMA_VERSION.to_string(),
            )]),
            created_at: rev as f64,
        });
    }
    Ok((node, edges))
}

pub fn node_to_construction(
    node: &FastNode,
) -> Result<(ConstructionTemplate, ConstructionNodeMeta), String> {
    if node.properties.get("schema_version").map(String::as_str) != Some(MIND_SCHEMA_VERSION) {
        return Err(format!(
            "construction node {:?} unsupported schema",
            node.id
        ));
    }
    let parts_json = req_prop(node, "parts_json")?;
    let parts: Vec<TemplatePart> = serde_json::from_str(parts_json).map_err(|e| e.to_string())?;
    let tmpl = ConstructionTemplate {
        id: req_prop(node, "template_id")?.to_string(),
        language_tag: req_prop(node, "language_tag")?.to_string(),
        parts,
        target_capability: req_prop(node, "target_capability")?.to_string(),
    };
    let anti_unified_pattern = node
        .properties
        .get("anti_unified_pattern_json")
        .map(|s| serde_json::from_str::<Vec<String>>(s).map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or_default();
    let meta = ConstructionNodeMeta {
        intent: node.properties.get("intent").cloned().unwrap_or_default(),
        domain: node.properties.get("domain").cloned().unwrap_or_default(),
        source: node.properties.get("source").cloned().unwrap_or_default(),
        exact_full_match: node
            .properties
            .get("exact_full_match")
            .is_some_and(|v| v == "true"),
        example_count: node
            .properties
            .get("example_count")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1),
        anti_unified_pattern,
    };
    Ok((tmpl, meta))
}

/// Hydrate active `construction_node`s into a [`ConstructionGrammar`] + metadata map.
pub fn hydrate_construction_grammar_from_graph(
    graph: &GraphState,
) -> Result<(ConstructionGrammar, BTreeMap<String, ConstructionNodeMeta>), KernelError> {
    let mut grammar = ConstructionGrammar::new();
    let mut metas = BTreeMap::new();
    let mut nodes: Vec<&FastNode> = graph
        .nodes_of_type(NODE_TYPE_CONSTRUCTION)
        .into_iter()
        .filter(|n| n.lifecycle == VALIDITY_ACTIVE)
        .collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    for node in nodes {
        let (tmpl, meta) = node_to_construction(node).map_err(KernelError::Codec)?;
        metas.insert(tmpl.id.clone(), meta);
        grammar.learn(tmpl);
    }
    Ok((grammar, metas))
}

/// Encode an admitted [`ExperienceEpisode`] as a typed `hcir.mind.v2` `episode_node`.
pub fn episode_to_node(ep: &ExperienceEpisode) -> Result<FastNode, String> {
    if ep.episode_id.trim().is_empty()
        || ep.utterance.trim().is_empty()
        || ep.verified_response.trim().is_empty()
    {
        return Err("episode requires non-empty id, utterance, and verified_response".to_string());
    }
    if !ep.reward_sum.is_finite() {
        return Err("episode reward_sum must be finite".to_string());
    }
    let tokens_json = serde_json::to_string(&ep.tokens).map_err(|e| e.to_string())?;
    let digest = digest_hex(&[
        &ep.episode_id,
        &ep.language_tag,
        &ep.utterance,
        &ep.verified_response,
        &ep.source_kind,
    ]);
    let mut properties = HashMap::new();
    properties.insert(
        "schema_version".to_string(),
        MIND_SCHEMA_VERSION.to_string(),
    );
    properties.insert("episode_id".to_string(), ep.episode_id.clone());
    properties.insert("language_tag".to_string(), ep.language_tag.clone());
    properties.insert("utterance".to_string(), ep.utterance.clone());
    properties.insert("tokens_json".to_string(), tokens_json);
    properties.insert(
        "verified_response".to_string(),
        ep.verified_response.clone(),
    );
    properties.insert("source_kind".to_string(), ep.source_kind.clone());
    properties.insert("positive_count".to_string(), ep.positive_count.to_string());
    properties.insert("negative_count".to_string(), ep.negative_count.to_string());
    properties.insert("reward_sum".to_string(), ep.reward_sum.to_string());
    properties.insert("revision".to_string(), ep.revision.to_string());
    properties.insert("episode_digest".to_string(), digest);
    Ok(FastNode {
        id: episode_node_id(&ep.episode_id),
        node_type: NODE_TYPE_EPISODE.to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties,
        created_at: ep.revision as f64,
    })
}

pub fn node_to_episode(node: &FastNode) -> Result<ExperienceEpisode, String> {
    if node.properties.get("schema_version").map(String::as_str) != Some(MIND_SCHEMA_VERSION) {
        return Err(format!("episode node {:?} unsupported schema", node.id));
    }
    let tokens: Vec<String> =
        serde_json::from_str(req_prop(node, "tokens_json")?).map_err(|e| e.to_string())?;
    Ok(ExperienceEpisode {
        episode_id: req_prop(node, "episode_id")?.to_string(),
        language_tag: req_prop(node, "language_tag")?.to_string(),
        utterance: req_prop(node, "utterance")?.to_string(),
        tokens,
        verified_response: req_prop(node, "verified_response")?.to_string(),
        source_kind: req_prop(node, "source_kind")?.to_string(),
        positive_count: req_u64(node, "positive_count")?,
        negative_count: req_u64(node, "negative_count")?,
        reward_sum: req_finite_f64(node, "reward_sum")?,
        revision: req_u64(node, "revision")?,
    })
}

/// Hydrate active `episode_node`s into an [`ExperienceMemory`] (rebuilding `TokenIdfIndex`).
pub fn hydrate_experience_memory_from_graph(
    graph: &GraphState,
) -> Result<ExperienceMemory, KernelError> {
    let mut mem = ExperienceMemory::new();
    let mut nodes: Vec<&FastNode> = graph
        .nodes_of_type(NODE_TYPE_EPISODE)
        .into_iter()
        .filter(|n| n.lifecycle == VALIDITY_ACTIVE)
        .collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    for node in nodes {
        let ep = node_to_episode(node).map_err(KernelError::Codec)?;
        mem.idf_index.observe_document(&ep.tokens);
        mem.episodes.push(ep);
    }
    Ok(mem)
}
