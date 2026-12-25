//! Homoiconic graph codecs & hydration helpers storing cognitive mind state
//! (`SkillNode`, `ClaimNode`, `TrackedObject`, `Affordance`, `CausalLaw`, `ValueNode`)
//! directly as `FastNode`s inside a scoped `WorkspaceRuntime` `GraphState`.
//!
//! Zero `tenant_id` parameters anywhere: authority comes strictly from the caller's
//! scoped `&ReadView` / `&GraphState` (`G14`, `AGENTS.md` §1.5 & §1.9).

use std::collections::{BTreeSet, HashMap};

use hbllm_hcir_graph::{FastNode, GraphState};
use hbllm_hcir_kernel::{KernelError, Partition, PreferenceEntry, ReadView};

use crate::learning::{PromotedSkill, PromotionGovernor};
use crate::modalities::{TrackedObject, VisionPipeline};
use crate::world::{CausalLaw, ClaimEntry, ReasoningEngine, WorldModel};

pub const NODE_TYPE_SKILL: &str = "skill_node";
pub const NODE_TYPE_CLAIM: &str = "claim_node";
pub const NODE_TYPE_TRACKED_OBJECT: &str = "tracked_object";
pub const NODE_TYPE_AFFORDANCE: &str = "affordance_node";
pub const NODE_TYPE_CAUSAL_LAW: &str = "causal_law";
pub const NODE_TYPE_PREFERENCE: &str = "value_node";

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

/// Encode an executable [`PromotedSkill`] (including its full ISA v2 `InstructionStream`)
/// as a homoiconic `FastNode`.
pub fn skill_to_node(skill: &PromotedSkill) -> Result<FastNode, String> {
    let payload = serde_json::to_string(skill).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("skill_id".to_string(), skill.skill_id.clone());
    properties.insert("bytecode_stream_json".to_string(), payload);
    properties.insert(
        "base_generation".to_string(),
        skill.base_generation.to_string(),
    );
    properties.insert("active".to_string(), skill.active.to_string());
    Ok(FastNode {
        id: skill_node_id(&skill.skill_id),
        node_type: NODE_TYPE_SKILL.to_string(),
        lifecycle: if skill.active { "ACTIVE" } else { "SUSPENDED" }.to_string(),
        properties,
        created_at: skill.base_generation as f64,
    })
}

pub fn node_to_skill(node: &FastNode) -> Result<PromotedSkill, String> {
    let raw = node
        .properties
        .get("bytecode_stream_json")
        .ok_or_else(|| format!("skill_node {:?} missing bytecode_stream_json", node.id))?;
    let mut skill: PromotedSkill = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    if node.lifecycle == "SUSPENDED" || node.lifecycle == "RETIRED" {
        skill.active = false;
    }
    Ok(skill)
}

/// Encode a [`ClaimEntry`] as a homoiconic `FastNode`.
pub fn claim_to_node(claim: &ClaimEntry) -> Result<FastNode, String> {
    let payload = serde_json::to_string(claim).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("claim_id".to_string(), claim.claim_id.clone());
    properties.insert("subject".to_string(), claim.subject.clone());
    properties.insert("predicate".to_string(), claim.predicate.clone());
    properties.insert("object".to_string(), claim.object.clone());
    properties.insert("negated".to_string(), claim.negated.to_string());
    properties.insert("claim_json".to_string(), payload);
    Ok(FastNode {
        id: claim_node_id(&claim.claim_id),
        node_type: NODE_TYPE_CLAIM.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: claim.epistemic_confidence,
    })
}

pub fn node_to_claim(node: &FastNode) -> Result<ClaimEntry, String> {
    let raw = node
        .properties
        .get("claim_json")
        .ok_or_else(|| format!("claim_node {:?} missing claim_json", node.id))?;
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

/// Encode a [`TrackedObject`] as a homoiconic `FastNode`.
pub fn tracked_object_to_node(obj: &TrackedObject) -> Result<FastNode, String> {
    let payload = serde_json::to_string(obj).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("object_id".to_string(), obj.object_id.clone());
    properties.insert("occluded".to_string(), obj.occluded.to_string());
    properties.insert(
        "last_seen_frame".to_string(),
        obj.last_seen_frame.to_string(),
    );
    properties.insert("track_json".to_string(), payload);
    Ok(FastNode {
        id: tracked_object_node_id(&obj.object_id),
        node_type: NODE_TYPE_TRACKED_OBJECT.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: obj.last_seen_frame as f64,
    })
}

pub fn node_to_tracked_object(node: &FastNode) -> Result<TrackedObject, String> {
    let raw = node
        .properties
        .get("track_json")
        .ok_or_else(|| format!("tracked_object {:?} missing track_json", node.id))?;
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

/// Encode an object kind's learned affordances as a homoiconic `FastNode`.
pub fn affordance_to_node(
    object_kind: &str,
    actions: &BTreeSet<String>,
) -> Result<FastNode, String> {
    let payload = serde_json::to_string(actions).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("object_kind".to_string(), object_kind.to_string());
    properties.insert("actions_json".to_string(), payload);
    Ok(FastNode {
        id: affordance_node_id(object_kind),
        node_type: NODE_TYPE_AFFORDANCE.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 0.0,
    })
}

/// Encode a [`CausalLaw`] as a homoiconic `FastNode`.
pub fn causal_law_to_node(law: &CausalLaw) -> Result<FastNode, String> {
    let payload = serde_json::to_string(law).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("law_id".to_string(), law.law_id.clone());
    properties.insert("law_json".to_string(), payload);
    Ok(FastNode {
        id: causal_law_node_id(&law.law_id),
        node_type: NODE_TYPE_CAUSAL_LAW.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: law.observations as f64,
    })
}

/// Encode a scoped [`PreferenceEntry`] as a homoiconic `value_node`.
pub fn preference_to_node(entry: &PreferenceEntry) -> Result<FastNode, String> {
    let payload = serde_json::to_string(entry).map_err(|e| e.to_string())?;
    let mut properties = HashMap::new();
    properties.insert("pref_key".to_string(), entry.key.clone());
    properties.insert("pref_value".to_string(), entry.value.clone());
    properties.insert("pref_json".to_string(), payload);
    Ok(FastNode {
        id: preference_node_id(&entry.key),
        node_type: NODE_TYPE_PREFERENCE.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: entry.revision as f64,
    })
}

/// Decode a [`PreferenceEntry`] verifying it belongs to the expected `Partition`.
pub fn node_to_preference(
    node: &FastNode,
    expected_partition: &Partition,
) -> Result<PreferenceEntry, String> {
    let raw = node
        .properties
        .get("pref_json")
        .ok_or_else(|| format!("value_node {:?} missing pref_json", node.id))?;
    let entry: PreferenceEntry = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    if &entry.partition != expected_partition {
        return Err("preference node partition mismatch".to_string());
    }
    Ok(entry)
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

/// Hydrate a [`ReasoningEngine`] directly from graph `claim_node`s.
pub fn hydrate_reasoning_engine_from_graph(
    graph: &GraphState,
) -> Result<ReasoningEngine, KernelError> {
    let mut re = ReasoningEngine::new();
    for node in graph.nodes_of_type(NODE_TYPE_CLAIM) {
        let claim = node_to_claim(node).map_err(KernelError::Codec)?;
        re.add_claim(claim);
    }
    Ok(re)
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
        let Some(kind) = node.properties.get("object_kind") else {
            return Err(KernelError::Codec(format!(
                "affordance_node {:?} missing object_kind",
                node.id
            )));
        };
        let Some(raw) = node.properties.get("actions_json") else {
            return Err(KernelError::Codec(format!(
                "affordance_node {:?} missing actions_json",
                node.id
            )));
        };
        let actions: BTreeSet<String> =
            serde_json::from_str(raw).map_err(|e| KernelError::Codec(e.to_string()))?;
        for act in actions {
            wm.register_affordance(kind, &act);
        }
    }
    for node in graph.nodes_of_type(NODE_TYPE_CAUSAL_LAW) {
        let Some(raw) = node.properties.get("law_json") else {
            return Err(KernelError::Codec(format!(
                "causal_law {:?} missing law_json",
                node.id
            )));
        };
        let law: CausalLaw =
            serde_json::from_str(raw).map_err(|e| KernelError::Codec(e.to_string()))?;
        wm.insert_law(law);
    }
    Ok(wm)
}

pub fn hydrate_world_model(view: &ReadView) -> Result<WorldModel, KernelError> {
    let snap = view.snapshot()?;
    hydrate_world_model_from_graph(&snap)
}
