//! Phases 2–6 / Section 3 production-path multimodal evidence fusion & continuous learning.
//!
//! Guarantees:
//! - **Phase 2 (True Evidence Fusion):** `score_concept_hypotheses` independently evaluates
//!   every active concept across ALL available & admitted modalities with equal default
//!   weights (zero fixed visual precedence!). Unavailable modalities are neutral (absent
//!   from denominator, never negative). Ambiguous or heavily contradicted inputs yield
//!   competing `ConceptHypothesis` records and provisional concept formation.
//! - **Phase 3 (Continuous Learning):** Bounded multi-prototype visual/audio exemplars
//!   (`MAX_VISUAL_PROTOTYPES = 6`, `MAX_AUDIO_PROTOTYPES = 6`), per-modality counters,
//!   calibrated evidence confidence (`independent_sources`, modality diversity, prediction
//!   accuracy, contradiction penalty), reversible merge/split, controlled forgetting, and
//!   strict self-output non-reinforcement (`allowed_use == "self_output"` rejected).
//! - **Phase 4–5 (Universal Ingress & In-Tx Authority):** Sensor sequences (`sensors`),
//!   authoritative `allowed_use` gate, rejection of batches with zero valid admitted
//!   observations, empty-attachment rejection, full-metadata replay digests, and optional
//!   in-transaction `pre_commit_guard` revalidating live grant/epoch/policy right inside
//!   the M1 publication lock.
//! - **Phase 6 (Developmental Language):** Unsupervised acoustic segment codes, grapheme
//!   bigram discovery, contextual pronunciations (`HAS_PRONUNCIATION`), unseen symbols,
//!   and separation of transcription, spoken concept ID, and environmental sound matching.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::lower_to_meaning_ir;
use hbllm_hcir_graph::{FastEdge, GraphState};
use hbllm_hcir_kernel::{KernelError, ReadView, WorkspaceRuntime};
use hbllm_perception_rs::ffi::NativePerceptionCore;
use serde::{Deserialize, Serialize};

use crate::mind_graph::{
    co_occurs_edge, compute_calibrated_confidence, concept_node_id, concept_to_node,
    forget_concept_in_graph, form_node_id, form_to_node, lookup_concepts_for_audio,
    lookup_concepts_for_form, lookup_concepts_for_sensor, lookup_concepts_for_unnamed_audio,
    lookup_concepts_for_visual, lookup_forms_for_concept, merge_concepts_in_graph, named_by_edge,
    node_to_concept, node_to_form, normalize_sensor_unit_value, observation_to_node,
    observed_as_edge, resolve_active_concept_id, split_concept_in_graph, supersede_named_by_edge,
    traverse_dependent_skills, unmerge_concept_in_graph, ConceptRecord, FormRecord,
    MultimodalObservationRecord, EDGE_TYPE_HAS_PRONUNCIATION, EDGE_TYPE_NAMED_BY,
    MAX_AUDIO_PROTOTYPES, MAX_VISUAL_PROTOTYPES, MIND_SCHEMA_VERSION, NODE_TYPE_CONCEPT,
    NODE_TYPE_FORM, VALIDITY_ACTIVE,
};
use crate::modalities::SensorSample;

/// Atomic deduplication ledger stored alongside the graph inside `WorkspaceRuntime`.
pub const MULTIMODAL_DEDUP_EXT_KEY: &str = "hcir.mm.seen_events.v1";
pub const MM_OBS_SCHEMA_VERSION: &str = "hcir.mm.obs.v1";

/// Modality weights — defaults are strictly equal (`1.0`) so NO modality has fixed precedence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModalityWeights {
    pub visual: f64,
    pub audio: f64,
    pub sensor: f64,
    pub text: f64,
}

impl Default for ModalityWeights {
    fn default() -> Self {
        Self {
            visual: 1.0,
            audio: 1.0,
            sensor: 1.0,
            text: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalLearnerConfig {
    pub visual_match_cosine: f32,
    pub visual_contradict_cosine: f32,
    pub audio_max_dtw: f32,
    pub audio_contradict_dtw: f32,
    pub sync_window_ms: i64,
    pub weights: ModalityWeights,
    pub fusion_admit_threshold: f64,
    pub ambiguity_margin: f64,
    /// Optional registered alias -> physical source identity map (`A4 #5`).
    pub source_aliases: BTreeMap<String, String>,
    /// Policy version stamped onto immutable `SeenEventV3` decision receipts (`A3`).
    pub policy_version: String,
}

impl Default for MultimodalLearnerConfig {
    fn default() -> Self {
        Self {
            visual_match_cosine: 0.92,
            visual_contradict_cosine: 0.72,
            audio_max_dtw: 0.28,
            audio_contradict_dtw: 0.42,
            sync_window_ms: 1_500,
            weights: ModalityWeights::default(),
            fusion_admit_threshold: 0.55,
            ambiguity_margin: 0.08,
            source_aliases: BTreeMap::new(),
            policy_version: "mm-v1".to_string(),
        }
    }
}

fn canonical_source<'a>(aliases: &'a BTreeMap<String, String>, raw: &'a str) -> &'a str {
    aliases.get(raw).map(String::as_str).unwrap_or(raw)
}

/// Authoritative permitted-use check (`Phase 3 #26`, `Phase 4 #30`).
/// Self-generated outputs, fictional/non-executable/tainted payloads MUST NOT reinforce beliefs.
pub fn is_permitted_for_learning(allowed_use: &str, provenance: &str) -> bool {
    if matches!(
        allowed_use,
        "self_output" | "non_executable" | "fictional" | "tainted" | "diagnostic_only"
    ) {
        return false;
    }
    if provenance.starts_with("self:") || provenance == "model_output" {
        return false;
    }
    matches!(
        allowed_use,
        "learning" | "observation" | "naming" | "live_verification"
    )
}

/// Raw image buffer stimulus — carries NO label, class ID, or filename.
#[derive(Clone, Debug, PartialEq)]
pub struct RawVisionStimulus {
    pub obs_id: String,
    pub source_id: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Raw PCM16 WAV waveform stimulus — carries NO transcript text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawAudioStimulus {
    pub obs_id: String,
    pub source_id: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub wav_bytes: Vec<u8>,
}

/// Sensor reading paired with its explicit clock domain (distinct from spatial `reference_frame`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawSensorStimulus {
    pub sample: SensorSample,
    pub clock_domain: String,
}

/// Text/written span stimulus carrying script/language hint without hidden concept labels.
#[derive(Clone, Debug, PartialEq)]
pub struct RawTextStimulus {
    pub obs_id: String,
    pub source_id: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub text: String,
    pub language_tag: String,
    pub context_key: Option<String>,
}

/// Versioned nonempty observation batch supporting sound-first, sensor-first, text-first,
/// vision-first, sensor sequences (`sensors`), or synchronized multimodal acquisition (`Phase 4`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalBatch {
    pub event_id: String,
    pub schema_version: String,
    pub vision: Option<RawVisionStimulus>,
    pub audio: Option<RawAudioStimulus>,
    pub sensor: Option<RawSensorStimulus>,
    pub sensors: Vec<RawSensorStimulus>,
    pub text: Option<RawTextStimulus>,
    pub provenance: String,
    pub allowed_use: String,
}

impl Default for MultimodalBatch {
    fn default() -> Self {
        Self {
            event_id: String::new(),
            schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
            vision: None,
            audio: None,
            sensor: None,
            sensors: Vec::new(),
            text: None,
            provenance: "sensor_stream".to_string(),
            allowed_use: "learning".to_string(),
        }
    }
}

/// Legacy vision-anchored unlabeled episode wrapper (delegates to `observe_batch`).
#[derive(Clone, Debug, PartialEq)]
pub struct RawUnlabeledEpisode {
    pub event_id: String,
    pub vision: RawVisionStimulus,
    pub audio: Option<RawAudioStimulus>,
    pub sensor: Option<SensorSample>,
}

/// Delayed naming event attaching arbitrary written and/or spoken forms to a viewed entity.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayedNamingEvent {
    pub event_id: String,
    pub vision: RawVisionStimulus,
    pub written_form: Option<String>,
    pub spoken_wav: Option<RawAudioStimulus>,
    pub language_tag: String,
    pub context_key: Option<String>,
    pub provenance: String,
}

/// Explainable competing concept hypothesis emitted by evidence fusion (`Phase 2 #11/#15`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptHypothesis {
    pub concept_id: String,
    pub total_score: f64,
    pub modality_scores: BTreeMap<String, f64>,
    pub contradictions: Vec<String>,
    pub temporal_factor: f64,
    pub context_factor: f64,
    pub source_diversity_factor: f64,
    pub explanation: String,
}

/// Full outcome of `observe_batch_fused`, exposing competing hypotheses & provisional status.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FusionOutcome {
    pub concept_id: String,
    pub replayed: bool,
    pub provisional: bool,
    pub ambiguous: bool,
    pub competing_hypotheses: Vec<ConceptHypothesis>,
    pub explanation: String,
}

/// Evidence-linked prediction or explicit abstention returned by multimodal queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundedPrediction {
    pub query_id: String,
    pub modality: String,
    pub concept_id: Option<String>,
    pub names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_form: Option<String>,
    pub confidence: f64,
    pub ambiguous_candidates: Vec<String>,
    pub evidence_obs_ids: Vec<String>,
    pub abstained: bool,
    pub reason: String,
}

pub const MAX_MM_SEEN_EVENTS: usize = 4_096;
pub const MAX_MM_EVICTED_DIGESTS: usize = 16_384;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SeenEventV3 {
    op_kind: String,
    schema_version: String,
    policy_version: String,
    decision_rev: u64,
    #[serde(default)]
    recorded_seq: u64,
    payload_digest: String,
    result_concept_id: String,
    provisional: bool,
    ambiguous: bool,
    competing_hypotheses: Vec<ConceptHypothesis>,
    explanation: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SeenEventV2 {
    op_kind: String,
    schema_version: String,
    payload_digest: String,
    result_concept_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum SeenEntry {
    V3(SeenEventV3),
    V2(SeenEventV2),
    Legacy(String),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SeenEventsLedger {
    events: BTreeMap<String, SeenEntry>,
    #[serde(default)]
    next_seq: u64,
    #[serde(default)]
    evicted_event_digests: BTreeSet<String>,
    #[serde(default)]
    replay_requires_reconciliation: bool,
}

fn mm_event_digest(event_id: &str) -> String {
    blake3::hash(event_id.as_bytes()).to_hex()[..16].to_string()
}

fn record_seen_entry(ledger: &mut SeenEventsLedger, event_id: String, mut entry: SeenEventV3) {
    if ledger.events.len() >= MAX_MM_SEEN_EVENTS && !ledger.events.contains_key(&event_id) {
        if let Some((evict_id, _)) = ledger
            .events
            .iter()
            .map(|(k, v)| {
                let seq = match v {
                    SeenEntry::V3(r) => r.recorded_seq,
                    SeenEntry::V2(_) | SeenEntry::Legacy(_) => 0,
                };
                (k.clone(), seq)
            })
            .min_by(|(ka, sa), (kb, sb)| sa.cmp(sb).then_with(|| ka.cmp(kb)))
        {
            ledger.events.remove(&evict_id);
            if ledger.evicted_event_digests.len() >= MAX_MM_EVICTED_DIGESTS {
                ledger.replay_requires_reconciliation = true;
            } else {
                ledger
                    .evicted_event_digests
                    .insert(mm_event_digest(&evict_id));
            }
        }
    }
    ledger.next_seq = ledger.next_seq.saturating_add(1);
    entry.recorded_seq = ledger.next_seq;
    ledger.events.insert(event_id, SeenEntry::V3(entry));
}

fn check_replay_entry_outcome(
    ledger: &SeenEventsLedger,
    graph: &GraphState,
    event_id: &str,
    op_kind: &str,
    payload_digest: &str,
) -> Result<Option<FusionOutcome>, KernelError> {
    let Some(entry) = ledger.events.get(event_id) else {
        if ledger.replay_requires_reconciliation
            || ledger
                .evicted_event_digests
                .contains(&mm_event_digest(event_id))
        {
            return Err(KernelError::Codec(format!(
                "idempotency_evicted_requires_reconciliation: event_id {event_id:?} fell outside bounded seen_events window"
            )));
        }
        return Ok(None);
    };
    match entry {
        SeenEntry::V3(rec) => {
            if rec.op_kind != op_kind || rec.payload_digest != payload_digest {
                return Err(KernelError::Codec(format!(
                    "idempotency_conflict: event_id {event_id:?} reused with different op_kind or payload_digest"
                )));
            }
            // A1/A3: never leak forgotten/erased concept details through exact replay.
            let Some(canon_cid) = resolve_active_concept_id(graph, &rec.result_concept_id) else {
                return Err(KernelError::Codec(format!(
                    "replay_target_inactive: concept {} for event_id {event_id:?} is inactive or forgotten",
                    rec.result_concept_id
                )));
            };
            Ok(Some(FusionOutcome {
                concept_id: canon_cid,
                replayed: true,
                provisional: rec.provisional,
                ambiguous: rec.ambiguous,
                competing_hypotheses: rec.competing_hypotheses.clone(),
                explanation: rec.explanation.clone(),
            }))
        }
        SeenEntry::V2(rec) => {
            if rec.op_kind != op_kind || rec.payload_digest != payload_digest {
                return Err(KernelError::Codec(format!(
                    "idempotency_conflict: event_id {event_id:?} reused with different op_kind or payload_digest"
                )));
            }
            let Some(canon_cid) = resolve_active_concept_id(graph, &rec.result_concept_id) else {
                return Err(KernelError::Codec(format!(
                    "replay_target_inactive: concept {} for event_id {event_id:?} is inactive or forgotten",
                    rec.result_concept_id
                )));
            };
            // Honestly disclose missing historical fields rather than fabricating confident false/false.
            Ok(Some(FusionOutcome {
                concept_id: canon_cid,
                replayed: true,
                provisional: false,
                ambiguous: false,
                competing_hypotheses: Vec::new(),
                explanation: "legacy_v2_replay_unknown_decision_fields".to_string(),
            }))
        }
        SeenEntry::Legacy(_) => Err(KernelError::Codec(format!(
            "legacy_event_migration_conflict: event_id {event_id:?} predates payload_digest tracking"
        ))),
    }
}

fn check_replay_entry(
    ledger: &SeenEventsLedger,
    graph: &GraphState,
    event_id: &str,
    op_kind: &str,
    payload_digest: &str,
) -> Result<Option<String>, KernelError> {
    Ok(
        check_replay_entry_outcome(ledger, graph, event_id, op_kind, payload_digest)?
            .map(|o| o.concept_id),
    )
}

fn check_unique_obs_id(
    graph: &GraphState,
    obs_id: &str,
    modality: &str,
    source_id: &str,
    payload_digest: &str,
) -> Result<(), KernelError> {
    let nid = crate::mind_graph::observation_node_id(obs_id);
    if let Some(existing) = graph.get_node(&nid) {
        let same_digest = existing
            .properties
            .get("payload_digest")
            .map(String::as_str)
            == Some(payload_digest);
        let same_mod = existing.properties.get("modality").map(String::as_str) == Some(modality);
        let same_src = existing.properties.get("source_id").map(String::as_str) == Some(source_id);
        if !(same_digest && same_mod && same_src) {
            return Err(KernelError::Codec(format!(
                "obs_id_conflict: observation {obs_id:?} already exists with different content/modality/source"
            )));
        }
    }
    Ok(())
}

/// Deterministic, order-invariant largest synchronized cluster selector (`A3`).
/// Never lets a stale first camera frame or invalid sensor exclude a valid synchronized cluster.
fn select_largest_sync_cluster<'a>(
    candidates: &[(&'a str, i64, &'a str)],
    sync_window_ms: i64,
) -> Option<(i64, &'a str, &'a str)> {
    if candidates.is_empty() {
        return None;
    }
    let mut best: Option<(usize, i64, &'a str, &'a str)> = None;
    for &(aid, at, aclk) in candidates {
        let count = candidates
            .iter()
            .filter(|&&(_, bt, bclk)| {
                within_sync_window(at, aclk, bt, bclk, sync_window_ms).is_some()
            })
            .count();
        let better = match best {
            None => true,
            Some((bc, bt, bclk, bid)) => {
                (count > bc) || (count == bc && (at, aclk, aid) < (bt, bclk, bid))
            }
        };
        if better {
            best = Some((count, at, aclk, aid));
        }
    }
    best.map(|(_, t, clk, id)| (t, clk, id))
}

fn parse_seen_ledger(prev: Option<&str>) -> Result<SeenEventsLedger, KernelError> {
    match prev {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| KernelError::Codec(format!("corrupt mm seen ledger: {e}"))),
        None => Ok(SeenEventsLedger::default()),
    }
}

fn within_sync_window(
    t_anchor: i64,
    c_anchor: &str,
    t_other: i64,
    c_other: &str,
    win: i64,
) -> Option<i64> {
    if c_anchor != c_other {
        return None;
    }
    let dt = t_other.checked_sub(t_anchor)?;
    let abs_dt = dt.checked_abs()?;
    if abs_dt <= win {
        Some(dt)
    } else {
        None
    }
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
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

fn blend_and_normalize(proto: &[f32], sample: &[f32], prior_count: u64) -> Vec<f32> {
    let w = prior_count.max(1) as f32;
    let mut out: Vec<f32> = proto
        .iter()
        .zip(sample.iter())
        .map(|(p, s)| (p * w + s) / (w + 1.0))
        .collect();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 && norm.is_finite() {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

fn evidence_for_concept(graph: &GraphState, concept_id: &str) -> Vec<String> {
    let cid = concept_node_id(concept_id);
    let mut ids: Vec<String> = graph
        .edges
        .values()
        .filter(|e| e.edge_type == "OBSERVED_AS")
        .filter(|e| {
            e.properties
                .get("validity_state")
                .map(String::as_str)
                .unwrap_or(VALIDITY_ACTIVE)
                == VALIDITY_ACTIVE
        })
        .filter(|e| e.targets.first().map(String::as_str) == Some(cid.as_str()))
        .filter_map(|e| e.sources.first().cloned())
        .collect();
    ids.sort();
    ids
}

fn active_text_names(graph: &GraphState, concept_id: &str) -> Vec<String> {
    lookup_forms_for_concept(graph, concept_id)
        .into_iter()
        .filter(|f| f.modality == "text")
        .map(|f| f.surface)
        .collect()
}

fn mean_mfcc(mfccs: &[Vec<f32>]) -> Vec<f32> {
    let mean_len = mfccs.first().map(|v| v.len()).unwrap_or(0);
    let mut mean_vec = vec![0.0f32; mean_len];
    if !mfccs.is_empty() && mean_len > 0 {
        for f in mfccs {
            for (acc, x) in mean_vec.iter_mut().zip(f.iter()) {
                *acc += *x;
            }
        }
        let inv = 1.0 / mfccs.len() as f32;
        for acc in &mut mean_vec {
            *acc *= inv;
        }
    }
    mean_vec
}

fn canonical_batch_digest(
    batch: &MultimodalBatch,
    vis_digest: Option<(&RawVisionStimulus, &str)>,
    aud_digest: Option<(&RawAudioStimulus, &str)>,
) -> String {
    let sensors_val: Vec<serde_json::Value> = batch
        .sensors
        .iter()
        .map(|s| serde_json::json!({"sample": s.sample, "clk": s.clock_domain}))
        .collect();
    let val = serde_json::json!({
        "op_kind": "observe_batch",
        "schema_version": batch.schema_version,
        "vision": vis_digest.map(|(v, d)| serde_json::json!({
            "obs_id": v.obs_id, "source_id": v.source_id, "t": v.acquisition_ms,
            "clk": v.clock_domain, "w": v.width, "h": v.height, "digest": d,
        })),
        "audio": aud_digest.map(|(a, d)| serde_json::json!({
            "obs_id": a.obs_id, "source_id": a.source_id, "t": a.acquisition_ms,
            "clk": a.clock_domain, "digest": d,
        })),
        "sensor": batch.sensor.as_ref().map(|s| serde_json::json!({
            "sample": s.sample, "clk": s.clock_domain,
        })),
        "sensors": sensors_val,
        "text": batch.text.as_ref().map(|t| serde_json::json!({
            "obs_id": t.obs_id, "source_id": t.source_id, "t": t.acquisition_ms,
            "clk": t.clock_domain, "text": t.text, "lang": t.language_tag, "ctx": t.context_key,
        })),
        "provenance": batch.provenance,
        "allowed_use": batch.allowed_use,
    });
    blake3::hash(&serde_json::to_vec(&val).unwrap_or_default())
        .to_hex()
        .to_string()
}

struct AdmittedEvidence<'a> {
    visual: Option<(&'a [f32], i64, &'a str)>,
    audio: Option<(&'a [Vec<f32>], i64, &'a str)>,
    sensors: Vec<(&'a SensorSample, i64)>,
    text: Option<(&'a RawTextStimulus, i64)>,
}

/// Phase 2 true modality-neutral evidence fusion: evaluates EVERY active concept
/// against EVERY available & admitted modality (no fixed visual precedence!).
/// Unavailable modalities are omitted from denominator (never negative evidence).
fn score_concept_hypotheses(
    graph: &GraphState,
    ev: &AdmittedEvidence<'_>,
    cfg: &MultimodalLearnerConfig,
) -> Result<Vec<ConceptHypothesis>, String> {
    let core = NativePerceptionCore;
    let mut hypotheses = Vec::new();
    let sync_denom = cfg.sync_window_ms.max(1) as f64;

    for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let concept = node_to_concept(node)?;
        let cid = concept_node_id(&concept.concept_id);
        let mut modality_scores: BTreeMap<String, f64> = BTreeMap::new();
        let mut contradictions: Vec<String> = Vec::new();
        let mut weighted_sum = 0.0f64;
        let mut weight_total = 0.0f64;
        let mut temporal_sum = 0.0f64;
        let mut temporal_cnt = 0usize;
        let mut context_factor = 1.0f64;

        // 1. Visual modality (max across bounded multi-prototypes)
        if let Some((vdesc, dt, _src)) = ev.visual {
            let v_protos = if concept.visual_prototypes.is_empty() {
                std::slice::from_ref(&concept.visual_prototype)
            } else {
                concept.visual_prototypes.as_slice()
            };
            let best_sim = v_protos
                .iter()
                .filter(|p| !p.is_empty())
                .map(|p| cosine_f32(vdesc, p))
                .fold(f32::NEG_INFINITY, f32::max);
            if best_sim.is_finite() {
                let t_fac = (1.0 - 0.15 * (dt.abs() as f64 / sync_denom)).clamp(0.5, 1.0);
                temporal_sum += t_fac;
                temporal_cnt += 1;
                let w = cfg.weights.visual;
                let score = if best_sim >= cfg.visual_match_cosine {
                    let span = (1.0 - cfg.visual_match_cosine).max(1e-4);
                    (0.60 + 0.40 * ((best_sim - cfg.visual_match_cosine) / span)).clamp(0.0, 1.0)
                        as f64
                } else {
                    if best_sim < cfg.visual_contradict_cosine {
                        contradictions.push(format!("visual_mismatch(cos={best_sim:.3})"));
                    }
                    (best_sim.max(0.0) * 0.45) as f64
                };
                modality_scores.insert("visual".to_string(), score);
                weighted_sum += w * score * t_fac;
                weight_total += w;
            }
        }

        // 2. Audio modality (min DTW across bounded multi-prototypes)
        if let Some((frames, dt, _src)) = ev.audio {
            let a_protos = if concept.audio_prototypes.is_empty() {
                if concept.audio_prototype.is_empty() {
                    &[]
                } else {
                    std::slice::from_ref(&concept.audio_prototype)
                }
            } else {
                concept.audio_prototypes.as_slice()
            };
            let mut best_dist: Option<f32> = None;
            for ap in a_protos {
                if ap.is_empty() {
                    continue;
                }
                let d = core.speech_dtw_distance(frames, ap, 0.35)?;
                if best_dist.is_none_or(|cur| d < cur) {
                    best_dist = Some(d);
                }
            }
            if let Some(dist) = best_dist {
                let t_fac = (1.0 - 0.15 * (dt.abs() as f64 / sync_denom)).clamp(0.5, 1.0);
                temporal_sum += t_fac;
                temporal_cnt += 1;
                let w = cfg.weights.audio;
                let score = if dist <= cfg.audio_max_dtw {
                    (0.65 + 0.35 * (1.0 - (dist / cfg.audio_max_dtw.max(1e-4)))).clamp(0.0, 1.0)
                        as f64
                } else {
                    if dist > cfg.audio_contradict_dtw {
                        contradictions.push(format!("audio_mismatch(dtw={dist:.3})"));
                    }
                    (1.0 - dist.min(1.0)) as f64 * 0.40
                };
                modality_scores.insert("audio".to_string(), score);
                weighted_sum += w * score * t_fac;
                weight_total += w;
            }
        }

        // 3. Sensor modality (calibrated SI-normalized match across admitted samples)
        if !ev.sensors.is_empty() {
            if let (Some(cu), Some(cm)) = (concept.sensor_unit.as_deref(), concept.sensor_mean) {
                let c_unc = concept.sensor_uncertainty.unwrap_or(0.0);
                let (ck, c_si, c_si_unc) = normalize_sensor_unit_value(cu, cm, c_unc);
                let mut best_s_score: Option<(f64, f64)> = None;
                for (sample, dt) in &ev.sensors {
                    let Some(val) = sample.value else {
                        continue;
                    };
                    let (sk, s_si, s_si_unc) =
                        normalize_sensor_unit_value(&sample.unit, val, sample.uncertainty);
                    if ck != sk || (ck == "custom" && cu != sample.unit) {
                        continue;
                    }
                    let band = s_si_unc.hypot(c_si_unc).max(1e-9);
                    let z = (s_si - c_si).abs() / band;
                    let s_score = if z <= 2.5 {
                        (1.0 / (1.0 + z * 0.25)).clamp(0.55, 1.0)
                    } else {
                        if z > 4.5 {
                            contradictions.push(format!("sensor_mismatch(z={z:.2})"));
                        }
                        (1.0 / (1.0 + z)).clamp(0.0, 0.40)
                    };
                    let t_fac = (1.0 - 0.15 * (dt.abs() as f64 / sync_denom)).clamp(0.5, 1.0);
                    if best_s_score.is_none_or(|(cur, _)| s_score > cur) {
                        best_s_score = Some((s_score, t_fac));
                    }
                }
                if let Some((score, t_fac)) = best_s_score {
                    temporal_sum += t_fac;
                    temporal_cnt += 1;
                    let w = cfg.weights.sensor;
                    modality_scores.insert("sensor".to_string(), score);
                    weighted_sum += w * score * t_fac;
                    weight_total += w;
                }
            }
        }

        // 4. Text / contextual modality
        if let Some((txt, dt)) = ev.text {
            let matches = lookup_concepts_for_form(graph, &txt.text, txt.context_key.as_deref());
            let any_form = lookup_concepts_for_form(graph, &txt.text, None);
            let t_fac = (1.0 - 0.10 * (dt.abs() as f64 / sync_denom)).clamp(0.6, 1.0);
            let w = cfg.weights.text;
            if let Some((_, conf, _)) = matches.iter().find(|(c, _, _)| c == &cid) {
                let score = (0.70 + 0.30 * conf).clamp(0.0, 1.0);
                if let Some(ref ctx) = txt.context_key {
                    if concept.context_tags.contains(ctx) {
                        context_factor = 1.08;
                    }
                }
                temporal_sum += t_fac;
                temporal_cnt += 1;
                modality_scores.insert("text".to_string(), score);
                weighted_sum += w * score * t_fac;
                weight_total += w;
            } else if any_form.iter().any(|(c, _, _)| c == &cid) && txt.context_key.is_some() {
                // Same spelling, conflicting context tag -> reduce score!
                context_factor = 0.78;
                contradictions.push("context_mismatch".to_string());
                modality_scores.insert("text".to_string(), 0.25);
                weighted_sum += w * 0.25 * t_fac;
                weight_total += w;
            }
        }

        if weight_total <= 0.0 {
            continue;
        }
        let base_score = weighted_sum / weight_total;
        let contra_pen = 0.22 * contradictions.len() as f64;
        let acc_factor = if concept.prediction_total > 0 {
            0.90 + 0.15
                * ((concept.prediction_hits as f64 + 1.0) / (concept.prediction_total as f64 + 2.0))
        } else {
            1.0
        };
        let src_div = 1.0 + 0.03 * (concept.independent_sources.len().min(5) as f64);
        let total_score =
            ((base_score * context_factor * acc_factor * src_div) - contra_pen).clamp(0.0, 1.0);
        let temporal_factor = if temporal_cnt > 0 {
            temporal_sum / temporal_cnt as f64
        } else {
            1.0
        };
        let explanation = format!(
            "modalities={modality_scores:?} contra={} base={base_score:.3} ctx={context_factor:.2} total={total_score:.3}",
            contradictions.len()
        );
        hypotheses.push(ConceptHypothesis {
            concept_id: cid,
            total_score,
            modality_scores,
            contradictions,
            temporal_factor,
            context_factor,
            source_diversity_factor: src_div,
            explanation,
        });
    }

    hypotheses.sort_by(|a, b| {
        b.total_score
            .total_cmp(&a.total_score)
            .then_with(|| a.concept_id.cmp(&b.concept_id))
    });
    Ok(hypotheses)
}

fn update_concept_with_admitted(
    concept: &mut ConceptRecord,
    ev: &AdmittedEvidence<'_>,
    source_aliases: &BTreeMap<String, String>,
    has_contradiction: bool,
    timestamp_ms: i64,
    ambiguous: bool,
) {
    if let Some((vdesc, _, src)) = ev.visual {
        concept.independent_sources.insert(src.to_string());
        if concept.visual_prototypes.is_empty() {
            if !concept.visual_prototype.is_empty() {
                concept
                    .visual_prototypes
                    .push(concept.visual_prototype.clone());
            } else {
                concept.visual_prototype = vdesc.to_vec();
                concept.visual_prototypes.push(vdesc.to_vec());
            }
        }
        // Bounded adaptive multi-prototype visual update (preserves viewpoints/lighting!).
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, p) in concept.visual_prototypes.iter().enumerate() {
            let s = cosine_f32(vdesc, p);
            if s > best_sim {
                best_sim = s;
                best_idx = idx;
            }
        }
        if best_sim < 0.985 && concept.visual_prototypes.len() < MAX_VISUAL_PROTOTYPES {
            concept.visual_prototypes.push(vdesc.to_vec());
        } else if !concept.visual_prototypes.is_empty() {
            let blended = blend_and_normalize(
                &concept.visual_prototypes[best_idx],
                vdesc,
                concept.visual_count,
            );
            concept.visual_prototypes[best_idx] = blended.clone();
            if best_idx == 0 {
                concept.visual_prototype = blended;
            }
        }
        concept.visual_count = concept.visual_count.saturating_add(1);
    }

    if let Some((frames, _, src)) = ev.audio {
        concept.independent_sources.insert(src.to_string());
        if concept.audio_prototypes.is_empty() && !concept.audio_prototype.is_empty() {
            concept
                .audio_prototypes
                .push(concept.audio_prototype.clone());
        }
        let core = NativePerceptionCore;
        let min_d = concept
            .audio_prototypes
            .iter()
            .filter_map(|ap| core.speech_dtw_distance(frames, ap, 0.35).ok())
            .fold(f32::INFINITY, f32::min);
        if concept.audio_prototypes.is_empty() {
            concept.audio_prototype = frames.to_vec();
            concept.audio_prototypes.push(frames.to_vec());
        } else if min_d > 0.025 && concept.audio_prototypes.len() < MAX_AUDIO_PROTOTYPES {
            // Preserve speaker/pronunciation/environmental variation (`Phase 3 #18-#20`)!
            concept.audio_prototypes.push(frames.to_vec());
        }
        concept.audio_count = concept.audio_count.saturating_add(1);
    }

    for (s, _) in &ev.sensors {
        let Some(val) = s.value else {
            continue;
        };
        if !val.is_finite() || !s.uncertainty.is_finite() || s.uncertainty < 0.0 {
            continue;
        }
        concept
            .independent_sources
            .insert(canonical_source(source_aliases, &s.sensor_id).to_string());
        match (&concept.sensor_unit, concept.sensor_mean) {
            (Some(cu), Some(cm)) => {
                let (ck, c_si, c_si_u) =
                    normalize_sensor_unit_value(cu, cm, concept.sensor_uncertainty.unwrap_or(0.0));
                let (sk, s_si, s_si_u) = normalize_sensor_unit_value(&s.unit, val, s.uncertainty);
                if ck == sk && (ck != "custom" || cu == &s.unit) {
                    let n = concept.sensor_count.max(1) as f64;
                    let next_si = (c_si * n + s_si) / (n + 1.0);
                    let next_val = match cu.as_str() {
                        "C" => next_si - 273.15,
                        "F" => (next_si - 273.15) * (9.0 / 5.0) + 32.0,
                        "cm" => next_si * 100.0,
                        "mm" => next_si * 1_000.0,
                        "kPa" => next_si * 0.001,
                        _ => next_si,
                    };
                    // Standard error of the mean for independent samples (decreases as 1/sqrt(N); B2 #5).
                    let next_unc_si = (c_si_u * n).hypot(s_si_u) / (n + 1.0);
                    let next_unc = match cu.as_str() {
                        "F" => next_unc_si * (9.0 / 5.0),
                        "cm" => next_unc_si * 100.0,
                        "mm" => next_unc_si * 1_000.0,
                        "kPa" => next_unc_si * 0.001,
                        _ => next_unc_si,
                    };
                    concept.sensor_mean = Some(next_val);
                    concept.sensor_uncertainty = Some(next_unc);
                    concept.sensor_count = concept.sensor_count.saturating_add(1);
                }
            }
            (None, None) => {
                concept.sensor_unit = Some(s.unit.clone());
                concept.sensor_mean = Some(val);
                concept.sensor_uncertainty = Some(s.uncertainty);
                concept.sensor_count = 1;
            }
            _ => {}
        }
    }

    if let Some((t, _)) = ev.text {
        concept
            .independent_sources
            .insert(canonical_source(source_aliases, &t.source_id).to_string());
        if let Some(ref ctx) = t.context_key {
            concept.context_tags.insert(ctx.clone());
        }
    }

    if has_contradiction {
        concept.contradiction_count = concept.contradiction_count.saturating_add(1);
    }
    concept.provisional = ambiguous;
    concept.member_count = concept.member_count.saturating_add(1);
    concept.confidence = compute_calibrated_confidence(concept);
    concept.last_observed_ms = timestamp_ms;
}

/// Top-level attachment metadata hashed into replay identity (`Phase 4 #33`).
#[derive(Clone, Debug, PartialEq)]
pub struct AttachmentMeta<'a> {
    pub source_id: &'a str,
    pub clock_domain: &'a str,
    pub acquisition_ms: i64,
    pub allowed_use: &'a str,
}

impl<'a> Default for AttachmentMeta<'a> {
    fn default() -> Self {
        Self {
            source_id: "default",
            clock_domain: "mono",
            acquisition_ms: 0,
            allowed_use: "naming",
        }
    }
}

/// Stateless production multimodal learner operating exclusively through `WorkspaceRuntime`.
pub struct MultimodalCycleLearner;

impl MultimodalCycleLearner {
    /// Read-only hypothesis inspection across all active concepts using the exact same
    /// modality-neutral fusion scorer (`Phase 2 #11/#15`, `Phase 4 #35`).
    pub fn inspect_hypotheses(
        view: &ReadView,
        batch: &MultimodalBatch,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<Vec<ConceptHypothesis>, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let core = NativePerceptionCore;
        let vis_extracted = match batch.vision {
            Some(ref v) => Some((
                v,
                core.visual_descriptor_from_rgba(&v.rgba, v.width, v.height)?,
            )),
            None => None,
        };
        let aud_extracted = match batch.audio {
            Some(ref a) => {
                let frames = core.speech_frames_from_wav_robust(&a.wav_bytes, true)?;
                if frames.is_empty() {
                    return Err("empty speech frames extracted from WAV".to_string());
                }
                let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
                Some((a, mfccs))
            }
            None => None,
        };
        let mut all_sensors: Vec<&RawSensorStimulus> = Vec::new();
        if let Some(ref s) = batch.sensor {
            all_sensors.push(s);
        }
        for s in &batch.sensors {
            all_sensors.push(s);
        }
        if vis_extracted.is_none()
            && aud_extracted.is_none()
            && all_sensors.is_empty()
            && batch.text.is_none()
        {
            return Err("empty query batch".to_string());
        }
        let mut valid_cands: Vec<(&str, i64, &str)> = Vec::new();
        if let Some((v, _)) = &vis_extracted {
            valid_cands.push((v.obs_id.as_str(), v.acquisition_ms, v.clock_domain.as_str()));
        }
        if let Some((a, _)) = &aud_extracted {
            valid_cands.push((a.obs_id.as_str(), a.acquisition_ms, a.clock_domain.as_str()));
        }
        for s in &all_sensors {
            if let Some(val) = s.sample.value {
                if val.is_finite()
                    && s.sample.uncertainty.is_finite()
                    && s.sample.uncertainty >= 0.0
                {
                    valid_cands.push((
                        s.sample.sample_id.as_str(),
                        s.sample.timestamp_ms,
                        s.clock_domain.as_str(),
                    ));
                }
            }
        }
        if let Some(ref t) = batch.text {
            valid_cands.push((t.obs_id.as_str(), t.acquisition_ms, t.clock_domain.as_str()));
        }
        let Some((anchor_ms, anchor_clk, _)) =
            select_largest_sync_cluster(&valid_cands, cfg.sync_window_ms)
        else {
            return Err("no admitted query observations".to_string());
        };
        let vis_admitted = vis_extracted.as_ref().and_then(|(v, desc)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                v.acquisition_ms,
                &v.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| {
                (
                    desc.as_slice(),
                    dt,
                    canonical_source(&cfg.source_aliases, &v.source_id),
                )
            })
        });
        let aud_admitted = aud_extracted.as_ref().and_then(|(a, mfccs)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                a.acquisition_ms,
                &a.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| {
                (
                    mfccs.as_slice(),
                    dt,
                    canonical_source(&cfg.source_aliases, &a.source_id),
                )
            })
        });
        let mut sensors_admitted: Vec<(&SensorSample, i64)> = Vec::new();
        for s in &all_sensors {
            let Some(val) = s.sample.value else {
                continue;
            };
            if !val.is_finite() || !s.sample.uncertainty.is_finite() || s.sample.uncertainty < 0.0 {
                continue;
            }
            if let Some(dt) = within_sync_window(
                anchor_ms,
                anchor_clk,
                s.sample.timestamp_ms,
                &s.clock_domain,
                cfg.sync_window_ms,
            ) {
                sensors_admitted.push((&s.sample, dt));
            }
        }
        let text_admitted = batch.text.as_ref().and_then(|t| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                t.acquisition_ms,
                &t.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| (t, dt))
        });
        if vis_admitted.is_none()
            && aud_admitted.is_none()
            && sensors_admitted.is_empty()
            && text_admitted.is_none()
        {
            return Err("no admitted query observations".to_string());
        }
        let ev = AdmittedEvidence {
            visual: vis_admitted,
            audio: aud_admitted,
            sensors: sensors_admitted,
            text: text_admitted,
        };
        score_concept_hypotheses(&graph, &ev, cfg)
    }

    /// Observe any nonempty batch through true modality-neutral evidence fusion (`Phases 2–5`).
    pub fn observe_batch_fused(
        runtime: &mut WorkspaceRuntime,
        batch: &MultimodalBatch,
        cfg: &MultimodalLearnerConfig,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
    ) -> Result<FusionOutcome, String> {
        if batch.event_id.trim().is_empty() {
            return Err("batch event_id must be non-empty".to_string());
        }
        if batch.schema_version != MM_OBS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported multimodal schema_version {:?}",
                batch.schema_version
            ));
        }
        if !is_permitted_for_learning(&batch.allowed_use, &batch.provenance) {
            return Err(format!(
                "policy_denied: allowed_use={:?} provenance={:?} cannot reinforce beliefs",
                batch.allowed_use, batch.provenance
            ));
        }
        if batch.vision.is_none()
            && batch.audio.is_none()
            && batch.sensor.is_none()
            && batch.sensors.is_empty()
            && batch.text.is_none()
        {
            return Err("empty multimodal batch rejected".to_string());
        }

        let core = NativePerceptionCore;
        let vis_extracted = match batch.vision {
            Some(ref v) => {
                let desc = core.visual_descriptor_from_rgba(&v.rgba, v.width, v.height)?;
                let dig = blake3::hash(&v.rgba).to_hex().to_string();
                Some((v, desc, dig))
            }
            None => None,
        };
        let aud_extracted = match batch.audio {
            Some(ref a) => {
                let frames = core.speech_frames_from_wav_robust(&a.wav_bytes, true)?;
                if frames.is_empty() {
                    return Err("empty speech frames extracted from WAV".to_string());
                }
                let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
                let dig = blake3::hash(&a.wav_bytes).to_hex().to_string();
                Some((a, mfccs, dig))
            }
            None => None,
        };

        let mut all_sensors: Vec<&RawSensorStimulus> = Vec::new();
        if let Some(ref s) = batch.sensor {
            all_sensors.push(s);
        }
        for s in &batch.sensors {
            all_sensors.push(s);
        }

        let batch_digest = canonical_batch_digest(
            batch,
            vis_extracted.as_ref().map(|(v, _, d)| (*v, d.as_str())),
            aud_extracted.as_ref().map(|(a, _, d)| (*a, d.as_str())),
        );

        let mut valid_cands: Vec<(&str, i64, &str)> = Vec::new();
        if let Some((v, _, _)) = &vis_extracted {
            valid_cands.push((v.obs_id.as_str(), v.acquisition_ms, v.clock_domain.as_str()));
        }
        if let Some((a, _, _)) = &aud_extracted {
            valid_cands.push((a.obs_id.as_str(), a.acquisition_ms, a.clock_domain.as_str()));
        }
        for s in &all_sensors {
            if let Some(val) = s.sample.value {
                if val.is_finite()
                    && s.sample.uncertainty.is_finite()
                    && s.sample.uncertainty >= 0.0
                {
                    valid_cands.push((
                        s.sample.sample_id.as_str(),
                        s.sample.timestamp_ms,
                        s.clock_domain.as_str(),
                    ));
                }
            }
        }
        if let Some(ref t) = batch.text {
            valid_cands.push((t.obs_id.as_str(), t.acquisition_ms, t.clock_domain.as_str()));
        }
        let Some((anchor_ms, anchor_clk, anchor_obs_id)) =
            select_largest_sync_cluster(&valid_cands, cfg.sync_window_ms)
        else {
            return Err("no_admitted_observations: all observations missing, invalid, or outside sync window".to_string());
        };

        let vis_admitted = vis_extracted.as_ref().and_then(|(v, desc, _)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                v.acquisition_ms,
                &v.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| {
                (
                    desc.as_slice(),
                    dt,
                    canonical_source(&cfg.source_aliases, &v.source_id),
                )
            })
        });
        let aud_admitted = aud_extracted.as_ref().and_then(|(a, mfccs, _)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                a.acquisition_ms,
                &a.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| {
                (
                    mfccs.as_slice(),
                    dt,
                    canonical_source(&cfg.source_aliases, &a.source_id),
                )
            })
        });
        let mut sensors_admitted: Vec<(&SensorSample, i64)> = Vec::new();
        for s in &all_sensors {
            let Some(val) = s.sample.value else {
                continue;
            };
            if !val.is_finite() || !s.sample.uncertainty.is_finite() || s.sample.uncertainty < 0.0 {
                continue;
            }
            if let Some(dt) = within_sync_window(
                anchor_ms,
                anchor_clk,
                s.sample.timestamp_ms,
                &s.clock_domain,
                cfg.sync_window_ms,
            ) {
                sensors_admitted.push((&s.sample, dt));
            }
        }
        let text_admitted = batch.text.as_ref().and_then(|t| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                t.acquisition_ms,
                &t.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| (t, dt))
        });

        // Phase 4 #31: reject batches with ZERO valid admitted observations (e.g. missing/NaN sensor-only!).
        if vis_admitted.is_none()
            && aud_admitted.is_none()
            && sensors_admitted.is_empty()
            && text_admitted.is_none()
        {
            return Err("no_admitted_observations: all observations missing, invalid, or outside sync window".to_string());
        }

        let ev = AdmittedEvidence {
            visual: vis_admitted,
            audio: aud_admitted,
            sensors: sensors_admitted.clone(),
            text: text_admitted,
        };

        runtime
            .transact_graph_and_extension_or_noop(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    // Phase 5 #37: revalidate live grant/permission inside the M1 commit lock!
                    if let Some(guard) = pre_commit_guard {
                        guard()?;
                    }
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(replayed_outcome) = check_replay_entry_outcome(
                        &ledger,
                        graph,
                        &batch.event_id,
                        "observe_batch",
                        &batch_digest,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            replayed_outcome,
                        )));
                    }

                    let hyps =
                        score_concept_hypotheses(graph, &ev, cfg).map_err(KernelError::Codec)?;
                    let top = hyps.first();
                    let second = hyps.get(1);
                    let clear_winner = top.is_some_and(|t| {
                        t.total_score >= cfg.fusion_admit_threshold
                            && second.is_none_or(|s| {
                                t.total_score - s.total_score >= cfg.ambiguity_margin
                            })
                    });
                    let ambiguous = top.is_some_and(|t| {
                        t.total_score >= cfg.fusion_admit_threshold
                            && second.is_some_and(|s| {
                                t.total_score - s.total_score < cfg.ambiguity_margin
                            })
                    });

                    let (concept, sim, explanation, provisional) = if clear_winner {
                        let win = top.expect("checked");
                        let existing_node = graph
                            .get_node(&win.concept_id)
                            .ok_or(KernelError::Conflict)?;
                        let mut rec = node_to_concept(existing_node).map_err(KernelError::Codec)?;
                        update_concept_with_admitted(
                            &mut rec,
                            &ev,
                            &cfg.source_aliases,
                            !win.contradictions.is_empty(),
                            anchor_ms,
                            false,
                        );
                        (rec, win.total_score, win.explanation.clone(), false)
                    } else {
                        let origin_hash =
                            blake3::hash(format!("concept-origin:{rev}:{batch_digest}").as_bytes())
                                .to_hex()
                                .to_string();
                        let mut rec = ConceptRecord {
                            concept_id: format!("c_{}", &origin_hash[..12]),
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
                            context_tags: BTreeSet::new(),
                            independent_sources: BTreeSet::new(),
                            contradiction_count: 0,
                            prediction_hits: 0,
                            prediction_total: 0,
                            provisional: ambiguous,
                            merged_into: None,
                            split_from: None,
                            created_ms: anchor_ms,
                            last_observed_ms: anchor_ms,
                        };
                        update_concept_with_admitted(
                            &mut rec,
                            &ev,
                            &cfg.source_aliases,
                            false,
                            anchor_ms,
                            ambiguous,
                        );
                        let why = if ambiguous {
                            "provisional_concept_created_due_to_ambiguous_competing_hypotheses"
                        } else {
                            "new_concept_created_no_hypothesis_above_fusion_threshold"
                        };
                        (rec, 1.0, why.to_string(), ambiguous)
                    };

                    let mut next = graph
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);

                    if let Some((v, ref desc, ref dig)) = vis_extracted {
                        let csrc = canonical_source(&cfg.source_aliases, &v.source_id);
                        check_unique_obs_id(&next, &v.obs_id, "visual", csrc, dig)?;
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: v.obs_id.clone(),
                            source_id: csrc.to_string(),
                            modality: "visual".to_string(),
                            acquisition_ms: v.acquisition_ms,
                            clock_domain: v.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: batch.allowed_use.clone(),
                            vector: desc.clone(),
                            reference_frame: None,
                            calibration_rev: None,
                            audio_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt, _)) = vis_admitted {
                            next = next.with_edge_added(observed_as_edge(
                                &v.obs_id,
                                &concept.concept_id,
                                sim,
                                rev,
                            ));
                            if v.obs_id != anchor_obs_id {
                                next = next.with_edge_added(co_occurs_edge(
                                    anchor_obs_id,
                                    &v.obs_id,
                                    dt,
                                    rev,
                                ));
                            }
                        }
                    }

                    if let Some((a, ref mfccs, ref dig)) = aud_extracted {
                        let csrc = canonical_source(&cfg.source_aliases, &a.source_id);
                        check_unique_obs_id(&next, &a.obs_id, "audio", csrc, dig)?;
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: a.obs_id.clone(),
                            source_id: csrc.to_string(),
                            modality: "audio".to_string(),
                            acquisition_ms: a.acquisition_ms,
                            clock_domain: a.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: batch.allowed_use.clone(),
                            vector: mean_mfcc(mfccs),
                            reference_frame: None,
                            calibration_rev: None,
                            audio_frames: mfccs.clone(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt, _)) = aud_admitted {
                            next = next.with_edge_added(observed_as_edge(
                                &a.obs_id,
                                &concept.concept_id,
                                1.0,
                                rev,
                            ));
                            if a.obs_id != anchor_obs_id {
                                next = next.with_edge_added(co_occurs_edge(
                                    anchor_obs_id,
                                    &a.obs_id,
                                    dt,
                                    rev,
                                ));
                            }
                        }
                    }

                    for s in &all_sensors {
                        let csrc = canonical_source(&cfg.source_aliases, &s.sample.sensor_id);
                        let s_digest = blake3::hash(
                            serde_json::to_vec(&s.sample).unwrap_or_default().as_slice(),
                        )
                        .to_hex()
                        .to_string();
                        check_unique_obs_id(&next, &s.sample.sample_id, "sensor", csrc, &s_digest)?;
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: s.sample.sample_id.clone(),
                            source_id: csrc.to_string(),
                            modality: "sensor".to_string(),
                            acquisition_ms: s.sample.timestamp_ms,
                            clock_domain: s.clock_domain.clone(),
                            unit: Some(s.sample.unit.clone()),
                            uncertainty: Some(s.sample.uncertainty),
                            sensor_value: s.sample.value,
                            payload_digest: s_digest,
                            allowed_use: batch.allowed_use.clone(),
                            vector: Vec::new(),
                            reference_frame: Some(s.sample.reference_frame.clone()),
                            calibration_rev: Some(s.sample.calibration_rev),
                            audio_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt)) = sensors_admitted
                            .iter()
                            .find(|(adm, _)| adm.sample_id == s.sample.sample_id)
                        {
                            next = next.with_edge_added(observed_as_edge(
                                &s.sample.sample_id,
                                &concept.concept_id,
                                1.0,
                                rev,
                            ));
                            if s.sample.sample_id != anchor_obs_id {
                                next = next.with_edge_added(co_occurs_edge(
                                    anchor_obs_id,
                                    &s.sample.sample_id,
                                    *dt,
                                    rev,
                                ));
                            }
                        }
                    }

                    if let Some(ref t) = batch.text {
                        let csrc = canonical_source(&cfg.source_aliases, &t.source_id);
                        let t_digest = blake3::hash(t.text.as_bytes()).to_hex().to_string();
                        check_unique_obs_id(&next, &t.obs_id, "text", csrc, &t_digest)?;
                        let obs_node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: t.obs_id.clone(),
                            source_id: csrc.to_string(),
                            modality: "text".to_string(),
                            acquisition_ms: t.acquisition_ms,
                            clock_domain: t.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: t_digest,
                            allowed_use: batch.allowed_use.clone(),
                            vector: Vec::new(),
                            reference_frame: None,
                            calibration_rev: None,
                            audio_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(obs_node);
                        if let Some((_, dt)) = text_admitted {
                            let ir = lower_to_meaning_ir(&t.text, Some(&t.language_tag));
                            let script = ir
                                .tokens
                                .first()
                                .map(|tok| format!("{:?}", tok.script))
                                .unwrap_or_else(|| "Unknown".to_string());
                            let fid = form_node_id("text", &t.text);
                            let fnode = form_to_node(&FormRecord {
                                form_id: fid.clone(),
                                modality: "text".to_string(),
                                surface: t.text.clone(),
                                language_tag: t.language_tag.clone(),
                                script_tag: script,
                                mfcc_frames: Vec::new(),
                            })
                            .map_err(KernelError::Codec)?;
                            next = next
                                .with_node_added(fnode)
                                .with_edge_added(observed_as_edge(
                                    &t.obs_id,
                                    &concept.concept_id,
                                    1.0,
                                    rev,
                                ))
                                .with_edge_added(named_by_edge(
                                    &concept.concept_id,
                                    &fid,
                                    t.context_key.as_deref(),
                                    concept.confidence,
                                    &batch.provenance,
                                    rev,
                                ));
                            if t.obs_id != anchor_obs_id {
                                next = next.with_edge_added(co_occurs_edge(
                                    anchor_obs_id,
                                    &t.obs_id,
                                    dt,
                                    rev,
                                ));
                            }
                        }
                    }

                    let cid = concept_node_id(&concept.concept_id);
                    let top_hyps: Vec<ConceptHypothesis> = hyps.into_iter().take(5).collect();
                    record_seen_entry(
                        &mut ledger,
                        batch.event_id.clone(),
                        SeenEventV3 {
                            op_kind: "observe_batch".to_string(),
                            schema_version: batch.schema_version.clone(),
                            policy_version: cfg.policy_version.clone(),
                            decision_rev: rev,
                            recorded_seq: 0,
                            payload_digest: batch_digest,
                            result_concept_id: cid.clone(),
                            provisional,
                            ambiguous,
                            competing_hypotheses: top_hyps.clone(),
                            explanation: explanation.clone(),
                        },
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        FusionOutcome {
                            concept_id: cid,
                            replayed: false,
                            provisional,
                            ambiguous,
                            competing_hypotheses: top_hyps,
                            explanation,
                        },
                    )))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Observe any nonempty batch returning `(concept_id, replayed)`.
    pub fn observe_batch(
        runtime: &mut WorkspaceRuntime,
        batch: &MultimodalBatch,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<(String, bool), String> {
        let out = Self::observe_batch_fused(runtime, batch, cfg, None)?;
        Ok((out.concept_id, out.replayed))
    }

    /// Attach delayed forms/views directly to an existing concept with optional in-tx commit guard.
    /// Rejects empty attachment events (`Phase 4 #34`) and hashes ALL metadata (`#33`).
    #[allow(clippy::too_many_arguments)]
    pub fn attach_to_concept_guarded(
        runtime: &mut WorkspaceRuntime,
        event_id: &str,
        concept_id: &str,
        vision: Option<&RawVisionStimulus>,
        written_form: Option<&str>,
        spoken_wav: Option<&RawAudioStimulus>,
        language_tag: &str,
        context_key: Option<&str>,
        provenance: &str,
        meta: &AttachmentMeta<'_>,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
    ) -> Result<(String, bool), String> {
        if event_id.trim().is_empty() {
            return Err("event_id must be non-empty".to_string());
        }
        if vision.is_none() && written_form.is_none() && spoken_wav.is_none() {
            return Err("empty attachment event rejected".to_string());
        }
        if !is_permitted_for_learning(meta.allowed_use, provenance) {
            return Err(format!(
                "policy_denied: allowed_use={:?} provenance={provenance:?} cannot reinforce concept attachment",
                meta.allowed_use
            ));
        }
        let core = NativePerceptionCore;
        let vis_ex = match vision {
            Some(v) => {
                let d = core.visual_descriptor_from_rgba(&v.rgba, v.width, v.height)?;
                let h = blake3::hash(&v.rgba).to_hex().to_string();
                Some((v, d, h))
            }
            None => None,
        };
        let spk_ex = match spoken_wav {
            Some(a) => {
                let frames = core.speech_frames_from_wav_robust(&a.wav_bytes, true)?;
                if frames.is_empty() {
                    return Err("empty speech frames".to_string());
                }
                let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
                let h = blake3::hash(&a.wav_bytes).to_hex().to_string();
                Some((a, mfccs, h))
            }
            None => None,
        };
        let payload_digest = blake3::hash(
            &serde_json::to_vec(&serde_json::json!({
                "op_kind": "attach_to_concept",
                "concept_id": concept_node_id(concept_id),
                "vis": vis_ex.as_ref().map(|(v, _, h)| serde_json::json!({
                    "obs_id": v.obs_id, "src": v.source_id, "t": v.acquisition_ms,
                    "clk": v.clock_domain, "w": v.width, "h": v.height, "digest": h,
                })),
                "written": written_form,
                "spoken": spk_ex.as_ref().map(|(a, _, h)| serde_json::json!({
                    "obs_id": a.obs_id, "src": a.source_id, "t": a.acquisition_ms,
                    "clk": a.clock_domain, "digest": h,
                })),
                "lang": language_tag,
                "ctx": context_key,
                "prov": provenance,
                "source_id": meta.source_id,
                "clock_domain": meta.clock_domain,
                "acquisition_ms": meta.acquisition_ms,
                "allowed_use": meta.allowed_use,
            }))
            .unwrap_or_default(),
        )
        .to_hex()
        .to_string();

        let cid_norm = concept_node_id(concept_id);
        let eid_s = event_id.to_string();
        let lang_s = language_tag.to_string();
        let ctx_s = context_key.map(str::to_string);
        let prov_s = provenance.to_string();
        let w_s = written_form.map(str::to_string);

        runtime
            .transact_graph_and_extension_or_noop(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    if let Some(guard) = pre_commit_guard {
                        guard()?;
                    }
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(prev) = check_replay_entry(
                        &ledger,
                        graph,
                        &eid_s,
                        "attach_to_concept",
                        &payload_digest,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (prev, true),
                        )));
                    }
                    let cnode = graph.get_node(&cid_norm).ok_or_else(|| {
                        KernelError::Codec(format!("concept {cid_norm} not found"))
                    })?;
                    if cnode.lifecycle != VALIDITY_ACTIVE {
                        return Err(KernelError::Codec(format!(
                            "concept_inactive: cannot attach to {cid_norm} with lifecycle={}",
                            cnode.lifecycle
                        )));
                    }
                    let mut concept = node_to_concept(cnode).map_err(KernelError::Codec)?;
                    let mut next = graph.clone();

                    if let Some((v, ref desc, ref dig)) = vis_ex {
                        check_unique_obs_id(&next, &v.obs_id, "visual", &v.source_id, dig)?;
                        concept.independent_sources.insert(v.source_id.clone());
                        if concept.visual_prototypes.len() < MAX_VISUAL_PROTOTYPES {
                            concept.visual_prototypes.push(desc.clone());
                        }
                        if concept.visual_prototype.is_empty() {
                            concept.visual_prototype = desc.clone();
                        }
                        concept.visual_count = concept.visual_count.saturating_add(1);
                        let onode = observation_to_node(&MultimodalObservationRecord {
                            obs_id: v.obs_id.clone(),
                            source_id: v.source_id.clone(),
                            modality: "visual".to_string(),
                            acquisition_ms: v.acquisition_ms,
                            clock_domain: v.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: meta.allowed_use.to_string(),
                            vector: desc.clone(),
                            reference_frame: None,
                            calibration_rev: None,
                            audio_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next
                            .with_node_added(onode)
                            .with_edge_added(observed_as_edge(&v.obs_id, &cid_norm, 1.0, rev));
                    }
                    if let Some(ref wf) = w_s {
                        let ir = lower_to_meaning_ir(wf, Some(&lang_s));
                        let script = ir
                            .tokens
                            .first()
                            .map(|t| format!("{:?}", t.script))
                            .unwrap_or_else(|| "Unknown".to_string());
                        let fid = form_node_id("text", wf);
                        let fnode = form_to_node(&FormRecord {
                            form_id: fid.clone(),
                            modality: "text".to_string(),
                            surface: wf.clone(),
                            language_tag: lang_s.clone(),
                            script_tag: script,
                            mfcc_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(fnode).with_edge_added(named_by_edge(
                            &cid_norm,
                            &fid,
                            ctx_s.as_deref(),
                            concept.confidence,
                            &prov_s,
                            rev,
                        ));
                        if let Some(ref ctx) = ctx_s {
                            concept.context_tags.insert(ctx.clone());
                        }
                    }
                    if let Some((a, ref mfccs, ref dig)) = spk_ex {
                        check_unique_obs_id(&next, &a.obs_id, "audio", &a.source_id, dig)?;
                        concept.independent_sources.insert(a.source_id.clone());
                        if concept.audio_prototypes.len() < MAX_AUDIO_PROTOTYPES {
                            concept.audio_prototypes.push(mfccs.clone());
                        }
                        if concept.audio_prototype.is_empty() {
                            concept.audio_prototype = mfccs.clone();
                        }
                        concept.audio_count = concept.audio_count.saturating_add(1);
                        let fid = form_node_id("speech", dig);
                        let surface_label = w_s
                            .clone()
                            .unwrap_or_else(|| format!("acoustic:{}", &dig[..12]));
                        let fnode = form_to_node(&FormRecord {
                            form_id: fid.clone(),
                            modality: "speech".to_string(),
                            surface: surface_label,
                            language_tag: lang_s.clone(),
                            script_tag: "Acoustic".to_string(),
                            mfcc_frames: mfccs.clone(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(fnode).with_edge_added(named_by_edge(
                            &cid_norm,
                            &fid,
                            ctx_s.as_deref(),
                            concept.confidence,
                            &prov_s,
                            rev,
                        ));
                        // Phase 6 #49: co-presented written + spoken forms teach HAS_PRONUNCIATION.
                        if let Some(ref wf) = w_s {
                            let txt_fid = form_node_id("text", wf);
                            let mut pprops = std::collections::HashMap::from([
                                (
                                    "schema_version".to_string(),
                                    MIND_SCHEMA_VERSION.to_string(),
                                ),
                                ("validity_state".to_string(), VALIDITY_ACTIVE.to_string()),
                                ("provenance".to_string(), prov_s.clone()),
                                ("event_id".to_string(), eid_s.clone()),
                            ]);
                            if let Some(ref c) = ctx_s {
                                pprops.insert("context_key".to_string(), c.clone());
                            }
                            next = next.with_edge_added(FastEdge {
                                id: format!("edge:pron:{txt_fid}:{fid}:{rev}"),
                                edge_type: EDGE_TYPE_HAS_PRONUNCIATION.to_string(),
                                sources: vec![txt_fid],
                                targets: vec![fid.clone()],
                                weight: 1.0,
                                properties: pprops,
                                created_at: rev as f64,
                            });
                        }
                        let onode = observation_to_node(&MultimodalObservationRecord {
                            obs_id: a.obs_id.clone(),
                            source_id: a.source_id.clone(),
                            modality: "audio".to_string(),
                            acquisition_ms: a.acquisition_ms,
                            clock_domain: a.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: meta.allowed_use.to_string(),
                            vector: mean_mfcc(mfccs),
                            reference_frame: None,
                            calibration_rev: None,
                            audio_frames: mfccs.clone(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next
                            .with_node_added(onode)
                            .with_edge_added(observed_as_edge(&a.obs_id, &cid_norm, 1.0, rev));
                    }
                    concept.confidence = compute_calibrated_confidence(&concept);
                    next = next
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);
                    record_seen_entry(
                        &mut ledger,
                        eid_s,
                        SeenEventV3 {
                            op_kind: "attach_to_concept".to_string(),
                            schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
                            policy_version: "v1".to_string(),
                            decision_rev: rev,
                            recorded_seq: 0,
                            payload_digest,
                            result_concept_id: cid_norm.clone(),
                            provisional: concept.provisional,
                            ambiguous: false,
                            competing_hypotheses: Vec::new(),
                            explanation: "attached_to_concept".to_string(),
                        },
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        (cid_norm, false),
                    )))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_to_concept(
        runtime: &mut WorkspaceRuntime,
        event_id: &str,
        concept_id: &str,
        vision: Option<&RawVisionStimulus>,
        written_form: Option<&str>,
        spoken_wav: Option<&RawAudioStimulus>,
        language_tag: &str,
        context_key: Option<&str>,
        provenance: &str,
    ) -> Result<(String, bool), String> {
        Self::attach_to_concept_guarded(
            runtime,
            event_id,
            concept_id,
            vision,
            written_form,
            spoken_wav,
            language_tag,
            context_key,
            provenance,
            &AttachmentMeta::default(),
            None,
        )
    }

    /// Associate an additional contextual pronunciation with an existing written form (`Phase 6 #49`).
    #[allow(clippy::too_many_arguments)]
    pub fn attach_pronunciation_variant(
        runtime: &mut WorkspaceRuntime,
        event_id: &str,
        written_surface: &str,
        spoken_wav: &RawAudioStimulus,
        language_tag: &str,
        context_key: Option<&str>,
        provenance: &str,
    ) -> Result<String, String> {
        let frames =
            NativePerceptionCore.speech_frames_from_wav_robust(&spoken_wav.wav_bytes, true)?;
        if frames.is_empty() {
            return Err("empty speech frames".to_string());
        }
        let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
        let adig = blake3::hash(&spoken_wav.wav_bytes).to_hex().to_string();
        let txt_fid = form_node_id("text", written_surface);
        let spk_fid = form_node_id("speech", &adig);
        let wf = written_surface.to_string();
        let lang = language_tag.to_string();
        let ctx = context_key.map(str::to_string);
        let prov = provenance.to_string();
        let eid = event_id.to_string();
        let spk_surface = format!("{wf}@{adig_short}", adig_short = &adig[..8]);
        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, _prev_ext| {
                    let ir = lower_to_meaning_ir(&wf, Some(&lang));
                    let script = ir
                        .tokens
                        .first()
                        .map(|t| format!("{:?}", t.script))
                        .unwrap_or_else(|| "Unknown".to_string());
                    let txt_node = form_to_node(&FormRecord {
                        form_id: txt_fid.clone(),
                        modality: "text".to_string(),
                        surface: wf.clone(),
                        language_tag: lang.clone(),
                        script_tag: script,
                        mfcc_frames: Vec::new(),
                    })
                    .map_err(KernelError::Codec)?;
                    let spk_node = form_to_node(&FormRecord {
                        form_id: spk_fid.clone(),
                        modality: "speech".to_string(),
                        surface: spk_surface,
                        language_tag: lang.clone(),
                        script_tag: "Acoustic".to_string(),
                        mfcc_frames: mfccs,
                    })
                    .map_err(KernelError::Codec)?;
                    let mut props = std::collections::HashMap::from([
                        (
                            "schema_version".to_string(),
                            MIND_SCHEMA_VERSION.to_string(),
                        ),
                        ("validity_state".to_string(), VALIDITY_ACTIVE.to_string()),
                        ("provenance".to_string(), prov),
                        ("event_id".to_string(), eid),
                    ]);
                    if let Some(c) = ctx {
                        props.insert("context_key".to_string(), c);
                    }
                    let edge = FastEdge {
                        id: format!("edge:pron:{txt_fid}:{spk_fid}:{rev}"),
                        edge_type: EDGE_TYPE_HAS_PRONUNCIATION.to_string(),
                        sources: vec![txt_fid.clone()],
                        targets: vec![spk_fid.clone()],
                        weight: 1.0,
                        properties: props,
                        created_at: rev as f64,
                    };
                    *graph = graph
                        .with_node_added(txt_node)
                        .with_node_added(spk_node)
                        .with_edge_added(edge);
                    Ok((None, spk_fid))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    pub fn record_prediction_outcome(
        runtime: &mut WorkspaceRuntime,
        concept_id: &str,
        hit: bool,
    ) -> Result<f64, String> {
        let cid = concept_node_id(concept_id);
        runtime
            .transact_graph_and_extension(MULTIMODAL_DEDUP_EXT_KEY, |graph, _| {
                let node = graph
                    .get_node(&cid)
                    .ok_or_else(|| KernelError::Codec(format!("concept {cid} not found")))?;
                if node.lifecycle != VALIDITY_ACTIVE {
                    return Err(KernelError::Codec(format!(
                        "concept_inactive: cannot record prediction outcome on {cid} with lifecycle={}",
                        node.lifecycle
                    )));
                }
                let mut rec = node_to_concept(node).map_err(KernelError::Codec)?;
                rec.prediction_total = rec.prediction_total.saturating_add(1);
                if hit {
                    rec.prediction_hits = rec.prediction_hits.saturating_add(1);
                } else {
                    rec.contradiction_count = rec.contradiction_count.saturating_add(1);
                }
                rec.confidence = compute_calibrated_confidence(&rec);
                let conf = rec.confidence;
                *graph = graph.with_node_added(concept_to_node(&rec).map_err(KernelError::Codec)?);
                Ok((None, conf))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn record_contradiction(
        runtime: &mut WorkspaceRuntime,
        concept_id: &str,
    ) -> Result<f64, String> {
        Self::record_prediction_outcome(runtime, concept_id, false)
    }

    pub fn merge_concepts(
        runtime: &mut WorkspaceRuntime,
        cid_a: &str,
        cid_b: &str,
        reason: &str,
    ) -> Result<String, String> {
        let a = cid_a.to_string();
        let b = cid_b.to_string();
        let r = reason.to_string();
        runtime
            .transact_graph_and_extension_with_rev(MULTIMODAL_DEDUP_EXT_KEY, |rev, graph, _| {
                let (next, mid) =
                    merge_concepts_in_graph(graph, &a, &b, &r, rev).map_err(KernelError::Codec)?;
                *graph = next;
                Ok((None, mid))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn unmerge_concept(runtime: &mut WorkspaceRuntime, merged_cid: &str) -> Result<(), String> {
        let m = merged_cid.to_string();
        runtime
            .transact_graph_and_extension_with_rev(MULTIMODAL_DEDUP_EXT_KEY, |rev, graph, _| {
                *graph = unmerge_concept_in_graph(graph, &m, rev).map_err(KernelError::Codec)?;
                Ok((None, ()))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn split_concept(
        runtime: &mut WorkspaceRuntime,
        parent_cid: &str,
        obs_ids_for_child: &BTreeSet<String>,
        reason: &str,
    ) -> Result<String, String> {
        let p = parent_cid.to_string();
        let obs = obs_ids_for_child.clone();
        let r = reason.to_string();
        runtime
            .transact_graph_and_extension_with_rev(MULTIMODAL_DEDUP_EXT_KEY, |rev, graph, _| {
                let (next, child) =
                    split_concept_in_graph(graph, &p, &obs, &r, rev).map_err(KernelError::Codec)?;
                *graph = next;
                Ok((None, child))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn forget_concept(
        runtime: &mut WorkspaceRuntime,
        concept_id: &str,
        reason: &str,
    ) -> Result<(), String> {
        let c = concept_id.to_string();
        let r = reason.to_string();
        runtime
            .transact_graph_and_extension_with_rev(MULTIMODAL_DEDUP_EXT_KEY, |rev, graph, _| {
                *graph = forget_concept_in_graph(graph, &c, &r, rev).map_err(KernelError::Codec)?;
                Ok((None, ()))
            })
            .map_err(|e| format!("{e:?}"))
    }

    pub fn observe_unlabeled(
        runtime: &mut WorkspaceRuntime,
        ep: &RawUnlabeledEpisode,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<(String, bool), String> {
        let vis_clk = ep.vision.clock_domain.clone();
        Self::observe_batch(
            runtime,
            &MultimodalBatch {
                event_id: ep.event_id.clone(),
                schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
                vision: Some(ep.vision.clone()),
                audio: ep.audio.clone(),
                sensor: ep.sensor.clone().map(|sample| RawSensorStimulus {
                    sample,
                    clock_domain: vis_clk,
                }),
                sensors: Vec::new(),
                text: None,
                provenance: "unlabeled_episode".to_string(),
                allowed_use: "learning".to_string(),
            },
            cfg,
        )
    }

    pub fn bind_delayed_name(
        runtime: &mut WorkspaceRuntime,
        ev: &DelayedNamingEvent,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<(String, bool), String> {
        if ev.event_id.trim().is_empty() {
            return Err("naming event_id must be non-empty".to_string());
        }
        let core = NativePerceptionCore;
        let visual_desc =
            core.visual_descriptor_from_rgba(&ev.vision.rgba, ev.vision.width, ev.vision.height)?;
        let vis_digest = blake3::hash(&ev.vision.rgba).to_hex().to_string();
        let spoken_extracted = match ev.spoken_wav {
            Some(ref a) => {
                let frames = core.speech_frames_from_wav_robust(&a.wav_bytes, true)?;
                if frames.is_empty() {
                    return Err("empty speech frames in delayed spoken naming WAV".to_string());
                }
                let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
                let adig = blake3::hash(&a.wav_bytes).to_hex().to_string();
                Some((a, mfccs, adig))
            }
            None => None,
        };
        let payload_digest = blake3::hash(
            &serde_json::to_vec(&serde_json::json!({
                "op_kind": "bind_delayed_name",
                "vis": {
                    "obs_id": ev.vision.obs_id, "src": ev.vision.source_id,
                    "t": ev.vision.acquisition_ms, "clk": ev.vision.clock_domain,
                    "w": ev.vision.width, "h": ev.vision.height, "digest": vis_digest,
                },
                "written": ev.written_form,
                "spoken": spoken_extracted.as_ref().map(|(a, _, d)| serde_json::json!({
                    "obs_id": a.obs_id, "src": a.source_id, "t": a.acquisition_ms,
                    "clk": a.clock_domain, "digest": d,
                })),
                "lang": ev.language_tag,
                "ctx": ev.context_key,
                "prov": ev.provenance,
            }))
            .unwrap_or_default(),
        )
        .to_hex()
        .to_string();

        runtime
            .transact_graph_and_extension_or_noop(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(existing_cid) = check_replay_entry(
                        &ledger,
                        graph,
                        &ev.event_id,
                        "bind_delayed_name",
                        &payload_digest,
                    )? {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            (existing_cid, true),
                        )));
                    }

                    // A teacher's spoken *word* (`ev.spoken_wav`) is a linguistic label stored as a
                    // `speech` FormRecord via `NAMED_BY`, NOT an environmental sound of the object
                    // itself (Phase 6 separation). Scoring a spoken word against the object's
                    // environmental `audio_prototype` falsely splits named objects in V02.
                    let ev_admitted = AdmittedEvidence {
                        visual: Some((visual_desc.as_slice(), 0, ev.vision.source_id.as_str())),
                        audio: None,
                        sensors: Vec::new(),
                        text: None,
                    };
                    let hyps = score_concept_hypotheses(graph, &ev_admitted, cfg)
                        .map_err(KernelError::Codec)?;
                    let (mut concept, sim) = match hyps.first() {
                        Some(win) if win.total_score >= cfg.fusion_admit_threshold => {
                            let node = graph
                                .get_node(&win.concept_id)
                                .ok_or(KernelError::Conflict)?;
                            let rec = node_to_concept(node).map_err(KernelError::Codec)?;
                            (rec, win.total_score)
                        }
                        _ => {
                            let origin_hash = blake3::hash(
                                format!("concept-origin:{rev}:{payload_digest}").as_bytes(),
                            )
                            .to_hex()
                            .to_string();
                            (
                                ConceptRecord {
                                    concept_id: format!("c_{}", &origin_hash[..12]),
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
                                    context_tags: BTreeSet::new(),
                                    independent_sources: BTreeSet::new(),
                                    contradiction_count: 0,
                                    prediction_hits: 0,
                                    prediction_total: 0,
                                    provisional: false,
                                    merged_into: None,
                                    split_from: None,
                                    created_ms: ev.vision.acquisition_ms,
                                    last_observed_ms: ev.vision.acquisition_ms,
                                },
                                1.0,
                            )
                        }
                    };
                    update_concept_with_admitted(
                        &mut concept,
                        &ev_admitted,
                        &cfg.source_aliases,
                        false,
                        ev.vision.acquisition_ms,
                        false,
                    );
                    if let Some(ref ctx) = ev.context_key {
                        concept.context_tags.insert(ctx.clone());
                    }

                    let mut next = graph
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);
                    check_unique_obs_id(
                        &next,
                        &ev.vision.obs_id,
                        "visual",
                        &ev.vision.source_id,
                        &vis_digest,
                    )?;
                    let obs_node = observation_to_node(&MultimodalObservationRecord {
                        obs_id: ev.vision.obs_id.clone(),
                        source_id: ev.vision.source_id.clone(),
                        modality: "visual".to_string(),
                        acquisition_ms: ev.vision.acquisition_ms,
                        clock_domain: ev.vision.clock_domain.clone(),
                        unit: None,
                        uncertainty: None,
                        sensor_value: None,
                        payload_digest: vis_digest.clone(),
                        allowed_use: "naming".to_string(),
                        vector: visual_desc.clone(),
                        reference_frame: None,
                        calibration_rev: None,
                        audio_frames: Vec::new(),
                    })
                    .map_err(KernelError::Codec)?;
                    next = next
                        .with_node_added(obs_node)
                        .with_edge_added(observed_as_edge(
                            &ev.vision.obs_id,
                            &concept.concept_id,
                            sim,
                            rev,
                        ));

                    if let Some(ref wform) = ev.written_form {
                        let ir = lower_to_meaning_ir(wform, Some(&ev.language_tag));
                        let script = ir
                            .tokens
                            .first()
                            .map(|t| format!("{:?}", t.script))
                            .unwrap_or_else(|| "Unknown".to_string());
                        let fid = form_node_id("text", wform);
                        let fnode = form_to_node(&FormRecord {
                            form_id: fid.clone(),
                            modality: "text".to_string(),
                            surface: wform.clone(),
                            language_tag: ev.language_tag.clone(),
                            script_tag: script,
                            mfcc_frames: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(fnode).with_edge_added(named_by_edge(
                            &concept.concept_id,
                            &fid,
                            ev.context_key.as_deref(),
                            concept.confidence,
                            &ev.provenance,
                            rev,
                        ));
                    }

                    if let Some((_, ref mfccs, ref adig)) = spoken_extracted {
                        let fid = form_node_id("speech", adig);
                        let spk_surface = ev
                            .written_form
                            .clone()
                            .unwrap_or_else(|| format!("acoustic:{}", &adig[..12]));
                        let fnode = form_to_node(&FormRecord {
                            form_id: fid.clone(),
                            modality: "speech".to_string(),
                            surface: spk_surface,
                            language_tag: ev.language_tag.clone(),
                            script_tag: "Acoustic".to_string(),
                            mfcc_frames: mfccs.clone(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(fnode).with_edge_added(named_by_edge(
                            &concept.concept_id,
                            &fid,
                            ev.context_key.as_deref(),
                            concept.confidence,
                            &ev.provenance,
                            rev,
                        ));
                    }

                    let cid = concept_node_id(&concept.concept_id);
                    record_seen_entry(
                        &mut ledger,
                        ev.event_id.clone(),
                        SeenEventV3 {
                            op_kind: "bind_delayed_name".to_string(),
                            schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
                            policy_version: cfg.policy_version.clone(),
                            decision_rev: rev,
                            recorded_seq: 0,
                            payload_digest,
                            result_concept_id: cid.clone(),
                            provisional: concept.provisional,
                            ambiguous: false,
                            competing_hypotheses: Vec::new(),
                            explanation: "delayed_name_bound".to_string(),
                        },
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        (cid, false),
                    )))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    pub fn query_visual(
        view: &ReadView,
        query_id: &str,
        rgba: &[u8],
        width: u32,
        height: u32,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<GroundedPrediction, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let desc = NativePerceptionCore.visual_descriptor_from_rgba(rgba, width, height)?;
        let matches = lookup_concepts_for_visual(&graph, &desc, cfg.visual_match_cosine);
        let Some((cid, sim)) = matches.first() else {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "visual".to_string(),
                concept_id: None,
                names: Vec::new(),
                matched_form: None,
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no visual prototype above cosine threshold".to_string(),
            });
        };
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "visual".to_string(),
            concept_id: Some(cid.clone()),
            names: active_text_names(&graph, cid),
            matched_form: None,
            confidence: f64::from(*sim),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids: evidence_for_concept(&graph, cid),
            abstained: false,
            reason: "matched stored visual prototype".to_string(),
        })
    }

    pub fn query_unnamed_audio(
        view: &ReadView,
        query_id: &str,
        wav_bytes: &[u8],
        cfg: &MultimodalLearnerConfig,
    ) -> Result<GroundedPrediction, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let frames = NativePerceptionCore.speech_frames_from_wav_robust(wav_bytes, true)?;
        let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
        let matches = lookup_concepts_for_unnamed_audio(&graph, &mfccs, cfg.audio_max_dtw)?;
        let Some((cid, dist)) = matches.first() else {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "audio_unnamed".to_string(),
                concept_id: None,
                names: Vec::new(),
                matched_form: None,
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no unnamed acoustic concept prototype within DTW threshold".to_string(),
            });
        };
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "audio_unnamed".to_string(),
            concept_id: Some(cid.clone()),
            names: active_text_names(&graph, cid),
            matched_form: None,
            confidence: (1.0 - f64::from(*dist)).clamp(0.0, 1.0),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids: evidence_for_concept(&graph, cid),
            abstained: false,
            reason: format!("matched unnamed acoustic concept prototype DTW dist={dist:.4}"),
        })
    }

    pub fn query_audio_only(
        view: &ReadView,
        query_id: &str,
        wav_bytes: &[u8],
        cfg: &MultimodalLearnerConfig,
    ) -> Result<GroundedPrediction, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let core = NativePerceptionCore;
        let frames = core.speech_frames_from_wav_robust(wav_bytes, true)?;
        let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();

        let mut best_form: Option<(String, String, f32)> = None;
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
            let Some(cid) = resolve_active_concept_id(&graph, raw_cid) else {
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
            let dist = core.speech_dtw_distance(&mfccs, &form.mfcc_frames, 0.35)?;
            if dist <= cfg.audio_max_dtw && best_form.as_ref().is_none_or(|(_, _, d)| dist < *d) {
                best_form = Some((cid, form.surface, dist));
            }
        }
        if let Some((cid, matched_surface, dist)) = best_form {
            let matches = lookup_concepts_for_audio(&graph, &mfccs, cfg.audio_max_dtw)?;
            let matched_form = if matched_surface.starts_with("acoustic:") {
                None
            } else {
                Some(matched_surface)
            };
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "audio".to_string(),
                concept_id: Some(cid.clone()),
                names: active_text_names(&graph, &cid),
                matched_form,
                confidence: (1.0 - f64::from(dist)).clamp(0.0, 1.0),
                ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
                evidence_obs_ids: evidence_for_concept(&graph, &cid),
                abstained: false,
                reason: format!("matched spoken form via DTW dist={dist:.4}"),
            });
        }
        Self::query_unnamed_audio(view, query_id, wav_bytes, cfg)
    }

    pub fn query_text_only(
        view: &ReadView,
        query_id: &str,
        surface: &str,
        context_hint: Option<&str>,
    ) -> Result<GroundedPrediction, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let matches = lookup_concepts_for_form(&graph, surface, context_hint);
        if matches.is_empty() {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "text".to_string(),
                concept_id: None,
                names: Vec::new(),
                matched_form: None,
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no active concept bound to surface form".to_string(),
            });
        }
        if matches.len() > 1 && context_hint.is_none() {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "text".to_string(),
                concept_id: None,
                names: vec![surface.to_string()],
                matched_form: Some(surface.to_string()),
                confidence: 0.0,
                ambiguous_candidates: matches.into_iter().map(|(c, _, _)| c).collect(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "ambiguous homonym; context hint required".to_string(),
            });
        }
        let (cid, conf, _) = &matches[0];
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "text".to_string(),
            concept_id: Some(cid.clone()),
            names: active_text_names(&graph, cid),
            matched_form: Some(surface.to_string()),
            confidence: *conf,
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _, _)| c.clone()).collect(),
            evidence_obs_ids: evidence_for_concept(&graph, cid),
            abstained: false,
            reason: "resolved via active NAMED_BY graph edge".to_string(),
        })
    }

    pub fn query_sensor_only(
        view: &ReadView,
        query_id: &str,
        sample: &SensorSample,
    ) -> Result<GroundedPrediction, String> {
        let Some(val) = sample.value else {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "sensor".to_string(),
                concept_id: None,
                names: Vec::new(),
                matched_form: None,
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "incomplete sensor reading (missing value != 0.0)".to_string(),
            });
        };
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let matches = lookup_concepts_for_sensor(&graph, &sample.unit, val, sample.uncertainty);
        let Some((cid, z)) = matches.first() else {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "sensor".to_string(),
                concept_id: None,
                names: Vec::new(),
                matched_form: None,
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no compatible-unit concept within calibrated uncertainty band".to_string(),
            });
        };
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "sensor".to_string(),
            concept_id: Some(cid.clone()),
            names: active_text_names(&graph, cid),
            matched_form: None,
            confidence: (1.0 / (1.0 + *z)).clamp(0.0, 1.0),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids: evidence_for_concept(&graph, cid),
            abstained: false,
            reason: format!("matched compatible unit={} z={z:.3}", sample.unit),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn correct_name_binding(
        runtime: &mut WorkspaceRuntime,
        form_surface: &str,
        old_concept_id: &str,
        new_concept_id: &str,
        context_key: Option<&str>,
        reason: &str,
        provenance: &str,
        dependent_skill_id: Option<&str>,
    ) -> Result<(), String> {
        Self::correct_name_binding_guarded(
            runtime,
            form_surface,
            old_concept_id,
            new_concept_id,
            context_key,
            reason,
            provenance,
            dependent_skill_id,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn correct_name_binding_guarded(
        runtime: &mut WorkspaceRuntime,
        form_surface: &str,
        old_concept_id: &str,
        new_concept_id: &str,
        context_key: Option<&str>,
        reason: &str,
        provenance: &str,
        dependent_skill_id: Option<&str>,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
    ) -> Result<(), String> {
        let form_s = form_surface.to_string();
        let old_cid = concept_node_id(old_concept_id);
        let new_cid = concept_node_id(new_concept_id);
        let ctx = context_key.map(str::to_string);
        let reason_s = reason.to_string();
        let prov_s = provenance.to_string();
        let skill_opt = dependent_skill_id.map(str::to_string);
        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, _prev_ext| {
                    if let Some(guard) = pre_commit_guard {
                        guard()?;
                    }
                    let old_node = graph.get_node(&old_cid).ok_or_else(|| {
                        KernelError::Codec(format!("concept {old_cid} not found"))
                    })?;
                    if old_node.lifecycle != VALIDITY_ACTIVE {
                        return Err(KernelError::Codec(format!(
                            "concept_inactive: cannot correct binding from {old_cid} with lifecycle={}",
                            old_node.lifecycle
                        )));
                    }
                    let new_node = graph.get_node(&new_cid).ok_or_else(|| {
                        KernelError::Codec(format!("concept {new_cid} not found"))
                    })?;
                    if new_node.lifecycle != VALIDITY_ACTIVE {
                        return Err(KernelError::Codec(format!(
                            "concept_inactive: cannot correct binding to {new_cid} with lifecycle={}",
                            new_node.lifecycle
                        )));
                    }
                    let target_form_ids: BTreeSet<String> = graph
                        .nodes_of_type(NODE_TYPE_FORM)
                        .into_iter()
                        .filter(|n| {
                            n.properties.get("modality").map(String::as_str) == Some("text")
                                && n.properties.get("surface").map(String::as_str) == Some(&form_s)
                        })
                        .map(|n| n.id.clone())
                        .collect();
                    let matches: Vec<(String, String)> = graph
                        .edges
                        .values()
                        .filter(|e| {
                            e.edge_type == EDGE_TYPE_NAMED_BY
                                && e.properties.get("validity_state").map(String::as_str)
                                    == Some(VALIDITY_ACTIVE)
                                && e.sources.first().map(String::as_str) == Some(old_cid.as_str())
                                && e.targets
                                    .first()
                                    .is_some_and(|fid| target_form_ids.contains(fid))
                                && e.properties.get("context_key").map(String::as_str)
                                    == ctx.as_deref()
                        })
                        .map(|e| (e.id.clone(), e.targets[0].clone()))
                        .collect();
                    if matches.is_empty() {
                        return Err(KernelError::Codec(format!(
                            "active NAMED_BY edge not found for {form_s:?} -> {old_cid}"
                        )));
                    }
                    if matches.len() > 1 {
                        return Err(KernelError::Codec(format!(
                            "ambiguous correction: {} active NAMED_BY edges match {form_s:?} -> {old_cid}",
                            matches.len()
                        )));
                    }
                    let (old_edge_id, matched_form_id) = matches[0].clone();
                    let mut next = supersede_named_by_edge(
                        graph,
                        &old_edge_id,
                        &new_cid,
                        &matched_form_id,
                        ctx.as_deref(),
                        &reason_s,
                        &prov_s,
                        rev,
                    )
                    .map_err(KernelError::Codec)?;

                    let mut invalidated = BTreeSet::from([old_cid.clone(), old_edge_id]);
                    // Also supersede any linked spoken pronunciation (`HAS_PRONUNCIATION`)
                    // edges belonging to the corrected written form in the same context,
                    // and move their MFCC prototypes from old_cid -> new_cid so audio queries
                    // never resurrect the pre-correction binding!
                    let linked_speech_fids: BTreeSet<String> = next
                        .edges
                        .values()
                        .filter(|e| {
                            e.edge_type == EDGE_TYPE_HAS_PRONUNCIATION
                                && e.properties.get("validity_state").map(String::as_str)
                                    == Some(VALIDITY_ACTIVE)
                                && e.sources.first().map(String::as_str)
                                    == Some(matched_form_id.as_str())
                                && e.properties.get("context_key").map(String::as_str)
                                    == ctx.as_deref()
                        })
                        .filter_map(|e| e.targets.first().cloned())
                        .collect();
                    let speech_named_edges: Vec<(String, String)> = next
                        .edges
                        .values()
                        .filter(|e| {
                            e.edge_type == EDGE_TYPE_NAMED_BY
                                && e.properties.get("validity_state").map(String::as_str)
                                    == Some(VALIDITY_ACTIVE)
                                && e.sources.first().map(String::as_str) == Some(old_cid.as_str())
                                && e.targets
                                    .first()
                                    .is_some_and(|fid| linked_speech_fids.contains(fid))
                                && e.properties.get("context_key").map(String::as_str)
                                    == ctx.as_deref()
                        })
                        .map(|e| (e.id.clone(), e.targets[0].clone()))
                        .collect();
                    let mut moved_mfccs: Vec<Vec<Vec<f32>>> = Vec::new();
                    for (sp_edge_id, sp_fid) in speech_named_edges {
                        if let Some(fnode) = next.get_node(&sp_fid) {
                            if let Ok(frec) = node_to_form(fnode) {
                                if !frec.mfcc_frames.is_empty() {
                                    moved_mfccs.push(frec.mfcc_frames);
                                }
                            }
                        }
                        next = supersede_named_by_edge(
                            &next,
                            &sp_edge_id,
                            &new_cid,
                            &sp_fid,
                            ctx.as_deref(),
                            &reason_s,
                            &prov_s,
                            rev,
                        )
                        .map_err(KernelError::Codec)?;
                        invalidated.insert(sp_edge_id);
                    }
                    if !moved_mfccs.is_empty() {
                        if let Some(old_n) = next.get_node(&old_cid) {
                            if let Ok(mut old_c) = node_to_concept(old_n) {
                                for m in &moved_mfccs {
                                    if let Some(pos) =
                                        old_c.audio_prototypes.iter().position(|p| p == m)
                                    {
                                        old_c.audio_prototypes.remove(pos);
                                        old_c.audio_count = old_c.audio_count.saturating_sub(1);
                                    }
                                    if &old_c.audio_prototype == m {
                                        old_c.audio_prototype = old_c
                                            .audio_prototypes
                                            .first()
                                            .cloned()
                                            .unwrap_or_default();
                                    }
                                }
                                if let Ok(upd_old) = concept_to_node(&old_c) {
                                    next = next.with_node_added(upd_old);
                                }
                            }
                        }
                        if let Some(new_n) = next.get_node(&new_cid) {
                            if let Ok(mut new_c) = node_to_concept(new_n) {
                                for m in moved_mfccs {
                                    if new_c.audio_prototypes.len() < MAX_AUDIO_PROTOTYPES
                                        && !new_c.audio_prototypes.iter().any(|p| p == &m)
                                    {
                                        new_c.audio_prototypes.push(m.clone());
                                        new_c.audio_count = new_c.audio_count.saturating_add(1);
                                    }
                                    if new_c.audio_prototype.is_empty() {
                                        new_c.audio_prototype = m;
                                    }
                                }
                                if let Ok(upd_new) = concept_to_node(&new_c) {
                                    next = next.with_node_added(upd_new);
                                }
                            }
                        }
                    }

                    let mut affected_skills = traverse_dependent_skills(&next, &invalidated);
                    if let Some(ref sid) = skill_opt {
                        invalidated.insert(crate::mind_graph::skill_node_id(sid));
                        affected_skills.insert(crate::mind_graph::skill_node_id(sid));
                    }
                    for snid in affected_skills {
                        if let Some(snode) = next.get_node(&snid).cloned() {
                            let mut updated = snode;
                            updated.lifecycle = "SUSPENDED".to_string();
                            updated
                                .properties
                                .insert("active".to_string(), "false".to_string());
                            updated
                                .properties
                                .insert("suspended_reason".to_string(), reason_s.clone());
                            next = next.with_node_added(updated);
                        }
                    }
                    *graph = next;
                    Ok((None, ()))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }
}

/// Deterministic raw RGBA object patch generator (pure synthetic imagery, zero labels!).
pub fn render_synthetic_rgba(
    width: u32,
    height: u32,
    bg_rgb: [u8; 3],
    fg_rgb: [u8; 3],
    pattern: u8,
    brightness_shift: i16,
    noise_seed: u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    let mut st = noise_seed ^ 0xA076_1D64_78BD_642F;
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let r_lim = width.min(height) as f32 * 0.34;
    for y in 0..height {
        for x in 0..width {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let jitter = ((st >> 58) as i16) - 32;
            let n = jitter / 8;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let inside = match pattern % 3 {
                0 => dx * dx + dy * dy <= r_lim * r_lim,
                1 => dx.abs() <= r_lim * 0.9 && dy.abs() <= r_lim * 0.9,
                _ => dy.abs() <= r_lim && dx.abs() <= (r_lim - dy.abs()) * 1.15,
            };
            let base = if inside { fg_rgb } else { bg_rgb };
            for ch in base {
                let v = (i16::from(ch) + brightness_shift + n).clamp(0, 255) as u8;
                out.push(v);
            }
            out.push(255);
        }
    }
    out
}
