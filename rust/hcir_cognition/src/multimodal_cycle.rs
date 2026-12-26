//! Section 3 & R05–R07 production-path multimodal grounding cycle.
//!
//! Architectural guarantees:
//! - **R05 Replay identity & exact correction:** `SeenEventsLedger` binds every `event_id`
//!   to `(op_kind, schema_version, payload_digest, result_concept_id)`. Exact retries
//!   return the prior result with zero mutation; changed payload or op kind returns an
//!   explicit `idempotency_conflict`. Corrections reject ambiguity and transitively
//!   suspend every dependent `skill_node` via `DEPENDS_ON`.
//! - **R06 Evidence admission before assignment:** Clock domains (explicit, never derived
//!   from spatial `reference_frame`), checked timestamp deltas, units, calibration, and
//!   uncertainty are validated BEFORE concept scoring or prototype updates. Out-of-window
//!   observations may be saved as standalone nodes, never touching the paired concept.
//!   Per-modality counters (`visual_count`, `audio_count`, `sensor_count`) prevent visual
//!   streams from diluting sensor averages.
//! - **R07 Independent concept acquisition:** Any nonempty subset of visual, audio, sensor,
//!   or text observations (`MultimodalBatch`) can create a stable opaque concept from empty
//!   state. Unnamed sounds match `concept_node.audio_prototype` directly before any label
//!   exists. Zero labels, filenames, or answer keys are passed to the learner.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::lower_to_meaning_ir;
use hbllm_hcir_graph::GraphState;
use hbllm_hcir_kernel::{KernelError, ReadView, WorkspaceRuntime};
use hbllm_perception_rs::ffi::NativePerceptionCore;
use serde::{Deserialize, Serialize};

use crate::mind_graph::{
    co_occurs_edge, concept_node_id, concept_to_node, form_node_id, form_to_node,
    lookup_concepts_for_audio, lookup_concepts_for_form, lookup_concepts_for_sensor,
    lookup_concepts_for_unnamed_audio, lookup_concepts_for_visual, lookup_forms_for_concept,
    named_by_edge, node_to_concept, node_to_form, normalize_sensor_unit_value, observation_to_node,
    observed_as_edge, supersede_named_by_edge, traverse_dependent_skills, ConceptRecord,
    FormRecord, MultimodalObservationRecord, EDGE_TYPE_NAMED_BY, NODE_TYPE_CONCEPT, NODE_TYPE_FORM,
    VALIDITY_ACTIVE,
};
use crate::modalities::SensorSample;

/// Atomic deduplication ledger stored alongside the graph inside `WorkspaceRuntime`.
pub const MULTIMODAL_DEDUP_EXT_KEY: &str = "hcir.mm.seen_events.v1";
pub const MM_OBS_SCHEMA_VERSION: &str = "hcir.mm.obs.v1";

#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalLearnerConfig {
    pub visual_match_cosine: f32,
    pub audio_max_dtw: f32,
    pub sync_window_ms: i64,
}

impl Default for MultimodalLearnerConfig {
    fn default() -> Self {
        Self {
            visual_match_cosine: 0.92,
            audio_max_dtw: 0.28,
            sync_window_ms: 1_500,
        }
    }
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
#[derive(Clone, Debug, PartialEq)]
pub struct RawAudioStimulus {
    pub obs_id: String,
    pub source_id: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub wav_bytes: Vec<u8>,
}

/// Sensor reading paired with its explicit clock domain (distinct from spatial `reference_frame`).
#[derive(Clone, Debug, PartialEq)]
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
/// vision-first, or synchronized multimodal acquisition (`R07`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultimodalBatch {
    pub event_id: String,
    pub schema_version: String,
    pub vision: Option<RawVisionStimulus>,
    pub audio: Option<RawAudioStimulus>,
    pub sensor: Option<RawSensorStimulus>,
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
    V2(SeenEventV2),
    Legacy(String),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SeenEventsLedger {
    events: BTreeMap<String, SeenEntry>,
}

fn check_replay_entry(
    ledger: &SeenEventsLedger,
    event_id: &str,
    op_kind: &str,
    payload_digest: &str,
) -> Result<Option<String>, KernelError> {
    let Some(entry) = ledger.events.get(event_id) else {
        return Ok(None);
    };
    match entry {
        SeenEntry::V2(rec) => {
            if rec.op_kind == op_kind && rec.payload_digest == payload_digest {
                Ok(Some(rec.result_concept_id.clone()))
            } else {
                Err(KernelError::Codec(format!(
                    "idempotency_conflict: event_id {event_id:?} reused with different op_kind or payload_digest"
                )))
            }
        }
        SeenEntry::Legacy(_) => Err(KernelError::Codec(format!(
            "legacy_event_migration_conflict: event_id {event_id:?} predates payload_digest tracking"
        ))),
    }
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

#[allow(clippy::too_many_arguments)]
fn canonical_batch_digest(
    op_kind: &str,
    schema_version: &str,
    vis_digest: Option<(&RawVisionStimulus, &str)>,
    aud_digest: Option<(&RawAudioStimulus, &str)>,
    sensor: Option<&RawSensorStimulus>,
    text: Option<&RawTextStimulus>,
    provenance: &str,
    allowed_use: &str,
) -> String {
    let val = serde_json::json!({
        "op_kind": op_kind,
        "schema_version": schema_version,
        "vision": vis_digest.map(|(v, d)| serde_json::json!({
            "obs_id": v.obs_id, "source_id": v.source_id, "t": v.acquisition_ms,
            "clk": v.clock_domain, "w": v.width, "h": v.height, "digest": d,
        })),
        "audio": aud_digest.map(|(a, d)| serde_json::json!({
            "obs_id": a.obs_id, "source_id": a.source_id, "t": a.acquisition_ms,
            "clk": a.clock_domain, "digest": d,
        })),
        "sensor": sensor.map(|s| serde_json::json!({
            "sample": s.sample, "clk": s.clock_domain,
        })),
        "text": text.map(|t| serde_json::json!({
            "obs_id": t.obs_id, "source_id": t.source_id, "t": t.acquisition_ms,
            "clk": t.clock_domain, "text": t.text, "lang": t.language_tag, "ctx": t.context_key,
        })),
        "provenance": provenance,
        "allowed_use": allowed_use,
    });
    blake3::hash(&serde_json::to_vec(&val).unwrap_or_default())
        .to_hex()
        .to_string()
}

#[allow(clippy::too_many_arguments)]
fn assign_or_create_concept_admitted(
    graph: &GraphState,
    visual_desc: Option<&[f32]>,
    audio_frames: Option<&[Vec<f32>]>,
    sensor: Option<&SensorSample>,
    text: Option<&RawTextStimulus>,
    timestamp_ms: i64,
    origin_digest: &str,
    rev: u64,
    cfg: &MultimodalLearnerConfig,
) -> Result<(ConceptRecord, f64, bool), String> {
    let mut best: Option<(ConceptRecord, f32)> = None;
    let core = NativePerceptionCore;

    if let Some(vdesc) = visual_desc {
        for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
            let concept = node_to_concept(node)?;
            if !concept.visual_prototype.is_empty() {
                let sim = cosine_f32(vdesc, &concept.visual_prototype);
                if sim >= cfg.visual_match_cosine && best.as_ref().is_none_or(|(_, s)| sim > *s) {
                    best = Some((concept, sim));
                }
            }
        }
    } else if let Some(frames) = audio_frames {
        for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
            let concept = node_to_concept(node)?;
            if !concept.audio_prototype.is_empty() {
                let dist = core.speech_dtw_distance(frames, &concept.audio_prototype, 0.35)?;
                if dist <= cfg.audio_max_dtw {
                    let sim = (1.0 - dist).clamp(0.0, 1.0);
                    if best.as_ref().is_none_or(|(_, s)| sim > *s) {
                        best = Some((concept, sim));
                    }
                }
            }
        }
    } else if let Some(s) = sensor {
        if let Some(val) = s.value {
            if val.is_finite() && s.uncertainty.is_finite() && s.uncertainty >= 0.0 {
                let matches = lookup_concepts_for_sensor(graph, &s.unit, val, s.uncertainty);
                if let Some((cid, z)) = matches.first() {
                    if let Some(node) = graph.get_node(cid) {
                        let concept = node_to_concept(node)?;
                        best = Some((concept, (1.0 / (1.0 + *z)) as f32));
                    }
                }
            }
        }
    } else if let Some(t) = text {
        let matches = lookup_concepts_for_form(graph, &t.text, t.context_key.as_deref());
        if matches.len() == 1 {
            if let Some(node) = graph.get_node(&matches[0].0) {
                let concept = node_to_concept(node)?;
                best = Some((concept, matches[0].1 as f32));
            }
        }
    }

    if let Some((mut concept, sim)) = best {
        if let Some(vdesc) = visual_desc {
            if concept.visual_prototype.is_empty() {
                concept.visual_prototype = vdesc.to_vec();
            } else {
                concept.visual_prototype =
                    blend_and_normalize(&concept.visual_prototype, vdesc, concept.visual_count);
            }
            concept.visual_count = concept.visual_count.saturating_add(1);
        }
        if let Some(frames) = audio_frames {
            if concept.audio_prototype.is_empty() {
                concept.audio_prototype = frames.to_vec();
            }
            concept.audio_count = concept.audio_count.saturating_add(1);
        }
        if let Some(s) = sensor {
            if let Some(val) = s.value {
                if val.is_finite() && s.uncertainty.is_finite() && s.uncertainty >= 0.0 {
                    match (&concept.sensor_unit, concept.sensor_mean) {
                        (Some(cu), Some(cm)) => {
                            let (ck, c_si, c_si_u) = normalize_sensor_unit_value(
                                cu,
                                cm,
                                concept.sensor_uncertainty.unwrap_or(0.0),
                            );
                            let (sk, s_si, s_si_u) =
                                normalize_sensor_unit_value(&s.unit, val, s.uncertainty);
                            if ck == sk && (ck != "custom" || cu == &s.unit) {
                                // R06: weight strictly by per-modality `sensor_count` (never diluted by visual-only events!).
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
                                let next_unc_si = c_si_u.hypot(s_si_u);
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
            }
        }
        concept.member_count = concept.member_count.saturating_add(1);
        concept.confidence =
            (1.0 - 0.5_f64.powi(concept.member_count.min(16) as i32)).clamp(0.0, 0.999);
        concept.last_observed_ms = timestamp_ms;
        return Ok((concept, f64::from(sim), false));
    }

    // R07: opaque modality-independent concept identity derived from origin digest + rev.
    let origin_hash = blake3::hash(format!("concept-origin:{rev}:{origin_digest}").as_bytes())
        .to_hex()
        .to_string();
    let cid = format!("c_{}", &origin_hash[..12]);
    let (sensor_unit, sensor_mean, sensor_uncertainty, sensor_count) = match sensor {
        Some(s)
            if s.value.is_some_and(f64::is_finite)
                && s.uncertainty.is_finite()
                && s.uncertainty >= 0.0 =>
        {
            (Some(s.unit.clone()), s.value, Some(s.uncertainty), 1)
        }
        _ => (None, None, None, 0),
    };
    let rec = ConceptRecord {
        concept_id: cid,
        member_count: 1,
        visual_count: u64::from(visual_desc.is_some()),
        audio_count: u64::from(audio_frames.is_some()),
        sensor_count,
        confidence: 0.5,
        visual_prototype: visual_desc.map(|v| v.to_vec()).unwrap_or_default(),
        audio_prototype: audio_frames.map(|f| f.to_vec()).unwrap_or_default(),
        sensor_unit,
        sensor_mean,
        sensor_uncertainty,
        created_ms: timestamp_ms,
        last_observed_ms: timestamp_ms,
    };
    Ok((rec, 1.0, true))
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

/// Stateless production multimodal learner operating exclusively through `WorkspaceRuntime`.
pub struct MultimodalCycleLearner;

impl MultimodalCycleLearner {
    /// Observe any nonempty combination of visual, audio, sensor, or text evidence (`R05`–`R07`).
    /// Returns `(concept_id, replayed)`.
    pub fn observe_batch(
        runtime: &mut WorkspaceRuntime,
        batch: &MultimodalBatch,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<(String, bool), String> {
        if batch.event_id.trim().is_empty() {
            return Err("batch event_id must be non-empty".to_string());
        }
        if batch.schema_version != MM_OBS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported multimodal schema_version {:?}",
                batch.schema_version
            ));
        }
        if batch.vision.is_none()
            && batch.audio.is_none()
            && batch.sensor.is_none()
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

        let batch_digest = canonical_batch_digest(
            "observe_batch",
            &batch.schema_version,
            vis_extracted.as_ref().map(|(v, _, d)| (*v, d.as_str())),
            aud_extracted.as_ref().map(|(a, _, d)| (*a, d.as_str())),
            batch.sensor.as_ref(),
            batch.text.as_ref(),
            &batch.provenance,
            &batch.allowed_use,
        );

        // Anchor clock & timestamp come from the first present modality.
        let (anchor_ms, anchor_clk, anchor_obs_id) = if let Some((v, _, _)) = &vis_extracted {
            (v.acquisition_ms, v.clock_domain.as_str(), v.obs_id.as_str())
        } else if let Some((a, _, _)) = &aud_extracted {
            (a.acquisition_ms, a.clock_domain.as_str(), a.obs_id.as_str())
        } else if let Some(ref s) = batch.sensor {
            (
                s.sample.timestamp_ms,
                s.clock_domain.as_str(),
                s.sample.sample_id.as_str(),
            )
        } else {
            let t = batch.text.as_ref().expect("nonempty checked");
            (t.acquisition_ms, t.clock_domain.as_str(), t.obs_id.as_str())
        };

        // R06: Decide admission strictly BEFORE concept lookup, scoring, or prototype mutation!
        let vis_admitted = vis_extracted.as_ref().and_then(|(v, desc, _)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                v.acquisition_ms,
                &v.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| (desc.as_slice(), dt))
        });
        let aud_admitted = aud_extracted.as_ref().and_then(|(a, mfccs, _)| {
            within_sync_window(
                anchor_ms,
                anchor_clk,
                a.acquisition_ms,
                &a.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| (mfccs.as_slice(), dt))
        });
        let sensor_admitted = batch.sensor.as_ref().and_then(|s| {
            let val = s.sample.value?;
            if !val.is_finite() || !s.sample.uncertainty.is_finite() || s.sample.uncertainty < 0.0 {
                return None;
            }
            within_sync_window(
                anchor_ms,
                anchor_clk,
                s.sample.timestamp_ms,
                &s.clock_domain,
                cfg.sync_window_ms,
            )
            .map(|dt| (&s.sample, dt))
        });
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

        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(existing_cid) = check_replay_entry(
                        &ledger,
                        &batch.event_id,
                        "observe_batch",
                        &batch_digest,
                    )? {
                        return Ok((None, (existing_cid, true)));
                    }

                    let (concept, sim, _created) = assign_or_create_concept_admitted(
                        graph,
                        vis_admitted.map(|(d, _)| d),
                        aud_admitted.map(|(m, _)| m),
                        sensor_admitted.map(|(s, _)| s),
                        text_admitted.map(|(t, _)| t),
                        anchor_ms,
                        &batch_digest,
                        rev,
                        cfg,
                    )
                    .map_err(KernelError::Codec)?;

                    let mut next = graph
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);

                    if let Some((v, ref desc, ref dig)) = vis_extracted {
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: v.obs_id.clone(),
                            source_id: v.source_id.clone(),
                            modality: "visual".to_string(),
                            acquisition_ms: v.acquisition_ms,
                            clock_domain: v.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: batch.allowed_use.clone(),
                            vector: desc.clone(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt)) = vis_admitted {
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
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: a.obs_id.clone(),
                            source_id: a.source_id.clone(),
                            modality: "audio".to_string(),
                            acquisition_ms: a.acquisition_ms,
                            clock_domain: a.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: dig.clone(),
                            allowed_use: batch.allowed_use.clone(),
                            vector: mean_mfcc(mfccs),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt)) = aud_admitted {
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

                    if let Some(ref s) = batch.sensor {
                        let s_digest = blake3::hash(
                            serde_json::to_vec(&s.sample).unwrap_or_default().as_slice(),
                        )
                        .to_hex()
                        .to_string();
                        let node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: s.sample.sample_id.clone(),
                            source_id: s.sample.sensor_id.clone(),
                            modality: "sensor".to_string(),
                            acquisition_ms: s.sample.timestamp_ms,
                            clock_domain: s.clock_domain.clone(),
                            unit: Some(s.sample.unit.clone()),
                            uncertainty: Some(s.sample.uncertainty),
                            sensor_value: s.sample.value,
                            payload_digest: s_digest,
                            allowed_use: batch.allowed_use.clone(),
                            vector: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(node);
                        if let Some((_, dt)) = sensor_admitted {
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
                                    dt,
                                    rev,
                                ));
                            }
                        }
                    }

                    if let Some(ref t) = batch.text {
                        let t_digest = blake3::hash(t.text.as_bytes()).to_hex().to_string();
                        let obs_node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: t.obs_id.clone(),
                            source_id: t.source_id.clone(),
                            modality: "text".to_string(),
                            acquisition_ms: t.acquisition_ms,
                            clock_domain: t.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: t_digest,
                            allowed_use: batch.allowed_use.clone(),
                            vector: Vec::new(),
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
                    ledger.events.insert(
                        batch.event_id.clone(),
                        SeenEntry::V2(SeenEventV2 {
                            op_kind: "observe_batch".to_string(),
                            schema_version: batch.schema_version.clone(),
                            payload_digest: batch_digest,
                            result_concept_id: cid.clone(),
                        }),
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok((Some(encoded), (cid, false)))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Attach a delayed written form, spoken WAV, or first visual observation directly to an
    /// existing opaque `concept_id` (preserves original sound-first/sensor-first identity; `R07`).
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
        if event_id.trim().is_empty() {
            return Err("event_id must be non-empty".to_string());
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
                "vis": vis_ex.as_ref().map(|(_, _, h)| h),
                "written": written_form,
                "spoken": spk_ex.as_ref().map(|(_, _, h)| h),
                "lang": language_tag,
                "ctx": context_key,
                "prov": provenance,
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
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(prev) =
                        check_replay_entry(&ledger, &eid_s, "attach_to_concept", &payload_digest)?
                    {
                        return Ok((None, (prev, true)));
                    }
                    let cnode = graph.get_node(&cid_norm).ok_or_else(|| {
                        KernelError::Codec(format!("concept {cid_norm} not found"))
                    })?;
                    let mut concept = node_to_concept(cnode).map_err(KernelError::Codec)?;
                    let mut next = graph.clone();

                    if let Some((v, ref desc, ref dig)) = vis_ex {
                        concept.visual_prototype = if concept.visual_prototype.is_empty() {
                            desc.clone()
                        } else {
                            blend_and_normalize(
                                &concept.visual_prototype,
                                desc,
                                concept.visual_count,
                            )
                        };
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
                            allowed_use: "naming".to_string(),
                            vector: desc.clone(),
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
                    }
                    if let Some((a, ref mfccs, ref dig)) = spk_ex {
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
                            allowed_use: "naming".to_string(),
                            vector: mean_mfcc(mfccs),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(onode);
                    }
                    next = next
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);
                    ledger.events.insert(
                        eid_s,
                        SeenEntry::V2(SeenEventV2 {
                            op_kind: "attach_to_concept".to_string(),
                            schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
                            payload_digest,
                            result_concept_id: cid_norm.clone(),
                        }),
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok((Some(encoded), (cid_norm, false)))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Backwards-compatible wrapper delegating to `observe_batch`.
    /// Note: uses explicit `"mono"` clock domain on legacy `SensorSample` (never `reference_frame`).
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
                text: None,
                provenance: "unlabeled_episode".to_string(),
                allowed_use: "learning".to_string(),
            },
            cfg,
        )
    }

    /// Bind delayed arbitrary written and/or spoken forms to the visual concept currently shown.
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
                Some((mfccs, adig))
            }
            None => None,
        };

        let payload_digest = blake3::hash(
            &serde_json::to_vec(&serde_json::json!({
                "op_kind": "bind_delayed_name",
                "vis": vis_digest,
                "obs_id": ev.vision.obs_id,
                "written": ev.written_form,
                "spoken": spoken_extracted.as_ref().map(|(_, d)| d),
                "lang": ev.language_tag,
                "ctx": ev.context_key,
                "prov": ev.provenance,
            }))
            .unwrap_or_default(),
        )
        .to_hex()
        .to_string();

        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(existing_cid) = check_replay_entry(
                        &ledger,
                        &ev.event_id,
                        "bind_delayed_name",
                        &payload_digest,
                    )? {
                        return Ok((None, (existing_cid, true)));
                    }

                    let mfcc_ref = spoken_extracted.as_ref().map(|(m, _)| m.as_slice());
                    let (concept, sim, _created) = assign_or_create_concept_admitted(
                        graph,
                        Some(&visual_desc),
                        mfcc_ref,
                        None,
                        None,
                        ev.vision.acquisition_ms,
                        &payload_digest,
                        rev,
                        cfg,
                    )
                    .map_err(KernelError::Codec)?;

                    let mut next = graph
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);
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

                    if let Some((ref mfccs, ref adig)) = spoken_extracted {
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
                    ledger.events.insert(
                        ev.event_id.clone(),
                        SeenEntry::V2(SeenEventV2 {
                            op_kind: "bind_delayed_name".to_string(),
                            schema_version: MM_OBS_SCHEMA_VERSION.to_string(),
                            payload_digest,
                            result_concept_id: cid.clone(),
                        }),
                    );
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok((Some(encoded), (cid, false)))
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
        let names = active_text_names(&graph, cid);
        let evidence_obs_ids = evidence_for_concept(&graph, cid);
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "visual".to_string(),
            concept_id: Some(cid.clone()),
            names,
            matched_form: None,
            confidence: f64::from(*sim),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids,
            abstained: false,
            reason: "matched stored visual prototype".to_string(),
        })
    }

    /// Match an unnamed acoustic sound directly against `concept_node.audio_prototype` (`R07`).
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

    /// Audio query returning the **actual acoustically matched spoken form** (never an
    /// unrelated synonym!) and falling back to unnamed environmental sound prototype matching.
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

        // Find exact best matching speech form node (keeps spoken form distinct from synonyms!).
        let mut best_form: Option<(String, String, f32)> = None;
        for edge in graph.edges.values() {
            if edge.edge_type != EDGE_TYPE_NAMED_BY {
                continue;
            }
            if edge.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ACTIVE) {
                continue;
            }
            let (Some(cid), Some(fid)) = (edge.sources.first(), edge.targets.first()) else {
                continue;
            };
            let Some(fnode) = graph.get_node(fid) else {
                continue;
            };
            let Ok(form) = node_to_form(fnode) else {
                continue;
            };
            if form.modality != "speech" || form.mfcc_frames.is_empty() {
                continue;
            }
            let dist = core.speech_dtw_distance(&mfccs, &form.mfcc_frames, 0.35)?;
            if dist <= cfg.audio_max_dtw && best_form.as_ref().is_none_or(|(_, _, d)| dist < *d) {
                best_form = Some((cid.clone(), form.surface, dist));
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

    /// Correct a mistaken `NAMED_BY` association atomically (`R05`):
    /// - Rejects ambiguous matches if more than one active edge matches.
    /// - Marks old edge `SUPERSEDED`, adds replacement + `SUPERSEDES` edge.
    /// - Transitively traverses `DEPENDS_ON` edges to suspend EVERY invalidated `skill_node`
    ///   (plus any explicitly supplied `dependent_skill_id`), leaving unaffected senses active.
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
