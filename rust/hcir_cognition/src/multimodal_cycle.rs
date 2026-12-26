//! Section 3 / MM1–MM9 production-path delayed naming & multimodal grounding cycle.
//!
//! Architectural guarantees:
//! - Zero labels, object IDs, or answer keys are ever passed into the learner.
//! - Uses real `NativePerceptionCore` RGBA visual descriptors, cochlear MFCC+Δ WAV frames,
//!   and Sakoe-Chiba DTW cosine matching (zero transcript cheating).
//! - Validates sensor units, uncertainty, and missing values via `SensorFusionEngine`
//!   (missing readings NEVER coerce to `0.0`).
//! - Persists ALL state strictly inside the caller's scoped `WorkspaceRuntime` using typed
//!   `hcir.mind.v2` nodes/edges (`observation_node`, `concept_node`, `form_node`,
//!   `OBSERVED_AS`, `CO_OCCURS_WITH`, `NAMED_BY`, `SUPERSEDES`) plus atomic event-digest
//!   deduplication under `MULTIMODAL_DEDUP_EXT_KEY` (zero parallel state stores).
//! - Replaying identical events is strictly idempotent (zero confidence inflation).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::lower_to_meaning_ir;
use hbllm_hcir_graph::GraphState;
use hbllm_hcir_kernel::{KernelError, ReadView, WorkspaceRuntime};
use hbllm_perception_rs::ffi::NativePerceptionCore;
use serde::{Deserialize, Serialize};

use crate::mind_graph::{
    co_occurs_edge, concept_node_id, concept_to_node, form_node_id, form_to_node,
    lookup_concepts_for_audio, lookup_concepts_for_form, lookup_concepts_for_sensor,
    lookup_concepts_for_visual, lookup_forms_for_concept, named_by_edge, node_to_concept,
    observation_to_node, observed_as_edge, skill_node_id, supersede_named_by_edge, ConceptRecord,
    FormRecord, MultimodalObservationRecord, EDGE_TYPE_NAMED_BY, NODE_TYPE_CONCEPT, NODE_TYPE_FORM,
    VALIDITY_ACTIVE,
};
use crate::modalities::SensorSample;

/// Atomic deduplication ledger stored alongside the graph inside `WorkspaceRuntime`.
pub const MULTIMODAL_DEDUP_EXT_KEY: &str = "hcir.mm.seen_events.v1";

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

/// Raw image buffer stimulus — intentionally carries NO label, NO class ID, NO filename.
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

/// Raw PCM16 WAV waveform stimulus — intentionally carries NO transcript text.
#[derive(Clone, Debug, PartialEq)]
pub struct RawAudioStimulus {
    pub obs_id: String,
    pub source_id: String,
    pub acquisition_ms: i64,
    pub clock_domain: String,
    pub wav_bytes: Vec<u8>,
}

/// Unlabeled multimodal episode observed during pre-linguistic discovery.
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
    pub confidence: f64,
    pub ambiguous_candidates: Vec<String>,
    pub evidence_obs_ids: Vec<String>,
    pub abstained: bool,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SeenEventsLedger {
    /// `event_id -> assigned concept_id`
    events: BTreeMap<String, String>,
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

fn parse_seen_ledger(prev: Option<&str>) -> Result<SeenEventsLedger, KernelError> {
    match prev {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| KernelError::Codec(format!("corrupt mm seen ledger: {e}"))),
        None => Ok(SeenEventsLedger::default()),
    }
}

fn assign_or_create_concept(
    graph: &GraphState,
    visual_desc: &[f32],
    audio_frames: Option<&[Vec<f32>]>,
    sensor: Option<&SensorSample>,
    timestamp_ms: i64,
    seed_digest: &str,
    cfg: &MultimodalLearnerConfig,
) -> Result<(ConceptRecord, f64, bool), String> {
    let mut best: Option<(ConceptRecord, f32)> = None;
    for node in graph.nodes_of_type(NODE_TYPE_CONCEPT) {
        let concept = node_to_concept(node)?;
        if !concept.visual_prototype.is_empty() {
            let sim = cosine_f32(visual_desc, &concept.visual_prototype);
            if sim >= cfg.visual_match_cosine && best.as_ref().is_none_or(|(_, s)| sim > *s) {
                best = Some((concept, sim));
            }
        }
    }

    if let Some((mut concept, sim)) = best {
        let prev_n = concept.member_count;
        concept.visual_prototype =
            blend_and_normalize(&concept.visual_prototype, visual_desc, prev_n);
        if concept.audio_prototype.is_empty() {
            if let Some(frames) = audio_frames {
                concept.audio_prototype = frames.to_vec();
            }
        }
        if let Some(s) = sensor {
            if let Some(val) = s.value {
                if val.is_finite() && s.uncertainty.is_finite() && s.uncertainty >= 0.0 {
                    match (&concept.sensor_unit, concept.sensor_mean) {
                        (Some(cu), Some(cm)) if cu == &s.unit => {
                            let n = prev_n.max(1) as f64;
                            concept.sensor_mean = Some((cm * n + val) / (n + 1.0));
                            concept.sensor_uncertainty = Some(
                                concept
                                    .sensor_uncertainty
                                    .unwrap_or(0.0)
                                    .hypot(s.uncertainty),
                            );
                        }
                        (None, None) => {
                            concept.sensor_unit = Some(s.unit.clone());
                            concept.sensor_mean = Some(val);
                            concept.sensor_uncertainty = Some(s.uncertainty);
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

    let cid = format!("c_{}", &seed_digest[..12]);
    let (sensor_unit, sensor_mean, sensor_uncertainty) = match sensor {
        Some(s)
            if s.value.is_some_and(f64::is_finite)
                && s.uncertainty.is_finite()
                && s.uncertainty >= 0.0 =>
        {
            (Some(s.unit.clone()), s.value, Some(s.uncertainty))
        }
        _ => (None, None, None),
    };
    let rec = ConceptRecord {
        concept_id: cid,
        member_count: 1,
        confidence: 0.5,
        visual_prototype: visual_desc.to_vec(),
        audio_prototype: audio_frames.map(|f| f.to_vec()).unwrap_or_default(),
        sensor_unit,
        sensor_mean,
        sensor_uncertainty,
        created_ms: timestamp_ms,
        last_observed_ms: timestamp_ms,
    };
    Ok((rec, 1.0, true))
}

/// Stateless production multimodal learner operating exclusively through `WorkspaceRuntime`.
pub struct MultimodalCycleLearner;

impl MultimodalCycleLearner {
    /// Observe an unlabeled multimodal episode, cluster by raw appearance + sensor/co-occurrence,
    /// and commit typed `hcir.mind.v2` nodes/edges atomically. Returns `(concept_id, replayed)`.
    pub fn observe_unlabeled(
        runtime: &mut WorkspaceRuntime,
        ep: &RawUnlabeledEpisode,
        cfg: &MultimodalLearnerConfig,
    ) -> Result<(String, bool), String> {
        if ep.event_id.trim().is_empty() {
            return Err("episode event_id must be non-empty".to_string());
        }
        let core = NativePerceptionCore;
        let visual_desc =
            core.visual_descriptor_from_rgba(&ep.vision.rgba, ep.vision.width, ep.vision.height)?;
        let vis_digest = blake3::hash(&ep.vision.rgba).to_hex().to_string();

        let audio_extracted = match ep.audio {
            Some(ref a) => {
                let frames = core.speech_frames_from_wav_robust(&a.wav_bytes, true)?;
                if frames.is_empty() {
                    return Err("empty speech frames extracted from WAV".to_string());
                }
                let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
                let adig = blake3::hash(&a.wav_bytes).to_hex().to_string();
                Some((a, mfccs, adig))
            }
            None => None,
        };

        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(existing_cid) = ledger.events.get(&ep.event_id) {
                        return Ok((None, (existing_cid.clone(), true)));
                    }

                    let mfcc_ref = audio_extracted.as_ref().map(|(_, m, _)| m.as_slice());
                    let (concept, sim, _created) = assign_or_create_concept(
                        graph,
                        &visual_desc,
                        mfcc_ref,
                        ep.sensor.as_ref(),
                        ep.vision.acquisition_ms,
                        &vis_digest,
                        cfg,
                    )
                    .map_err(KernelError::Codec)?;

                    let mut next = graph
                        .with_node_added(concept_to_node(&concept).map_err(KernelError::Codec)?);
                    let vis_node = observation_to_node(&MultimodalObservationRecord {
                        obs_id: ep.vision.obs_id.clone(),
                        source_id: ep.vision.source_id.clone(),
                        modality: "visual".to_string(),
                        acquisition_ms: ep.vision.acquisition_ms,
                        clock_domain: ep.vision.clock_domain.clone(),
                        unit: None,
                        uncertainty: None,
                        sensor_value: None,
                        payload_digest: vis_digest.clone(),
                        allowed_use: "learning".to_string(),
                        vector: visual_desc.clone(),
                    })
                    .map_err(KernelError::Codec)?;
                    next = next
                        .with_node_added(vis_node)
                        .with_edge_added(observed_as_edge(
                            &ep.vision.obs_id,
                            &concept.concept_id,
                            sim,
                            rev,
                        ));

                    if let Some((aud, ref mfccs, ref adig)) = audio_extracted {
                        let dt = aud.acquisition_ms.saturating_sub(ep.vision.acquisition_ms);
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
                        let aud_node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: aud.obs_id.clone(),
                            source_id: aud.source_id.clone(),
                            modality: "audio".to_string(),
                            acquisition_ms: aud.acquisition_ms,
                            clock_domain: aud.clock_domain.clone(),
                            unit: None,
                            uncertainty: None,
                            sensor_value: None,
                            payload_digest: adig.clone(),
                            allowed_use: "learning".to_string(),
                            vector: mean_vec,
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(aud_node);
                        if dt.abs() <= cfg.sync_window_ms {
                            next = next
                                .with_edge_added(observed_as_edge(
                                    &aud.obs_id,
                                    &concept.concept_id,
                                    1.0,
                                    rev,
                                ))
                                .with_edge_added(co_occurs_edge(
                                    &ep.vision.obs_id,
                                    &aud.obs_id,
                                    dt,
                                    rev,
                                ));
                        }
                    }

                    if let Some(ref s) = ep.sensor {
                        let dt = s.timestamp_ms.saturating_sub(ep.vision.acquisition_ms);
                        let s_digest = blake3::hash(
                            format!(
                                "{}:{}:{:?}:{}:{}",
                                s.sample_id, s.sensor_id, s.value, s.unit, s.timestamp_ms
                            )
                            .as_bytes(),
                        )
                        .to_hex()
                        .to_string();
                        let s_node = observation_to_node(&MultimodalObservationRecord {
                            obs_id: s.sample_id.clone(),
                            source_id: s.sensor_id.clone(),
                            modality: "sensor".to_string(),
                            acquisition_ms: s.timestamp_ms,
                            clock_domain: s.reference_frame.clone(),
                            unit: Some(s.unit.clone()),
                            uncertainty: Some(s.uncertainty),
                            sensor_value: s.value,
                            payload_digest: s_digest,
                            allowed_use: "learning".to_string(),
                            vector: Vec::new(),
                        })
                        .map_err(KernelError::Codec)?;
                        next = next.with_node_added(s_node);
                        if s.value.is_some() && dt.abs() <= cfg.sync_window_ms {
                            next = next
                                .with_edge_added(observed_as_edge(
                                    &s.sample_id,
                                    &concept.concept_id,
                                    1.0,
                                    rev,
                                ))
                                .with_edge_added(co_occurs_edge(
                                    &ep.vision.obs_id,
                                    &s.sample_id,
                                    dt,
                                    rev,
                                ));
                        }
                    }

                    let cid = concept_node_id(&concept.concept_id);
                    ledger.events.insert(ep.event_id.clone(), cid.clone());
                    let encoded = serde_json::to_string(&ledger)
                        .map_err(|e| KernelError::Codec(e.to_string()))?;
                    *graph = next;
                    Ok((Some(encoded), (cid, false)))
                },
            )
            .map_err(|e| format!("{e:?}"))
    }

    /// Bind delayed arbitrary written and/or spoken forms to the visual concept currently shown.
    /// Replaying the same `event_id` is idempotent and never duplicates edges or boosts confidence.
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

        runtime
            .transact_graph_and_extension_with_rev(
                MULTIMODAL_DEDUP_EXT_KEY,
                |rev, graph, prev_ext| {
                    let mut ledger = parse_seen_ledger(prev_ext)?;
                    if let Some(existing_cid) = ledger.events.get(&ev.event_id) {
                        return Ok((None, (existing_cid.clone(), true)));
                    }

                    let mfcc_ref = spoken_extracted.as_ref().map(|(m, _)| m.as_slice());
                    let (concept, sim, _created) = assign_or_create_concept(
                        graph,
                        &visual_desc,
                        mfcc_ref,
                        None,
                        ev.vision.acquisition_ms,
                        &vis_digest,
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
                        let fnode = form_to_node(&FormRecord {
                            form_id: fid.clone(),
                            modality: "speech".to_string(),
                            surface: format!("acoustic:{}", &adig[..12]),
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
                    ledger.events.insert(ev.event_id.clone(), cid.clone());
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
            confidence: f64::from(*sim),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids,
            abstained: false,
            reason: "matched stored visual prototype".to_string(),
        })
    }

    pub fn query_audio_only(
        view: &ReadView,
        query_id: &str,
        wav_bytes: &[u8],
        cfg: &MultimodalLearnerConfig,
    ) -> Result<GroundedPrediction, String> {
        let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
        let frames = NativePerceptionCore.speech_frames_from_wav_robust(wav_bytes, true)?;
        let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
        let matches = lookup_concepts_for_audio(&graph, &mfccs, cfg.audio_max_dtw)?;
        let Some((cid, dist)) = matches.first() else {
            return Ok(GroundedPrediction {
                query_id: query_id.to_string(),
                modality: "audio".to_string(),
                concept_id: None,
                names: Vec::new(),
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no acoustic prototype within DTW threshold".to_string(),
            });
        };
        let names = active_text_names(&graph, cid);
        let evidence_obs_ids = evidence_for_concept(&graph, cid);
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "audio".to_string(),
            concept_id: Some(cid.clone()),
            names,
            confidence: (1.0 - f64::from(*dist)).clamp(0.0, 1.0),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids,
            abstained: false,
            reason: format!("matched acoustic prototype via DTW dist={dist:.4}"),
        })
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
                confidence: 0.0,
                ambiguous_candidates: Vec::new(),
                evidence_obs_ids: Vec::new(),
                abstained: true,
                reason: "no compatible-unit concept within uncertainty band".to_string(),
            });
        };
        Ok(GroundedPrediction {
            query_id: query_id.to_string(),
            modality: "sensor".to_string(),
            concept_id: Some(cid.clone()),
            names: active_text_names(&graph, cid),
            confidence: (1.0 / (1.0 + *z)).clamp(0.0, 1.0),
            ambiguous_candidates: matches.iter().skip(1).map(|(c, _)| c.clone()).collect(),
            evidence_obs_ids: evidence_for_concept(&graph, cid),
            abstained: false,
            reason: format!("matched compatible unit={} z={z:.3}", sample.unit),
        })
    }

    /// Correct a mistaken `NAMED_BY` association atomically, retaining the old edge as
    /// `SUPERSEDED` linked by a `SUPERSEDES` edge, and suspending any dependent skill node.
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
                            n.properties.get("surface").map(String::as_str) == Some(&form_s)
                        })
                        .map(|n| n.id.clone())
                        .collect();
                    let found = graph
                        .edges
                        .values()
                        .find(|e| {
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
                        .ok_or_else(|| {
                            KernelError::Codec(format!(
                                "active NAMED_BY edge not found for {form_s:?} -> {old_cid}"
                            ))
                        })?;
                    let mut next = supersede_named_by_edge(
                        graph,
                        &found.0,
                        &new_cid,
                        &found.1,
                        ctx.as_deref(),
                        &reason_s,
                        &prov_s,
                        rev,
                    )
                    .map_err(KernelError::Codec)?;
                    if let Some(ref sid) = skill_opt {
                        let snid = skill_node_id(sid);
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
            let jitter = ((st >> 58) as i16) - 32; // tiny +/- 32 raw noise? keep gentle:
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
