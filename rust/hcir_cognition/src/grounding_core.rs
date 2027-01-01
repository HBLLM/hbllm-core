//! Pure-Rust Wave 5 Layer-0 symbol grounding ALU primitives covering:
//! - Allen interval algebra (`AllenRelation`, `classify_allen_relation`).
//! - Bounded observation ring buffer (`RingObservationBuffer`).
//! - Ephemeral tenant-isolated online cosine prototype ALU (`GroundedConceptStore`) —
//!   NOT a competing persistent store; commit consolidated concepts transactionally to
//!   `mind_graph.rs` via [`GroundedConceptStore::to_graph_properties`].
//! - Kinematic dead-reckoning helper (`TrackletRegistry`) consuming canonical
//!   `modalities::TrackedObject` centroids from `VisionPipeline`.
//!
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Complete 13-relation Allen interval algebra.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllenRelation {
    Before,
    After,
    Meets,
    MetBy,
    Overlaps,
    OverlappedBy,
    Starts,
    StartedBy,
    During,
    Contains,
    Finishes,
    FinishedBy,
    Equals,
}

/// Classify temporal relation between `[a_start, a_end]` and `[b_start, b_end]`.
pub fn classify_allen_relation(
    a_start: f64,
    a_end: f64,
    b_start: f64,
    b_end: f64,
    eps: f64,
) -> Result<AllenRelation, &'static str> {
    if !a_start.is_finite()
        || !a_end.is_finite()
        || !b_start.is_finite()
        || !b_end.is_finite()
        || a_end < a_start
        || b_end < b_start
    {
        return Err("invalid temporal interval bounds");
    }
    let eq = |x: f64, y: f64| (x - y).abs() <= eps;
    if eq(a_start, b_start) && eq(a_end, b_end) {
        return Ok(AllenRelation::Equals);
    }
    if a_end < b_start - eps {
        return Ok(AllenRelation::Before);
    }
    if b_end < a_start - eps {
        return Ok(AllenRelation::After);
    }
    if eq(a_end, b_start) {
        return Ok(AllenRelation::Meets);
    }
    if eq(b_end, a_start) {
        return Ok(AllenRelation::MetBy);
    }
    if eq(a_start, b_start) {
        return Ok(if a_end < b_end {
            AllenRelation::Starts
        } else {
            AllenRelation::StartedBy
        });
    }
    if eq(a_end, b_end) {
        return Ok(if a_start > b_start {
            AllenRelation::Finishes
        } else {
            AllenRelation::FinishedBy
        });
    }
    if a_start > b_start && a_end < b_end {
        return Ok(AllenRelation::During);
    }
    if a_start < b_start && a_end > b_end {
        return Ok(AllenRelation::Contains);
    }
    Ok(if a_start < b_start {
        AllenRelation::Overlaps
    } else {
        AllenRelation::OverlappedBy
    })
}

/// Bounded FIFO observation ring buffer (`grounding/bus/ring_buffer.py`).
#[derive(Clone, Debug)]
pub struct RingObservationBuffer<T> {
    capacity: usize,
    items: VecDeque<T>,
    dropped: u64,
}

impl<T> RingObservationBuffer<T> {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            items: VecDeque::with_capacity(cap),
            dropped: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if self.items.len() >= self.capacity {
            self.items.pop_front();
            self.dropped += 1;
        }
        self.items.push_back(item);
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
}

/// Online concept prototype storing running centroid and tenant scope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptPrototype {
    pub concept_id: String,
    pub tenant_id: String,
    pub centroid: Vec<f64>,
    pub sample_count: u64,
    pub merged_into: Option<String>,
}

fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        (dot / (na * nb)).clamp(-1.0, 1.0)
    }
}

/// Tenant-isolated concept prototype registry with online EMA updates & merge lifecycle.
#[derive(Clone, Debug, Default)]
pub struct GroundedConceptStore {
    prototypes: BTreeMap<(String, String), ConceptPrototype>,
}

impl GroundedConceptStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(
        &mut self,
        tenant_id: &str,
        concept_id: &str,
        features: &[f64],
    ) -> Result<(), &'static str> {
        if features.is_empty() || features.iter().any(|x| !x.is_finite()) {
            return Err("feature vector must be non-empty and finite");
        }
        let key = (tenant_id.to_string(), concept_id.to_string());
        if let Some(proto) = self.prototypes.get_mut(&key) {
            if proto.centroid.len() != features.len() {
                return Err("feature dimension mismatch");
            }
            let n = proto.sample_count as f64;
            for (c, &x) in proto.centroid.iter_mut().zip(features.iter()) {
                *c = (*c * n + x) / (n + 1.0);
            }
            proto.sample_count += 1;
        } else {
            self.prototypes.insert(
                key,
                ConceptPrototype {
                    concept_id: concept_id.to_string(),
                    tenant_id: tenant_id.to_string(),
                    centroid: features.to_vec(),
                    sample_count: 1,
                    merged_into: None,
                },
            );
        }
        Ok(())
    }

    /// Nearest active prototype within `tenant_id` exceeding `min_similarity`.
    pub fn match_nearest(
        &self,
        tenant_id: &str,
        features: &[f64],
        min_similarity: f64,
    ) -> Option<(String, f64)> {
        let mut best: Option<(String, f64)> = None;
        for ((t, _), proto) in &self.prototypes {
            if t != tenant_id || proto.merged_into.is_some() {
                continue;
            }
            let sim = cosine_sim(&proto.centroid, features);
            if sim >= min_similarity && best.as_ref().is_none_or(|(_, s)| sim > *s) {
                best = Some((proto.concept_id.clone(), sim));
            }
        }
        best
    }

    /// Weighted merge of `source_id` into `target_id` within the same tenant.
    pub fn merge(
        &mut self,
        tenant_id: &str,
        source_id: &str,
        target_id: &str,
    ) -> Result<(), &'static str> {
        if source_id == target_id {
            return Err("cannot merge concept into itself");
        }
        let src_key = (tenant_id.to_string(), source_id.to_string());
        let tgt_key = (tenant_id.to_string(), target_id.to_string());
        let src = self
            .prototypes
            .get(&src_key)
            .cloned()
            .ok_or("source concept not found")?;
        let tgt = self
            .prototypes
            .get_mut(&tgt_key)
            .ok_or("target concept not found")?;
        if src.centroid.len() != tgt.centroid.len() {
            return Err("centroid dimension mismatch on merge");
        }
        let total = (src.sample_count + tgt.sample_count).max(1) as f64;
        for (tc, &sc) in tgt.centroid.iter_mut().zip(src.centroid.iter()) {
            *tc = (*tc * tgt.sample_count as f64 + sc * src.sample_count as f64) / total;
        }
        tgt.sample_count += src.sample_count;
        if let Some(src_mut) = self.prototypes.get_mut(&src_key) {
            src_mut.merged_into = Some(target_id.to_string());
        }
        Ok(())
    }

    /// Export a prototype's summary as graph node properties for transactional commit to `mind_graph.rs`.
    pub fn to_graph_properties(
        &self,
        tenant_id: &str,
        concept_id: &str,
    ) -> Option<BTreeMap<String, String>> {
        let proto = self
            .prototypes
            .get(&(tenant_id.to_string(), concept_id.to_string()))?;
        let mut props = BTreeMap::new();
        props.insert("concept_id".to_string(), proto.concept_id.clone());
        props.insert("tenant_id".to_string(), proto.tenant_id.clone());
        props.insert("sample_count".to_string(), proto.sample_count.to_string());
        props.insert("centroid_dim".to_string(), proto.centroid.len().to_string());
        if let Some(ref target) = proto.merged_into {
            props.insert("merged_into".to_string(), target.clone());
        }
        Some(props)
    }
}

/// Permanence-aware object tracklet state across temporary occlusion.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackletLifecycle {
    Visible,
    Occluded,
    Expired,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundedTracklet {
    pub track_id: String,
    pub pos: (f64, f64),
    pub vel: (f64, f64),
    pub last_seen_frame: u64,
    pub occluded_frames: u64,
    pub lifecycle: TrackletLifecycle,
}

/// Tracks object permanence and velocity across visible and occluded frames.
#[derive(Clone, Debug)]
pub struct TrackletRegistry {
    max_occluded_frames: u64,
    tracks: BTreeMap<String, GroundedTracklet>,
}

impl TrackletRegistry {
    pub fn new(max_occluded_frames: u64) -> Self {
        Self {
            max_occluded_frames,
            tracks: BTreeMap::new(),
        }
    }

    pub fn observe(&mut self, track_id: &str, pos: (f64, f64), frame: u64) {
        if let Some(t) = self.tracks.get_mut(track_id) {
            let dt = frame.saturating_sub(t.last_seen_frame).max(1) as f64;
            t.vel = ((pos.0 - t.pos.0) / dt, (pos.1 - t.pos.1) / dt);
            t.pos = pos;
            t.last_seen_frame = frame;
            t.occluded_frames = 0;
            t.lifecycle = TrackletLifecycle::Visible;
        } else {
            self.tracks.insert(
                track_id.to_string(),
                GroundedTracklet {
                    track_id: track_id.to_string(),
                    pos,
                    vel: (0.0, 0.0),
                    last_seen_frame: frame,
                    occluded_frames: 0,
                    lifecycle: TrackletLifecycle::Visible,
                },
            );
        }
    }

    /// Update kinematic dead-reckoning directly from a canonical `VisionPipeline` `TrackedObject`.
    pub fn observe_tracked_object(&mut self, obj: &crate::modalities::TrackedObject) {
        if obj.occluded {
            self.mark_unseen(obj.last_seen_frame.saturating_add(1));
        } else {
            let cx = ((obj.bbox[0] + obj.bbox[2]) * 0.5) as f64;
            let cy = ((obj.bbox[1] + obj.bbox[3]) * 0.5) as f64;
            self.observe(&obj.object_id, (cx, cy), obj.last_seen_frame);
        }
    }

    /// Advance unseen tracks one frame, keeping them `Occluded` until `max_occluded_frames`.
    pub fn mark_unseen(&mut self, frame: u64) {
        for t in self.tracks.values_mut() {
            if t.last_seen_frame < frame && t.lifecycle != TrackletLifecycle::Expired {
                t.occluded_frames = frame - t.last_seen_frame;
                t.pos = (t.pos.0 + t.vel.0, t.pos.1 + t.vel.1);
                t.lifecycle = if t.occluded_frames > self.max_occluded_frames {
                    TrackletLifecycle::Expired
                } else {
                    TrackletLifecycle::Occluded
                };
            }
        }
    }

    pub fn get(&self, track_id: &str) -> Option<&GroundedTracklet> {
        self.tracks.get(track_id)
    }

    pub fn active_count(&self) -> usize {
        self.tracks
            .values()
            .filter(|t| t.lifecycle != TrackletLifecycle::Expired)
            .count()
    }
}
