//! Ordered temporal symbolic motion patterns, sequence-aware DTW matching,
//! motion concept consolidation, typed learnable temporal/spatial relations,
//! and prefix-only prediction evaluation (`Phase 3 #9–#13`, zero Python, zero `unsafe`).
//!
//! Architectural guarantees:
//! - Zero hardcoded human action vocabulary (`walk`, `run`, `wave`, `open`, `close`, etc.) —
//!   every name binding is learned from delayed experience attachment!
//! - Semantic pattern identity (`pattern_id`) NEVER includes `stream_id` — separating
//!   experience identity (`experience_id`) from reusable movement identity!
//! - Correlation (`CORRELATES_WITH`) stays strictly distinct from causal hypotheses (`CAUSES`),
//!   which require independent corroborating evidence (`>= 2` distinct sources/streams).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::mind_graph::{
    compute_calibrated_confidence, concept_node_id, concept_to_node, node_to_concept,
    observation_node_id, ConceptRecord, EDGE_TYPE_CO_OCCURS_WITH, EDGE_TYPE_DERIVED_FROM,
    EDGE_TYPE_OBSERVED_AS, MIND_SCHEMA_VERSION, NODE_TYPE_CONCEPT, NODE_TYPE_OBSERVATION,
    VALIDITY_ACTIVE, VALIDITY_ERASED,
};
use crate::video_motion::{
    MotionEventRecord, MotionIntervalRecord, MotionTrackRecord, TrackSample2D,
    NODE_TYPE_MOTION_EVENT, NODE_TYPE_MOTION_INTERVAL, NODE_TYPE_MOTION_PATTERN,
    NODE_TYPE_MOTION_TRACK, VIDEO_SCHEMA_VERSION,
};

/// Canonical idempotent node ID for a motion track (`P0.2`).
pub fn motion_track_node_id(track_id: &str) -> String {
    if track_id.starts_with("mtrack:") {
        track_id.to_string()
    } else {
        format!("mtrack:{track_id}")
    }
}

/// Canonical idempotent node ID for a motion interval (`P0.2`).
pub fn motion_interval_node_id(interval_id: &str) -> String {
    if interval_id.starts_with("minterval:") {
        interval_id.to_string()
    } else {
        format!("minterval:{interval_id}")
    }
}

/// Canonical idempotent node ID for a motion event occurrence (`P0.2`).
pub fn motion_event_node_id(event_id: &str) -> String {
    if event_id.starts_with("mevent:") {
        event_id.to_string()
    } else {
        format!("mevent:{event_id}")
    }
}

pub const MAX_MOTION_PROTOTYPES: usize = 6;

/// Typed learnable temporal & spatial relation labels (`Phase 3 #12`).
pub const REL_BEFORE: &str = "BEFORE";
pub const REL_AFTER: &str = "AFTER";
pub const REL_DURING: &str = "DURING";
pub const REL_OVERLAPS: &str = "OVERLAPS";
pub const REL_MOVES_RELATIVE_TO: &str = "MOVES_RELATIVE_TO";
pub const REL_APPROACHES: &str = "APPROACHES";
pub const REL_SEPARATES: &str = "SEPARATES";
pub const REL_CONTACT_CANDIDATE: &str = "CONTACT_CANDIDATE";
pub const REL_CORRELATES_WITH: &str = "CORRELATES_WITH";
pub const REL_PREDICTS: &str = "PREDICTS";
pub const REL_CAUSES_HYPOTHESIS: &str = "CAUSES";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderedSegmentFeature {
    pub kind: String,
    pub dir_x: f64,
    pub dir_y: f64,
    pub norm_speed: f64,
    pub rel_start: f64,
    pub rel_duration: f64,
    pub accel_mag: f64,
    pub delta_speed: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemporalSpatialRelation {
    pub relation: String,
    pub source_id: String,
    pub target_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_kind: Option<String>,
    pub start_ms: i64,
    pub end_ms: i64,
    pub confidence: f64,
    pub independent_support: u32,
    pub causal_promoted: bool,
}

/// Ordered, reusable language-independent motion pattern (`Phase 3 #9`).
/// Note: `pattern_id` is derived strictly from reusable semantic features (NO `stream_id`!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderedMotionPattern {
    pub pattern_id: String,
    pub experience_id: String,
    pub concept_id: String,
    pub ordered_segments: Vec<OrderedSegmentFeature>,
    pub ordered_events: Vec<String>,
    pub heading_sequence: Vec<i8>,
    pub mean_dir: (f64, f64),
    pub norm_displacement: f64,
    pub total_duration_ms: i64,
    pub repetition_count: u32,
    pub participant_roles: Vec<String>,
    pub relative_relations: Vec<TemporalSpatialRelation>,
    pub coordinate_frame: String,
    pub precondition_summary: String,
    pub result_summary: String,
    pub confidence: f64,
    pub evidence_refs: Vec<String>,
    pub proposed_procedure_pending_verification: bool,
}

/// Configuration for sequence-aware DTW matching & concept consolidation (`Phase 3 #10–11`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionMatchConfig {
    pub speed_tolerance_ratio: f64,
    pub consolidate_threshold: f64,
    pub ambiguity_margin: f64,
    pub min_direction_cosine: f64,
}

impl Default for MotionMatchConfig {
    fn default() -> Self {
        Self {
            speed_tolerance_ratio: 2.5,
            consolidate_threshold: 0.72,
            ambiguity_margin: 0.08,
            min_direction_cosine: 0.4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatternCandidate {
    pub pattern_node_id: String,
    pub concept_id: String,
    pub total_score: f64,
    pub segment_dtw_score: f64,
    pub event_order_score: f64,
    pub direction_score: f64,
    pub repetition_score: f64,
    pub duration_score: f64,
    pub relation_score: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatternMatchResult {
    pub candidates: Vec<PatternCandidate>,
    pub accepted_concept_id: Option<String>,
    pub confidence: f64,
    pub uncertainty: f64,
    pub abstained: bool,
    pub ambiguous: bool,
    pub reason: String,
}

/// Enhanced prefix-only prediction & calibration evaluation (`Phase 3 #13`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictionEvaluation {
    pub pos_error_px: f64,
    pub vel_error: f64,
    pub direction_error_rad: f64,
    pub event_accuracy: f64,
    pub uncertainty_px: f64,
    pub recon_error_pos: f64,
    pub recon_error_vel: f64,
    pub calibration_brier: f64,
}

fn dir_heading_bin(dx: f64, dy: f64) -> i8 {
    if dx.hypot(dy) < 1e-6 {
        return -1;
    }
    let ang = dy.atan2(dx);
    let norm = (ang + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);
    ((norm * 8.0).floor() as i8).rem_euclid(8)
}

/// Detect repeating sub-cycles in ordered segment + heading tokens (distinguishes 1x vs 3x!).
pub fn detect_repetition_count(tokens: &[String]) -> u32 {
    let n = tokens.len();
    if n < 2 {
        return 1;
    }
    for period in 1..=(n / 2) {
        if !n.is_multiple_of(period) {
            continue;
        }
        let mut all_match = true;
        for i in period..n {
            if tokens[i] != tokens[i % period] {
                all_match = false;
                break;
            }
        }
        if all_match {
            return (n / period) as u32;
        }
    }
    // Partial count of repeated heading flips/cycles when surrounded by rest/start/stop.
    let mut best = 1u32;
    for period in 1..=(n / 2) {
        let mut run = 1u32;
        let mut i = period;
        while i + period <= n {
            if tokens[i..i + period] == tokens[0..period] {
                run += 1;
                i += period;
            } else {
                break;
            }
        }
        if run > best {
            best = run;
        }
    }
    best
}

/// Derive temporal & spatial relations (`BEFORE`, `AFTER`, `DURING`, `OVERLAPS`,
/// `APPROACHES`, `SEPARATES`, `CONTACT_CANDIDATE`, `MOVES_RELATIVE_TO`) directly from
/// tracks and events — zero hardcoded semantic action vocabulary (`Phase 3 #12`).
pub fn extract_temporal_spatial_relations(
    tracks: &[MotionTrackRecord],
    events: &[MotionEventRecord],
) -> Vec<TemporalSpatialRelation> {
    let mut rels = Vec::new();
    let mut sorted_evs: Vec<&MotionEventRecord> = events.iter().collect();
    sorted_evs.sort_by_key(|e| e.pts_ms);

    // Pairwise temporal event ordering (`BEFORE` / `AFTER` / `OVERLAPS`) using REAL occurrence IDs!
    for win in sorted_evs.windows(2) {
        let (a, b) = (win[0], win[1]);
        let (rel_ab, rel_ba) = if a.pts_ms < b.pts_ms {
            (REL_BEFORE, REL_AFTER)
        } else {
            (REL_OVERLAPS, REL_OVERLAPS)
        };
        let aid = motion_event_node_id(&a.event_id);
        let bid = motion_event_node_id(&b.event_id);
        rels.push(TemporalSpatialRelation {
            relation: rel_ab.to_string(),
            source_id: aid.clone(),
            target_id: bid.clone(),
            source_kind: Some(a.kind.clone()),
            target_kind: Some(b.kind.clone()),
            start_ms: a.pts_ms,
            end_ms: b.pts_ms,
            confidence: 0.9,
            independent_support: 1,
            causal_promoted: false,
        });
        rels.push(TemporalSpatialRelation {
            relation: rel_ba.to_string(),
            source_id: bid,
            target_id: aid,
            source_kind: Some(b.kind.clone()),
            target_kind: Some(a.kind.clone()),
            start_ms: a.pts_ms,
            end_ms: b.pts_ms,
            confidence: 0.9,
            independent_support: 1,
            causal_promoted: false,
        });
    }

    // Contact candidates & pairwise relative approach/separation trajectories using REAL node IDs!
    for ev in &sorted_evs {
        let eid = motion_event_node_id(&ev.event_id);
        if ev.kind == "contact_candidate" && ev.participants.len() >= 2 {
            rels.push(TemporalSpatialRelation {
                relation: REL_CONTACT_CANDIDATE.to_string(),
                source_id: motion_track_node_id(&ev.participants[0]),
                target_id: motion_track_node_id(&ev.participants[1]),
                source_kind: Some("track".to_string()),
                target_kind: Some("track".to_string()),
                start_ms: ev.pts_ms,
                end_ms: ev.pts_ms,
                confidence: 0.85,
                independent_support: 1,
                causal_promoted: false,
            });
        }
        for aid in &ev.correlated_audio_obs_ids {
            rels.push(TemporalSpatialRelation {
                relation: REL_CORRELATES_WITH.to_string(),
                source_id: eid.clone(),
                target_id: observation_node_id(aid),
                source_kind: Some(ev.kind.clone()),
                target_kind: Some("audio_obs".to_string()),
                start_ms: ev.pts_ms,
                end_ms: ev.pts_ms,
                confidence: 0.75,
                independent_support: 1,
                causal_promoted: false,
            });
        }
        for sid in &ev.correlated_sensor_obs_ids {
            rels.push(TemporalSpatialRelation {
                relation: REL_CORRELATES_WITH.to_string(),
                source_id: eid.clone(),
                target_id: observation_node_id(sid),
                source_kind: Some(ev.kind.clone()),
                target_kind: Some("sensor_obs".to_string()),
                start_ms: ev.pts_ms,
                end_ms: ev.pts_ms,
                confidence: 0.75,
                independent_support: 1,
                causal_promoted: false,
            });
        }
    }

    // Pairwise distance trend (`APPROACHES` vs `SEPARATES` vs `MOVES_RELATIVE_TO`).
    for i in 0..tracks.len() {
        for j in (i + 1)..tracks.len() {
            let ta = &tracks[i];
            let tb = &tracks[j];
            let mut by_pts_b: BTreeMap<i64, &TrackSample2D> = BTreeMap::new();
            for s in &tb.samples {
                if !s.interpolated {
                    by_pts_b.insert(s.pts_ms, s);
                }
            }
            let mut dists: Vec<(i64, f64)> = Vec::new();
            for sa in &ta.samples {
                if sa.interpolated {
                    continue;
                }
                if let Some(sb) = by_pts_b.get(&sa.pts_ms) {
                    dists.push((sa.pts_ms, (sa.cx - sb.cx).hypot(sa.cy - sb.cy)));
                }
            }
            if dists.len() >= 2 {
                let first = dists[0];
                let last = dists[dists.len() - 1];
                let delta = last.1 - first.1;
                let rel_kind = if delta < -2.0 {
                    REL_APPROACHES
                } else if delta > 2.0 {
                    REL_SEPARATES
                } else {
                    REL_MOVES_RELATIVE_TO
                };
                rels.push(TemporalSpatialRelation {
                    relation: rel_kind.to_string(),
                    source_id: motion_track_node_id(&ta.track_id),
                    target_id: motion_track_node_id(&tb.track_id),
                    source_kind: Some("track".to_string()),
                    target_kind: Some("track".to_string()),
                    start_ms: first.0,
                    end_ms: last.0,
                    confidence: 0.85,
                    independent_support: 1,
                    causal_promoted: false,
                });
            }
        }
    }

    // Interval overlap (`DURING` / `OVERLAPS`).
    let mut all_ivs: Vec<&MotionIntervalRecord> =
        tracks.iter().flat_map(|t| t.intervals.iter()).collect();
    all_ivs.sort_by_key(|iv| (iv.start_ms, iv.end_ms));
    for i in 0..all_ivs.len() {
        for j in (i + 1)..all_ivs.len() {
            let (a, b) = (all_ivs[i], all_ivs[j]);
            if a.track_id == b.track_id {
                continue;
            }
            if b.start_ms < a.end_ms {
                let kind = if b.end_ms <= a.end_ms {
                    REL_DURING
                } else {
                    REL_OVERLAPS
                };
                rels.push(TemporalSpatialRelation {
                    relation: kind.to_string(),
                    source_id: motion_interval_node_id(&b.interval_id),
                    target_id: motion_interval_node_id(&a.interval_id),
                    source_kind: Some(b.kind.clone()),
                    target_kind: Some(a.kind.clone()),
                    start_ms: b.start_ms,
                    end_ms: a.end_ms.min(b.end_ms),
                    confidence: 0.85,
                    independent_support: 1,
                    causal_promoted: false,
                });
            }
        }
    }
    rels
}

/// Promote a `CORRELATES_WITH` / `PREDICTS` relation to `CAUSES` hypothesis ONLY when
/// relation type is eligible and backed by `>= 2` distinct non-empty independent sources (`Phase 3 #12`, `P1.2`).
/// Never authorizes an actuator on its own!
pub fn promote_causal_hypothesis(
    rel: &TemporalSpatialRelation,
    independent_sources: &BTreeSet<String>,
) -> Result<TemporalSpatialRelation, String> {
    if !matches!(rel.relation.as_str(), REL_CORRELATES_WITH | REL_PREDICTS) {
        return Err(format!(
            "causal promotion rejected: relation type {:?} is not eligible (expected CORRELATES_WITH or PREDICTS)",
            rel.relation
        ));
    }
    let normalized: BTreeSet<String> = independent_sources
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if normalized.len() < 2 {
        return Err(
            "causal promotion rejected: requires >= 2 distinct independent corroborating sources"
                .to_string(),
        );
    }
    Ok(TemporalSpatialRelation {
        relation: REL_CAUSES_HYPOTHESIS.to_string(),
        independent_support: normalized.len() as u32,
        causal_promoted: true,
        confidence: (rel.confidence * 0.95).clamp(0.0, 1.0),
        ..rel.clone()
    })
}

/// Build an ordered, translation-invariant reusable [`OrderedMotionPattern`] from
/// extracted tracks and events (`Phase 3 #9`).
/// Excludes `stream_id` from the semantic `pattern_id` digest!
pub fn build_ordered_motion_pattern(
    stream_id: &str,
    tracks: &[MotionTrackRecord],
    events: &[MotionEventRecord],
    concept_id: &str,
) -> OrderedMotionPattern {
    // Select primary moving track (longest path length), while retaining all tracks for relations/roles.
    let mut best_track: Option<&MotionTrackRecord> = None;
    let mut best_path = -1.0f64;
    let mut participant_roles = Vec::new();
    let mut evidence_refs = Vec::new();

    for tr in tracks {
        evidence_refs.extend(tr.source_frame_digests.iter().take(4).cloned());
        let mut path_len = 0.0f64;
        for win in tr.samples.windows(2) {
            path_len += (win[1].cx - win[0].cx).hypot(win[1].cy - win[0].cy);
        }
        let role = if tr.occlusion_recoveries > 0 {
            "occluded_mover"
        } else if path_len >= 4.0 {
            "mover"
        } else {
            "stationary"
        };
        participant_roles.push(role.to_string());
        if path_len > best_path {
            best_path = path_len;
            best_track = Some(tr);
        }
    }
    participant_roles.sort();

    let mut ordered_segments = Vec::new();
    let mut heading_sequence = Vec::new();
    let mut cycle_tokens = Vec::new();
    let mut total_duration_ms = 0i64;
    let mut mean_dx = 0.0f64;
    let mut mean_dy = 0.0f64;
    let mut norm_displacement = 0.0f64;
    let mut precond = "unknown".to_string();
    let mut result = "unknown".to_string();

    if let Some(tr) = best_track {
        let measured: Vec<&TrackSample2D> = tr.samples.iter().filter(|s| !s.interpolated).collect();
        if let (Some(first), Some(last)) = (measured.first(), measured.last()) {
            total_duration_ms = (last.pts_ms - first.pts_ms).max(1);
            let net_dx = last.cx - first.cx;
            let net_dy = last.cy - first.cy;
            let net_dist = net_dx.hypot(net_dy);
            let mut plen = 0.0f64;
            for w in measured.windows(2) {
                plen += (w[1].cx - w[0].cx).hypot(w[1].cy - w[0].cy);
            }
            if net_dist > 1e-6 {
                mean_dx = net_dx / net_dist;
                mean_dy = net_dy / net_dist;
            }
            norm_displacement = if plen > 1e-6 {
                (net_dist / plen).clamp(0.0, 1.0)
            } else {
                0.0
            };
            precond = format!("track_count={}", tracks.len());
            result = format!(
                "disp_ratio={:.2}_events={}",
                norm_displacement,
                events.len()
            );
        }
        let max_spd = tr
            .intervals
            .iter()
            .map(|iv| iv.vx.hypot(iv.vy))
            .fold(1e-6f64, f64::max);
        let t0_ms = tr.intervals.first().map(|iv| iv.start_ms).unwrap_or(0);
        let mut prev_spd = 0.0f64;
        for iv in &tr.intervals {
            let spd = iv.vx.hypot(iv.vy);
            let (dx, dy) = if spd > 1e-6 {
                (iv.vx / spd, iv.vy / spd)
            } else {
                (0.0, 0.0)
            };
            let hbin = dir_heading_bin(dx, dy);
            heading_sequence.push(hbin);
            cycle_tokens.push(format!("{}:{hbin}", iv.kind));
            ordered_segments.push(OrderedSegmentFeature {
                kind: iv.kind.clone(),
                dir_x: dx,
                dir_y: dy,
                norm_speed: (spd / max_spd).clamp(0.0, 1.0),
                rel_start: ((iv.start_ms - t0_ms) as f64 / total_duration_ms.max(1) as f64)
                    .clamp(0.0, 1.0),
                rel_duration: ((iv.end_ms - iv.start_ms).max(0) as f64
                    / total_duration_ms.max(1) as f64)
                    .clamp(0.0, 1.0),
                accel_mag: iv.ax.hypot(iv.ay),
                delta_speed: spd - prev_spd,
            });
            prev_spd = spd;
        }
    }

    let mut sorted_evs = events.to_vec();
    sorted_evs.sort_by_key(|e| (e.pts_ms, e.event_id.clone()));
    let ordered_events: Vec<String> = sorted_evs.iter().map(|e| e.kind.clone()).collect();
    let repetition_count = detect_repetition_count(&cycle_tokens);
    let relative_relations = extract_temporal_spatial_relations(tracks, events);

    // Semantic pattern identity STRICTLY EXCLUDES `stream_id`!
    let semantic_payload = serde_json::json!({
        "segments": ordered_segments.iter().map(|s| (&s.kind, dir_heading_bin(s.dir_x, s.dir_y))).collect::<Vec<_>>(),
        "events": &ordered_events,
        "heading_seq": &heading_sequence,
        "repetition_count": repetition_count,
        "roles": &participant_roles,
    });
    let sem_hex = blake3::hash(semantic_payload.to_string().as_bytes())
        .to_hex()
        .to_string();
    let exp_hex = blake3::hash(format!("exp:{stream_id}:{sem_hex}").as_bytes())
        .to_hex()
        .to_string();

    OrderedMotionPattern {
        pattern_id: format!("opat_{}", &sem_hex[..12]),
        experience_id: format!("exp_{}", &exp_hex[..12]),
        concept_id: concept_node_id(concept_id),
        ordered_segments,
        ordered_events,
        heading_sequence,
        mean_dir: (mean_dx, mean_dy),
        norm_displacement,
        total_duration_ms,
        repetition_count,
        participant_roles,
        relative_relations,
        coordinate_frame: "image_2d".to_string(),
        precondition_summary: precond,
        result_summary: result,
        confidence: 0.6,
        evidence_refs,
        proposed_procedure_pending_verification: true,
    }
}

fn seg_cost(a: &OrderedSegmentFeature, b: &OrderedSegmentFeature) -> f64 {
    let kind_pen = if a.kind == b.kind { 0.0 } else { 0.85 };
    let mag_a = a.dir_x.hypot(a.dir_y);
    let mag_b = b.dir_x.hypot(b.dir_y);
    let dir_pen = if mag_a > 1e-3 && mag_b > 1e-3 {
        let cos = (a.dir_x * b.dir_x + a.dir_y * b.dir_y).clamp(-1.0, 1.0);
        (1.0 - cos) * 0.5
    } else if (mag_a > 1e-3) != (mag_b > 1e-3) {
        0.5
    } else {
        0.0
    };
    let spd_pen = (a.norm_speed - b.norm_speed).abs() * 0.25;
    (kind_pen + dir_pen * 0.9 + spd_pen).clamp(0.0, 1.5)
}

/// Ordered DTW alignment score in `[0.0, 1.0]` (tolerant to execution speed, sensitive to order & direction!).
fn ordered_segment_dtw_score(a: &[OrderedSegmentFeature], b: &[OrderedSegmentFeature]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![f64::INFINITY; n + 1]; m + 1];
    dp[0][0] = 0.0;
    for i in 1..=m {
        for j in 1..=n {
            let cost = seg_cost(&a[i - 1], &b[j - 1]);
            let prev = dp[i - 1][j].min(dp[i][j - 1]).min(dp[i - 1][j - 1]);
            dp[i][j] = cost + prev;
        }
    }
    let avg_cost = dp[m][n] / m.max(n) as f64;
    (1.0 / (1.0 + avg_cost * 2.2)).clamp(0.0, 1.0)
}

/// Order-preserving sequence alignment score in `[0.0, 1.0]` (distinguishes `[A, B]` vs `[B, A]`!).
fn ordered_event_lcs_score(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 1..=m {
        for j in 1..=n {
            if a[i - 1] == b[j - 1] {
                dp[i][j] = dp[i - 1][j - 1] + 1;
            } else {
                dp[i][j] = dp[i - 1][j].max(dp[i][j - 1]);
            }
        }
    }
    let lcs = dp[m][n] as f64;
    (2.0 * lcs) / (m + n) as f64
}

/// Score two ordered motion patterns across DTW segments, event order, direction,
/// repetition count, duration ratio, and spatial relation labels (`Phase 3 #10`).
pub fn score_ordered_patterns(
    query: &OrderedMotionPattern,
    stored: &OrderedMotionPattern,
    cfg: &MotionMatchConfig,
) -> PatternCandidate {
    let seg_score = ordered_segment_dtw_score(&query.ordered_segments, &stored.ordered_segments);
    let ev_score = ordered_event_lcs_score(&query.ordered_events, &stored.ordered_events);

    let q_mag = query.mean_dir.0.hypot(query.mean_dir.1);
    let s_mag = stored.mean_dir.0.hypot(stored.mean_dir.1);
    let dir_score = if q_mag > 1e-3 && s_mag > 1e-3 {
        let cos = (query.mean_dir.0 * stored.mean_dir.0 + query.mean_dir.1 * stored.mean_dir.1)
            .clamp(-1.0, 1.0);
        ((cos + 1.0) * 0.5).clamp(0.0, 1.0)
    } else if (q_mag > 1e-3) != (s_mag > 1e-3) {
        0.1
    } else {
        1.0
    };

    let rep_hi = query.repetition_count.max(stored.repetition_count).max(1) as f64;
    let rep_lo = query.repetition_count.min(stored.repetition_count) as f64;
    let rep_score = (rep_lo / rep_hi).clamp(0.0, 1.0);

    let dur_hi = query.total_duration_ms.max(stored.total_duration_ms).max(1) as f64;
    let dur_lo = query.total_duration_ms.min(stored.total_duration_ms).max(1) as f64;
    let ratio = dur_hi / dur_lo;
    let dur_score = if ratio <= cfg.speed_tolerance_ratio {
        1.0
    } else {
        (cfg.speed_tolerance_ratio / ratio).clamp(0.2, 1.0)
    };

    let rel_a: BTreeSet<&str> = query
        .relative_relations
        .iter()
        .map(|r| r.relation.as_str())
        .collect();
    let rel_b: BTreeSet<&str> = stored
        .relative_relations
        .iter()
        .map(|r| r.relation.as_str())
        .collect();
    let rel_score = if rel_a.is_empty() && rel_b.is_empty() {
        1.0
    } else {
        rel_a.intersection(&rel_b).count() as f64 / rel_a.union(&rel_b).count().max(1) as f64
    };

    // Strict sensitivity: opposing direction or mismatched repetition heavily penalizes score!
    let total_raw = 0.28 * seg_score
        + 0.24 * ev_score
        + 0.20 * dir_score
        + 0.14 * rep_score
        + 0.06 * dur_score
        + 0.08 * rel_score;
    let dir_gate = if q_mag > 1e-3 && s_mag > 1e-3 {
        let cos = query.mean_dir.0 * stored.mean_dir.0 + query.mean_dir.1 * stored.mean_dir.1;
        if cos < cfg.min_direction_cosine {
            0.55
        } else {
            1.0
        }
    } else {
        1.0
    };
    let rep_gate = if query.repetition_count != stored.repetition_count {
        0.72
    } else {
        1.0
    };
    let total_score = (total_raw * dir_gate * rep_gate).clamp(0.0, 1.0);

    PatternCandidate {
        pattern_node_id: format!("mpattern:{}", stored.pattern_id),
        concept_id: stored.concept_id.clone(),
        total_score,
        segment_dtw_score: seg_score,
        event_order_score: ev_score,
        direction_score: dir_score,
        repetition_score: rep_score,
        duration_score: dur_score,
        relation_score: rel_score,
    }
}

/// Match an incoming [`OrderedMotionPattern`] against all active stored `motion_pattern_node`s
/// with full sequence-aware ranking, competing candidates, uncertainty, and abstention (`Phase 3 #10`).
pub fn match_ordered_pattern(
    graph: &GraphState,
    query: &OrderedMotionPattern,
    cfg: &MotionMatchConfig,
) -> PatternMatchResult {
    let mut best_by_concept: BTreeMap<String, PatternCandidate> = BTreeMap::new();
    for node in graph.nodes_of_type(NODE_TYPE_MOTION_PATTERN) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let Some(raw) = node.properties.get("ordered_pattern_json") else {
            continue;
        };
        let Ok(stored) = serde_json::from_str::<OrderedMotionPattern>(raw) else {
            continue;
        };
        let cid = node
            .properties
            .get("concept_id")
            .cloned()
            .unwrap_or_else(|| stored.concept_id.clone());
        if graph
            .get_node(&cid)
            .is_none_or(|cn| cn.lifecycle != VALIDITY_ACTIVE)
        {
            continue;
        }
        let mut cand = score_ordered_patterns(query, &stored, cfg);
        cand.concept_id = cid.clone();
        cand.pattern_node_id = node.id.clone();
        best_by_concept
            .entry(cid)
            .and_modify(|cur| {
                if cand.total_score > cur.total_score {
                    *cur = cand.clone();
                }
            })
            .or_insert(cand);
    }

    let mut candidates: Vec<PatternCandidate> = best_by_concept.into_values().collect();
    candidates.sort_by(|a, b| {
        b.total_score
            .total_cmp(&a.total_score)
            .then_with(|| a.concept_id.cmp(&b.concept_id))
    });

    let Some(top) = candidates.first() else {
        return PatternMatchResult {
            candidates,
            accepted_concept_id: None,
            confidence: 0.0,
            uncertainty: 1.0,
            abstained: true,
            ambiguous: false,
            reason: "no active motion prototypes stored".to_string(),
        };
    };
    let ambiguous = candidates.get(1).is_some_and(|second| {
        top.total_score >= cfg.consolidate_threshold
            && (top.total_score - second.total_score) < cfg.ambiguity_margin
    });
    if top.total_score < cfg.consolidate_threshold {
        return PatternMatchResult {
            candidates: candidates.clone(),
            accepted_concept_id: None,
            confidence: top.total_score,
            uncertainty: (1.0 - top.total_score).clamp(0.0, 1.0),
            abstained: true,
            ambiguous: false,
            reason: format!(
                "best score {:.3} below threshold {:.3}",
                top.total_score, cfg.consolidate_threshold
            ),
        };
    }
    if ambiguous {
        return PatternMatchResult {
            candidates: candidates.clone(),
            accepted_concept_id: None,
            confidence: top.total_score,
            uncertainty: 0.5,
            abstained: true,
            ambiguous: true,
            reason: "competing motion pattern hypotheses within ambiguity margin".to_string(),
        };
    }
    PatternMatchResult {
        accepted_concept_id: Some(top.concept_id.clone()),
        confidence: top.total_score,
        uncertainty: (1.0 - top.total_score).clamp(0.0, 1.0),
        abstained: false,
        ambiguous: false,
        reason: format!("sequence-aligned match score={:.3}", top.total_score),
        candidates,
    }
}

/// Contextual metadata for consolidating an [`OrderedMotionPattern`] into `GraphState`.
#[derive(Clone, Copy, Debug)]
pub struct MotionConsolidationContext<'a> {
    pub stream_id: &'a str,
    pub source_id: &'a str,
    pub created_ms: i64,
    pub last_observed_ms: i64,
    pub rev: u64,
}

/// Single evidence-driven reducer recomputing a motion concept's counts, independent sources,
/// time bounds, and calibrated confidence from surviving `ACTIVE` `OBSERVED_AS` memberships (`P0.3`).
/// Returns `Ok(None)` when zero active motion or non-motion evidence remains.
pub fn recompute_motion_concept_from_graph(
    graph: &GraphState,
    concept_id: &str,
) -> Result<Option<(FastNode, usize)>, String> {
    let cid = concept_node_id(concept_id);
    let Some(cnode) = graph.get_node(&cid) else {
        return Ok(None);
    };
    let mut rec = node_to_concept(cnode)?;
    let mut active_members: BTreeSet<String> = BTreeSet::new();
    let mut motion_count = 0usize;
    let mut sources: BTreeSet<String> = BTreeSet::new();
    let mut min_created: Option<i64> = None;
    let mut max_obs: Option<i64> = None;

    for e in graph.edges.values() {
        if e.edge_type != EDGE_TYPE_OBSERVED_AS {
            continue;
        }
        if e.properties.get("validity_state").map(String::as_str) == Some(VALIDITY_ERASED) {
            continue;
        }
        if e.targets.first().map(String::as_str) != Some(cid.as_str()) {
            continue;
        }
        let Some(src_id) = e.sources.first() else {
            continue;
        };
        let Some(sn) = graph.get_node(src_id) else {
            continue;
        };
        if sn.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        if !active_members.insert(src_id.clone()) {
            continue;
        }
        if sn.node_type == NODE_TYPE_MOTION_PATTERN {
            motion_count += 1;
        }
        if let Some(sid) = sn.properties.get("source_id") {
            if !sid.trim().is_empty() {
                sources.insert(sid.clone());
            }
        } else if sn.node_type == NODE_TYPE_OBSERVATION {
            if let Ok(orec) = crate::mind_graph::node_to_observation(sn) {
                sources.insert(orec.source_id);
                min_created =
                    Some(min_created.map_or(orec.acquisition_ms, |m| m.min(orec.acquisition_ms)));
                max_obs = Some(max_obs.map_or(orec.acquisition_ms, |m| m.max(orec.acquisition_ms)));
            }
        }
        if let Some(cm) = sn
            .properties
            .get("created_ms")
            .and_then(|s| s.parse::<i64>().ok())
        {
            min_created = Some(min_created.map_or(cm, |m| m.min(cm)));
        }
        if let Some(lm) = sn
            .properties
            .get("last_observed_ms")
            .and_then(|s| s.parse::<i64>().ok())
        {
            max_obs = Some(max_obs.map_or(lm, |m| m.max(lm)));
        }
    }

    if active_members.is_empty() {
        return Ok(None);
    }
    rec.member_count = active_members.len() as u64;
    rec.independent_sources = sources;
    if let Some(cm) = min_created {
        rec.created_ms = cm;
    }
    if let Some(lm) = max_obs {
        rec.last_observed_ms = lm;
    }
    rec.provisional = false;
    rec.confidence = compute_calibrated_confidence(&rec);
    let mut updated = concept_to_node(&rec)?;
    updated
        .properties
        .insert("motion_count".to_string(), motion_count.to_string());
    Ok(Some((updated, motion_count)))
}

/// Consolidate an incoming [`OrderedMotionPattern`] into `graph` (`Phase 3 #11`, `P0.2`, `P0.3`, `V18`):
/// - Repeated compatible movement experiences **strengthen** the matched existing `concept_node`
///   via the single [`recompute_motion_concept_from_graph`] reducer (bounded `MAX_MOTION_PROTOTYPES = 6`)!
/// - Resolves every temporal/spatial relation endpoint strictly against real `ACTIVE` nodes in `graph`
///   before emitting any edge (zero active dangling edges!).
pub fn consolidate_motion_pattern_into_graph(
    graph: &GraphState,
    ctx: &MotionConsolidationContext<'_>,
    pattern: &mut OrderedMotionPattern,
    cfg: &MotionMatchConfig,
) -> Result<(GraphState, String, bool), String> {
    let stream_id = ctx.stream_id;
    let source_id = ctx.source_id;
    let created_ms = ctx.created_ms;
    let last_observed_ms = ctx.last_observed_ms;
    let rev = ctx.rev;
    let matched = match_ordered_pattern(graph, pattern, cfg);
    let mut next = graph.clone();
    let (concept_id, consolidated) = if let Some(ref existing_cid) = matched.accepted_concept_id {
        if next.get_node(existing_cid).is_none() {
            return Err(format!("matched concept {existing_cid} missing"));
        }
        (existing_cid.clone(), true)
    } else {
        let new_cid = format!(
            "c_mp_{}",
            &blake3::hash(format!("mp:{}:{rev}", pattern.pattern_id).as_bytes()).to_hex()[..10]
        );
        let full_cid = concept_node_id(&new_cid);
        let concept = ConceptRecord {
            concept_id: new_cid,
            member_count: 1,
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
            context_tags: BTreeSet::from(["motion_pattern".to_string()]),
            independent_sources: BTreeSet::from([source_id.to_string()]),
            contradiction_count: 0,
            prediction_hits: 0,
            prediction_total: 0,
            provisional: matched.ambiguous,
            merged_into: None,
            split_from: None,
            created_ms,
            last_observed_ms,
        };
        let mut cnode = concept_to_node(&concept)?;
        cnode
            .properties
            .insert("motion_count".to_string(), "0".to_string());
        next = next.with_node_added(cnode);
        (full_cid, false)
    };

    pattern.concept_id = concept_id.clone();
    // Bounded prototype count per concept: keep node ID unique per experience without overwriting!
    let existing_proto_count = next
        .nodes_of_type(NODE_TYPE_MOTION_PATTERN)
        .into_iter()
        .filter(|n| {
            n.lifecycle == VALIDITY_ACTIVE
                && n.properties.get("concept_id").map(String::as_str) == Some(concept_id.as_str())
        })
        .count();
    let pnid = format!("mpattern:{}:{}", pattern.pattern_id, pattern.experience_id);
    if existing_proto_count < MAX_MOTION_PROTOTYPES || !consolidated {
        let pnode = FastNode {
            id: pnid.clone(),
            node_type: NODE_TYPE_MOTION_PATTERN.into(),
            lifecycle: VALIDITY_ACTIVE.into(),
            properties: HashMap::from([
                ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                ("stream_id".into(), stream_id.to_string()),
                ("source_id".into(), source_id.to_string()),
                ("created_ms".into(), created_ms.to_string()),
                ("last_observed_ms".into(), last_observed_ms.to_string()),
                ("experience_id".into(), pattern.experience_id.clone()),
                ("pattern_id".into(), pattern.pattern_id.clone()),
                ("concept_id".into(), concept_id.clone()),
                (
                    "segment_kinds_json".into(),
                    serde_json::to_string(
                        &pattern
                            .ordered_segments
                            .iter()
                            .map(|s| &s.kind)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap_or_default(),
                ),
                (
                    "event_kinds_json".into(),
                    serde_json::to_string(&pattern.ordered_events).unwrap_or_default(),
                ),
                (
                    "ordered_pattern_json".into(),
                    serde_json::to_string(&pattern).unwrap_or_default(),
                ),
                (
                    "repetition_count".into(),
                    pattern.repetition_count.to_string(),
                ),
                ("coordinate_frame".into(), pattern.coordinate_frame.clone()),
                (
                    "proposed_procedure_pending_verification".into(),
                    "true".into(),
                ),
                ("validity_state".into(), VALIDITY_ACTIVE.into()),
            ]),
            created_at: rev as f64,
        };
        next = next.with_node_added(pnode).with_edge_added(FastEdge {
            id: format!("edge:obs_as:{pnid}:{concept_id}"),
            edge_type: EDGE_TYPE_OBSERVED_AS.to_string(),
            sources: vec![pnid.clone()],
            targets: vec![concept_id.clone()],
            weight: 1.0,
            properties: HashMap::from([
                ("schema_version".into(), MIND_SCHEMA_VERSION.into()),
                ("stream_id".into(), stream_id.to_string()),
                ("rev".into(), rev.to_string()),
                ("validity_state".into(), VALIDITY_ACTIVE.into()),
            ]),
            created_at: rev as f64,
        });
    }

    // Recompute the concept through the single evidence-driven reducer (fixes motion_count & sources!).
    if let Some((reduced_node, _mc)) = recompute_motion_concept_from_graph(&next, &concept_id)? {
        next = next.with_node_added(reduced_node);
    }

    // Persist learned typed temporal/spatial relation edges ONLY when BOTH endpoints exist & are ACTIVE (`P0.2`)!
    let mut deferred_relations = 0usize;
    for (ri, rel) in pattern.relative_relations.iter().enumerate() {
        let src_ok = next
            .get_node(&rel.source_id)
            .is_some_and(|n| n.lifecycle == VALIDITY_ACTIVE);
        let tgt_ok = next
            .get_node(&rel.target_id)
            .is_some_and(|n| n.lifecycle == VALIDITY_ACTIVE);
        if !src_ok || !tgt_ok {
            deferred_relations += 1;
            continue;
        }
        let edge_id = format!("edge:trel:{}:{ri}:{rev}", pattern.experience_id);
        let mut props = HashMap::from([
            ("schema_version".into(), MIND_SCHEMA_VERSION.into()),
            ("stream_id".into(), stream_id.to_string()),
            ("concept_id".into(), concept_id.clone()),
            ("start_ms".into(), rel.start_ms.to_string()),
            ("end_ms".into(), rel.end_ms.to_string()),
            ("causal_promoted".into(), rel.causal_promoted.to_string()),
            ("validity_state".into(), VALIDITY_ACTIVE.into()),
        ]);
        if let Some(ref sk) = rel.source_kind {
            props.insert("source_kind".into(), sk.clone());
        }
        if let Some(ref tk) = rel.target_kind {
            props.insert("target_kind".into(), tk.clone());
        }
        next = next.with_edge_added(FastEdge {
            id: edge_id,
            edge_type: rel.relation.clone(),
            sources: vec![rel.source_id.clone()],
            targets: vec![rel.target_id.clone()],
            weight: rel.confidence,
            properties: props,
            created_at: rev as f64,
        });
    }
    if deferred_relations > 0 {
        if let Some(mut pnode) = next.get_node(&pnid).cloned() {
            pnode.properties.insert(
                "deferred_relation_count".into(),
                deferred_relations.to_string(),
            );
            next = next.with_node_added(pnode);
        }
    }

    let _ = NODE_TYPE_CONCEPT;
    Ok((next, concept_id, consolidated))
}

/// Graph invariant checker (`P0.2 #4`): verifies every `ACTIVE` motion-related edge
/// resolves to existing `ACTIVE` source and target nodes (zero dangling active edges!).
pub fn verify_motion_graph_invariants(graph: &GraphState) -> Result<(), Vec<String>> {
    let motion_edge_types: &[&str] = &[
        REL_BEFORE,
        REL_AFTER,
        REL_DURING,
        REL_OVERLAPS,
        REL_MOVES_RELATIVE_TO,
        REL_APPROACHES,
        REL_SEPARATES,
        REL_CONTACT_CANDIDATE,
        REL_CORRELATES_WITH,
        REL_PREDICTS,
        REL_CAUSES_HYPOTHESIS,
        EDGE_TYPE_CO_OCCURS_WITH,
        EDGE_TYPE_DERIVED_FROM,
        EDGE_TYPE_OBSERVED_AS,
    ];
    let is_motion_node = |n: &FastNode| {
        matches!(
            n.node_type.as_str(),
            NODE_TYPE_MOTION_TRACK
                | NODE_TYPE_MOTION_INTERVAL
                | NODE_TYPE_MOTION_EVENT
                | NODE_TYPE_MOTION_PATTERN
        )
    };
    let mut violations = Vec::new();
    for e in graph.edges.values() {
        if !motion_edge_types.contains(&e.edge_type.as_str()) {
            continue;
        }
        if e.properties.get("validity_state").map(String::as_str) == Some(VALIDITY_ERASED) {
            continue;
        }
        let touches_motion_prefix = e.sources.iter().chain(e.targets.iter()).any(|id| {
            id.starts_with("mtrack:")
                || id.starts_with("minterval:")
                || id.starts_with("mevent:")
                || id.starts_with("mpattern:")
                || graph.get_node(id).is_some_and(is_motion_node)
        });
        if !touches_motion_prefix {
            continue;
        }
        for s in &e.sources {
            match graph.get_node(s) {
                None => violations.push(format!(
                    "dangling active edge {} ({}): missing source {s}",
                    e.id, e.edge_type
                )),
                Some(n) if n.lifecycle != VALIDITY_ACTIVE => violations.push(format!(
                    "inactive source on active edge {} ({}): {s} lifecycle={}",
                    e.id, e.edge_type, n.lifecycle
                )),
                Some(_) => {}
            }
        }
        for t in &e.targets {
            match graph.get_node(t) {
                None => violations.push(format!(
                    "dangling active edge {} ({}): missing target {t}",
                    e.id, e.edge_type
                )),
                Some(n) if n.lifecycle != VALIDITY_ACTIVE => violations.push(format!(
                    "inactive target on active edge {} ({}): {t} lifecycle={}",
                    e.id, e.edge_type, n.lifecycle
                )),
                Some(_) => {}
            }
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Pre-outcome frozen forecast evaluation (`P1.1`):
/// - Requires aligned timestamps (`p.0 == t.0`).
/// - Evaluates velocity from each trajectory's OWN elapsed time (`dt_pred`, `dt_truth`).
/// - Uses a fixed caller-declared `fixed_threshold_px` independent of model uncertainty.
/// - Computes Brier calibration strictly from the **pre-outcome frozen** `pre_outcome_event_prob`
///   versus independently annotated `outcome_event_occurred`!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_prefix_forecast(
    predicted: &[(i64, f64, f64)],
    withheld_truth: &[(i64, f64, f64)],
    recon_pos: f64,
    recon_vel: f64,
    pre_outcome_event_prob: f64,
    outcome_event_occurred: bool,
    fixed_threshold_px: f64,
    uncertainty_px: f64,
) -> Result<PredictionEvaluation, String> {
    if predicted.is_empty() || predicted.len() != withheld_truth.len() {
        return Err("predicted and withheld_truth must be non-empty and equal length".to_string());
    }
    if !pre_outcome_event_prob.is_finite() || !(0.0..=1.0).contains(&pre_outcome_event_prob) {
        return Err("pre_outcome_event_prob must be finite in [0.0, 1.0]".to_string());
    }
    if !fixed_threshold_px.is_finite() || fixed_threshold_px <= 0.0 {
        return Err("fixed_threshold_px must be finite and > 0".to_string());
    }
    let mut pos_sum = 0.0f64;
    for (p, t) in predicted.iter().zip(withheld_truth.iter()) {
        if p.0 != t.0 {
            return Err(format!(
                "timestamp misalignment: predicted {} != truth {}",
                p.0, t.0
            ));
        }
        pos_sum += (p.1 - t.1).hypot(p.2 - t.2);
    }
    let pos_err = pos_sum / predicted.len() as f64;
    let (vel_err, dir_err) = if predicted.len() >= 2 {
        let pdx = predicted[predicted.len() - 1].1 - predicted[0].1;
        let pdy = predicted[predicted.len() - 1].2 - predicted[0].2;
        let tdx = withheld_truth[withheld_truth.len() - 1].1 - withheld_truth[0].1;
        let tdy = withheld_truth[withheld_truth.len() - 1].2 - withheld_truth[0].2;
        let dt_pred =
            ((predicted[predicted.len() - 1].0 - predicted[0].0) as f64 / 1000.0).max(0.001);
        let dt_truth = ((withheld_truth[withheld_truth.len() - 1].0 - withheld_truth[0].0) as f64
            / 1000.0)
            .max(0.001);
        let pspd = pdx.hypot(pdy) / dt_pred;
        let tspd = tdx.hypot(tdy) / dt_truth;
        let ve = (pspd - tspd).abs();
        let de = if pdx.hypot(pdy) > 1e-6 && tdx.hypot(tdy) > 1e-6 {
            let cos =
                ((pdx * tdx + pdy * tdy) / (pdx.hypot(pdy) * tdx.hypot(tdy))).clamp(-1.0, 1.0);
            cos.acos()
        } else {
            0.0
        };
        (ve, de)
    } else {
        (0.0, 0.0)
    };
    let outcome_f = f64::from(u8::from(outcome_event_occurred));
    let brier = (pre_outcome_event_prob - outcome_f).powi(2);
    let pos_hit = f64::from(u8::from(pos_err <= fixed_threshold_px));
    Ok(PredictionEvaluation {
        pos_error_px: pos_err,
        vel_error: vel_err,
        direction_error_rad: dir_err,
        event_accuracy: pos_hit,
        uncertainty_px,
        recon_error_pos: recon_pos,
        recon_error_vel: recon_vel,
        calibration_brier: brier,
    })
}

/// Evaluate prefix-only predictions strictly against withheld ground-truth suffix samples (`Phase 3 #13`).
/// Uses fixed threshold `12.0 px` independent of `uncertainty_px` (`P1.1`).
#[deprecated(
    note = "compatibility helper derives probability from hit flag; use evaluate_prefix_forecast with pre-outcome frozen probability"
)]
pub fn evaluate_prefix_prediction(
    predicted: &[(i64, f64, f64)],
    withheld_truth: &[(i64, f64, f64)],
    recon_pos: f64,
    recon_vel: f64,
    predicted_event_hit: bool,
    uncertainty_px: f64,
) -> Result<PredictionEvaluation, String> {
    let mut ev = evaluate_prefix_forecast(
        predicted,
        withheld_truth,
        recon_pos,
        recon_vel,
        if predicted_event_hit { 0.85 } else { 0.15 },
        predicted_event_hit,
        12.0,
        uncertainty_px,
    )?;
    ev.event_accuracy = f64::from(u8::from(predicted_event_hit));
    Ok(ev)
}
