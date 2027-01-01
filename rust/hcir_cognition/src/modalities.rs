//! M4/R3 Vision, Audio, Motion & Sensor Fusion pipelines (`G07`, `A07`).
//!
//! Enforces:
//! - Immutable `ObservationEnvelope` with BLAKE3 digest & clock-drift validation (`A07`).
//! - `VisionPipeline` dimension bounds, object tracking across occlusion & rendering lineage.
//! - `AudioPipeline` sample-rate/channel validation, partial->final transcripts, self-echo
//!   suppression (never counted as corroboration), and explicit `Unavailable` model state.
//! - `SensorFusionEngine` retaining absolute samples alongside derived `SampleDelta`
//!   (`20 -> 23` over `2s` => `+3.0` and `+1.5/s`); rejects missing samples, clock reversals,
//!   and incompatible calibration without fabricating `0.0` (`G07`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Immutable observation envelope frozen at the trust boundary (`A07`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationEnvelope {
    pub observation_id: String,
    pub source_id: String,
    pub modality: String,
    pub sequence: u64,
    pub timestamp_ms: i64,
    pub clock_domain: String,
    pub payload_digest: String,
    pub payload_bytes_len: usize,
    pub allowed_use: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl ObservationEnvelope {
    pub fn verify(
        &self,
        raw_payload: &[u8],
        max_payload_bytes: usize,
        reference_now_ms: i64,
        max_clock_drift_ms: i64,
    ) -> Result<(), &'static str> {
        if self.observation_id.trim().is_empty()
            || self.source_id.trim().is_empty()
            || self.clock_domain.trim().is_empty()
        {
            return Err("observation_id, source_id, and clock_domain must be non-empty");
        }
        if max_clock_drift_ms < 0 {
            return Err("max_clock_drift_ms must be non-negative");
        }
        if raw_payload.len() != self.payload_bytes_len || raw_payload.len() > max_payload_bytes {
            return Err("payload size mismatch or limit exceeded");
        }
        let actual_digest = blake3::hash(raw_payload).to_hex().to_string();
        if actual_digest != self.payload_digest {
            return Err("payload digest mismatch");
        }
        let drift = (i128::from(reference_now_ms) - i128::from(self.timestamp_ms)).abs();
        if drift > i128::from(max_clock_drift_ms) {
            return Err("clock drift exceeded");
        }
        Ok(())
    }
}

// ── Vision Pipeline ─────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackedObject {
    pub object_id: String,
    pub bbox: [f32; 4],
    pub occluded: bool,
    pub last_seen_frame: u64,
    pub rendering_lineage_digest: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrSpan {
    pub text: String,
    pub bbox: [f32; 4],
    pub confidence: f64,
}

pub struct VisionPipeline {
    max_width: usize,
    max_height: usize,
    tracks: BTreeMap<String, TrackedObject>,
}

impl VisionPipeline {
    pub fn new(max_width: usize, max_height: usize) -> Self {
        Self {
            max_width,
            max_height,
            tracks: BTreeMap::new(),
        }
    }

    pub fn validate_frame(
        &self,
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<(), &'static str> {
        if width == 0 || height == 0 || width > self.max_width || height > self.max_height {
            return Err("frame dimensions out of bounds");
        }
        if channels == 0 || channels > 4 {
            return Err("unsupported channel count");
        }
        Ok(())
    }

    /// Maintain object permanence across occlusion frames with rendering lineage digest.
    pub fn update_track(
        &mut self,
        object_id: &str,
        bbox: [f32; 4],
        occluded: bool,
        frame_index: u64,
        source_frame_digest: &str,
    ) -> TrackedObject {
        let lineage =
            blake3::hash(format!("{object_id}:{frame_index}:{source_frame_digest}").as_bytes())
                .to_hex()
                .to_string();
        let entry = self
            .tracks
            .entry(object_id.to_string())
            .or_insert_with(|| TrackedObject {
                object_id: object_id.to_string(),
                bbox,
                occluded,
                last_seen_frame: frame_index,
                rendering_lineage_digest: lineage.clone(),
            });
        if !occluded {
            entry.bbox = bbox;
            entry.last_seen_frame = frame_index;
        }
        entry.occluded = occluded;
        entry.rendering_lineage_digest = lineage;
        entry.clone()
    }

    pub fn track(&self, object_id: &str) -> Option<&TrackedObject> {
        self.tracks.get(object_id)
    }

    pub fn restore_track(&mut self, obj: TrackedObject) {
        self.tracks.insert(obj.object_id.clone(), obj);
    }

    pub fn all_tracks(&self) -> Vec<&TrackedObject> {
        self.tracks.values().collect()
    }
}

// ── Audio Pipeline ──────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptEvent {
    pub utterance_id: String,
    pub speaker_id: String,
    pub text: String,
    pub is_final: bool,
    pub is_self_echo: bool,
    pub corroborates_evidence: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AudioError {
    InvalidFormat,
    ClockDriftExceeded,
    ModelUnavailable,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfOutputRecord {
    pub output_event_id: String,
    pub text: String,
    pub start_ms: i64,
    pub end_ms: i64,
}

pub struct AudioPipeline {
    model_available: bool,
    emitted_utterances: Vec<SelfOutputRecord>,
}

fn normalize_echo_text(s: &str) -> String {
    // Preserve Unicode letters, digits, and combining marks (essential for Sinhala/Tamil vowel signs)
    // while stripping punctuation/symbols and collapsing whitespace for case-insensitive echo matching.
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let is_punct = ch.is_ascii_punctuation()
            || matches!(
                ch,
                '\u{0964}' | '\u{0965}' | '\u{2013}' | '\u{2014}' | '\u{2018}'
                    ..='\u{201D}' | '\u{2026}' | '\u{00AB}' | '\u{00BB}'
            );
        if ch.is_whitespace() || is_punct {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

impl AudioPipeline {
    pub fn new(model_available: bool) -> Self {
        Self {
            model_available,
            emitted_utterances: Vec::new(),
        }
    }

    pub fn register_self_output(&mut self, text: &str) {
        self.emitted_utterances.push(SelfOutputRecord {
            output_event_id: format!("self-{}", self.emitted_utterances.len()),
            text: text.to_string(),
            start_ms: i64::MIN,
            end_ms: i64::MAX,
        });
    }

    /// Record self-generated speech with output event ID and playback time window (`E4`).
    pub fn register_self_output_window(
        &mut self,
        output_event_id: &str,
        text: &str,
        start_ms: i64,
        end_ms: i64,
    ) {
        self.emitted_utterances.push(SelfOutputRecord {
            output_event_id: output_event_id.to_string(),
            text: text.to_string(),
            start_ms,
            end_ms: end_ms.max(start_ms),
        });
    }

    pub fn validate_pcm(&self, sample_rate_hz: u32, channels: u8) -> Result<(), AudioError> {
        if !(8_000..=96_000).contains(&sample_rate_hz) || !(1..=8).contains(&channels) {
            return Err(AudioError::InvalidFormat);
        }
        Ok(())
    }

    /// Emit a transcript event; self-generated echoes are flagged and NEVER count
    /// as independent corroboration (`G07`).
    pub fn emit_transcript(
        &self,
        utterance_id: &str,
        speaker_id: &str,
        text: &str,
        is_final: bool,
    ) -> Result<TranscriptEvent, AudioError> {
        self.emit_transcript_at(utterance_id, speaker_id, text, is_final, 0)
    }

    /// Time-windowed echo suppression (`E4`): distinguishes overlapping self-playback
    /// from an independent speaker repeating the same phrase outside the echo window.
    pub fn emit_transcript_at(
        &self,
        utterance_id: &str,
        speaker_id: &str,
        text: &str,
        is_final: bool,
        timestamp_ms: i64,
    ) -> Result<TranscriptEvent, AudioError> {
        if !self.model_available {
            return Err(AudioError::ModelUnavailable);
        }
        let norm_in = normalize_echo_text(text);
        let is_self_echo = !norm_in.is_empty()
            && self.emitted_utterances.iter().any(|u| {
                normalize_echo_text(&u.text) == norm_in
                    && timestamp_ms >= u.start_ms
                    && timestamp_ms <= u.end_ms
            });
        Ok(TranscriptEvent {
            utterance_id: utterance_id.to_string(),
            speaker_id: speaker_id.to_string(),
            text: text.to_string(),
            is_final,
            is_self_echo,
            corroborates_evidence: is_final && !is_self_echo,
        })
    }
}

// ── Motion & Sensors (`G07` absolute + delta semantics & output lifecycle) ──

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorSample {
    pub sample_id: String,
    pub sensor_id: String,
    pub value: Option<f64>,
    pub timestamp_ms: i64,
    pub unit: String,
    pub reference_frame: String,
    pub calibration_rev: u64,
    pub uncertainty: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampleDelta {
    pub from_sample_id: String,
    pub to_sample_id: String,
    pub from_value: f64,
    pub to_value: f64,
    pub delta: f64,
    pub dt_s: f64,
    pub rate_per_sec: f64,
    pub unit: String,
    pub reference_frame: String,
    pub calibration_rev: u64,
    pub combined_uncertainty: f64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputEventKind {
    Intent,
    Rendering,
    Transmission,
    ObservedEffect,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OutputLifecycleEvent {
    pub operation_id: String,
    pub kind: OutputEventKind,
    pub corroborated: bool,
    pub detail: String,
}

/// Retains absolute samples alongside derived deltas (`G07`).
#[derive(Default)]
pub struct SensorFusionEngine {
    samples: Vec<SensorSample>,
    pub emergency_stopped: bool,
}

impl SensorFusionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger_emergency_stop(&mut self) {
        self.emergency_stopped = true;
    }

    pub fn record_sample(&mut self, sample: SensorSample) {
        self.samples.push(sample);
    }

    pub fn samples(&self) -> &[SensorSample] {
        &self.samples
    }

    /// Compute a verified `SampleDelta` between two absolute samples (`G07`, `E4`).
    /// Never turns missing readings into `0.0`; rejects unrelated sensors, negative
    /// uncertainty, clock reversal/overflow, non-finite rates & incompatible metadata.
    pub fn compute_delta(
        &self,
        prev: &SensorSample,
        curr: &SensorSample,
    ) -> Result<SampleDelta, &'static str> {
        let (Some(v0), Some(v1)) = (prev.value, curr.value) else {
            return Err("missing sensor reading");
        };
        if prev.sensor_id != curr.sensor_id {
            return Err("incompatible sensor identity");
        }
        if !v0.is_finite()
            || !v1.is_finite()
            || !prev.uncertainty.is_finite()
            || !curr.uncertainty.is_finite()
            || prev.uncertainty < 0.0
            || curr.uncertainty < 0.0
        {
            return Err("invalid sensor reading or negative/non-finite uncertainty");
        }
        if prev.unit != curr.unit {
            return Err("incompatible sensor units");
        }
        if prev.reference_frame != curr.reference_frame {
            return Err("incompatible reference frame");
        }
        if prev.calibration_rev != curr.calibration_rev {
            return Err("incompatible calibration revision");
        }
        let dt_ms = curr
            .timestamp_ms
            .checked_sub(prev.timestamp_ms)
            .ok_or("timestamp subtraction overflow")?;
        if dt_ms <= 0 {
            return Err("clock reversal or zero interval");
        }
        let dt_s = dt_ms as f64 / 1000.0;
        let delta = v1 - v0;
        let rate_per_sec = delta / dt_s;
        let combined_uncertainty = prev.uncertainty.hypot(curr.uncertainty);
        if !delta.is_finite() || !rate_per_sec.is_finite() || !combined_uncertainty.is_finite() {
            return Err("non-finite derived sensor delta");
        }
        Ok(SampleDelta {
            from_sample_id: prev.sample_id.clone(),
            to_sample_id: curr.sample_id.clone(),
            from_value: v0,
            to_value: v1,
            delta,
            dt_s,
            rate_per_sec,
            unit: curr.unit.clone(),
            reference_frame: curr.reference_frame.clone(),
            calibration_rev: curr.calibration_rev,
            combined_uncertainty,
        })
    }
}
