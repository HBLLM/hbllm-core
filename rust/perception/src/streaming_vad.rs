//! Pure-Rust Layer-0 streaming Voice Activity Detector & utterance chunker.
//!
//! Operates incrementally on arbitrary-size PCM16 or `f32` audio chunks with
//! bounded pre-roll buffering, adaptive noise-floor tracking, hang-over timing,
//! and hard maximum-utterance duration caps. Zero `unsafe`, zero Python/GIL.

use std::collections::VecDeque;

use crate::audio_primitives::encode_wav_pcm16;

/// Single segmented speech utterance emitted by [`StreamingSpeechVad`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadSegment {
    pub start_s: f32,
    pub end_s: f32,
    pub peak_rms: f32,
    pub mean_rms: f32,
    pub wav_bytes: Vec<u8>,
}

/// Stateful incremental VAD with adaptive noise floor and bounded pre-roll buffer.
#[derive(Debug, Clone)]
pub struct StreamingSpeechVad {
    sample_rate: u32,
    frame_ms: usize,
    frame_len: usize,
    energy_threshold: f32,
    min_speech_frames: usize,
    silence_hangover_frames: usize,
    pre_roll_frames: usize,
    max_utterance_samples: usize,

    pending_samples: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    active_samples: Vec<f32>,
    in_speech: bool,
    speech_frames: usize,
    silence_frames: usize,
    speech_start_sample: u64,
    active_peak_rms: f32,
    active_rms_sum: f64,
    active_frame_count: usize,
    noise_floor_rms: f32,
    total_samples_seen: u64,
}

impl StreamingSpeechVad {
    /// Construct a new streaming VAD instance with validated audio parameters.
    pub fn new(
        sample_rate: u32,
        frame_ms: usize,
        energy_threshold: f32,
        min_speech_frames: usize,
        silence_hangover_frames: usize,
        pre_roll_frames: usize,
        max_utterance_s: f32,
    ) -> Result<Self, String> {
        if sample_rate < 8000 {
            return Err(format!("sample_rate must be >= 8000 Hz, got {sample_rate}"));
        }
        if !(10..=100).contains(&frame_ms) {
            return Err(format!("frame_ms must be in [10, 100], got {frame_ms}"));
        }
        if !energy_threshold.is_finite() || energy_threshold <= 0.0 || energy_threshold >= 1.0 {
            return Err(format!(
                "energy_threshold must be finite in (0, 1), got {energy_threshold}"
            ));
        }
        if min_speech_frames == 0 {
            return Err("min_speech_frames must be >= 1".to_string());
        }
        if silence_hangover_frames == 0 {
            return Err("silence_hangover_frames must be >= 1".to_string());
        }
        if !max_utterance_s.is_finite() || !(0.5..=60.0).contains(&max_utterance_s) {
            return Err(format!(
                "max_utterance_s must be finite in [0.5, 60.0], got {max_utterance_s}"
            ));
        }
        let frame_len = ((sample_rate as usize) * frame_ms / 1000).max(80);
        let max_utterance_samples = ((sample_rate as f32) * max_utterance_s)
            .round()
            .max(frame_len as f32) as usize;

        Ok(Self {
            sample_rate,
            frame_ms,
            frame_len,
            energy_threshold,
            min_speech_frames,
            silence_hangover_frames,
            pre_roll_frames,
            max_utterance_samples,
            pending_samples: Vec::with_capacity(frame_len * 2),
            pre_roll: VecDeque::with_capacity(pre_roll_frames.max(1) + 1),
            active_samples: Vec::new(),
            in_speech: false,
            speech_frames: 0,
            silence_frames: 0,
            speech_start_sample: 0,
            active_peak_rms: 0.0,
            active_rms_sum: 0.0,
            active_frame_count: 0,
            noise_floor_rms: 0.003,
            total_samples_seen: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn frame_ms(&self) -> usize {
        self.frame_ms
    }

    pub fn is_speaking(&self) -> bool {
        self.in_speech
    }

    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    pub fn total_samples_seen(&self) -> u64 {
        self.total_samples_seen
    }

    /// Clear buffered state and reset adaptive noise-floor tracking.
    pub fn reset(&mut self) {
        self.pending_samples.clear();
        self.pre_roll.clear();
        self.active_samples.clear();
        self.in_speech = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.speech_start_sample = 0;
        self.active_peak_rms = 0.0;
        self.active_rms_sum = 0.0;
        self.active_frame_count = 0;
        self.noise_floor_rms = 0.003;
        self.total_samples_seen = 0;
    }

    fn reset_active_only(&mut self) {
        self.active_samples.clear();
        self.in_speech = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.speech_start_sample = 0;
        self.active_peak_rms = 0.0;
        self.active_rms_sum = 0.0;
        self.active_frame_count = 0;
    }

    fn frame_rms_zcr(frame: &[f32]) -> (f32, f32) {
        if frame.is_empty() {
            return (0.0, 0.0);
        }
        let mut sq_sum = 0.0_f64;
        let mut flips = 0usize;
        let mut prev_pos = frame[0] >= 0.0;
        for (idx, &s) in frame.iter().enumerate() {
            let sf = s as f64;
            sq_sum += sf * sf;
            if idx > 0 {
                let pos = s >= 0.0;
                if pos != prev_pos {
                    flips += 1;
                    prev_pos = pos;
                }
            }
        }
        let rms = (sq_sum / (frame.len() as f64)).sqrt() as f32;
        let zcr = if frame.len() > 1 {
            (flips as f32) / ((frame.len() - 1) as f32)
        } else {
            0.0
        };
        (rms, zcr)
    }

    fn finalize_active_segment(&mut self) -> Result<Option<VadSegment>, String> {
        let valid = self.in_speech
            && self.speech_frames >= self.min_speech_frames
            && !self.active_samples.is_empty();
        if !valid {
            self.reset_active_only();
            return Ok(None);
        }

        let start_s = (self.speech_start_sample as f32) / (self.sample_rate as f32);
        let dur_s = (self.active_samples.len() as f32) / (self.sample_rate as f32);
        let end_s = start_s + dur_s;
        let peak_rms = self.active_peak_rms;
        let mean_rms = if self.active_frame_count > 0 {
            (self.active_rms_sum / (self.active_frame_count as f64)) as f32
        } else {
            peak_rms
        };
        let wav_bytes = encode_wav_pcm16(&self.active_samples, self.sample_rate)?;
        self.reset_active_only();
        Ok(Some(VadSegment {
            start_s,
            end_s,
            peak_rms,
            mean_rms,
            wav_bytes,
        }))
    }

    /// Push little-endian PCM16 mono bytes and return zero or more completed speech segments.
    pub fn push_pcm_i16(&mut self, pcm_le_bytes: &[u8]) -> Result<Vec<VadSegment>, String> {
        if !pcm_le_bytes.len().is_multiple_of(2) {
            return Err(format!(
                "PCM16 byte stream must have even length, got {}",
                pcm_le_bytes.len()
            ));
        }
        if pcm_le_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let mut samples = Vec::with_capacity(pcm_le_bytes.len() / 2);
        for &pair in pcm_le_bytes.as_chunks::<2>().0 {
            let v = i16::from_le_bytes(pair) as f32 / 32768.0;
            samples.push(v);
        }
        Ok(self.push_samples(&samples))
    }

    /// Push normalized mono `f32` samples (`[-1.0, 1.0]`) and emit completed speech segments.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<VadSegment> {
        if samples.is_empty() {
            return Vec::new();
        }
        self.pending_samples.extend_from_slice(samples);
        let mut emitted = Vec::new();

        while self.pending_samples.len() >= self.frame_len {
            let frame: Vec<f32> = self.pending_samples.drain(..self.frame_len).collect();
            let frame_start_sample = self.total_samples_seen;
            self.total_samples_seen += self.frame_len as u64;

            let (rms, zcr) = Self::frame_rms_zcr(&frame);
            let gate = self.energy_threshold.max(self.noise_floor_rms * 2.8);
            let is_speech = rms >= gate && zcr <= 0.48;

            if !self.in_speech {
                if is_speech {
                    let pre_samples: usize = self.pre_roll.iter().map(Vec::len).sum();
                    self.speech_start_sample =
                        frame_start_sample.saturating_sub(pre_samples as u64);
                    while let Some(prev) = self.pre_roll.pop_front() {
                        self.active_samples.extend_from_slice(&prev);
                    }
                    self.in_speech = true;
                    self.speech_frames = 1;
                    self.silence_frames = 0;
                    self.active_peak_rms = rms;
                    self.active_rms_sum = rms as f64;
                    self.active_frame_count = 1;
                    self.active_samples.extend_from_slice(&frame);
                } else {
                    self.noise_floor_rms = 0.94 * self.noise_floor_rms + 0.06 * rms;
                    if self.pre_roll_frames > 0 {
                        if self.pre_roll.len() >= self.pre_roll_frames {
                            self.pre_roll.pop_front();
                        }
                        self.pre_roll.push_back(frame);
                    }
                }
            } else {
                self.active_samples.extend_from_slice(&frame);
                if rms > self.active_peak_rms {
                    self.active_peak_rms = rms;
                }
                self.active_rms_sum += rms as f64;
                self.active_frame_count += 1;

                if is_speech {
                    self.speech_frames += 1;
                    self.silence_frames = 0;
                } else {
                    self.silence_frames += 1;
                }

                if self.silence_frames >= self.silence_hangover_frames
                    || self.active_samples.len() >= self.max_utterance_samples
                {
                    if let Ok(Some(seg)) = self.finalize_active_segment() {
                        emitted.push(seg);
                    }
                }
            }
        }

        emitted
    }

    /// Flush any currently active utterance (plus residual tail samples) at end of stream.
    pub fn flush(&mut self) -> Result<Option<VadSegment>, String> {
        if !self.pending_samples.is_empty() {
            self.total_samples_seen += self.pending_samples.len() as u64;
            if self.in_speech {
                let tail = std::mem::take(&mut self.pending_samples);
                let (rms, _) = Self::frame_rms_zcr(&tail);
                if rms > self.active_peak_rms {
                    self.active_peak_rms = rms;
                }
                self.active_rms_sum += rms as f64;
                self.active_frame_count += 1;
                self.active_samples.extend_from_slice(&tail);
            } else {
                self.pending_samples.clear();
            }
        }
        self.finalize_active_segment()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_primitives::decode_wav_pcm16;
    use crate::speech_synth::synthesize_text_wav;

    fn wav_to_pcm_i16_bytes(wav_bytes: &[u8]) -> Vec<u8> {
        let (_sr, samples) = decode_wav_pcm16(wav_bytes).unwrap();
        let mut out = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_streaming_vad_segments_utterance_across_chunk_sizes() {
        let speech_wav = synthesize_text_wav("turbine valve", 16000, 135.0, 0.075).unwrap();
        let speech_pcm = wav_to_pcm_i16_bytes(&speech_wav);
        let silence_300ms = vec![0u8; 16000 * 30 / 100 * 2];
        let silence_500ms = vec![0u8; 16000 * 50 / 100 * 2];

        let mut full = Vec::new();
        full.extend_from_slice(&silence_300ms);
        full.extend_from_slice(&speech_pcm);
        full.extend_from_slice(&silence_500ms);

        // Stream with irregular unaligned chunk sizes (e.g. 500 bytes at a time).
        let mut vad = StreamingSpeechVad::new(16000, 20, 0.015, 6, 12, 4, 8.0).unwrap();
        let mut segs = Vec::new();
        for chunk in full.chunks(500) {
            segs.extend(vad.push_pcm_i16(chunk).unwrap());
        }
        if let Some(tail) = vad.flush().unwrap() {
            segs.push(tail);
        }

        assert_eq!(segs.len(), 1);
        assert!(segs[0].start_s >= 0.15 && segs[0].start_s <= 0.45);
        assert!(segs[0].end_s > segs[0].start_s + 0.3);
        assert!(segs[0].peak_rms > 0.15);
        let (sr, decoded) = decode_wav_pcm16(&segs[0].wav_bytes).unwrap();
        assert_eq!(sr, 16000);
        assert!(decoded.len() > 4000);
    }

    #[test]
    fn test_streaming_vad_enforces_max_utterance_and_rejects_bad_inputs() {
        assert!(StreamingSpeechVad::new(4000, 20, 0.02, 5, 10, 2, 5.0).is_err());
        let mut vad = StreamingSpeechVad::new(16000, 20, 0.015, 4, 10, 2, 0.6).unwrap();
        assert!(vad.push_pcm_i16(&[0u8; 3]).is_err());

        // Continuous 1.5s tone should split when max_utterance_s=0.6 is hit.
        let tone: Vec<f32> = (0..24000)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 16000.0).sin())
            .collect();
        let mut segs = vad.push_samples(&tone);
        if let Some(last) = vad.flush().unwrap() {
            segs.push(last);
        }
        assert!(segs.len() >= 2);
    }
}
