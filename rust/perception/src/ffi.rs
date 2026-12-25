//! Zero-Python pure-Rust facade (`rlib`-safe, C/UniFFI & standalone binary ready).
//!
//! Collects all Layer-0 visual, speech, DTW, and synthesis ALUs behind a Python-free
//! struct so Flutter / native Rust daemons can consume the same kernels directly.

use crate::speech_features::{
    dtw_speech_distance_rs, extract_speech_frames_from_wav, extract_speech_frames_from_wav_opts,
    subsequence_dtw_best_match_rs, ExtractedSpeechFrame,
};
use crate::speech_synth::{synthesize_articulatory_wav, synthesize_text_wav};
pub use crate::streaming_vad::{StreamingSpeechVad, VadSegment};
use crate::visual_features::{
    extract_multiscale_patch_descriptors_rgba, extract_natural_regions_from_rgba,
    extract_visual_descriptor_rgba, match_multiscale_patch_bags_rs, ExtractedVisualRegion,
    VisualPatchDescriptor,
};

/// Standalone pure-Rust perception & speech ALU facade (zero PyO3 / GIL dependencies).
///
/// Note (MM-047): This is a Rust `rlib` facade — NOT yet a versioned stable C/UniFFI ABI.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativePerceptionCore;

impl NativePerceptionCore {
    /// Honest ABI stability status (`"experimental"` until C/UniFFI surface is frozen, MM-047).
    pub const fn abi_stability(&self) -> &'static str {
        "experimental"
    }

    /// Returns `false` because this facade is not yet a versioned stable C/UniFFI ABI.
    pub const fn is_stable_c_abi(&self) -> bool {
        false
    }

    /// Extract an L2-normalized 64-D visual appearance descriptor from an RGBA image buffer.
    pub fn visual_descriptor_from_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, String> {
        extract_visual_descriptor_rgba(rgba, width, height)
    }

    /// Propose salient visual foreground regions on textured backgrounds with 64-D descriptors.
    pub fn natural_visual_regions_from_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        min_area: u32,
        max_regions: usize,
    ) -> Result<Vec<ExtractedVisualRegion>, String> {
        extract_natural_regions_from_rgba(rgba, width, height, min_area, max_regions)
    }

    /// Extract multi-scale rotation-, scale-, and occlusion-invariant patch + LIF-SNN descriptors.
    pub fn multiscale_patch_descriptors_from_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        max_patches: usize,
    ) -> Result<Vec<VisualPatchDescriptor>, String> {
        extract_multiscale_patch_descriptors_rgba(rgba, width, height, max_patches)
    }

    /// Trimmed bidirectional Chamfer cosine matcher across patch descriptor bags.
    pub fn match_patch_bags(
        &self,
        query: &[Vec<f32>],
        proto: &[Vec<f32>],
        top_k_ratio: f32,
    ) -> Result<f32, String> {
        match_multiscale_patch_bags_rs(query, proto, top_k_ratio)
    }

    /// Extract speaker-normalized 10 ms cochlear/articulatory frames from WAV bytes.
    pub fn speech_frames_from_wav(
        &self,
        wav_bytes: &[u8],
    ) -> Result<Vec<ExtractedSpeechFrame>, String> {
        extract_speech_frames_from_wav(wav_bytes)
    }

    /// Extract 10 ms cochlear frames with optional spectral noise suppression for noisy audio.
    pub fn speech_frames_from_wav_robust(
        &self,
        wav_bytes: &[u8],
        noise_suppress: bool,
    ) -> Result<Vec<ExtractedSpeechFrame>, String> {
        extract_speech_frames_from_wav_opts(wav_bytes, noise_suppress)
    }

    /// Sakoe-Chiba banded DTW cosine distance across 24-D MFCC+Δ speech sequences.
    pub fn speech_dtw_distance(
        &self,
        seq_a: &[Vec<f32>],
        seq_b: &[Vec<f32>],
        band_ratio: f32,
    ) -> Result<f32, String> {
        dtw_speech_distance_rs(seq_a, seq_b, band_ratio)
    }

    /// Open-begin / open-end subsequence DTW for continuous keyword spotting.
    pub fn speech_subsequence_match(
        &self,
        utterance: &[Vec<f32>],
        template: &[Vec<f32>],
    ) -> Result<(f32, usize, usize), String> {
        subsequence_dtw_best_match_rs(utterance, template)
    }

    /// Synthesize PCM16 WAV speech directly from Layer-1 articulatory manner tokens.
    pub fn synthesize_articulatory_wav(
        &self,
        tokens: &[String],
        sample_rate: u32,
        f0_hz: f32,
        phone_duration_s: f32,
    ) -> Result<Vec<u8>, String> {
        synthesize_articulatory_wav(tokens, sample_rate, f0_hz, phone_duration_s)
    }

    /// Synthesize PCM16 WAV speech directly from text via universal articulatory tokens.
    pub fn synthesize_text_wav(
        &self,
        text: &str,
        sample_rate: u32,
        f0_hz: f32,
        phone_duration_s: f32,
    ) -> Result<Vec<u8>, String> {
        synthesize_text_wav(text, sample_rate, f0_hz, phone_duration_s)
    }

    /// Deterministic 768-D perceptual embedding without requiring Python or ONNX.
    pub fn embed_image_mock(&self, image_bytes: &[u8]) -> Result<Vec<f32>, String> {
        crate::vision_engine::VisionEngine::new()
            .embed(image_bytes)
            .map_err(|e| e.to_string())
    }

    /// 64-bit perceptual difference hash of encoded image bytes.
    pub fn image_perceptual_hash(&self, image_bytes: &[u8]) -> Result<u64, String> {
        crate::vision_engine::VisionEngine::new()
            .frame_hash(image_bytes)
            .map_err(|e| e.to_string())
    }

    /// Construct a stateful streaming VAD & utterance chunker with default or tuned settings.
    #[allow(clippy::too_many_arguments)]
    pub fn new_streaming_vad(
        &self,
        sample_rate: u32,
        frame_ms: usize,
        energy_threshold: f32,
        min_speech_frames: usize,
        silence_hangover_frames: usize,
        pre_roll_frames: usize,
        max_utterance_s: f32,
    ) -> Result<StreamingSpeechVad, String> {
        StreamingSpeechVad::new(
            sample_rate,
            frame_ms,
            energy_threshold,
            min_speech_frames,
            silence_hangover_frames,
            pre_roll_frames,
            max_utterance_s,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_native_perception_core_end_to_end_without_python() {
        let core = NativePerceptionCore;
        let rgba = vec![120u8; 32 * 32 * 4];
        let desc = core.visual_descriptor_from_rgba(&rgba, 32, 32).unwrap();
        assert_eq!(desc.len(), 64);

        let wav = core
            .synthesize_text_wav("turbine valve", 16000, 130.0, 0.07)
            .unwrap();
        let frames = core.speech_frames_from_wav(&wav).unwrap();
        let vecs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
        let self_dtw = core.speech_dtw_distance(&vecs, &vecs, 0.30).unwrap();
        assert!(self_dtw < 1e-4);

        let mut vad = core
            .new_streaming_vad(16000, 20, 0.015, 5, 10, 3, 8.0)
            .unwrap();
        let (_, pcm) = crate::audio_primitives::decode_wav_pcm16(&wav).unwrap();
        let mut segs = vad.push_samples(&pcm);
        if let Some(tail) = vad.flush().unwrap() {
            segs.push(tail);
        }
        assert_eq!(segs.len(), 1);
    }
}
