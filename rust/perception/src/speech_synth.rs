//! Pure-Rust Layer-0 Klatt-inspired formant/articulatory speech synthesizer.
//!
//! Synthesizes natural-sounding voiced/unvoiced phonetic waveforms directly from
//! HBLLM's 9 universal Layer-1 articulatory classes (`phonetic_priors.yaml`) or raw
//! text — with zero external TTS models, zero `unsafe` blocks, and zero Python/GIL deps.

use std::f32::consts::PI;

use crate::audio_primitives::encode_wav_pcm16;

#[derive(Debug, Clone, Copy)]
struct ArticulatoryTarget {
    f1_hz: f32,
    bw1_hz: f32,
    g1: f32,
    f2_hz: f32,
    bw2_hz: f32,
    g2: f32,
    f3_hz: f32,
    bw3_hz: f32,
    g3: f32,
    voiced_gain: f32,
    noise_gain: f32,
    dur_scale: f32,
    is_plosive: bool,
    is_silence: bool,
}

fn target_for_class(cls: &str) -> ArticulatoryTarget {
    match cls.trim().to_ascii_lowercase().as_str() {
        "silence" | "pause" => ArticulatoryTarget {
            f1_hz: 300.0,
            bw1_hz: 100.0,
            g1: 0.0,
            f2_hz: 1200.0,
            bw2_hz: 200.0,
            g2: 0.0,
            f3_hz: 2500.0,
            bw3_hz: 300.0,
            g3: 0.0,
            voiced_gain: 0.0,
            noise_gain: 0.0,
            dur_scale: 0.70,
            is_plosive: false,
            is_silence: true,
        },
        "vowel_open" => ArticulatoryTarget {
            f1_hz: 730.0,
            bw1_hz: 90.0,
            g1: 1.0,
            f2_hz: 1090.0,
            bw2_hz: 110.0,
            g2: 0.72,
            f3_hz: 2440.0,
            bw3_hz: 150.0,
            g3: 0.25,
            voiced_gain: 1.0,
            noise_gain: 0.0,
            dur_scale: 1.25,
            is_plosive: false,
            is_silence: false,
        },
        "vowel_front" => ArticulatoryTarget {
            f1_hz: 340.0,
            bw1_hz: 70.0,
            g1: 0.85,
            f2_hz: 2150.0,
            bw2_hz: 120.0,
            g2: 0.85,
            f3_hz: 2950.0,
            bw3_hz: 160.0,
            g3: 0.35,
            voiced_gain: 1.0,
            noise_gain: 0.0,
            dur_scale: 1.15,
            is_plosive: false,
            is_silence: false,
        },
        "vowel_back" => ArticulatoryTarget {
            f1_hz: 380.0,
            bw1_hz: 75.0,
            g1: 1.0,
            f2_hz: 780.0,
            bw2_hz: 95.0,
            g2: 0.65,
            f3_hz: 2300.0,
            bw3_hz: 150.0,
            g3: 0.15,
            voiced_gain: 1.0,
            noise_gain: 0.0,
            dur_scale: 1.15,
            is_plosive: false,
            is_silence: false,
        },
        "nasal" => ArticulatoryTarget {
            f1_hz: 280.0,
            bw1_hz: 65.0,
            g1: 1.0,
            f2_hz: 1050.0,
            bw2_hz: 160.0,
            g2: 0.22,
            f3_hz: 2200.0,
            bw3_hz: 220.0,
            g3: 0.08,
            voiced_gain: 0.72,
            noise_gain: 0.0,
            dur_scale: 0.95,
            is_plosive: false,
            is_silence: false,
        },
        "fricative_sibilant" => ArticulatoryTarget {
            f1_hz: 1800.0,
            bw1_hz: 400.0,
            g1: 0.10,
            f2_hz: 3900.0,
            bw2_hz: 700.0,
            g2: 0.90,
            f3_hz: 5400.0,
            bw3_hz: 900.0,
            g3: 1.0,
            voiced_gain: 0.0,
            noise_gain: 0.90,
            dur_scale: 1.0,
            is_plosive: false,
            is_silence: false,
        },
        "fricative_soft" => ArticulatoryTarget {
            f1_hz: 1200.0,
            bw1_hz: 350.0,
            g1: 0.25,
            f2_hz: 2200.0,
            bw2_hz: 600.0,
            g2: 0.65,
            f3_hz: 3600.0,
            bw3_hz: 800.0,
            g3: 0.55,
            voiced_gain: 0.0,
            noise_gain: 0.65,
            dur_scale: 0.90,
            is_plosive: false,
            is_silence: false,
        },
        "plosive_burst" => ArticulatoryTarget {
            f1_hz: 600.0,
            bw1_hz: 220.0,
            g1: 0.35,
            f2_hz: 1650.0,
            bw2_hz: 420.0,
            g2: 0.75,
            f3_hz: 3100.0,
            bw3_hz: 650.0,
            g3: 0.60,
            voiced_gain: 0.25,
            noise_gain: 0.95,
            dur_scale: 0.65,
            is_plosive: true,
            is_silence: false,
        },
        // liquid_glide or default voiced approximant
        _ => ArticulatoryTarget {
            f1_hz: 450.0,
            bw1_hz: 85.0,
            g1: 0.90,
            f2_hz: 1450.0,
            bw2_hz: 130.0,
            g2: 0.70,
            f3_hz: 2450.0,
            bw3_hz: 170.0,
            g3: 0.28,
            voiced_gain: 0.85,
            noise_gain: 0.05,
            dur_scale: 0.85,
            is_plosive: false,
            is_silence: false,
        },
    }
}

#[derive(Debug, Clone, Copy)]
struct BiquadBandpass {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadBandpass {
    fn new(center_hz: f32, bw_hz: f32, sr: f32) -> Self {
        let fc = center_hz.clamp(80.0, sr * 0.45);
        let q = (fc / bw_hz.max(40.0)).clamp(0.5, 25.0);
        let w0 = 2.0 * PI * fc / sr;
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

#[inline]
fn unicode_char_articulatory_class(ch: char) -> Option<&'static str> {
    if ch.is_ascii_alphabetic() {
        return Some(single_char_class(ch.to_ascii_lowercase() as u8));
    }
    let cp = ch as u32;
    // Sinhala block (U+0D80..U+0DFF)
    if (0x0D80..=0x0DFF).contains(&cp) {
        return match cp {
            0x0DCA | 0x200D => None, // virama hal kirima / ZWJ suppresses inherent vowel
            0x0D82 | 0x0D83 | 0x0D9E | 0x0DA4 | 0x0DAB | 0x0DB1 | 0x0DB8 | 0x0D9F | 0x0DA5
            | 0x0DB9 => Some("nasal"),
            0x0D89..=0x0D90 | 0x0DD2..=0x0DD4 | 0x0DD9..=0x0DDB => Some("vowel_front"),
            0x0D91..=0x0D96 | 0x0DD6 | 0x0DDC..=0x0DDF | 0x0DF2 | 0x0DF3 => Some("vowel_back"),
            0x0D85..=0x0D88 | 0x0DCF..=0x0DD1 | 0x0DD8 => Some("vowel_open"),
            0x0DC1..=0x0DC3 => Some("fricative_sibilant"),
            0x0DC4 | 0x0DC6 => Some("fricative_soft"),
            0x0DBA | 0x0DBB | 0x0DBD | 0x0DC0 | 0x0DC5 => Some("liquid_glide"),
            0x0D9A..=0x0DC6 => Some("plosive_burst"),
            _ => None,
        };
    }
    // Tamil block (U+0B80..U+0BFF)
    if (0x0B80..=0x0BFF).contains(&cp) {
        return match cp {
            0x0BCD => None, // pulli (virama)
            0x0B82 | 0x0B99 | 0x0B9E | 0x0BA3 | 0x0BA8..=0x0BAA => Some("nasal"),
            0x0B87..=0x0B8A | 0x0BC0 | 0x0BC6..=0x0BC8 | 0x0BBF => Some("vowel_front"),
            0x0B8E..=0x0B94 | 0x0BC1 | 0x0BC2 | 0x0BCA..=0x0BCC => Some("vowel_back"),
            0x0B85 | 0x0B86 | 0x0BBE => Some("vowel_open"),
            0x0B9A | 0x0BB6..=0x0BB8 => Some("fricative_sibilant"),
            0x0B83 | 0x0BB9 => Some("fricative_soft"),
            0x0BAF..=0x0BB5 => Some("liquid_glide"),
            0x0B95..=0x0BA4 => Some("plosive_burst"),
            _ => None,
        };
    }
    None
}

/// Language-agnostic grapheme/manner mapper (`en` / `si` / `ta`) matching Python.
pub fn text_to_articulatory_tokens_rs(text: &str) -> Vec<String> {
    let mut seq: Vec<String> = Vec::new();
    for raw_word in text.split_whitespace() {
        let chars: Vec<char> = raw_word.chars().collect();
        let mut word_seq: Vec<&'static str> = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if ch.is_ascii_alphabetic() && i + 1 < chars.len() && chars[i + 1].is_ascii_alphabetic()
            {
                let a = ch.to_ascii_lowercase();
                let b = chars[i + 1].to_ascii_lowercase();
                let dig = match (a, b) {
                    ('s', 'h') | ('c', 'h') | ('z', 'h') => Some("fricative_sibilant"),
                    ('t', 'h') | ('p', 'h') | ('g', 'h') => Some("fricative_soft"),
                    ('n', 'g') => Some("nasal"),
                    _ => None,
                };
                if let Some(cls) = dig {
                    if word_seq.last().copied() != Some(cls) {
                        word_seq.push(cls);
                    }
                    i += 2;
                    continue;
                }
            }
            if let Some(cls) = unicode_char_articulatory_class(ch) {
                if word_seq.last().copied() != Some(cls) {
                    word_seq.push(cls);
                }
                // Inherent schwa/open vowel after Indic consonant unless followed by vowel sign or virama
                let cp = ch as u32;
                let is_si_cons = (0x0D9A..=0x0DC6).contains(&cp);
                let is_ta_cons = (0x0B95..=0x0BB9).contains(&cp);
                if is_si_cons || is_ta_cons {
                    let next_mod = chars.get(i + 1).copied().map(|n| n as u32).unwrap_or(0);
                    let has_si_sign = (0x0DCA..=0x0DDF).contains(&next_mod)
                        || (0x0DF2..=0x0DF3).contains(&next_mod);
                    let has_ta_sign = (0x0BBE..=0x0BCD).contains(&next_mod);
                    if !(has_si_sign || has_ta_sign)
                        && word_seq.last().copied() != Some("vowel_open")
                    {
                        word_seq.push("vowel_open");
                    }
                }
            }
            i += 1;
        }
        if word_seq.is_empty() {
            continue;
        }
        if !seq.is_empty() && seq.last().map(String::as_str) != Some("silence") {
            seq.push("silence".to_string());
        }
        for tok in word_seq {
            seq.push(tok.to_string());
        }
    }
    seq
}

#[inline]
fn single_char_class(ch: u8) -> &'static str {
    match ch {
        b's' | b'z' | b'x' => "fricative_sibilant",
        b'f' | b'v' | b'h' => "fricative_soft",
        b'm' | b'n' => "nasal",
        b'p' | b'b' | b't' | b'd' | b'k' | b'g' | b'c' | b'q' => "plosive_burst",
        b'l' | b'r' | b'w' | b'y' | b'j' => "liquid_glide",
        b'i' | b'e' => "vowel_front",
        b'o' | b'u' => "vowel_back",
        _ => "vowel_open",
    }
}

/// Synthesize PCM float32 waveform in `[-1.0, 1.0]` from universal articulatory manner tokens.
pub fn synthesize_articulatory_pcm(
    tokens: &[String],
    sample_rate: u32,
    f0_hz: f32,
    phone_duration_s: f32,
) -> Result<Vec<f32>, String> {
    if tokens.is_empty() {
        return Err("articulatory token list must be non-empty".to_string());
    }
    if sample_rate < 8000 {
        return Err(format!("sample_rate must be >= 8000 Hz, got {sample_rate}"));
    }
    if !f0_hz.is_finite() || !(50.0..=500.0).contains(&f0_hz) {
        return Err(format!("f0_hz must be in [50, 500], got {f0_hz}"));
    }
    if !phone_duration_s.is_finite() || !(0.02..=0.40).contains(&phone_duration_s) {
        return Err(format!(
            "phone_duration_s must be in [0.02, 0.40], got {phone_duration_s}"
        ));
    }

    let sr = sample_rate as f32;
    let total_phones = tokens.len();
    let fade_samples = ((0.008 * sr) as usize).max(4);
    let mut all_samples: Vec<f32> =
        Vec::with_capacity(tokens.len() * (sr * phone_duration_s) as usize);

    let mut phase = 0.0_f32;
    let mut prng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut prev_noise = 0.0_f32;

    for (idx, tok) in tokens.iter().enumerate() {
        let tgt = target_for_class(tok);
        let n_samp =
            ((phone_duration_s * tgt.dur_scale * sr).round() as usize).max(fade_samples * 2);
        let mut bp1 = BiquadBandpass::new(tgt.f1_hz, tgt.bw1_hz, sr);
        let mut bp2 = BiquadBandpass::new(tgt.f2_hz, tgt.bw2_hz, sr);
        let mut bp3 = BiquadBandpass::new(tgt.f3_hz, tgt.bw3_hz, sr);

        let decline = 1.0 - 0.12 * (idx as f32 / (total_phones.max(1) as f32));
        let eff_f0 = f0_hz * decline;

        for s_idx in 0..n_samp {
            if tgt.is_silence {
                all_samples.push(0.0);
                continue;
            }

            let u = (s_idx as f32) / (n_samp as f32);
            let env = if tgt.is_plosive {
                if u < 0.35 {
                    0.04
                } else {
                    let rel = (u - 0.35) / 0.65;
                    (-4.0 * rel).exp()
                }
            } else {
                let ramp_in = if s_idx < fade_samples {
                    0.5 * (1.0 - (PI * (s_idx as f32) / (fade_samples as f32)).cos())
                } else {
                    1.0
                };
                let rem = n_samp - 1 - s_idx;
                let ramp_out = if rem < fade_samples {
                    0.5 * (1.0 - (PI * (rem as f32) / (fade_samples as f32)).cos())
                } else {
                    1.0
                };
                ramp_in * ramp_out
            };

            // Glottal-like harmonic source (rich sawtooth harmonics + fundamental)
            phase += eff_f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let saw = 2.0 * phase - 1.0;
            let glottal = 0.55 * (2.0 * PI * phase).sin() + 0.45 * saw;

            // Deterministic broadband noise source (+ mild pre-differencing for high frication)
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let white = (((prng >> 33) as u32) as f32) / 1_073_741_823.5 - 1.0;
            let diff_noise = white - 0.65 * prev_noise;
            prev_noise = white;

            let exc = tgt.voiced_gain * glottal + tgt.noise_gain * diff_noise;
            let f_out = tgt.g1 * bp1.step(exc) + tgt.g2 * bp2.step(exc) + tgt.g3 * bp3.step(exc);
            all_samples.push(env * f_out);
        }
    }

    let peak = all_samples
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if peak > 1e-6 {
        let scale = 0.85 / peak;
        for v in &mut all_samples {
            *v = (*v * scale).clamp(-1.0, 1.0);
        }
    }
    Ok(all_samples)
}

/// Synthesize PCM16 WAV bytes from universal articulatory manner tokens.
pub fn synthesize_articulatory_wav(
    tokens: &[String],
    sample_rate: u32,
    f0_hz: f32,
    phone_duration_s: f32,
) -> Result<Vec<u8>, String> {
    let samples = synthesize_articulatory_pcm(tokens, sample_rate, f0_hz, phone_duration_s)?;
    encode_wav_pcm16(&samples, sample_rate)
}

/// Synthesize PCM16 WAV bytes directly from text via universal articulatory manner tokens.
pub fn synthesize_text_wav(
    text: &str,
    sample_rate: u32,
    f0_hz: f32,
    phone_duration_s: f32,
) -> Result<Vec<u8>, String> {
    let tokens = text_to_articulatory_tokens_rs(text);
    if tokens.is_empty() {
        return Err("text contains no pronounceable alphabetic tokens".to_string());
    }
    synthesize_articulatory_wav(&tokens, sample_rate, f0_hz, phone_duration_s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech_features::extract_speech_frames_from_wav;

    #[test]
    fn test_articulatory_synth_spectral_contrast_and_roundtrip() {
        let sib = synthesize_articulatory_wav(
            &[
                "fricative_sibilant".to_string(),
                "fricative_sibilant".to_string(),
            ],
            16000,
            140.0,
            0.09,
        )
        .unwrap();
        let vow = synthesize_articulatory_wav(
            &["vowel_back".to_string(), "vowel_back".to_string()],
            16000,
            140.0,
            0.09,
        )
        .unwrap();

        let f_sib = extract_speech_frames_from_wav(&sib).unwrap();
        let f_vow = extract_speech_frames_from_wav(&vow).unwrap();
        let high_sib = f_sib.iter().map(|f| f.high_ratio).sum::<f32>() / (f_sib.len() as f32);
        let high_vow = f_vow.iter().map(|f| f.high_ratio).sum::<f32>() / (f_vow.len() as f32);
        assert!(high_sib > high_vow + 0.25, "sib={high_sib}, vow={high_vow}");

        let turb_wav = synthesize_text_wav("turbine valve", 16000, 130.0, 0.075).unwrap();
        let f_turb = extract_speech_frames_from_wav(&turb_wav).unwrap();
        assert!(f_turb.len() >= 30);

        let si_wav = synthesize_text_wav("වතුර උෂ්ණත්වය", 16000, 130.0, 0.075).unwrap();
        let ta_wav = synthesize_text_wav("தண்ணீர் வெப்பநிலை", 16000, 130.0, 0.075).unwrap();
        assert!(si_wav.len() > 2000 && ta_wav.len() > 2000);
    }
}
