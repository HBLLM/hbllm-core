//! Unicode-preserving normalization, span-offset tokenization (exact UTF-8 byte ranges
//! for English, Sinhala, Tamil, and unseen scripts — zero English pivoting), and
//! language-neutral `MeaningIr` lowering.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A single token preserving its exact UTF-8 byte span in the *original* input text.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TextSpanToken {
    pub surface: String,
    pub normalized: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub is_word: bool,
    pub script: ScriptTag,
}

/// Coarse Unicode script classification (no hardcoded dictionaries or keywords).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptTag {
    Latin,
    Sinhala,
    Tamil,
    Numeric,
    Punctuation,
    Symbol,
    Other,
}

fn classify_char_script(c: char) -> ScriptTag {
    let cp = c as u32;
    if (0x0D80..=0x0DFF).contains(&cp) {
        ScriptTag::Sinhala
    } else if (0x0B80..=0x0BFF).contains(&cp) {
        ScriptTag::Tamil
    } else if c.is_ascii_digit() || c.is_numeric() {
        ScriptTag::Numeric
    } else if c.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&cp) {
        ScriptTag::Latin
    } else if c.is_ascii_punctuation() || cp == 0x2013 || cp == 0x2014 {
        ScriptTag::Punctuation
    } else if c.is_alphabetic() || is_combining_mark(c) {
        ScriptTag::Other
    } else {
        ScriptTag::Symbol
    }
}

/// Preserves Sinhala/Tamil virama & vowel signs (combining marks) attached to base letters.
fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0B82..=0x0B83
            | 0x0BBE..=0x0BCD
            | 0x0BD7
            | 0x0D81..=0x0D83
            | 0x0DCA
            | 0x0DCF..=0x0DDF
            | 0x0DF2..=0x0DF3
            | 0x200C
            | 0x200D
    )
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || is_combining_mark(c) || c == '_'
}

/// Normalize a token conservatively (preserving Sinhala/Tamil combining marks, ZWNJ/ZWJ,
/// and non-Latin codepoints verbatim; only ASCII uppercase folds to lowercase).
pub fn normalize_token_preserve_unicode(surface: &str) -> String {
    surface
        .chars()
        .map(|c| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c
            }
        })
        .collect()
}

/// Tokenize UTF-8 text into exact original-byte-range tokens (zero English pivoting!).
pub fn tokenize_with_spans(input: &str) -> Vec<TextSpanToken> {
    let mut out = Vec::new();
    let mut iter = input.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        if ch.is_whitespace() {
            continue;
        }
        if is_word_char(ch) {
            let mut end = start + ch.len_utf8();
            let mut script = classify_char_script(ch);
            while let Some(&(next_idx, next_ch)) = iter.peek() {
                if !is_word_char(next_ch) {
                    break;
                }
                if script == ScriptTag::Numeric && !next_ch.is_numeric() {
                    script = classify_char_script(next_ch);
                }
                end = next_idx + next_ch.len_utf8();
                iter.next();
            }
            let surface = input[start..end].to_string();
            let normalized = normalize_token_preserve_unicode(&surface);
            out.push(TextSpanToken {
                surface,
                normalized,
                byte_start: start,
                byte_end: end,
                is_word: true,
                script,
            });
        } else {
            let end = start + ch.len_utf8();
            let surface = input[start..end].to_string();
            out.push(TextSpanToken {
                normalized: surface.clone(),
                surface,
                byte_start: start,
                byte_end: end,
                is_word: false,
                script: classify_char_script(ch),
            });
        }
    }
    out
}

/// Language-neutral intermediate representation retaining original spans & language tag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeaningIr {
    pub language_tag: String,
    pub original_text_digest: String,
    pub tokens: Vec<TextSpanToken>,
    pub slots: BTreeMap<String, TextSpanToken>,
    pub dominant_script: ScriptTag,
}

/// Lower raw multilingual text into a language-neutral `MeaningIr` preserving original byte spans.
pub fn lower_to_meaning_ir(text: &str, language_tag: Option<&str>) -> MeaningIr {
    let tokens = tokenize_with_spans(text);
    let mut script_counts: BTreeMap<String, (ScriptTag, usize)> = BTreeMap::new();
    for t in &tokens {
        if t.is_word {
            let key = format!("{:?}", t.script);
            let entry = script_counts.entry(key).or_insert((t.script, 0));
            entry.1 += 1;
        }
    }
    let dominant_script = script_counts
        .into_values()
        .max_by_key(|(_, count)| *count)
        .map(|(tag, _)| tag)
        .unwrap_or(ScriptTag::Other);

    let inferred_lang = match language_tag {
        Some(l) if !l.is_empty() => l.to_string(),
        _ => match dominant_script {
            ScriptTag::Sinhala => "si".to_string(),
            ScriptTag::Tamil => "ta".to_string(),
            ScriptTag::Latin => "und-Latn".to_string(),
            _ => "und".to_string(),
        },
    };

    MeaningIr {
        language_tag: inferred_lang,
        original_text_digest: blake3::hash(text.as_bytes()).to_hex().to_string(),
        tokens,
        slots: BTreeMap::new(),
        dominant_script,
    }
}

/// Declarative per-language profile (zero hardcoded grammar/word lists in Rust control flow).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LanguageProfile {
    pub language_tag: String,
    pub script: ScriptTag,
    pub preserve_combining_marks: bool,
    pub fold_ascii_case: bool,
    pub right_to_left: bool,
}

impl LanguageProfile {
    /// Generic script-agnostic fallback profile for unseen languages/scripts.
    pub fn for_language(tag: &str, script: ScriptTag) -> Self {
        let rtl = matches!(tag, "ar" | "he" | "fa" | "ur");
        Self {
            language_tag: tag.to_string(),
            script,
            preserve_combining_marks: true,
            fold_ascii_case: matches!(script, ScriptTag::Latin),
            right_to_left: rtl,
        }
    }
}

/// Single learned lexical sense binding a surface form to a language-neutral `sense_id`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LexicalSenseEntry {
    pub language_tag: String,
    pub surface_normalized: String,
    pub sense_id: String,
    pub symbol_id: String,
    #[serde(default = "default_sense_weight")]
    pub prior_weight: f64,
}

fn default_sense_weight() -> f64 {
    1.0
}

/// Pure-data multilingual lexical index supporting homonyms (preserves ALL candidate senses).
///
/// Indexes strictly by `(language_tag, normalized_surface)` — zero English pivoting.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LexicalIndex {
    entries: BTreeMap<(String, String), Vec<LexicalSenseEntry>>,
    profiles: BTreeMap<String, LanguageProfile>,
}

impl LexicalIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_profile(&mut self, profile: LanguageProfile) {
        self.profiles.insert(profile.language_tag.clone(), profile);
    }

    pub fn profile(&self, language_tag: &str) -> Option<&LanguageProfile> {
        self.profiles.get(language_tag)
    }

    pub fn insert_sense(&mut self, entry: LexicalSenseEntry) {
        let key = (entry.language_tag.clone(), entry.surface_normalized.clone());
        self.entries.entry(key).or_default().push(entry);
    }

    /// Return ALL candidate senses for `(language_tag, surface)` (never drops homonyms).
    pub fn lookup_senses(&self, language_tag: &str, surface: &str) -> &[LexicalSenseEntry] {
        let norm = normalize_token_preserve_unicode(surface);
        self.entries
            .get(&(language_tag.to_string(), norm))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// `MeaningIr` paired with per-token candidate senses and language profile (zero English pivot).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeaningWithSenses {
    pub ir: MeaningIr,
    pub profile: LanguageProfile,
    /// Ordered candidate senses aligned 1:1 with `ir.tokens`.
    pub token_senses: Vec<Vec<LexicalSenseEntry>>,
}

/// Lower raw multilingual text using a learned `LexicalIndex`, preserving ALL homonym senses
/// and original UTF-8 byte spans for English, Sinhala, Tamil, and unseen scripts.
pub fn lower_with_lexicon(
    text: &str,
    language_tag: Option<&str>,
    lexicon: &LexicalIndex,
) -> MeaningWithSenses {
    let ir = lower_to_meaning_ir(text, language_tag);
    let profile = lexicon
        .profile(&ir.language_tag)
        .cloned()
        .unwrap_or_else(|| LanguageProfile::for_language(&ir.language_tag, ir.dominant_script));
    let token_senses = ir
        .tokens
        .iter()
        .map(|tok| {
            if tok.is_word {
                lexicon
                    .lookup_senses(&ir.language_tag, &tok.surface)
                    .to_vec()
            } else {
                Vec::new()
            }
        })
        .collect();
    MeaningWithSenses {
        ir,
        profile,
        token_senses,
    }
}
