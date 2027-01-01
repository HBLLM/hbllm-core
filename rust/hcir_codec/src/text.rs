//! Unicode-preserving normalization, span-offset tokenization (exact UTF-8 byte ranges
//! for English, Sinhala, Tamil, and unseen scripts — zero English pivoting), and
//! language-neutral `MeaningIr` lowering.

use std::collections::{BTreeMap, BTreeSet};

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

/// Preserves Sinhala, Tamil, Arabic, Hebrew, Devanagari, Indic, Thai, Lao, Tibetan,
/// Myanmar, Khmer, and Latin combining marks attached to base letters (M1 enum unchanged).
pub fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F      // Combining Diacritical Marks (Latin/Cyrillic/Greek)
            | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7 // Hebrew
            | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED // Arabic
            | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 // Devanagari
            | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09CD | 0x09D7 | 0x09E2..=0x09E3 // Bengali
            | 0x0A01..=0x0A03 | 0x0A3C | 0x0A3E..=0x0A51 // Gurmukhi
            | 0x0A81..=0x0A83 | 0x0ABC | 0x0ABE..=0x0ACD | 0x0AE2..=0x0AE3 // Gujarati
            | 0x0B01..=0x0B03 | 0x0B3C | 0x0B3E..=0x0B4D | 0x0B56..=0x0B57 // Oriya
            | 0x0B82..=0x0B83 | 0x0BBE..=0x0BCD | 0x0BD7 // Tamil
            | 0x0C00..=0x0C04 | 0x0C3E..=0x0C4D | 0x0C55..=0x0C56 // Telugu
            | 0x0C81..=0x0C83 | 0x0CBC | 0x0CBE..=0x0CCD | 0x0CD5..=0x0CD6 // Kannada
            | 0x0D00..=0x0D03 | 0x0D3B..=0x0D4D | 0x0D57 // Malayalam
            | 0x0D81..=0x0D83 | 0x0DCA | 0x0DCF..=0x0DDF | 0x0DF2..=0x0DF3 // Sinhala
            | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E // Thai
            | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECD // Lao
            | 0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F71..=0x0F84 | 0x0F86..=0x0F87 | 0x0F8D..=0x0FBC // Tibetan
            | 0x102B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060 | 0x1062..=0x1064 | 0x1067..=0x106D | 0x1071..=0x1074 | 0x1082..=0x108D // Myanmar
            | 0x17B4..=0x17D3 | 0x17DD // Khmer
            | 0x200C
            | 0x200D
    )
}

/// Additive fine-grained Unicode script tag name (keeps M1-frozen `ScriptTag` enum untouched).
pub fn detect_unicode_script_name(c: char) -> &'static str {
    let cp = c as u32;
    match cp {
        0x0D80..=0x0DFF => "sinhala",
        0x0B80..=0x0BFF => "tamil",
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF => "arabic",
        0x0590..=0x05FF => "hebrew",
        0x0900..=0x097F => "devanagari",
        0x0980..=0x09FF => "bengali",
        0x0C00..=0x0C7F => "telugu",
        0x0C80..=0x0CFF => "kannada",
        0x0D00..=0x0D7F => "malayalam",
        0x0E00..=0x0E7F => "thai",
        0x1000..=0x109F => "myanmar",
        0x1780..=0x17FF => "khmer",
        0x1200..=0x137F => "ethiopic",
        0x0530..=0x058F => "armenian",
        0x10A0..=0x10FF => "georgian",
        0x0400..=0x04FF => "cyrillic",
        0x0370..=0x03FF => "greek",
        0x3040..=0x309F => "hiragana",
        0x30A0..=0x30FF => "katakana",
        0xAC00..=0xD7AF => "hangul",
        0x4E00..=0x9FFF | 0x3400..=0x4DBF => "han",
        0x0041..=0x005A | 0x0061..=0x007A | 0x00C0..=0x024F => "latin",
        _ if c.is_numeric() => "numeric",
        _ if c.is_ascii_punctuation() => "punctuation",
        _ => "other",
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || is_combining_mark(c) || c == '_'
}

/// Normalize a token using Unicode lowercase folding while preserving Indic/Sinhala/Tamil/
/// Arabic combining marks, ZWNJ/ZWJ, and non-cased scripts verbatim.
pub fn normalize_token_preserve_unicode(surface: &str) -> String {
    let mut out = String::with_capacity(surface.len());
    for c in surface.chars() {
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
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

/// Lifecycle status of a lexical sense entry (matching Python `ontology_store.py`).
#[derive(
    Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SenseStatus {
    #[default]
    Active,
    Deprecated,
    Retired,
    Superseded,
}

/// Single learned lexical sense binding a surface form to a language-neutral `sense_id`.
/// Keeps `confidence` strictly separate from `prior_weight` and tracks durable lifecycle,
/// provenance, deduplicated evidence support, relations, pronunciations, and byte spans.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LexicalSenseEntry {
    pub language_tag: String,
    pub surface_normalized: String,
    pub sense_id: String,
    pub symbol_id: String,
    #[serde(default = "default_sense_weight")]
    pub prior_weight: f64,
    #[serde(default = "default_sense_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub status: SenseStatus,
    #[serde(default = "default_sense_revision")]
    pub revision: u64,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub support_count: u64,
    #[serde(default)]
    pub seen_evidence_ids: BTreeSet<String>,
    #[serde(default)]
    pub synset_id: Option<String>,
    #[serde(default)]
    pub hypernyms: Vec<String>,
    #[serde(default)]
    pub synonyms: Vec<String>,
    #[serde(default)]
    pub antonyms: Vec<String>,
    #[serde(default)]
    pub thematic_frames: Vec<String>,
    #[serde(default)]
    pub pronunciations: Vec<String>,
    #[serde(default)]
    pub byte_spans: Vec<(usize, usize)>,
    #[serde(default)]
    pub aligned_sense_ids: Vec<String>,
    #[serde(default)]
    pub inflection_of: Option<String>,
    #[serde(default)]
    pub transliteration_of: Option<String>,
}

impl Default for LexicalSenseEntry {
    fn default() -> Self {
        Self {
            language_tag: String::new(),
            surface_normalized: String::new(),
            sense_id: String::new(),
            symbol_id: String::new(),
            prior_weight: 1.0,
            confidence: 1.0,
            status: SenseStatus::Active,
            revision: 1,
            source: String::new(),
            support_count: 0,
            seen_evidence_ids: BTreeSet::new(),
            synset_id: None,
            hypernyms: Vec::new(),
            synonyms: Vec::new(),
            antonyms: Vec::new(),
            thematic_frames: Vec::new(),
            pronunciations: Vec::new(),
            byte_spans: Vec::new(),
            aligned_sense_ids: Vec::new(),
            inflection_of: None,
            transliteration_of: None,
        }
    }
}

fn default_sense_weight() -> f64 {
    1.0
}

fn default_sense_confidence() -> f64 {
    1.0
}

fn default_sense_revision() -> u64 {
    1
}

fn sort_senses_deterministic(list: &mut [LexicalSenseEntry]) {
    // Active entries first, then confidence DESC, prior_weight DESC, stable tie-break sense_id ASC.
    list.sort_by(|a, b| {
        (a.status != SenseStatus::Active)
            .cmp(&(b.status != SenseStatus::Active))
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| b.prior_weight.total_cmp(&a.prior_weight))
            .then_with(|| a.sense_id.cmp(&b.sense_id))
    });
}

fn merge_unique_sorted(dst: &mut Vec<String>, src: &[String]) {
    let mut set: BTreeSet<String> = dst.iter().cloned().collect();
    for s in src {
        let t = s.trim();
        if !t.is_empty() {
            set.insert(t.to_string());
        }
    }
    *dst = set.into_iter().collect();
}

fn merge_unique_spans(dst: &mut Vec<(usize, usize)>, src: &[(usize, usize)]) {
    let mut set: BTreeSet<(usize, usize)> = dst.iter().copied().collect();
    for &(s, e) in src {
        if s <= e {
            set.insert((s, e));
        }
    }
    *dst = set.into_iter().collect();
}

/// Normalize a language tag consistently (trimmed + ASCII lowercase, matching Python
/// `language.strip().lower()`). Preserves non-ASCII/private-use subtags verbatim.
pub fn normalize_language_tag(tag: &str) -> String {
    tag.trim().to_ascii_lowercase()
}

/// Centralized lifecycle transition table (`R4`).
/// Direct reactivation from ANY inactive state (`Deprecated`, `Retired`, `Superseded`) back to
/// `Active`, as well as indirect escape paths out of `Retired`/`Superseded` (e.g.
/// `Retired -> Deprecated -> Active`), are forbidden in `revise_sense` and require
/// [`LexicalIndex::reactivate_sense_authorized`] with a verified principal, reason, and audit ref.
pub fn is_allowed_direct_transition(from: SenseStatus, to: SenseStatus) -> bool {
    match from {
        SenseStatus::Active => true,
        SenseStatus::Deprecated => matches!(
            to,
            SenseStatus::Deprecated | SenseStatus::Retired | SenseStatus::Superseded
        ),
        SenseStatus::Retired => to == SenseStatus::Retired,
        SenseStatus::Superseded => to == SenseStatus::Superseded,
    }
}

/// Immutable audit record appended on every authorized lexical reactivation (`R4`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LexicalAuditEntry {
    pub sense_id: String,
    pub from_status: SenseStatus,
    pub to_status: SenseStatus,
    pub principal: String,
    pub reason: String,
    pub audit_ref: String,
    pub revision_after: u64,
}

#[derive(Serialize, Deserialize)]
struct SerializedLexicalBucket {
    language_tag: String,
    surface_normalized: String,
    senses: Vec<LexicalSenseEntry>,
}

fn validate_entry_invariants(
    entry: &LexicalSenseEntry,
    expected_lang: &str,
    expected_surf: &str,
) -> Result<(), String> {
    let entry_lang = normalize_language_tag(&entry.language_tag);
    let entry_surf = normalize_token_preserve_unicode(entry.surface_normalized.trim());
    if entry_lang.is_empty() || entry_surf.is_empty() || entry.sense_id.trim().is_empty() {
        return Err(
            "lexical sense requires non-empty language_tag, surface_normalized, and sense_id"
                .into(),
        );
    }
    if entry_lang != expected_lang || entry_surf != expected_surf {
        return Err(format!(
            "lexical_bucket_mismatch: entry ({entry_lang:?}, {entry_surf:?}) disagrees with bucket ({expected_lang:?}, {expected_surf:?})"
        ));
    }
    if !entry.confidence.is_finite() || !(0.0..=1.0).contains(&entry.confidence) {
        return Err(format!(
            "confidence must be finite in [0, 1], got {}",
            entry.confidence
        ));
    }
    if !entry.prior_weight.is_finite() || entry.prior_weight < 0.0 {
        return Err(format!(
            "prior_weight must be finite and >= 0, got {}",
            entry.prior_weight
        ));
    }
    if entry.support_count < entry.seen_evidence_ids.len() as u64 {
        return Err(format!(
            "invalid_evidence_count: sense {:?} support_count={} < seen_evidence_ids={}",
            entry.sense_id,
            entry.support_count,
            entry.seen_evidence_ids.len()
        ));
    }
    for &(s, e) in &entry.byte_spans {
        if s > e {
            return Err(format!("invalid byte span ({s}, {e})"));
        }
    }
    Ok(())
}

fn validate_all_hypernym_acyclic(
    map: &BTreeMap<(String, String), Vec<LexicalSenseEntry>>,
) -> Result<(), String> {
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for list in map.values() {
        for e in list {
            let slot = adj.entry(e.sense_id.as_str()).or_default();
            for h in &e.hypernyms {
                if h == &e.sense_id {
                    return Err(format!("hypernym cycle detected: {} -> {h}", e.sense_id));
                }
                slot.push(h.as_str());
            }
        }
    }
    // 3-color DFS cycle check (0 = unvisited, 1 = visiting, 2 = done).
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    let keys: Vec<&str> = adj.keys().copied().collect();
    for start in keys {
        if color.get(start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(&str, usize)> = vec![(start, 0)];
        color.insert(start, 1);
        while let Some((node, idx)) = stack.last_mut() {
            let next_parent = adj.get(*node).and_then(|v| v.get(*idx)).copied();
            if let Some(p) = next_parent {
                *idx += 1;
                match color.get(p).copied().unwrap_or(0) {
                    1 => return Err(format!("hypernym cycle detected: {} -> {p}", *node)),
                    0 => {
                        color.insert(p, 1);
                        stack.push((p, 0));
                    }
                    _ => {}
                }
            } else {
                color.insert(*node, 2);
                stack.pop();
            }
        }
    }
    Ok(())
}

mod lex_entries_serde {
    use super::*;
    use serde::{de::Error as _, Deserializer, Serializer};

    pub fn serialize<S>(
        map: &BTreeMap<(String, String), Vec<LexicalSenseEntry>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let buckets: Vec<SerializedLexicalBucket> = map
            .iter()
            .map(|((lang, surf), senses)| SerializedLexicalBucket {
                language_tag: lang.clone(),
                surface_normalized: surf.clone(),
                senses: senses.clone(),
            })
            .collect();
        buckets.serialize(serializer)
    }

    type EntryMap = BTreeMap<(String, String), Vec<LexicalSenseEntry>>;

    pub fn deserialize<'de, D>(deserializer: D) -> Result<EntryMap, D::Error>
    where
        D: Deserializer<'de>,
    {
        let buckets = Vec::<SerializedLexicalBucket>::deserialize(deserializer)?;
        let mut map: EntryMap = BTreeMap::new();
        for mut b in buckets {
            let norm_lang = normalize_language_tag(&b.language_tag);
            let norm_surf = normalize_token_preserve_unicode(b.surface_normalized.trim());
            if norm_lang.is_empty() || norm_surf.is_empty() {
                return Err(D::Error::custom(
                    "lexical bucket requires non-empty normalized language_tag and surface_normalized",
                ));
            }
            let key = (norm_lang.clone(), norm_surf.clone());
            if map.contains_key(&key) {
                return Err(D::Error::custom(format!(
                    "duplicate_normalized_bucket: ({norm_lang:?}, {norm_surf:?})"
                )));
            }
            let mut seen_ids = BTreeSet::new();
            for entry in &mut b.senses {
                validate_entry_invariants(entry, &norm_lang, &norm_surf)
                    .map_err(D::Error::custom)?;
                let sid = entry.sense_id.trim().to_string();
                if !seen_ids.insert(sid.clone()) {
                    return Err(D::Error::custom(format!(
                        "duplicate_sense_id {sid:?} in bucket ({norm_lang:?}, {norm_surf:?})"
                    )));
                }
                entry.language_tag = norm_lang.clone();
                entry.surface_normalized = norm_surf.clone();
                entry.sense_id = sid;
            }
            sort_senses_deterministic(&mut b.senses);
            map.insert(key, b.senses);
        }
        validate_all_hypernym_acyclic(&map).map_err(D::Error::custom)?;
        Ok(map)
    }
}

/// Pure-data multilingual lexical index supporting homonyms (preserves ALL candidate senses),
/// lifecycle status (active-only default lookup + explicit historical lookup), deterministic
/// ranking independent of insertion order, deduplicated evidence support, hypernym cycle checks,
/// and lossless JSON persistence (serializes buckets as a string-keyed array, never tuple keys).
///
/// Tie-break policy vs Python `ontology_store.py:1254`:
/// - Python orders `confidence DESC, sense_id ASC` (no `prior_weight` column in SQLite).
/// - Rust keeps `confidence` strictly separate from `prior_weight`, ordering `Active` first,
///   then `confidence DESC`, then `prior_weight DESC`, then `sense_id ASC` (matches Python
///   identically whenever `prior_weight` ties).
///
/// Indexes strictly by `(normalized_language_tag, normalized_surface)` — zero English pivoting.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LexicalIndex {
    #[serde(with = "lex_entries_serde")]
    entries: BTreeMap<(String, String), Vec<LexicalSenseEntry>>,
    profiles: BTreeMap<String, LanguageProfile>,
    #[serde(default)]
    audit_log: Vec<LexicalAuditEntry>,
}

impl LexicalIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn audit_log(&self) -> &[LexicalAuditEntry] {
        &self.audit_log
    }

    pub fn register_profile(&mut self, mut profile: LanguageProfile) {
        profile.language_tag = normalize_language_tag(&profile.language_tag);
        self.profiles.insert(profile.language_tag.clone(), profile);
    }

    pub fn profile(&self, language_tag: &str) -> Option<&LanguageProfile> {
        let key = normalize_language_tag(language_tag);
        self.profiles.get(&key)
    }

    fn hypernym_reaches(&self, start_sense_id: &str, target_sense_id: &str) -> bool {
        let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for list in self.entries.values() {
            for e in list {
                let slot = adj.entry(e.sense_id.as_str()).or_default();
                for h in &e.hypernyms {
                    slot.push(h.as_str());
                }
            }
        }
        let mut visited = BTreeSet::new();
        let mut stack = vec![start_sense_id];
        while let Some(cur) = stack.pop() {
            if cur == target_sense_id {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            if let Some(parents) = adj.get(cur) {
                for &p in parents {
                    stack.push(p);
                }
            }
        }
        false
    }

    /// Validated insertion/upsert deduplicating by `(normalized_language_tag, surface_normalized, sense_id)`.
    /// Rejects invalid confidence/prior weights, empty keys, bad spans, stale revisions,
    /// replaying active records over retired/deprecated senses, and hypernym cycles.
    /// Returns `Ok(true)` if new state/evidence was recorded, `Ok(false)` on duplicate evidence no-op.
    pub fn try_insert_sense(&mut self, mut entry: LexicalSenseEntry) -> Result<bool, String> {
        entry.language_tag = normalize_language_tag(&entry.language_tag);
        entry.surface_normalized =
            normalize_token_preserve_unicode(entry.surface_normalized.trim());
        entry.sense_id = entry.sense_id.trim().to_string();
        if entry.language_tag.is_empty()
            || entry.surface_normalized.is_empty()
            || entry.sense_id.is_empty()
        {
            return Err(
                "lexical sense requires non-empty language_tag, surface_normalized, and sense_id"
                    .into(),
            );
        }
        if !entry.confidence.is_finite() || !(0.0..=1.0).contains(&entry.confidence) {
            return Err(format!(
                "confidence must be finite in [0, 1], got {}",
                entry.confidence
            ));
        }
        if !entry.prior_weight.is_finite() || entry.prior_weight < 0.0 {
            return Err(format!(
                "prior_weight must be finite and >= 0, got {}",
                entry.prior_weight
            ));
        }
        for &(s, e) in &entry.byte_spans {
            if s > e {
                return Err(format!("invalid byte span ({s}, {e})"));
            }
        }
        for h in &entry.hypernyms {
            if h == &entry.sense_id || self.hypernym_reaches(h, &entry.sense_id) {
                return Err(format!(
                    "hypernym cycle detected: {} -> {h}",
                    entry.sense_id
                ));
            }
        }
        merge_unique_sorted(&mut entry.hypernyms, &[]);
        merge_unique_sorted(&mut entry.synonyms, &[]);
        merge_unique_sorted(&mut entry.antonyms, &[]);
        merge_unique_sorted(&mut entry.thematic_frames, &[]);
        merge_unique_sorted(&mut entry.pronunciations, &[]);
        merge_unique_sorted(&mut entry.aligned_sense_ids, &[]);
        merge_unique_spans(&mut entry.byte_spans, &[]);

        let key = (entry.language_tag.clone(), entry.surface_normalized.clone());
        let list = self.entries.entry(key).or_default();
        if let Some(existing) = list.iter_mut().find(|e| e.sense_id == entry.sense_id) {
            // Section 5: Stale or active replays MUST NEVER overwrite a retired/deprecated/superseded
            // sense's status, source, symbol, or confidence!
            if existing.status != SenseStatus::Active {
                if entry.revision < existing.revision {
                    return Err(format!(
                        "stale_revision: sense {:?} at rev {} > incoming rev {}",
                        existing.sense_id, existing.revision, entry.revision
                    ));
                }
                if entry.status == SenseStatus::Active {
                    return Err(format!(
                        "stale_sense_conflict: sense {:?} is {:?}; use reactivate_sense_authorized to reactivate",
                        existing.sense_id, existing.status
                    ));
                }
                if entry
                    .seen_evidence_ids
                    .is_subset(&existing.seen_evidence_ids)
                    && entry.symbol_id == existing.symbol_id
                    && entry.confidence == existing.confidence
                    && entry.prior_weight == existing.prior_weight
                    && entry.status == existing.status
                {
                    return Ok(false);
                }
                return Err(format!(
                    "stale_sense_conflict: cannot mutate non-active sense {:?} via insert",
                    existing.sense_id
                ));
            }
            if entry.revision < existing.revision {
                return Err(format!(
                    "stale_revision: sense {:?} at rev {} > incoming rev {}",
                    existing.sense_id, existing.revision, entry.revision
                ));
            }
            // R4: Equal-revision replacement with conflicting core metadata is rejected;
            // identical replay returns Ok(false) without bumping revision!
            if entry.revision == existing.revision {
                let metadata_conflict = (!entry.symbol_id.is_empty()
                    && existing.symbol_id != entry.symbol_id)
                    || existing.confidence != entry.confidence
                    || existing.prior_weight != entry.prior_weight
                    || existing.status != entry.status
                    || (!entry.source.is_empty() && existing.source != entry.source);
                if metadata_conflict {
                    return Err(format!(
                        "equal_revision_conflict: sense {:?} at rev {} disagrees with incoming metadata",
                        existing.sense_id, existing.revision
                    ));
                }
            }
            let mut changed = false;
            let new_ev_count = entry
                .seen_evidence_ids
                .iter()
                .filter(|id| existing.seen_evidence_ids.insert((*id).clone()))
                .count() as u64;
            if new_ev_count > 0 {
                existing.support_count = existing.support_count.saturating_add(new_ev_count);
                changed = true;
            }
            if existing.symbol_id != entry.symbol_id && !entry.symbol_id.is_empty() {
                existing.symbol_id = entry.symbol_id;
                changed = true;
            }
            if existing.confidence != entry.confidence
                || existing.prior_weight != entry.prior_weight
                || existing.status != entry.status
                || (!entry.source.is_empty() && existing.source != entry.source)
            {
                existing.confidence = entry.confidence;
                existing.prior_weight = entry.prior_weight;
                existing.status = entry.status;
                if !entry.source.is_empty() {
                    existing.source = entry.source;
                }
                changed = true;
            }
            let prev_lens = (
                existing.hypernyms.len(),
                existing.synonyms.len(),
                existing.antonyms.len(),
                existing.thematic_frames.len(),
                existing.pronunciations.len(),
                existing.aligned_sense_ids.len(),
                existing.byte_spans.len(),
            );
            merge_unique_sorted(&mut existing.hypernyms, &entry.hypernyms);
            merge_unique_sorted(&mut existing.synonyms, &entry.synonyms);
            merge_unique_sorted(&mut existing.antonyms, &entry.antonyms);
            merge_unique_sorted(&mut existing.thematic_frames, &entry.thematic_frames);
            merge_unique_sorted(&mut existing.pronunciations, &entry.pronunciations);
            merge_unique_sorted(&mut existing.aligned_sense_ids, &entry.aligned_sense_ids);
            merge_unique_spans(&mut existing.byte_spans, &entry.byte_spans);
            if prev_lens
                != (
                    existing.hypernyms.len(),
                    existing.synonyms.len(),
                    existing.antonyms.len(),
                    existing.thematic_frames.len(),
                    existing.pronunciations.len(),
                    existing.aligned_sense_ids.len(),
                    existing.byte_spans.len(),
                )
            {
                changed = true;
            }
            if existing.inflection_of.is_none() && entry.inflection_of.is_some() {
                existing.inflection_of = entry.inflection_of;
                changed = true;
            }
            if existing.transliteration_of.is_none() && entry.transliteration_of.is_some() {
                existing.transliteration_of = entry.transliteration_of;
                changed = true;
            }
            if existing.synset_id.is_none() && entry.synset_id.is_some() {
                existing.synset_id = entry.synset_id;
                changed = true;
            }
            if changed {
                existing.revision = existing.revision.saturating_add(1);
                sort_senses_deterministic(list);
            }
            Ok(changed)
        } else {
            if entry.support_count == 0 && !entry.seen_evidence_ids.is_empty() {
                entry.support_count = entry.seen_evidence_ids.len() as u64;
            }
            list.push(entry);
            sort_senses_deterministic(list);
            Ok(true)
        }
    }

    /// Checked insertion alias delegating directly to [`Self::try_insert_sense`] (never discards errors).
    pub fn insert_sense(&mut self, entry: LexicalSenseEntry) -> Result<bool, String> {
        self.try_insert_sense(entry)
    }

    /// Atomically validate and insert a batch of entries/aliases (`R4`).
    /// If ANY entry conflicts or violates an invariant (including cross-entry hypernym cycles),
    /// every revision, status, and provenance in `self` remains completely untouched.
    pub fn try_insert_senses_atomic(
        &mut self,
        entries: Vec<LexicalSenseEntry>,
    ) -> Result<usize, String> {
        let mut staged = self.clone();
        let mut changed_count = 0usize;
        for entry in entries {
            if staged.try_insert_sense(entry)? {
                changed_count += 1;
            }
        }
        validate_all_hypernym_acyclic(&staged.entries)?;
        *self = staged;
        Ok(changed_count)
    }

    /// Return ALL active candidate senses for `(language_tag, surface)` in deterministic order
    /// (`confidence DESC`, `prior_weight DESC`, `sense_id ASC`). Excludes retired/deprecated senses.
    pub fn lookup_senses(&self, language_tag: &str, surface: &str) -> Vec<LexicalSenseEntry> {
        self.lookup_senses_with_options(language_tag, surface, false)
    }

    /// Return candidate senses for `(language_tag, surface)`, optionally including historical
    /// (`Deprecated` / `Retired` / `Superseded`) senses when `include_historical` is `true`.
    pub fn lookup_senses_with_options(
        &self,
        language_tag: &str,
        surface: &str,
        include_historical: bool,
    ) -> Vec<LexicalSenseEntry> {
        let lang = normalize_language_tag(language_tag);
        let norm = normalize_token_preserve_unicode(surface.trim());
        let Some(list) = self.entries.get(&(lang, norm)) else {
            return Vec::new();
        };
        let mut out: Vec<LexicalSenseEntry> = list
            .iter()
            .filter(|e| include_historical || e.status == SenseStatus::Active)
            .cloned()
            .collect();
        sort_senses_deterministic(&mut out);
        out
    }

    /// Non-destructively revise a sense (supports confidence decreases, prior weight updates,
    /// status deprecation/retirement, and provenance updates) bumping `revision`.
    /// Enforces [`is_allowed_direct_transition`] across ALL inactive states (`Deprecated`,
    /// `Retired`, `Superseded`); reactivation requires [`Self::reactivate_sense_authorized`].
    pub fn revise_sense(
        &mut self,
        sense_id: &str,
        confidence: Option<f64>,
        prior_weight: Option<f64>,
        status: Option<SenseStatus>,
        source: Option<&str>,
    ) -> Result<bool, String> {
        if let Some(c) = confidence {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(format!("confidence must be finite in [0, 1], got {c}"));
            }
        }
        if let Some(w) = prior_weight {
            if !w.is_finite() || w < 0.0 {
                return Err(format!("prior_weight must be finite and >= 0, got {w}"));
            }
        }
        // Pre-validate EVERY alias sharing sense_id before mutating any of them (atomic R4).
        for list in self.entries.values() {
            for e in list.iter() {
                if e.sense_id == sense_id {
                    if let Some(st) = status {
                        if !is_allowed_direct_transition(e.status, st) {
                            return Err(format!(
                                "unauthorized_transition: sense {:?} cannot transition {:?} -> {:?}; use reactivate_sense_authorized",
                                e.sense_id, e.status, st
                            ));
                        }
                    }
                }
            }
        }
        let mut found = false;
        for list in self.entries.values_mut() {
            let mut touched = false;
            for e in list.iter_mut() {
                if e.sense_id == sense_id {
                    if let Some(c) = confidence {
                        e.confidence = c;
                    }
                    if let Some(w) = prior_weight {
                        e.prior_weight = w;
                    }
                    if let Some(st) = status {
                        e.status = st;
                    }
                    if let Some(src) = source {
                        e.source = src.trim().to_string();
                    }
                    e.revision = e.revision.saturating_add(1);
                    touched = true;
                    found = true;
                }
            }
            if touched {
                sort_senses_deterministic(list);
            }
        }
        Ok(found)
    }

    /// Separately authorized reactivation of an inactive sense (`R4`), appending an immutable
    /// [`LexicalAuditEntry`] carrying verified principal, reason, and audit reference.
    pub fn reactivate_sense_authorized(
        &mut self,
        sense_id: &str,
        principal: &str,
        reason: &str,
        audit_ref: &str,
        confidence: Option<f64>,
    ) -> Result<bool, String> {
        let p = principal.trim();
        let r = reason.trim();
        let a = audit_ref.trim();
        if p.is_empty()
            || r.is_empty()
            || a.is_empty()
            || p.chars().any(char::is_control)
            || r.chars().any(char::is_control)
            || a.chars().any(char::is_control)
        {
            return Err(
                "reactivation requires non-empty control-char-free principal, reason, and audit_ref"
                    .into(),
            );
        }
        if let Some(c) = confidence {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(format!("confidence must be finite in [0, 1], got {c}"));
            }
        }
        let prov = format!("{p}:{a}:{r}");
        let mut found = false;
        let mut new_audits = Vec::new();
        for list in self.entries.values_mut() {
            let mut touched = false;
            for e in list.iter_mut() {
                if e.sense_id == sense_id {
                    let from_status = e.status;
                    e.status = SenseStatus::Active;
                    e.source = prov.clone();
                    if let Some(c) = confidence {
                        e.confidence = c;
                    }
                    e.revision = e.revision.saturating_add(1);
                    new_audits.push(LexicalAuditEntry {
                        sense_id: e.sense_id.clone(),
                        from_status,
                        to_status: SenseStatus::Active,
                        principal: p.to_string(),
                        reason: r.to_string(),
                        audit_ref: a.to_string(),
                        revision_after: e.revision,
                    });
                    touched = true;
                    found = true;
                }
            }
            if touched {
                sort_senses_deterministic(list);
            }
        }
        self.audit_log.extend(new_audits);
        Ok(found)
    }

    /// Retire `sense_id` non-destructively (hidden from default lookup, visible in historical lookup).
    pub fn retire_sense(&mut self, sense_id: &str, source: Option<&str>) -> Result<bool, String> {
        self.revise_sense(sense_id, None, None, Some(SenseStatus::Retired), source)
    }

    /// Record a hypernym link `sense_id -> parent_sense_id`, rejecting self-loops and multi-hop cycles.
    pub fn add_hypernym(&mut self, sense_id: &str, parent_sense_id: &str) -> Result<(), String> {
        if sense_id == parent_sense_id || self.hypernym_reaches(parent_sense_id, sense_id) {
            return Err(format!(
                "hypernym cycle detected: {sense_id} -> {parent_sense_id}"
            ));
        }
        let mut found = false;
        for list in self.entries.values_mut() {
            for e in list.iter_mut() {
                if e.sense_id == sense_id {
                    let prev = e.hypernyms.len();
                    merge_unique_sorted(&mut e.hypernyms, &[parent_sense_id.to_string()]);
                    if e.hypernyms.len() != prev {
                        e.revision = e.revision.saturating_add(1);
                    }
                    found = true;
                }
            }
        }
        if !found {
            return Err(format!("sense_id not found: {sense_id}"));
        }
        Ok(())
    }

    /// Return the transitive hypernym closure of `sense_id` with cycle guarding.
    pub fn hypernym_closure(&self, sense_id: &str) -> BTreeSet<String> {
        let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for list in self.entries.values() {
            for e in list {
                let slot = adj.entry(e.sense_id.as_str()).or_default();
                for h in &e.hypernyms {
                    slot.push(h.as_str());
                }
            }
        }
        let mut out = BTreeSet::new();
        let mut stack: Vec<&str> = adj.get(sense_id).cloned().unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if cur == sense_id || !out.insert(cur.to_string()) {
                continue;
            }
            if let Some(parents) = adj.get(cur) {
                for &p in parents {
                    stack.push(p);
                }
            }
        }
        out
    }

    /// Lookup senses matching a pronunciation key within `language_tag` (zero English pivot).
    pub fn lookup_by_pronunciation(
        &self,
        language_tag: &str,
        pronunciation: &str,
        include_historical: bool,
    ) -> Vec<LexicalSenseEntry> {
        let lang = normalize_language_tag(language_tag);
        let pron = pronunciation.trim();
        let mut out: Vec<LexicalSenseEntry> = self
            .entries
            .values()
            .flat_map(|v| v.iter())
            .filter(|e| {
                e.language_tag == lang
                    && (include_historical || e.status == SenseStatus::Active)
                    && e.pronunciations.iter().any(|p| p == pron)
            })
            .cloned()
            .collect();
        sort_senses_deterministic(&mut out);
        out
    }

    /// Lookup cross-lingual senses aligned directly to `sense_id` (zero English pivot).
    pub fn lookup_aligned(
        &self,
        sense_id: &str,
        include_historical: bool,
    ) -> Vec<LexicalSenseEntry> {
        let mut out: Vec<LexicalSenseEntry> = self
            .entries
            .values()
            .flat_map(|v| v.iter())
            .filter(|e| {
                (include_historical || e.status == SenseStatus::Active)
                    && e.aligned_sense_ids.iter().any(|a| a == sense_id)
            })
            .cloned()
            .collect();
        sort_senses_deterministic(&mut out);
        out
    }

    /// Lookup inflected or transliterated forms pointing at `base_surface` within `language_tag`.
    pub fn lookup_inflections(
        &self,
        language_tag: &str,
        base_surface: &str,
        include_historical: bool,
    ) -> Vec<LexicalSenseEntry> {
        let lang = normalize_language_tag(language_tag);
        let base = normalize_token_preserve_unicode(base_surface.trim());
        let mut out: Vec<LexicalSenseEntry> = self
            .entries
            .values()
            .flat_map(|v| v.iter())
            .filter(|e| {
                e.language_tag == lang
                    && (include_historical || e.status == SenseStatus::Active)
                    && (e.inflection_of.as_deref() == Some(base.as_str())
                        || e.transliteration_of.as_deref() == Some(base.as_str()))
            })
            .cloned()
            .collect();
        sort_senses_deterministic(&mut out);
        out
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
