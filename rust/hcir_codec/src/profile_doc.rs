//! Pure-Rust declarative language profile schema, validator, morphological stemmer,
//! template renderer, and genesis seed domain-purity guard.
//!
//! Direct port of `hbllm/hcir/language/core/profile.py` and
//! `hbllm/hcir/seed/loader.py::_assert_domain_purity` (zero Python, zero new deps,
//! zero hardcoded natural-language word lists).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ast::{ParseError, ParseLimits};
use crate::seed::{validate_seed_bundle, SeedSummary};

/// Maximum JSON profile size accepted fail-closed (2 MiB).
pub const MAX_PROFILE_JSON_BYTES: u64 = 2 * 1024 * 1024;

/// Allowed placeholder names inside [`RealizationTemplates`], matching Python
/// `RealizationTemplates._validate_template_placeholders`.
pub const ALLOWED_TEMPLATE_PLACEHOLDERS: &[&str] = &[
    "theme",
    "location",
    "adposition",
    "subject",
    "definition",
    "effect",
    "cause",
    "target",
    "step",
];

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TypologyConfig {
    #[serde(default = "default_svo")]
    pub word_order: String,
    #[serde(default = "default_preposition")]
    pub adposition_type: String,
    #[serde(default = "default_front")]
    pub wh_movement: String,
    #[serde(default = "default_inversion")]
    pub yes_no_strategy: String,
    #[serde(default = "default_explicit_verb")]
    pub copula_style: String,
    #[serde(default = "default_true")]
    pub has_articles: bool,
    #[serde(default)]
    pub case_marking: bool,
}

fn default_svo() -> String {
    "SVO".into()
}
fn default_preposition() -> String {
    "preposition".into()
}
fn default_front() -> String {
    "front".into()
}
fn default_inversion() -> String {
    "inversion".into()
}
fn default_explicit_verb() -> String {
    "explicit_verb".into()
}
fn default_true() -> bool {
    true
}

impl Default for TypologyConfig {
    fn default() -> Self {
        Self {
            word_order: default_svo(),
            adposition_type: default_preposition(),
            wh_movement: default_front(),
            yes_no_strategy: default_inversion(),
            copula_style: default_explicit_verb(),
            has_articles: true,
            case_marking: false,
        }
    }
}

impl TypologyConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.word_order.as_str(), "SVO" | "SOV" | "VSO") {
            return Err(format!("invalid word_order {:?}", self.word_order));
        }
        if !matches!(
            self.adposition_type.as_str(),
            "preposition" | "postposition"
        ) {
            return Err(format!(
                "invalid adposition_type {:?}",
                self.adposition_type
            ));
        }
        if !matches!(self.wh_movement.as_str(), "front" | "in_situ") {
            return Err(format!("invalid wh_movement {:?}", self.wh_movement));
        }
        if !matches!(
            self.yes_no_strategy.as_str(),
            "inversion" | "particle" | "tag"
        ) {
            return Err(format!(
                "invalid yes_no_strategy {:?}",
                self.yes_no_strategy
            ));
        }
        if !matches!(
            self.copula_style.as_str(),
            "explicit_verb" | "zero_copula" | "postpositional_particle"
        ) {
            return Err(format!("invalid copula_style {:?}", self.copula_style));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ClosedClassLexicon {
    #[serde(default)]
    pub specifiers: BTreeMap<String, String>,
    #[serde(default)]
    pub adpositions: BTreeMap<String, String>,
    #[serde(default)]
    pub question_markers: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default)]
    pub question_particles: Vec<String>,
    #[serde(default)]
    pub copula_forms: Vec<String>,
    #[serde(default)]
    pub command_verbs: BTreeMap<String, String>,
    #[serde(default)]
    pub polite_wrappers: Vec<String>,
    #[serde(default)]
    pub expository_markers: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub concept_map: BTreeMap<String, String>,
    #[serde(default)]
    pub color_map: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct MorphologyConfig {
    #[serde(default)]
    pub strip_suffixes: Vec<String>,
    #[serde(default)]
    pub strip_prefixes: Vec<String>,
    #[serde(default)]
    pub plural_endings: Vec<String>,
    #[serde(default)]
    pub stemming_rules: Vec<Vec<String>>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RealizationTemplates {
    #[serde(default = "tpl_loc_known")]
    pub location_known: String,
    #[serde(default = "tpl_loc_prob")]
    pub location_probable: String,
    #[serde(default = "tpl_loc_plaus")]
    pub location_plausible: String,
    #[serde(default = "tpl_loc_unc")]
    pub location_uncertain: String,
    #[serde(default = "tpl_loc_unk")]
    pub location_unknown: String,
    #[serde(default = "tpl_insuff")]
    pub insufficient_evidence: String,
    #[serde(default = "tpl_insuff_gen")]
    pub insufficient_evidence_general: String,
    #[serde(default = "tpl_contra")]
    pub contradicted_evidence: String,
    #[serde(default = "tpl_ver_t")]
    pub verification_true: String,
    #[serde(default = "tpl_ver_tp")]
    pub verification_true_probable: String,
    #[serde(default = "tpl_ver_tpl")]
    pub verification_true_plausible: String,
    #[serde(default = "tpl_ver_f")]
    pub verification_false: String,
    #[serde(default = "tpl_ver_fp")]
    pub verification_false_probable: String,
    #[serde(default = "tpl_ver_fpl")]
    pub verification_false_plausible: String,
    #[serde(default = "tpl_ver_u")]
    pub verification_uncertain: String,
    #[serde(default = "tpl_ver_uk")]
    pub verification_unknown: String,
    #[serde(default = "tpl_ver_c")]
    pub verification_contradicted: String,
    #[serde(default = "tpl_def")]
    pub definition_template: String,
    #[serde(default = "tpl_cause")]
    pub cause_template: String,
    #[serde(default = "tpl_proc")]
    pub procedure_template: String,
    #[serde(default = "tpl_cmd")]
    pub command_receipt: String,
    #[serde(default = "tpl_ok")]
    pub understood_assertion: String,
    #[serde(default = "tpl_ok")]
    pub assertion_acknowledged: String,
}

fn tpl_loc_known() -> String {
    "{theme} is {adposition} {location}.".into()
}
fn tpl_loc_prob() -> String {
    "{theme} is probably {adposition} {location}.".into()
}
fn tpl_loc_plaus() -> String {
    "I think {theme} may be {adposition} {location}.".into()
}
fn tpl_loc_unc() -> String {
    "I am not certain where {theme} is.".into()
}
fn tpl_loc_unk() -> String {
    "I do not know where {theme} is.".into()
}
fn tpl_insuff() -> String {
    "There is not enough evidence to determine where {theme} is.".into()
}
fn tpl_insuff_gen() -> String {
    "I do not have enough evidence to determine {theme}.".into()
}
fn tpl_contra() -> String {
    "There is contradictory evidence regarding {theme}.".into()
}
fn tpl_ver_t() -> String {
    "Yes, {theme} is {adposition} {location}.".into()
}
fn tpl_ver_tp() -> String {
    "Yes, {theme} is probably {adposition} {location}.".into()
}
fn tpl_ver_tpl() -> String {
    "I think {theme} may be {adposition} {location}.".into()
}
fn tpl_ver_f() -> String {
    "No, {theme} is not {adposition} {location}.".into()
}
fn tpl_ver_fp() -> String {
    "No, {theme} is probably not {adposition} {location}.".into()
}
fn tpl_ver_fpl() -> String {
    "I do not think {theme} is {adposition} {location}.".into()
}
fn tpl_ver_u() -> String {
    "I am not certain whether {theme} is {adposition} {location}.".into()
}
fn tpl_ver_uk() -> String {
    "I do not know whether {theme} is {adposition} {location}.".into()
}
fn tpl_ver_c() -> String {
    "There is contradictory evidence regarding whether {theme} is {adposition} {location}.".into()
}
fn tpl_def() -> String {
    "{subject} is {definition}.".into()
}
fn tpl_cause() -> String {
    "{effect} occurs because {cause} occurs.".into()
}
fn tpl_proc() -> String {
    "{target} requires {step}.".into()
}
fn tpl_cmd() -> String {
    "Goal accepted.".into()
}
fn tpl_ok() -> String {
    "Understood.".into()
}

impl Default for RealizationTemplates {
    fn default() -> Self {
        Self {
            location_known: tpl_loc_known(),
            location_probable: tpl_loc_prob(),
            location_plausible: tpl_loc_plaus(),
            location_uncertain: tpl_loc_unc(),
            location_unknown: tpl_loc_unk(),
            insufficient_evidence: tpl_insuff(),
            insufficient_evidence_general: tpl_insuff_gen(),
            contradicted_evidence: tpl_contra(),
            verification_true: tpl_ver_t(),
            verification_true_probable: tpl_ver_tp(),
            verification_true_plausible: tpl_ver_tpl(),
            verification_false: tpl_ver_f(),
            verification_false_probable: tpl_ver_fp(),
            verification_false_plausible: tpl_ver_fpl(),
            verification_uncertain: tpl_ver_u(),
            verification_unknown: tpl_ver_uk(),
            verification_contradicted: tpl_ver_c(),
            definition_template: tpl_def(),
            cause_template: tpl_cause(),
            procedure_template: tpl_proc(),
            command_receipt: tpl_cmd(),
            understood_assertion: tpl_ok(),
            assertion_acknowledged: tpl_ok(),
        }
    }
}

fn extract_placeholders(tpl: &str) -> Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    let chars: Vec<char> = tpl.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '{' => {
                if i + 1 < chars.len() && chars[i + 1] == '{' {
                    i += 2;
                    continue;
                }
                let start = i + 1;
                let mut end = start;
                while end < chars.len() && chars[end] != '}' && chars[end] != '{' {
                    end += 1;
                }
                if end >= chars.len() || chars[end] != '}' {
                    return Err(format!("unclosed '{{' in template {tpl:?}"));
                }
                let field: String = chars[start..end].iter().collect();
                if field.is_empty() || !field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    return Err(format!(
                        "invalid placeholder {{{field}}} in template {tpl:?}"
                    ));
                }
                out.insert(field);
                i = end + 1;
            }
            '}' => {
                if i + 1 < chars.len() && chars[i + 1] == '}' {
                    i += 2;
                    continue;
                }
                return Err(format!("unmatched '}}' in template {tpl:?}"));
            }
            _ => i += 1,
        }
    }
    Ok(out)
}

impl RealizationTemplates {
    pub fn fields(&self) -> [(&'static str, &str); 23] {
        [
            ("location_known", &self.location_known),
            ("location_probable", &self.location_probable),
            ("location_plausible", &self.location_plausible),
            ("location_uncertain", &self.location_uncertain),
            ("location_unknown", &self.location_unknown),
            ("insufficient_evidence", &self.insufficient_evidence),
            (
                "insufficient_evidence_general",
                &self.insufficient_evidence_general,
            ),
            ("contradicted_evidence", &self.contradicted_evidence),
            ("verification_true", &self.verification_true),
            (
                "verification_true_probable",
                &self.verification_true_probable,
            ),
            (
                "verification_true_plausible",
                &self.verification_true_plausible,
            ),
            ("verification_false", &self.verification_false),
            (
                "verification_false_probable",
                &self.verification_false_probable,
            ),
            (
                "verification_false_plausible",
                &self.verification_false_plausible,
            ),
            ("verification_uncertain", &self.verification_uncertain),
            ("verification_unknown", &self.verification_unknown),
            ("verification_contradicted", &self.verification_contradicted),
            ("definition_template", &self.definition_template),
            ("cause_template", &self.cause_template),
            ("procedure_template", &self.procedure_template),
            ("command_receipt", &self.command_receipt),
            ("understood_assertion", &self.understood_assertion),
            ("assertion_acknowledged", &self.assertion_acknowledged),
        ]
    }

    pub fn validate(&self) -> Result<(), String> {
        let allowed: BTreeSet<&str> = ALLOWED_TEMPLATE_PLACEHOLDERS.iter().copied().collect();
        for (fname, tpl) in self.fields() {
            let phs = extract_placeholders(tpl).map_err(|e| format!("{fname}: {e}"))?;
            let unknown: Vec<&str> = phs
                .iter()
                .map(String::as_str)
                .filter(|p| !allowed.contains(p))
                .collect();
            if !unknown.is_empty() {
                return Err(format!(
                    "Unknown template placeholder(s) in '{fname}': {unknown:?}"
                ));
            }
        }
        Ok(())
    }

    /// Safely render a named realization template with strict placeholder checking.
    pub fn render(&self, template_name: &str, vars: &[(&str, &str)]) -> Result<String, String> {
        let tpl = self
            .fields()
            .into_iter()
            .find_map(|(k, v)| (k == template_name).then_some(v))
            .ok_or_else(|| format!("unknown template {template_name:?}"))?;
        let map: BTreeMap<&str, &str> = vars.iter().copied().collect();
        let mut out = String::with_capacity(tpl.len() + 32);
        let chars: Vec<char> = tpl.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            match chars[i] {
                '{' => {
                    if i + 1 < chars.len() && chars[i + 1] == '{' {
                        out.push('{');
                        i += 2;
                        continue;
                    }
                    let start = i + 1;
                    let mut end = start;
                    while end < chars.len() && chars[end] != '}' {
                        end += 1;
                    }
                    if end >= chars.len() {
                        return Err(format!("unclosed '{{' in template {template_name:?}"));
                    }
                    let key: String = chars[start..end].iter().collect();
                    let val = map
                        .get(key.as_str())
                        .ok_or_else(|| format!("missing placeholder value {{{key}}}"))?;
                    out.push_str(val);
                    i = end + 1;
                }
                '}' => {
                    if i + 1 < chars.len() && chars[i + 1] == '}' {
                        out.push('}');
                        i += 2;
                        continue;
                    }
                    return Err(format!("unmatched '}}' in template {template_name:?}"));
                }
                ch => {
                    out.push(ch);
                    i += 1;
                }
            }
        }
        Ok(out)
    }
}

/// Complete declarative language profile loaded from JSON (e.g., `rust/assets/language_profiles/<iso>.json`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LanguageProfileDoc {
    pub iso_code: String,
    pub name: String,
    #[serde(default = "default_profile_version")]
    pub profile_version: String,
    #[serde(default)]
    pub typology: TypologyConfig,
    #[serde(default)]
    pub closed_class: ClosedClassLexicon,
    #[serde(default)]
    pub morphology: MorphologyConfig,
    #[serde(default)]
    pub templates: RealizationTemplates,
    #[serde(default)]
    pub localized_messages: BTreeMap<String, String>,
}

fn default_profile_version() -> String {
    "1.0.0".into()
}

impl LanguageProfileDoc {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        if raw.len() as u64 > MAX_PROFILE_JSON_BYTES {
            return Err(format!(
                "language profile exceeds {MAX_PROFILE_JSON_BYTES} bytes"
            ));
        }
        let doc: Self =
            serde_json::from_str(raw).map_err(|e| format!("parse language profile: {e}"))?;
        doc.validate()?;
        Ok(doc)
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let meta = fs::metadata(path).map_err(|e| format!("stat profile {path:?}: {e}"))?;
        if meta.len() > MAX_PROFILE_JSON_BYTES {
            return Err(format!(
                "language profile {path:?} exceeds {MAX_PROFILE_JSON_BYTES} bytes"
            ));
        }
        let raw = fs::read_to_string(path).map_err(|e| format!("read profile {path:?}: {e}"))?;
        Self::from_json_str(&raw)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.iso_code.trim().is_empty() || self.name.trim().is_empty() {
            return Err("language profile requires non-empty iso_code and name".into());
        }
        self.typology.validate()?;
        self.templates.validate()?;
        for rule in &self.morphology.stemming_rules {
            if rule.len() != 2 {
                return Err(format!(
                    "morphology stemming_rule must be [suffix, replacement], got {rule:?}"
                ));
            }
        }
        Ok(())
    }

    /// Apply declarative prefix/stemming/suffix rules in Unicode scalar order (never panics on non-ASCII).
    pub fn stem_token(&self, token: &str) -> String {
        let mut cur = token.trim().to_lowercase();
        if cur.is_empty() {
            return cur;
        }
        for pfx in &self.morphology.strip_prefixes {
            let p_lo = pfx.to_lowercase();
            if !p_lo.is_empty() && cur.chars().count() > p_lo.chars().count() + 1 {
                if let Some(rest) = cur.strip_prefix(&p_lo) {
                    cur = rest.to_string();
                    break;
                }
            }
        }
        for rule in &self.morphology.stemming_rules {
            let suf = rule[0].to_lowercase();
            let rep = rule[1].to_lowercase();
            if !suf.is_empty() && cur.chars().count() > suf.chars().count() + 1 {
                if let Some(stem) = cur.strip_suffix(&suf) {
                    let mut out = String::with_capacity(stem.len() + rep.len());
                    out.push_str(stem);
                    out.push_str(&rep);
                    return out;
                }
            }
        }
        for suf in &self.morphology.strip_suffixes {
            let s_lo = suf.to_lowercase();
            if !s_lo.is_empty() && cur.chars().count() > s_lo.chars().count() + 1 {
                if let Some(stem) = cur.strip_suffix(&s_lo) {
                    cur = stem.to_string();
                    break;
                }
            }
        }
        cur
    }

    /// Map a surface adposition/postposition token to its canonical relation label (if declared).
    pub fn canonical_adposition(&self, surface: &str) -> Option<&str> {
        let key = surface.trim();
        if let Some(canon) = self.closed_class.adpositions.get(key) {
            return Some(canon.as_str());
        }
        let lower = key.to_lowercase();
        self.closed_class
            .adpositions
            .iter()
            .find(|(k, _)| k.to_lowercase() == lower)
            .map(|(_, v)| v.as_str())
    }

    /// Return all declarative surface adposition synonyms sharing the same canonical relation tag
    /// (language-blind equivalence class, e.g., `ta.json` maps both `மீது` and `மேல்` -> `located_on`).
    pub fn adposition_synonyms(&self, surface: &str) -> Vec<String> {
        let Some(canon) = self.canonical_adposition(surface) else {
            return Vec::new();
        };
        let mut out: Vec<String> = self
            .closed_class
            .adpositions
            .iter()
            .filter(|(_, v)| v.as_str() == canon)
            .map(|(k, _)| k.clone())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Return the canonical preferred surface adposition for either a surface synonym or
    /// canonical relation tag (shortest by char count, then deterministic lexicographical order).
    /// Zero hardcoded natural-language strings: derived purely from `closed_class.adpositions`.
    pub fn preferred_adposition_surface(&self, surface_or_canon: &str) -> Option<&str> {
        let key = surface_or_canon.trim();
        let canon = self.canonical_adposition(key).unwrap_or(key);
        self.closed_class
            .adpositions
            .iter()
            .filter(|(_, v)| v.as_str() == canon)
            .map(|(k, _)| k.as_str())
            .min_by(|a, b| {
                a.chars()
                    .count()
                    .cmp(&b.chars().count())
                    .then_with(|| a.cmp(b))
            })
    }

    /// Load and validate all bundled declarative language profiles embedded inside `rust/assets/`.
    /// Standalone-safe: works from any working directory with zero Python or filesystem dependency.
    pub fn builtin_profiles() -> &'static BTreeMap<String, LanguageProfileDoc> {
        static BUILTIN: std::sync::OnceLock<BTreeMap<String, LanguageProfileDoc>> =
            std::sync::OnceLock::new();
        BUILTIN.get_or_init(|| {
            let sources: &[(&str, &str)] = &[
                ("en", include_str!("../../assets/language_profiles/en.json")),
                ("si", include_str!("../../assets/language_profiles/si.json")),
                ("ta", include_str!("../../assets/language_profiles/ta.json")),
                ("fr", include_str!("../../assets/language_profiles/fr.json")),
                ("de", include_str!("../../assets/language_profiles/de.json")),
            ];
            let mut map = BTreeMap::new();
            for &(iso, raw) in sources {
                let doc: LanguageProfileDoc = serde_json::from_str(raw)
                    .unwrap_or_else(|e| panic!("bundled language profile {iso}.json invalid: {e}"));
                doc.validate().unwrap_or_else(|e| {
                    panic!("bundled language profile {iso}.json failed validation: {e}")
                });
                map.insert(iso.to_string(), doc);
            }
            map
        })
    }

    /// Strip longest matching leading or trailing declarative `polite_wrappers` (up to 2 passes).
    pub fn strip_polite_wrappers(&self, utterance: &str) -> String {
        let mut cur = utterance.trim().to_string();
        let mut wrappers: Vec<String> = self
            .closed_class
            .polite_wrappers
            .iter()
            .map(|w| w.trim().to_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
        wrappers.sort_by_key(|w| std::cmp::Reverse(w.len()));
        for _ in 0..2 {
            let low = cur.to_lowercase();
            let mut stripped = false;
            for w in &wrappers {
                if let Some(rest) = low.strip_prefix(w.as_str()) {
                    let tail_ok = rest.starts_with(char::is_whitespace);
                    if tail_ok {
                        cur = cur[w.len()..].trim().to_string();
                        stripped = true;
                        break;
                    }
                }
            }
            if !stripped {
                break;
            }
        }
        cur
    }

    /// Classify expository cue phrases present in `utterance` using profile `expository_markers`.
    pub fn match_expository_markers(&self, utterance: &str) -> Vec<(String, String)> {
        let low = utterance.to_lowercase();
        let mut hits = Vec::new();
        for (cat, cues) in &self.closed_class.expository_markers {
            for cue in cues {
                let c_lo = cue.to_lowercase();
                if !c_lo.is_empty() && low.contains(&c_lo) {
                    hits.push((cat.clone(), cue.clone()));
                }
            }
        }
        hits
    }

    /// Load all `*.json` declarative language profiles in `dir` keyed by normalized `iso_code`.
    pub fn load_dir(dir: &Path) -> Result<BTreeMap<String, Self>, String> {
        let mut out = BTreeMap::new();
        let entries = fs::read_dir(dir).map_err(|e| format!("read profile dir {dir:?}: {e}"))?;
        for ent in entries {
            let path = ent.map_err(|e| e.to_string())?.path();
            if path.extension().and_then(|s| s.to_str()) == Some("json") {
                let doc = Self::from_file(&path)?;
                out.insert(doc.iso_code.to_lowercase(), doc);
            }
        }
        Ok(out)
    }
}

/// Enforce `docs/architecture/priors.md §3` domain-purity invariant matching Python
/// `hbllm/hcir/seed/loader.py::_FORBIDDEN_RE` (forbids bare `lava`, `key`, `door`,
/// `color <n> is`, or `action <n> =` game mechanics inside core priors seeds).
pub fn assert_core_priors_domain_purity(raw_text: &str) -> Result<(), String> {
    let bytes = raw_text.as_bytes();
    let lower = raw_text.to_lowercase();
    let lb = lower.as_bytes();
    for term in ["lava", "key", "door"] {
        let tb = term.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = lower[pos..].find(term) {
            let idx = pos + rel;
            let end = idx + tb.len();
            let prev_is_colon = idx > 0 && bytes[idx - 1] == b':';
            let prev_is_word =
                idx > 0 && (lb[idx - 1].is_ascii_alphanumeric() || lb[idx - 1] == b'_');
            let next_is_word =
                end < lb.len() && (lb[end].is_ascii_alphanumeric() || lb[end] == b'_');
            if !prev_is_colon && !prev_is_word && !next_is_word {
                return Err(format!(
                    "core_priors seed violates docs/architecture/priors.md §3: forbidden token {term:?}"
                ));
            }
            pos = idx + 1;
        }
    }
    // Check `color <digits> is` (word-boundary safe even inside quotes/parens).
    let mut cpos = 0usize;
    while let Some(rel) = lower[cpos..].find("color") {
        let idx = cpos + rel;
        let prev_ok = idx == 0 || !(lb[idx - 1].is_ascii_alphanumeric() || lb[idx - 1] == b'_');
        if prev_ok {
            let after = &lower[idx + 5..];
            let ws1 = after.len() - after.trim_start().len();
            if ws1 > 0 {
                let dpart = &after[ws1..];
                let dlen = dpart.bytes().take_while(|b| b.is_ascii_digit()).count();
                if dlen > 0 {
                    let after_d = &dpart[dlen..];
                    let ws2 = after_d.len() - after_d.trim_start().len();
                    if ws2 > 0 {
                        let tail = &after_d[ws2..];
                        let is_end = tail.starts_with("is")
                            && tail
                                .as_bytes()
                                .get(2)
                                .is_none_or(|b| !(b.is_ascii_alphanumeric() || *b == b'_'));
                        if is_end {
                            return Err(
                                "core_priors seed violates docs/architecture/priors.md §3: color <n> is"
                                    .into(),
                            );
                        }
                    }
                }
            }
        }
        cpos = idx + 5;
    }
    // Check `action <digits> =` (word-boundary safe even inside quotes/parens).
    let mut apos = 0usize;
    while let Some(rel) = lower[apos..].find("action") {
        let idx = apos + rel;
        let prev_ok = idx == 0 || !(lb[idx - 1].is_ascii_alphanumeric() || lb[idx - 1] == b'_');
        if prev_ok {
            let after = &lower[idx + 6..];
            let ws1 = after.len() - after.trim_start().len();
            if ws1 > 0 {
                let dpart = &after[ws1..];
                let dlen = dpart.bytes().take_while(|b| b.is_ascii_digit()).count();
                if dlen > 0 && dpart[dlen..].trim_start().starts_with('=') {
                    return Err(
                        "core_priors seed violates docs/architecture/priors.md §3: action <n> ="
                            .into(),
                    );
                }
            }
        }
        apos = idx + 6;
    }
    Ok(())
}

/// Validate a core-priors `.hcir` bundle enforcing BOTH structural `.hcir` rules and
/// `docs/architecture/priors.md §3` domain purity.
pub fn validate_core_priors_pure(
    src: &str,
    limits: ParseLimits,
) -> Result<SeedSummary, ParseError> {
    assert_core_priors_domain_purity(src).map_err(|e| ParseError::new(e, 1, 1))?;
    validate_seed_bundle(src, limits)
}
