//! Opt-in, license-verified, SHA-256-checked multilingual pack loader (`HBLLM_LANGUAGE_PACK_DIR`).
//!
//! Zero Python, zero new Cargo dependencies, `#![forbid(unsafe_code)]`.
//! - Fails closed on `eval_only: true`, unrecognized/rejected license tiers, or SHA-256 mismatch.
//! - Honors `HBLLM_REQUIRE_PERMISSIVE_PACK=true` to refuse `sharealike` bundles in widget deployments.
//! - Lazy-loads per-locale `lexical_index`, `concept_bridge`, and `constructions` behind a bounded
//!   LRU/FIFO cache (`HBLLM_LANGUAGE_PACK_MAX_LOCALES`, default `8`) to preserve low RSS.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use hbllm_hcir_codec::{normalize_language_tag, tokenize_with_spans, LexicalIndex};
use hbllm_hcir_cognition::TemplatePart;
use serde::{Deserialize, Serialize};

use crate::auth::sha256;

const DEFAULT_MAX_CACHED_LOCALES: usize = 8;
const MAX_EXPANSION_TERMS: usize = 16;

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn is_safe_relative_path(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && !rel
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
}

#[derive(Clone, Debug, Deserialize)]
struct PackFileEntry {
    path: String,
    sha256: String,
    #[serde(default)]
    #[allow(dead_code)]
    bytes: u64,
    #[serde(default)]
    #[allow(dead_code)]
    license_tier: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PackManifest {
    #[serde(default)]
    pack_version: String,
    license_tier: String,
    #[serde(default)]
    eval_only: bool,
    #[serde(default)]
    locales: Vec<String>,
    #[serde(default)]
    files: Vec<PackFileEntry>,
}

#[derive(Clone, Debug, Deserialize)]
struct BridgeTarget {
    target: String,
    #[serde(default)]
    confidence: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct BridgeFile {
    #[serde(default)]
    entries: BTreeMap<String, Vec<BridgeTarget>>,
}

#[derive(Clone, Debug, Deserialize)]
struct PackTemplate {
    id: String,
    #[serde(default)]
    parts: Vec<TemplatePart>,
    target_capability: String,
    #[serde(default)]
    intent: String,
    #[serde(default)]
    domain: String,
}

#[derive(Clone, Debug, Deserialize)]
struct ConstructionsFile {
    #[serde(default)]
    templates: Vec<PackTemplate>,
}

#[derive(Clone, Debug, Default)]
struct LocalePackData {
    lexical: Option<LexicalIndex>,
    bridge: BTreeMap<String, Vec<BridgeTarget>>,
    templates: Vec<PackTemplate>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MatchedIntent {
    pub template_id: String,
    pub target_capability: String,
    pub intent: String,
    pub domain: String,
    pub bindings: BTreeMap<String, String>,
}

/// Verified, lazy-loaded multilingual pack store with bounded per-locale caching.
pub struct LanguagePackStore {
    root_dir: PathBuf,
    pack_version: String,
    license_tier: String,
    available_locales: BTreeSet<String>,
    file_hashes: HashMap<String, String>,
    cldr_locale_count: usize,
    max_cached_locales: usize,
    cache: Mutex<(HashMap<String, LocalePackData>, VecDeque<String>)>,
}

impl LanguagePackStore {
    /// Open and fail-closed verify a multilingual pack directory (`manifest.json`).
    pub fn open(
        dir: &Path,
        max_cached_locales: usize,
        require_permissive: bool,
    ) -> Result<Self, String> {
        let root_dir = dir
            .canonicalize()
            .map_err(|e| format!("canonicalize language pack dir {dir:?}: {e}"))?;
        let manifest_path = root_dir.join("manifest.json");
        let raw_manifest = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read manifest {manifest_path:?}: {e}"))?;
        let manifest: PackManifest = serde_json::from_str(&raw_manifest)
            .map_err(|e| format!("parse manifest {manifest_path:?}: {e}"))?;

        if manifest.eval_only {
            return Err("refusing eval_only=true pack in hbllm-node runtime".to_string());
        }
        match manifest.license_tier.as_str() {
            "permissive" => {}
            "sharealike" if !require_permissive => {}
            "sharealike" => {
                return Err(
                    "refusing sharealike pack while HBLLM_REQUIRE_PERMISSIVE_PACK=true".to_string(),
                );
            }
            other => {
                return Err(format!(
                    "refusing unsupported/restricted pack license_tier: {other:?}"
                ));
            }
        }

        let mut file_hashes = HashMap::with_capacity(manifest.files.len());
        for fe in &manifest.files {
            if !is_safe_relative_path(&fe.path) {
                return Err(format!("unsafe manifest file path: {:?}", fe.path));
            }
            let fp = root_dir.join(&fe.path);
            let bytes = fs::read(&fp).map_err(|e| format!("read pack file {fp:?}: {e}"))?;
            let actual = hex_encode(&sha256(&bytes));
            if actual != fe.sha256 {
                return Err(format!(
                    "SHA-256 mismatch for pack file {:?}: expected {}, got {}",
                    fe.path, fe.sha256, actual
                ));
            }
            file_hashes.insert(fe.path.clone(), fe.sha256.clone());
        }

        let cldr_locale_count = if file_hashes.contains_key("cldr_locales.json") {
            let raw = fs::read_to_string(root_dir.join("cldr_locales.json"))
                .map_err(|e| format!("read cldr_locales.json: {e}"))?;
            let v: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("parse cldr_locales.json: {e}"))?;
            v.get("locales")
                .and_then(|m| m.as_object())
                .map_or(0, |m| m.len())
        } else {
            0
        };

        let available_locales: BTreeSet<String> = manifest
            .locales
            .into_iter()
            .map(|l| normalize_language_tag(&l))
            .filter(|l| !l.is_empty())
            .collect();

        Ok(Self {
            root_dir,
            pack_version: manifest.pack_version,
            license_tier: manifest.license_tier,
            available_locales,
            file_hashes,
            cldr_locale_count,
            max_cached_locales: max_cached_locales.max(1),
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
        })
    }

    /// Construct from environment (`HBLLM_LANGUAGE_PACK_DIR`). Returns `Ok(None)` when unset.
    pub fn from_env() -> Result<Option<Self>, String> {
        let Ok(raw_dir) = std::env::var("HBLLM_LANGUAGE_PACK_DIR") else {
            return Ok(None);
        };
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let max_cached = std::env::var("HBLLM_LANGUAGE_PACK_MAX_LOCALES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_CACHED_LOCALES);
        let require_permissive = std::env::var("HBLLM_REQUIRE_PERMISSIVE_PACK")
            .ok()
            .is_some_and(|s| {
                matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        Self::open(Path::new(trimmed), max_cached, require_permissive).map(Some)
    }

    fn read_verified_string(&self, rel: &str) -> Result<Option<String>, String> {
        let Some(expected_sha) = self.file_hashes.get(rel) else {
            return Ok(None);
        };
        if !is_safe_relative_path(rel) {
            return Err(format!("unsafe pack path: {rel:?}"));
        }
        let bytes =
            fs::read(self.root_dir.join(rel)).map_err(|e| format!("read pack file {rel}: {e}"))?;
        let actual = hex_encode(&sha256(&bytes));
        if &actual != expected_sha {
            return Err(format!("runtime SHA-256 mismatch for {rel}"));
        }
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|e| format!("utf8 error reading {rel}: {e}"))
    }

    fn load_locale(&self, lang: &str) -> Option<LocalePackData> {
        let key = normalize_language_tag(lang);
        if key.is_empty() {
            return None;
        }
        // Try exact tag first (e.g. `zh-cn`), else primary subtag (e.g. `fr` from `fr-FR`).
        let resolved = if self.available_locales.contains(&key) {
            key.clone()
        } else if let Some((primary, _)) = key.split_once('-') {
            if self.available_locales.contains(primary) {
                primary.to_string()
            } else {
                return None;
            }
        } else {
            return None;
        };

        {
            let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = guard.0.get(&resolved).cloned() {
                guard.1.retain(|k| k != &resolved);
                guard.1.push_back(resolved);
                return Some(hit);
            }
        }

        let mut data = LocalePackData::default();
        if let Ok(Some(raw)) = self.read_verified_string(&format!("lexical_index.{resolved}.json"))
        {
            if let Ok(idx) = serde_json::from_str::<LexicalIndex>(&raw) {
                data.lexical = Some(idx);
            }
        }
        if let Ok(Some(raw)) = self.read_verified_string(&format!("concept_bridge.{resolved}.json"))
        {
            if let Ok(bf) = serde_json::from_str::<BridgeFile>(&raw) {
                data.bridge = bf.entries;
            }
        }
        if let Ok(Some(raw)) = self.read_verified_string(&format!("constructions.{resolved}.json"))
        {
            if let Ok(cf) = serde_json::from_str::<ConstructionsFile>(&raw) {
                data.templates = cf.templates;
            }
        }

        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0.len() >= self.max_cached_locales && !guard.0.contains_key(&resolved) {
            if let Some(evicted) = guard.1.pop_front() {
                guard.0.remove(&evicted);
            }
        }
        guard.1.retain(|k| k != &resolved);
        guard.1.push_back(resolved.clone());
        guard.0.insert(resolved, data.clone());
        Some(data)
    }

    /// Expand query tokens using verified `concept_bridge` + `LexicalIndex` (cross-lingual & lemmas).
    pub fn expand_terms(&self, lang: &str, stimulus: &str) -> Vec<String> {
        let Some(data) = self.load_locale(lang) else {
            return Vec::new();
        };
        let norm_lang = normalize_language_tag(lang);
        let words: Vec<String> = tokenize_with_spans(stimulus)
            .into_iter()
            .filter(|t| t.is_word && !t.normalized.is_empty())
            .map(|t| t.normalized)
            .collect();
        // Also retain whitespace-delimited tokens preserving internal hyphens/apostrophes
        // (e.g. Sinhala "වයි-ෆයි", "check-in", "wi-fi") so concept_bridge keys match verbatim.
        let raw_tokens: Vec<String> = stimulus
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
                    .trim_matches(|c: char| c == '-' || c == '\'')
            })
            .filter(|w| !w.is_empty())
            .map(hbllm_hcir_codec::normalize_token_preserve_unicode)
            .collect();
        let mut seen: BTreeSet<String> = words.iter().cloned().collect();
        for rt in &raw_tokens {
            seen.insert(rt.clone());
        }
        let mut out: Vec<String> = Vec::new();
        let push_term = |out: &mut Vec<String>, seen: &mut BTreeSet<String>, t: &str| {
            let trimmed = t.trim();
            if !trimmed.is_empty()
                && out.len() < MAX_EXPANSION_TERMS
                && seen.insert(trimmed.to_string())
            {
                out.push(trimmed.to_string());
            }
        };

        // Check hyphenated/raw tokens first (highest specificity, e.g. "වයි-ෆයි" -> "wifi").
        for rt in &raw_tokens {
            if rt.contains('-') || rt.contains('\'') {
                if let Some(targets) = data.bridge.get(rt) {
                    for bt in targets.iter().take(3) {
                        if bt.confidence >= 0.5 {
                            push_term(&mut out, &mut seen, &bt.target);
                        }
                    }
                }
                if let Some(ref lex) = data.lexical {
                    for sense in lex.lookup_senses(&norm_lang, rt).into_iter().take(2) {
                        if let Some(inf) = sense.inflection_of.as_deref() {
                            push_term(&mut out, &mut seen, inf);
                        }
                    }
                }
            }
        }

        // Check bigrams next (e.g., multi-word concepts like "petit déjeuner", "காலை உணவு").
        for pair in words.windows(2) {
            let bg = format!("{} {}", pair[0], pair[1]);
            if let Some(targets) = data.bridge.get(&bg) {
                for bt in targets.iter().take(2) {
                    if bt.confidence >= 0.5 {
                        push_term(&mut out, &mut seen, &bt.target);
                    }
                }
            }
        }

        for w in &words {
            if let Some(targets) = data.bridge.get(w) {
                for bt in targets.iter().take(3) {
                    if bt.confidence >= 0.5 {
                        push_term(&mut out, &mut seen, &bt.target);
                    }
                }
            }
            if let Some(ref lex) = data.lexical {
                for sense in lex.lookup_senses(&norm_lang, w).into_iter().take(3) {
                    if let Some(inf) = sense.inflection_of.as_deref() {
                        push_term(&mut out, &mut seen, inf);
                    }
                    if let Some(tr) = sense.transliteration_of.as_deref() {
                        push_term(&mut out, &mut seen, tr);
                    }
                    for syn in sense.synonyms.iter().take(2) {
                        push_term(&mut out, &mut seen, syn);
                    }
                }
            }
            if out.len() >= MAX_EXPANSION_TERMS {
                break;
            }
        }
        out
    }

    /// Match normalized stimulus tokens against loaded `ConstructionTemplate` patterns.
    pub fn match_construction(&self, lang: &str, stimulus: &str) -> Option<MatchedIntent> {
        let data = self.load_locale(lang)?;
        if data.templates.is_empty() {
            return None;
        }
        let tokens: Vec<String> = tokenize_with_spans(stimulus)
            .into_iter()
            .filter(|t| t.is_word && !t.normalized.is_empty())
            .map(|t| t.normalized)
            .collect();
        if tokens.is_empty() {
            return None;
        }

        let mut best: Option<(usize, MatchedIntent)> = None;
        for tmpl in &data.templates {
            if tmpl.parts.len() != tokens.len() {
                continue;
            }
            let mut matched = true;
            let mut lit_count = 0usize;
            let mut bindings = BTreeMap::new();
            for (part, tok) in tmpl.parts.iter().zip(tokens.iter()) {
                match part {
                    TemplatePart::Literal { token } => {
                        if token == tok {
                            lit_count += 1;
                        } else {
                            matched = false;
                            break;
                        }
                    }
                    TemplatePart::Slot { name } => {
                        bindings.insert(name.clone(), tok.clone());
                    }
                }
            }
            // Require >= 2 literal tokens (prevents 1-word query noise like "price" -> "takeaway_order").
            if matched && lit_count >= 2 {
                let candidate = MatchedIntent {
                    template_id: tmpl.id.clone(),
                    target_capability: tmpl.target_capability.clone(),
                    intent: tmpl.intent.clone(),
                    domain: tmpl.domain.clone(),
                    bindings,
                };
                if best.as_ref().is_none_or(|(b_lits, _)| lit_count > *b_lits) {
                    best = Some((lit_count, candidate));
                }
            }
        }
        best.map(|(_, m)| m)
    }

    /// Non-sensitive summary for `GET /v1/health`.
    pub fn summary(&self) -> serde_json::Value {
        let cached = self.cache.lock().unwrap_or_else(|e| e.into_inner()).0.len();
        serde_json::json!({
            "pack_version": self.pack_version,
            "license_tier": self.license_tier,
            "locale_count": self.available_locales.len(),
            "cldr_locale_count": self.cldr_locale_count,
            "cached_locales": cached,
            "max_cached_locales": self.max_cached_locales
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_with_sha(dir: &Path, rel: &str, body: &str, tier: &str) -> serde_json::Value {
        let bytes = body.as_bytes();
        fs::write(dir.join(rel), bytes).unwrap();
        serde_json::json!({
            "path": rel,
            "sha256": hex_encode(&sha256(bytes)),
            "bytes": bytes.len(),
            "license_tier": tier,
        })
    }

    #[test]
    fn loads_verified_pack_expands_bridge_and_matches_template() {
        let tmp = std::env::temp_dir().join(format!("hbllm_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let lex_json = r#"{"entries":[{"language_tag":"fr","surface_normalized":"chambres","senses":[{"language_tag":"fr","surface_normalized":"chambres","sense_id":"s1","symbol_id":"lemma:fr:chambre","inflection_of":"chambre"}]}],"profiles":{},"audit_log":[]}"#;
        let br_json = r#"{"language_tag":"fr","license_tier":"permissive","entries":{"tarif":[{"target":"price","confidence":0.92}],"check-in":[{"target":"arrival","confidence":0.95}]}}"#;
        let cxn_json = r#"{"language_tag":"fr","license_tier":"permissive","templates":[{"id":"cxn:1","language_tag":"fr","parts":[{"kind":"literal","token":"bonjour"},{"kind":"slot","name":"person"}],"target_capability":"massive.greet","intent":"greet","domain":"general"},{"id":"cxn:2","language_tag":"fr","parts":[{"kind":"literal","token":"bonjour"},{"kind":"literal","token":"mon"},{"kind":"slot","name":"person"}],"target_capability":"massive.greet","intent":"greet","domain":"general"}]}"#;
        let f1 = write_with_sha(&tmp, "lexical_index.fr.json", lex_json, "permissive");
        let f2 = write_with_sha(&tmp, "concept_bridge.fr.json", br_json, "permissive");
        let f3 = write_with_sha(&tmp, "constructions.fr.json", cxn_json, "permissive");

        let manifest = serde_json::json!({
            "pack_version": "v1-test",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["fr"],
            "files": [f1, f2, f3]
        });
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();

        let store = LanguagePackStore::open(&tmp, 4, true).unwrap();
        let expanded = store.expand_terms("fr", "tarif chambres check-in?");
        assert!(expanded.contains(&"price".to_string()));
        assert!(expanded.contains(&"chambre".to_string()));
        assert!(expanded.contains(&"arrival".to_string()));
        // Single-literal template must NOT fire (prevents 1-word false positives).
        assert!(store.match_construction("fr", "Bonjour Amaya").is_none());
        // Multi-literal template (>= 2 literal tokens) matches cleanly with slot binding.
        let matched = store.match_construction("fr", "Bonjour mon Amaya").unwrap();
        assert_eq!(matched.intent, "greet");
        assert_eq!(
            matched.bindings.get("person").map(String::as_str),
            Some("amaya")
        );

        // Tamper detection fails closed
        fs::write(tmp.join("concept_bridge.fr.json"), "{}").unwrap();
        assert!(LanguagePackStore::open(&tmp, 4, true).is_err());

        // eval_only=true fails closed
        let eval_mf = serde_json::json!({"pack_version": "ev", "license_tier": "permissive", "eval_only": true, "locales": [], "files": []});
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string(&eval_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&tmp, 4, true).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
