//! Opt-in, license-verified, SHA-256-checked multilingual pack loader (`HBLLM_LANGUAGE_PACK_DIR`).
//!
//! Zero Python, zero new Cargo dependencies, `#![forbid(unsafe_code)]`.
//! - Fails closed on `eval_only: true`, unrecognized/rejected license tiers, or SHA-256 mismatch.
//! - Honors `HBLLM_REQUIRE_PERMISSIVE_PACK=true` to refuse `sharealike` bundles in widget deployments.
//! - Lazy-loads per-locale `lexical_index`, `concept_bridge`, `constructions`, and
//!   `dialogue_frames` behind a bounded LRU cache (`HBLLM_LANGUAGE_PACK_MAX_LOCALES`, default `8`)
//!   to preserve low RSS. Zero hardcoded natural-language strings live in this module.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use hbllm_hcir_codec::{normalize_language_tag, tokenize_with_spans, LexicalIndex};
use hbllm_hcir_cognition::{split_unicode_clauses, ConstructionTemplate, TemplatePart};
use serde::{Deserialize, Serialize};

use crate::auth::sha256;

const DEFAULT_MAX_CACHED_LOCALES: usize = 8;
const MAX_CACHED_LOCALES_CEILING: usize = 64;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_PACK_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_EXPANSION_TERMS: usize = 20;

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_locale_tag(tag: &str) -> bool {
    if tag.len() < 2 || tag.len() > 16 || tag.starts_with('-') || tag.ends_with('-') {
        return false;
    }
    if tag.contains("--") {
        return false;
    }
    tag.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn is_safe_relative_path(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && !rel.contains('\0')
        && !rel
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
}

/// Read a pack file fail-closed: rejects traversal, symlinks (leaf or parent),
/// escape outside `root_dir`, oversized files, and SHA-256 mismatch.
fn read_verified_pack_file(
    root_dir: &Path,
    rel: &str,
    expected_sha: &str,
    expected_bytes: Option<u64>,
    max_bytes: u64,
) -> Result<Vec<u8>, String> {
    if !is_safe_relative_path(rel) {
        return Err(format!("unsafe pack path: {rel:?}"));
    }
    if !is_valid_sha256_hex(expected_sha) {
        return Err(format!("invalid sha256 digest format for {rel:?}"));
    }
    let mut cur = root_dir.to_path_buf();
    let parts: Vec<&str> = rel.split('/').collect();
    for (idx, seg) in parts.iter().enumerate() {
        cur.push(seg);
        let meta =
            fs::symlink_metadata(&cur).map_err(|e| format!("stat pack path {cur:?}: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlink in language pack: {rel:?}"));
        }
        if idx + 1 < parts.len() {
            if !meta.is_dir() {
                return Err(format!(
                    "expected directory component in pack path: {rel:?}"
                ));
            }
        } else {
            if !meta.is_file() {
                return Err(format!("expected regular file in pack path: {rel:?}"));
            }
            if meta.len() > max_bytes {
                return Err(format!(
                    "pack file {rel:?} exceeds size limit ({} > {max_bytes})",
                    meta.len()
                ));
            }
            if let Some(exp_len) = expected_bytes {
                if exp_len > 0 && meta.len() != exp_len {
                    return Err(format!(
                        "size mismatch for pack file {rel:?}: expected {exp_len}, got {}",
                        meta.len()
                    ));
                }
            }
        }
    }
    let canon = cur
        .canonicalize()
        .map_err(|e| format!("canonicalize pack file {rel:?}: {e}"))?;
    if !canon.starts_with(root_dir) {
        return Err(format!("pack file escapes root directory: {rel:?}"));
    }
    let bytes = fs::read(&canon).map_err(|e| format!("read pack file {rel:?}: {e}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err(format!("pack file {rel:?} exceeded size limit during read"));
    }
    if let Some(exp_len) = expected_bytes {
        if exp_len > 0 && bytes.len() as u64 != exp_len {
            return Err(format!(
                "size mismatch during read for pack file {rel:?}: expected {exp_len}, got {}",
                bytes.len()
            ));
        }
    }
    let actual = hex_encode(&sha256(&bytes));
    if actual != expected_sha {
        return Err(format!(
            "SHA-256 mismatch for pack file {rel:?}: expected {expected_sha}, got {actual}"
        ));
    }
    Ok(bytes)
}

#[derive(Clone, Debug, Deserialize)]
struct PackFileEntry {
    path: String,
    sha256: String,
    #[serde(default)]
    bytes: u64,
    #[serde(default)]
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
    default_locale: Option<String>,
    #[serde(default)]
    script_default_locales: BTreeMap<String, String>,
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
    #[serde(default)]
    exact_full_match: bool,
    #[serde(default)]
    allow_single_literal: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct ConstructionsFile {
    #[serde(default)]
    templates: Vec<PackTemplate>,
}

/// Declarative action slot specification loaded from `dialogue_frames.<lang>.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionSpec {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub required_slots: Vec<String>,
    #[serde(default)]
    pub optional_slots: Vec<String>,
}

/// Declarative per-locale dialogue realization frames & polite wrappers (`CC0-1.0`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DialogueFramesDoc {
    #[serde(default)]
    pub language_tag: String,
    #[serde(default)]
    pub polite_wrappers: Vec<String>,
    #[serde(default)]
    pub action_labels: BTreeMap<String, String>,
    #[serde(default)]
    pub slot_labels: BTreeMap<String, String>,
    #[serde(default)]
    pub frames: BTreeMap<String, String>,
    #[serde(default)]
    pub action_specs: BTreeMap<String, ActionSpec>,
}

#[derive(Clone, Debug, Default)]
struct LocalePackData {
    lexical: Option<LexicalIndex>,
    bridge: BTreeMap<String, Vec<BridgeTarget>>,
    templates: Vec<PackTemplate>,
    dialogue_frames: Option<DialogueFramesDoc>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MatchedIntent {
    pub template_id: String,
    pub target_capability: String,
    pub intent: String,
    pub domain: String,
    pub bindings: BTreeMap<String, String>,
    pub exact_full_match: bool,
}

/// Verified, lazy-loaded multilingual pack store with bounded per-locale caching.
pub struct LanguagePackStore {
    root_dir: PathBuf,
    pack_version: String,
    license_tier: String,
    available_locales: BTreeSet<String>,
    default_locale: Option<String>,
    script_default_locales: BTreeMap<String, String>,
    file_hashes: HashMap<String, (String, u64)>,
    cldr_locale_count: usize,
    max_cached_locales: usize,
    cache: Mutex<(HashMap<String, LocalePackData>, VecDeque<String>, u64)>,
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
        let manifest_meta = fs::symlink_metadata(&manifest_path)
            .map_err(|e| format!("stat manifest {manifest_path:?}: {e}"))?;
        if manifest_meta.file_type().is_symlink() || !manifest_meta.is_file() {
            return Err("refusing non-regular or symlinked manifest.json".to_string());
        }
        if manifest_meta.len() > MAX_MANIFEST_BYTES {
            return Err(format!(
                "manifest.json exceeds size limit ({} > {MAX_MANIFEST_BYTES})",
                manifest_meta.len()
            ));
        }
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
        let mut cldr_bytes: Option<Vec<u8>> = None;
        for fe in &manifest.files {
            if file_hashes.contains_key(&fe.path) {
                return Err(format!("duplicate manifest file entry: {:?}", fe.path));
            }
            // Enforce per-file license_tier when declared (never allow sharealike/eval inside permissive).
            match fe.license_tier.as_str() {
                "" | "permissive" => {}
                "sharealike" if manifest.license_tier == "sharealike" && !require_permissive => {}
                other => {
                    return Err(format!(
                        "refusing file {:?} with license_tier={other:?} in {:?} pack",
                        fe.path, manifest.license_tier
                    ));
                }
            }
            let bytes = read_verified_pack_file(
                &root_dir,
                &fe.path,
                &fe.sha256,
                if fe.bytes > 0 { Some(fe.bytes) } else { None },
                MAX_PACK_FILE_BYTES,
            )?;
            if fe.path == "cldr_locales.json" {
                cldr_bytes = Some(bytes);
            }
            file_hashes.insert(fe.path.clone(), (fe.sha256.clone(), fe.bytes));
        }

        // Parse cldr_locales.json directly from the verified buffer (zero TOCTOU double read).
        let cldr_locale_count = if let Some(raw_bytes) = cldr_bytes {
            let v: serde_json::Value = serde_json::from_slice(&raw_bytes)
                .map_err(|e| format!("parse cldr_locales.json: {e}"))?;
            v.get("locales")
                .and_then(|m| m.as_object())
                .map_or(0, |m| m.len())
        } else {
            0
        };

        let mut available_locales: BTreeSet<String> = BTreeSet::new();
        for raw_loc in manifest.locales {
            let norm = normalize_language_tag(&raw_loc);
            if !is_valid_locale_tag(&norm) {
                return Err(format!(
                    "invalid locale identifier in manifest: {raw_loc:?}"
                ));
            }
            available_locales.insert(norm);
        }
        let default_locale = manifest
            .default_locale
            .as_deref()
            .map(normalize_language_tag)
            .filter(|l| !l.is_empty() && available_locales.contains(l))
            .or_else(|| {
                if available_locales.len() == 1 {
                    available_locales.iter().next().cloned()
                } else {
                    None
                }
            });
        let script_default_locales: BTreeMap<String, String> = manifest
            .script_default_locales
            .into_iter()
            .map(|(k, v)| (k.trim().to_ascii_lowercase(), normalize_language_tag(&v)))
            .filter(|(k, v)| !k.is_empty() && available_locales.contains(v))
            .collect();

        Ok(Self {
            root_dir,
            pack_version: manifest.pack_version,
            license_tier: manifest.license_tier,
            available_locales,
            default_locale,
            script_default_locales,
            file_hashes,
            cldr_locale_count,
            max_cached_locales: max_cached_locales.clamp(1, MAX_CACHED_LOCALES_CEILING),
            cache: Mutex::new((HashMap::new(), VecDeque::new(), 0)),
        })
    }

    /// Explicitly evict all cached locale payloads (forces fresh SHA-256 re-verification on next load).
    pub fn clear_cache(&self) {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.0.clear();
        guard.1.clear();
        guard.2 = guard.2.wrapping_add(1);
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
        let Some((expected_sha, expected_bytes)) = self.file_hashes.get(rel) else {
            return Ok(None);
        };
        let bytes = read_verified_pack_file(
            &self.root_dir,
            rel,
            expected_sha,
            if *expected_bytes > 0 {
                Some(*expected_bytes)
            } else {
                None
            },
            MAX_PACK_FILE_BYTES,
        )?;
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|e| format!("utf8 error reading {rel}: {e}"))
    }

    fn load_locale(&self, lang: &str) -> Result<Option<LocalePackData>, String> {
        let key = normalize_language_tag(lang);
        if key.is_empty() {
            return Ok(None);
        }
        // Try exact tag first (e.g. `zh-cn`), else primary subtag (e.g. `fr` from `fr-FR`).
        let resolved = if self.available_locales.contains(&key) {
            key.clone()
        } else if let Some((primary, _)) = key.split_once('-') {
            if self.available_locales.contains(primary) {
                primary.to_string()
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };

        let load_epoch = {
            let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = guard.0.get(&resolved).cloned() {
                guard.1.retain(|k| k != &resolved);
                guard.1.push_back(resolved);
                return Ok(Some(hit));
            }
            guard.2
        };

        let mut data = LocalePackData::default();
        if let Some(raw) = self.read_verified_string(&format!("lexical_index.{resolved}.json"))? {
            let idx = serde_json::from_str::<LexicalIndex>(&raw)
                .map_err(|e| format!("parse lexical_index.{resolved}.json: {e}"))?;
            data.lexical = Some(idx);
        }
        if let Some(raw) = self.read_verified_string(&format!("concept_bridge.{resolved}.json"))? {
            let bf = serde_json::from_str::<BridgeFile>(&raw)
                .map_err(|e| format!("parse concept_bridge.{resolved}.json: {e}"))?;
            data.bridge = bf.entries;
        }
        if let Some(raw) = self.read_verified_string(&format!("constructions.{resolved}.json"))? {
            let cf = serde_json::from_str::<ConstructionsFile>(&raw)
                .map_err(|e| format!("parse constructions.{resolved}.json: {e}"))?;
            data.templates = cf.templates;
        }
        if let Some(raw) = self.read_verified_string(&format!("dialogue_frames.{resolved}.json"))? {
            let df = serde_json::from_str::<DialogueFramesDoc>(&raw)
                .map_err(|e| format!("parse dialogue_frames.{resolved}.json: {e}"))?;
            data.dialogue_frames = Some(df);
        }

        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.2 == load_epoch {
            if guard.0.len() >= self.max_cached_locales && !guard.0.contains_key(&resolved) {
                if let Some(evicted) = guard.1.pop_front() {
                    guard.0.remove(&evicted);
                }
            }
            guard.1.retain(|k| k != &resolved);
            guard.1.push_back(resolved.clone());
            guard.0.insert(resolved, data.clone());
        }
        Ok(Some(data))
    }

    pub fn dialogue_frames_checked(&self, lang: &str) -> Result<Option<DialogueFramesDoc>, String> {
        Ok(self.load_locale(lang)?.and_then(|d| d.dialogue_frames))
    }

    pub fn dialogue_frames(&self, lang: &str) -> Option<DialogueFramesDoc> {
        self.dialogue_frames_checked(lang).ok().flatten()
    }

    pub fn polite_wrappers_checked(&self, lang: &str) -> Result<Vec<String>, String> {
        Ok(self
            .dialogue_frames_checked(lang)?
            .map(|d| d.polite_wrappers)
            .unwrap_or_default())
    }

    pub fn polite_wrappers(&self, lang: &str) -> Vec<String> {
        self.polite_wrappers_checked(lang).unwrap_or_default()
    }

    /// Manifest-declared default fallback locale (zero hardcoded locale literal in Rust).
    pub fn default_locale(&self) -> Option<&str> {
        self.default_locale.as_deref()
    }

    /// Manifest-declared Unicode script -> default locale mapping (zero hardcoded table in Rust).
    pub fn infer_locale_for_script(&self, script_name: &str) -> Option<&str> {
        self.script_default_locales
            .get(&script_name.trim().to_ascii_lowercase())
            .map(String::as_str)
    }

    /// Render a named frame template from `dialogue_frames.<lang>.json`
    /// (falls back only to manifest-declared `default_locale`).
    pub fn render_frame_checked(
        &self,
        lang: &str,
        frame_key: &str,
        vars: &[(&str, &str)],
    ) -> Result<Option<String>, String> {
        let mut tmpl = self
            .dialogue_frames_checked(lang)?
            .and_then(|d| d.frames.get(frame_key).cloned());
        if tmpl.is_none() {
            if let Some(def) = self.default_locale.as_deref() {
                if normalize_language_tag(lang) != def {
                    tmpl = self
                        .dialogue_frames_checked(def)?
                        .and_then(|d| d.frames.get(frame_key).cloned());
                }
            }
        }
        let Some(mut out) = tmpl else {
            return Ok(None);
        };
        for (k, v) in vars {
            out = out.replace(&format!("{{{k}}}"), v);
        }
        Ok(Some(out))
    }

    pub fn render_frame(
        &self,
        lang: &str,
        frame_key: &str,
        vars: &[(&str, &str)],
    ) -> Option<String> {
        self.render_frame_checked(lang, frame_key, vars)
            .ok()
            .flatten()
    }

    pub fn action_spec_checked(
        &self,
        lang: &str,
        capability: &str,
    ) -> Result<Option<ActionSpec>, String> {
        if let Some(spec) = self
            .dialogue_frames_checked(lang)?
            .and_then(|d| d.action_specs.get(capability).cloned())
        {
            return Ok(Some(spec));
        }
        if let Some(def) = self.default_locale.as_deref() {
            if normalize_language_tag(lang) != def {
                return Ok(self
                    .dialogue_frames_checked(def)?
                    .and_then(|d| d.action_specs.get(capability).cloned()));
            }
        }
        Ok(None)
    }

    pub fn action_spec(&self, lang: &str, capability: &str) -> Option<ActionSpec> {
        self.action_spec_checked(lang, capability).ok().flatten()
    }

    pub fn action_label_checked(
        &self,
        lang: &str,
        capability: &str,
    ) -> Result<Option<String>, String> {
        if let Some(lbl) = self
            .dialogue_frames_checked(lang)?
            .and_then(|d| d.action_labels.get(capability).cloned())
        {
            return Ok(Some(lbl));
        }
        Ok(self.action_spec_checked(lang, capability)?.map(|s| s.label))
    }

    pub fn action_label(&self, lang: &str, capability: &str) -> Option<String> {
        self.action_label_checked(lang, capability).ok().flatten()
    }

    pub fn slot_label_checked(&self, lang: &str, slot: &str) -> Result<Option<String>, String> {
        if let Some(lbl) = self
            .dialogue_frames_checked(lang)?
            .and_then(|d| d.slot_labels.get(slot).cloned())
        {
            return Ok(Some(lbl));
        }
        if let Some(def) = self.default_locale.as_deref() {
            if normalize_language_tag(lang) != def {
                return Ok(self
                    .dialogue_frames_checked(def)?
                    .and_then(|d| d.slot_labels.get(slot).cloned()));
            }
        }
        Ok(None)
    }

    pub fn slot_label(&self, lang: &str, slot: &str) -> Option<String> {
        self.slot_label_checked(lang, slot).ok().flatten()
    }

    /// Strip leading/trailing declarative polite wrappers from normalized word tokens.
    pub fn strip_polite_tokens_checked(
        &self,
        lang: &str,
        tokens: &[String],
    ) -> Result<Vec<String>, String> {
        let wrappers = self.polite_wrappers_checked(lang)?;
        if wrappers.is_empty() || tokens.is_empty() {
            return Ok(tokens.to_vec());
        }
        let wrapper_seqs: Vec<Vec<String>> = wrappers
            .iter()
            .map(|w| {
                tokenize_with_spans(w)
                    .into_iter()
                    .filter(|t| t.is_word && !t.normalized.is_empty())
                    .map(|t| t.normalized)
                    .collect::<Vec<_>>()
            })
            .filter(|seq| !seq.is_empty())
            .collect();
        let mut slice = tokens;
        for _ in 0..2 {
            let mut changed = false;
            for seq in &wrapper_seqs {
                if slice.len() > seq.len() && slice.starts_with(seq.as_slice()) {
                    slice = &slice[seq.len()..];
                    changed = true;
                    break;
                }
                if slice.len() > seq.len() && slice.ends_with(seq.as_slice()) {
                    slice = &slice[..slice.len() - seq.len()];
                    changed = true;
                    break;
                }
            }
            if !changed {
                break;
            }
        }
        Ok(slice.to_vec())
    }

    pub fn strip_polite_tokens(&self, lang: &str, tokens: &[String]) -> Vec<String> {
        self.strip_polite_tokens_checked(lang, tokens)
            .unwrap_or_else(|_| tokens.to_vec())
    }

    /// Convert loaded locale templates into `hcir_cognition::ConstructionTemplate` records.
    pub fn templates_as_cognition(&self, lang: &str) -> Vec<ConstructionTemplate> {
        let Ok(Some(data)) = self.load_locale(lang) else {
            return Vec::new();
        };
        let norm_lang = normalize_language_tag(lang);
        data.templates
            .into_iter()
            .map(|t| ConstructionTemplate {
                id: t.id,
                language_tag: norm_lang.clone(),
                parts: t.parts,
                target_capability: t.target_capability,
            })
            .collect()
    }

    /// Expand query tokens using verified `concept_bridge` + `LexicalIndex` (fail-closed on tamper/parse error).
    pub fn expand_terms_checked(&self, lang: &str, stimulus: &str) -> Result<Vec<String>, String> {
        let Some(data) = self.load_locale(lang)? else {
            return Ok(Vec::new());
        };
        let norm_lang = normalize_language_tag(lang);
        let words: Vec<String> = tokenize_with_spans(stimulus)
            .into_iter()
            .filter(|t| t.is_word && !t.normalized.is_empty())
            .map(|t| t.normalized)
            .collect();
        // Retain whitespace-delimited tokens preserving internal hyphens/apostrophes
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

        // 1. Hyphenated/raw tokens (highest specificity, e.g. "වයි-ෆයි" -> "wifi").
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

        // 2. Trigrams (e.g., 3-word Wikidata aliases like "ආරෝග්යශාලා හෙවත් රෝහල්" -> "hospital").
        for tri in words.windows(3) {
            let tg = format!("{} {} {}", tri[0], tri[1], tri[2]);
            if let Some(targets) = data.bridge.get(&tg) {
                for bt in targets.iter().take(2) {
                    if bt.confidence >= 0.5 {
                        push_term(&mut out, &mut seen, &bt.target);
                    }
                }
            }
        }

        // 3. Bigrams (e.g., "petit déjeuner", "காலை உணவு").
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

        // 4. Unigrams + morphological lemmas/synonyms/transliterations.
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
        Ok(out)
    }

    pub fn expand_terms(&self, lang: &str, stimulus: &str) -> Vec<String> {
        self.expand_terms_checked(lang, stimulus)
            .unwrap_or_default()
    }

    fn match_tokens_against(
        templates: &[PackTemplate],
        tokens: &[String],
    ) -> Option<MatchedIntent> {
        if tokens.is_empty() {
            return None;
        }
        let mut best: Option<(usize, u8, MatchedIntent)> = None;
        for tmpl in templates {
            if tmpl.parts.len() != tokens.len() {
                continue;
            }
            let mut matched = true;
            let mut lit_count = 0usize;
            let mut has_slot = false;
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
                        has_slot = true;
                        bindings.insert(name.clone(), tok.clone());
                    }
                }
            }
            if !matched {
                continue;
            }
            // - Exact full-match dialogue acts (`exact_full_match: true`, no slots) allow 1 literal.
            // - Explicitly flagged slotted templates (`allow_single_literal: true`, or legacy v1.3
            //   `action.*` compatibility) allow 1 literal + slot (e.g. `book <target>`).
            // - All general MASSIVE templates require >= 2 literals to block 1-word query noise.
            let single_lit_ok =
                tmpl.allow_single_literal || tmpl.target_capability.starts_with("action.");
            let allowed = if (tmpl.exact_full_match && !has_slot) || (has_slot && single_lit_ok) {
                lit_count >= 1
            } else {
                lit_count >= 2
            };
            if allowed {
                let specificity_rank = u8::from(tmpl.exact_full_match) + u8::from(single_lit_ok);
                let candidate = MatchedIntent {
                    template_id: tmpl.id.clone(),
                    target_capability: tmpl.target_capability.clone(),
                    intent: tmpl.intent.clone(),
                    domain: tmpl.domain.clone(),
                    bindings,
                    exact_full_match: tmpl.exact_full_match,
                };
                if best.as_ref().is_none_or(|(b_lits, b_rank, _)| {
                    (lit_count, specificity_rank) > (*b_lits, *b_rank)
                }) {
                    best = Some((lit_count, specificity_rank, candidate));
                }
            }
        }
        best.map(|(_, _, m)| m)
    }

    /// Match normalized stimulus tokens (and wrapper-stripped tokens) fail-closed on tamper/parse error.
    pub fn match_construction_checked(
        &self,
        lang: &str,
        stimulus: &str,
    ) -> Result<Option<MatchedIntent>, String> {
        let Some(data) = self.load_locale(lang)? else {
            return Ok(None);
        };
        if data.templates.is_empty() {
            return Ok(None);
        }
        let tokens: Vec<String> = tokenize_with_spans(stimulus)
            .into_iter()
            .filter(|t| t.is_word && !t.normalized.is_empty())
            .map(|t| t.normalized)
            .collect();
        if let Some(hit) = Self::match_tokens_against(&data.templates, &tokens) {
            return Ok(Some(hit));
        }
        let stripped = self.strip_polite_tokens_checked(lang, &tokens)?;
        if stripped != tokens {
            if let Some(hit) = Self::match_tokens_against(&data.templates, &stripped) {
                return Ok(Some(hit));
            }
        }
        // Clause-level fallback (e.g. `"Hi, how are you?"` -> clause `["hi"]`).
        let clauses = split_unicode_clauses(stimulus);
        if clauses.len() > 1 {
            for cl in clauses {
                if let Some(hit) = Self::match_tokens_against(&data.templates, &cl) {
                    return Ok(Some(hit));
                }
                let cl_stripped = self.strip_polite_tokens_checked(lang, &cl)?;
                if cl_stripped != cl {
                    if let Some(hit) = Self::match_tokens_against(&data.templates, &cl_stripped) {
                        return Ok(Some(hit));
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn match_construction(&self, lang: &str, stimulus: &str) -> Option<MatchedIntent> {
        self.match_construction_checked(lang, stimulus)
            .ok()
            .flatten()
    }

    /// Load verified `syntax_patterns.<lang>.json` (optional UD POS/dependency statistics).
    pub fn syntax_patterns_checked(&self, lang: &str) -> Result<Option<serde_json::Value>, String> {
        let norm = normalize_language_tag(lang);
        let Some(raw) = self.read_verified_string(&format!("syntax_patterns.{norm}.json"))? else {
            return Ok(None);
        };
        serde_json::from_str::<serde_json::Value>(&raw)
            .map(Some)
            .map_err(|e| format!("parse syntax_patterns.{norm}.json: {e}"))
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
    fn loads_verified_pack_expands_trigrams_dialogue_acts_and_frames() {
        let tmp = std::env::temp_dir().join(format!("hbllm_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let lex_json = r#"{"entries":[{"language_tag":"fr","surface_normalized":"chambres","senses":[{"language_tag":"fr","surface_normalized":"chambres","sense_id":"s1","symbol_id":"lemma:fr:chambre","inflection_of":"chambre"}]}],"profiles":{},"audit_log":[]}"#;
        let br_json = r#"{"language_tag":"fr","license_tier":"permissive","entries":{"tarif":[{"target":"price","confidence":0.92}],"check-in":[{"target":"arrival","confidence":0.95}],"grand hotel spa":[{"target":"resort","confidence":0.94}]}}"#;
        let cxn_json = r#"{"language_tag":"fr","license_tier":"permissive","templates":[{"id":"cxn:1","language_tag":"fr","parts":[{"kind":"literal","token":"bonjour"},{"kind":"slot","name":"person"}],"target_capability":"massive.greet","intent":"greet","domain":"general"},{"id":"dlg:1","language_tag":"fr","parts":[{"kind":"literal","token":"bonjour"}],"target_capability":"dialogue.greet","intent":"greet","domain":"general","exact_full_match":true},{"id":"act:1","language_tag":"fr","parts":[{"kind":"literal","token":"réserver"},{"kind":"slot","name":"target"}],"target_capability":"action.booking_request","intent":"booking_request","domain":"commerce"},{"id":"cxn:2","language_tag":"fr","parts":[{"kind":"literal","token":"bonjour"},{"kind":"literal","token":"mon"},{"kind":"slot","name":"person"}],"target_capability":"massive.greet","intent":"greet","domain":"general"}]}"#;
        let df_json = r#"{"language_tag":"fr","license_tier":"permissive","spdx_license":"CC0-1.0","polite_wrappers":["s'il vous plaît","je voudrais"],"action_labels":{"action.booking_request":"demande de réservation"},"slot_labels":{"date":"date","quantity":"quantité"},"frames":{"greet":"Bonjour !","clarify_slot":"Pour {action}, précisez : {missing_slots}."},"action_specs":{"action.booking_request":{"label":"booking request","required_slots":["date","quantity"],"optional_slots":["target"]}}}"#;

        let f1 = write_with_sha(&tmp, "lexical_index.fr.json", lex_json, "permissive");
        let f2 = write_with_sha(&tmp, "concept_bridge.fr.json", br_json, "permissive");
        let f3 = write_with_sha(&tmp, "constructions.fr.json", cxn_json, "permissive");
        let f4 = write_with_sha(&tmp, "dialogue_frames.fr.json", df_json, "permissive");

        let manifest = serde_json::json!({
            "pack_version": "v1-test",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["fr"],
            "files": [f1, f2, f3, f4]
        });
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();

        let store = LanguagePackStore::open(&tmp, 4, true).unwrap();
        let expanded = store.expand_terms("fr", "tarif chambres check-in grand hotel spa?");
        assert!(expanded.contains(&"price".to_string()));
        assert!(expanded.contains(&"chambre".to_string()));
        assert!(expanded.contains(&"arrival".to_string()));
        assert!(expanded.contains(&"resort".to_string()));

        // General 1-literal template still blocked (prevents 1-word MASSIVE noise).
        assert!(store.match_construction("fr", "Bonjour Amaya").is_none());
        // Exact-full-match dialogue act matches cleanly on single token.
        let dlg = store.match_construction("fr", "Bonjour!").unwrap();
        assert_eq!(dlg.target_capability, "dialogue.greet");
        assert!(dlg.exact_full_match);
        // Declarative action.* template matches with polite wrapper stripped!
        let act = store
            .match_construction("fr", "je voudrais réserver suite")
            .unwrap();
        assert_eq!(act.target_capability, "action.booking_request");
        assert_eq!(
            act.bindings.get("target").map(String::as_str),
            Some("suite")
        );
        // Declarative frame realization.
        assert_eq!(
            store.render_frame(
                "fr",
                "clarify_slot",
                &[
                    ("action", "demande de réservation"),
                    ("missing_slots", "date")
                ]
            ),
            Some("Pour demande de réservation, précisez : date.".to_string())
        );
        // Multi-literal template (>= 2 literal tokens) matches cleanly.
        let matched = store.match_construction("fr", "Bonjour mon Amaya").unwrap();
        assert_eq!(matched.intent, "greet");
        assert_eq!(
            matched.bindings.get("person").map(String::as_str),
            Some("amaya")
        );

        // Tamper detection on dialogue_frames.fr.json fails closed at runtime without caching empty data.
        let store_df = LanguagePackStore::open(&tmp, 4, true).unwrap();
        fs::write(tmp.join("dialogue_frames.fr.json"), "{}").unwrap();
        assert!(store_df.dialogue_frames_checked("fr").is_err());
        assert!(store_df.expand_terms_checked("fr", "tarif").is_err());
        assert_eq!(
            store_df
                .cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .len(),
            0
        );

        // Tamper detection fails closed at open time.
        fs::write(tmp.join("concept_bridge.fr.json"), "{}").unwrap();
        assert!(LanguagePackStore::open(&tmp, 4, true).is_err());

        // eval_only=true fails closed.
        let eval_mf = serde_json::json!({"pack_version": "ev", "license_tier": "permissive", "eval_only": true, "locales": [], "files": []});
        fs::write(
            tmp.join("manifest.json"),
            serde_json::to_string(&eval_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&tmp, 4, true).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn language_pack_security_negative_matrix_and_concurrency() {
        let base = std::env::temp_dir().join(format!(
            "hbllm_pack_sec_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let outside = base.join("outside");
        let pack = base.join("pack");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&pack).unwrap();
        let secret_file = outside.join("secret.json");
        fs::write(
            &secret_file,
            r#"{"entries":[],"profiles":{},"audit_log":[]}"#,
        )
        .unwrap();

        // 1. Path traversal, invalid sha256, invalid locale, duplicate entry, sharealike-in-permissive.
        assert!(!is_safe_relative_path("../secret.json"));
        assert!(!is_safe_relative_path("/etc/passwd"));
        assert!(!is_safe_relative_path("dir\\file.json"));
        assert!(!is_safe_relative_path("a\0b.json"));
        assert!(!is_valid_locale_tag("../fr"));
        assert!(!is_valid_locale_tag("EN_US"));
        assert!(!is_valid_locale_tag("a"));
        assert!(is_valid_locale_tag("zh-cn"));

        let f_ok = write_with_sha(
            &pack,
            "concept_bridge.en.json",
            r#"{"entries":{}}"#,
            "permissive",
        );
        // Duplicate path
        let dup_mf = serde_json::json!({
            "pack_version": "dup",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["en"],
            "files": [f_ok, f_ok]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&dup_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&pack, 4, true).is_err());

        // ShareAlike file inside permissive manifest
        let f_sa = write_with_sha(
            &pack,
            "concept_bridge.fr.json",
            r#"{"entries":{}}"#,
            "sharealike",
        );
        let mix_mf = serde_json::json!({
            "pack_version": "mix",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["fr"],
            "files": [f_sa]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&mix_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&pack, 4, true).is_err());

        // Invalid locale tag
        let bad_loc_mf = serde_json::json!({
            "pack_version": "badloc",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["../en"],
            "files": [f_ok]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&bad_loc_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&pack, 4, true).is_err());

        // Bad SHA-256 format
        let bad_sha_mf = serde_json::json!({
            "pack_version": "badsha",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["en"],
            "files": [{"path": "concept_bridge.en.json", "sha256": "DEAD", "bytes": 14, "license_tier": "permissive"}]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&bad_sha_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&pack, 4, true).is_err());

        // Missing file referenced in manifest
        let miss_mf = serde_json::json!({
            "pack_version": "miss",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["en"],
            "files": [{"path": "missing.json", "sha256": "a".repeat(64), "bytes": 2, "license_tier": "permissive"}]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&miss_mf).unwrap(),
        )
        .unwrap();
        assert!(LanguagePackStore::open(&pack, 4, true).is_err());

        // Malformed JSON (valid SHA) fails closed without caching!
        let f_bad_json = write_with_sha(&pack, "concept_bridge.en.json", "{not-json", "permissive");
        let mj_mf = serde_json::json!({
            "pack_version": "mj",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["en"],
            "files": [f_bad_json]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&mj_mf).unwrap(),
        )
        .unwrap();
        let mj_store = LanguagePackStore::open(&pack, 4, true).unwrap();
        assert!(mj_store.expand_terms_checked("en", "hello").is_err());
        assert_eq!(mj_store.cache.lock().unwrap().0.len(), 0);

        // Symlink inside pack dir rejected both at open time AND after runtime replacement!
        #[cfg(unix)]
        {
            let link_path = pack.join("lexical_index.en.json");
            std::os::unix::fs::symlink(&secret_file, &link_path).unwrap();
            let secret_sha = hex_encode(&sha256(&fs::read(&secret_file).unwrap()));
            let sym_mf = serde_json::json!({
                "pack_version": "sym",
                "license_tier": "permissive",
                "eval_only": false,
                "locales": ["en"],
                "files": [{"path": "lexical_index.en.json", "sha256": secret_sha, "bytes": 0, "license_tier": "permissive"}]
            });
            fs::write(
                pack.join("manifest.json"),
                serde_json::to_string(&sym_mf).unwrap(),
            )
            .unwrap();
            assert!(
                LanguagePackStore::open(&pack, 4, true).is_err(),
                "symlink in pack must be rejected at open()"
            );
            fs::remove_file(&link_path).unwrap();

            // Runtime symlink replacement after open() + clear_cache() must fail closed!
            let f_lex = write_with_sha(
                &pack,
                "lexical_index.en.json",
                r#"{"entries":[],"profiles":{},"audit_log":[]}"#,
                "permissive",
            );
            let good_mf = serde_json::json!({
                "pack_version": "rt",
                "license_tier": "permissive",
                "eval_only": false,
                "locales": ["en"],
                "files": [f_lex]
            });
            fs::write(
                pack.join("manifest.json"),
                serde_json::to_string(&good_mf).unwrap(),
            )
            .unwrap();
            let rt_store = LanguagePackStore::open(&pack, 9999, true).unwrap();
            assert_eq!(rt_store.max_cached_locales, MAX_CACHED_LOCALES_CEILING);
            fs::remove_file(&link_path).unwrap();
            std::os::unix::fs::symlink(&secret_file, &link_path).unwrap();
            rt_store.clear_cache();
            assert!(
                rt_store.expand_terms_checked("en", "hello").is_err(),
                "runtime symlink replacement must fail closed!"
            );
            fs::remove_file(&link_path).unwrap();
        }

        // Malformed manifest, oversized file check, parent-directory symlink,
        // exact byte-length mismatch, and concurrent clear_cache() race safety.
        let tiny_file = pack.join("tiny.json");
        fs::write(&tiny_file, "{}").unwrap();
        let tiny_sha = hex_encode(&sha256(b"{}"));
        assert!(read_verified_pack_file(&pack, "tiny.json", &tiny_sha, Some(2), 1).is_err());
        assert!(read_verified_pack_file(&pack, "tiny.json", &tiny_sha, Some(99), 1024).is_err());

        // Oversized manifest.json (> MAX_MANIFEST_BYTES) fails closed.
        let big_mf_dir = base.join("big_mf");
        fs::create_dir_all(&big_mf_dir).unwrap();
        fs::write(
            big_mf_dir.join("manifest.json"),
            vec![b' '; (MAX_MANIFEST_BYTES as usize) + 1],
        )
        .unwrap();
        assert!(LanguagePackStore::open(&big_mf_dir, 4, true).is_err());

        // Manifest mutation after open() does not silently accept tampered locale payloads.
        let f_mut = write_with_sha(
            &pack,
            "concept_bridge.it.json",
            r#"{"entries":{"ciao":[{"target":"hello","confidence":0.9}]}}"#,
            "permissive",
        );
        let mut_mf = serde_json::json!({
            "pack_version": "mut",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["it"],
            "files": [f_mut]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&mut_mf).unwrap(),
        )
        .unwrap();
        let mut_store = LanguagePackStore::open(&pack, 4, true).unwrap();
        let f_mut_tampered = write_with_sha(
            &pack,
            "concept_bridge.it.json",
            r#"{"entries":{"ciao":[{"target":"evil","confidence":0.9}]}}"#,
            "permissive",
        );
        let tampered_mf = serde_json::json!({
            "pack_version": "mut2",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["it"],
            "files": [f_mut_tampered]
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&tampered_mf).unwrap(),
        )
        .unwrap();
        assert!(mut_store.expand_terms_checked("it", "ciao").is_err());

        #[cfg(unix)]
        {
            // Parent-directory symlink inside pack must be rejected.
            let sub_link = pack.join("sub");
            std::os::unix::fs::symlink(&outside, &sub_link).unwrap();
            let secret_sha = hex_encode(&sha256(&fs::read(&secret_file).unwrap()));
            let p_sym_mf = serde_json::json!({
                "pack_version": "psym",
                "license_tier": "permissive",
                "eval_only": false,
                "locales": ["en"],
                "files": [{"path": "sub/secret.json", "sha256": secret_sha, "bytes": 0, "license_tier": "permissive"}]
            });
            fs::write(
                pack.join("manifest.json"),
                serde_json::to_string(&p_sym_mf).unwrap(),
            )
            .unwrap();
            assert!(
                LanguagePackStore::open(&pack, 4, true).is_err(),
                "parent directory symlink in pack must be rejected"
            );
            fs::remove_file(&sub_link).unwrap();
        }

        // Concurrent multi-threaded access + clear_cache() epoch invalidation + bounded eviction
        let mut files = Vec::new();
        for loc in ["en", "fr", "de", "es"] {
            files.push(write_with_sha(
                &pack,
                &format!("concept_bridge.{loc}.json"),
                r#"{"entries":{"ping":[{"target":"pong","confidence":0.9}]}}"#,
                "permissive",
            ));
        }
        let conc_mf = serde_json::json!({
            "pack_version": "conc",
            "license_tier": "permissive",
            "eval_only": false,
            "locales": ["en", "fr", "de", "es"],
            "files": files
        });
        fs::write(
            pack.join("manifest.json"),
            serde_json::to_string(&conc_mf).unwrap(),
        )
        .unwrap();
        let store = std::sync::Arc::new(LanguagePackStore::open(&pack, 2, true).unwrap());
        let mut handles = Vec::new();
        for i in 0..8 {
            let s = store.clone();
            handles.push(std::thread::spawn(move || {
                for j in 0..20 {
                    if j % 7 == 0 {
                        s.clear_cache();
                    }
                    let loc = ["en", "fr", "de", "es"][(i + j) % 4];
                    let exp = s.expand_terms_checked(loc, "ping").unwrap();
                    assert!(exp.contains(&"pong".to_string()));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(store.cache.lock().unwrap().0.len() <= 2);
        store.clear_cache();
        assert_eq!(store.cache.lock().unwrap().0.len(), 0);

        let _ = fs::remove_dir_all(&base);
    }
}
