//! Pure-Rust `SKILL.md` parser matching `hbllm/hbpkg/parser.py`.
//!
//! Extracts YAML frontmatter metadata (reusing [`crate::yaml::parse_yaml_to_hcir`])
//! and Markdown body sections (`# Steps`, `# Success Criteria`, `# Examples`, `# Notes`)
//! with zero external dependencies and `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::value::HcirValue;
use crate::yaml::parse_yaml_to_hcir;

/// Structured skill extracted from a `SKILL.md` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParsedSkill {
    pub skill_id: String,
    pub name: String,
    pub description: String,
    pub category: String,
    pub trigger_patterns: Vec<String>,
    pub tools_used: Vec<String>,
    pub tags: Vec<String>,
    pub version: u64,
    pub author: String,
    pub steps: Vec<String>,
    pub success_criteria: String,
    pub examples: Vec<BTreeMap<String, String>>,
    pub notes: String,
    pub source_path: String,
    pub raw_markdown: String,
}

impl ParsedSkill {
    /// Convert to a JSON object compatible with `SkillRegistry.store()` / `to_skill_dict()`.
    pub fn to_skill_json(&self) -> serde_json::Value {
        let source = if self.source_path.is_empty() {
            "skill-md".to_string()
        } else {
            format!("skill-md:{}", self.source_path)
        };
        serde_json::json!({
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "steps": self.steps,
            "tools_used": self.tools_used,
            "success_criteria": self.success_criteria,
            "examples": self.examples,
            "version": self.version,
            "source": source,
        })
    }
}

/// Parses `SKILL.md` files (agentskills.io format) into [`ParsedSkill`] records.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkillParser;

impl SkillParser {
    pub fn new() -> Self {
        Self
    }

    /// Parse a single `SKILL.md` file from disk. Returns `None` if missing, unreadable, or invalid.
    pub fn parse_file(&self, path: &Path) -> Option<ParsedSkill> {
        let content = std::fs::read_to_string(path).ok()?;
        let mut skill = self.parse_string(&content)?;
        skill.source_path = path.to_string_lossy().into_owned();
        Some(skill)
    }

    /// Parse a `SKILL.md` string. Returns `None` if frontmatter is missing/invalid or `name` is empty.
    pub fn parse_string(&self, content: &str) -> Option<ParsedSkill> {
        let (frontmatter_raw, body) = split_frontmatter(content)?;
        let parsed = parse_yaml_to_hcir(frontmatter_raw).ok()?;
        let map = match parsed {
            HcirValue::Map(m) => m,
            _ => return None,
        };

        let name = get_string(&map, "name").unwrap_or_default();
        if name.trim().is_empty() {
            return None;
        }
        let description = get_string(&map, "description").unwrap_or_default();
        let category = get_string(&map, "category").unwrap_or_else(|| "general".to_string());
        let author = get_string(&map, "author").unwrap_or_default();
        let version = match map.get("version") {
            Some(HcirValue::Int(v)) => {
                if *v >= 0 {
                    *v as u64
                } else {
                    1
                }
            }
            Some(HcirValue::Str(s)) => s.trim().parse::<u64>().unwrap_or(1),
            Some(HcirValue::Float(f)) if f.is_finite() && *f >= 0.0 => *f as u64,
            _ => 1,
        };
        let tools_used = get_string_list(&map, "tools");
        let tags = get_string_list(&map, "tags");
        let trigger_patterns = match map.get("trigger") {
            Some(HcirValue::Str(s)) => s
                .split('|')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect(),
            Some(HcirValue::List(items)) => items
                .iter()
                .filter_map(hcir_value_to_string)
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            _ => Vec::new(),
        };

        // Deterministic 12-hex content-derived skill_id (zero RNG dependency).
        let skill_id = blake3::hash(content.as_bytes()).to_hex()[..12].to_string();

        let sections = split_sections(body);
        let steps = sections
            .get("steps")
            .map(|t| extract_numbered_items(t))
            .unwrap_or_default();
        let success_criteria = sections
            .get("success criteria")
            .map(|t| t.trim().to_string())
            .unwrap_or_default();
        let examples = sections
            .get("examples")
            .map(|t| extract_examples(t))
            .unwrap_or_default();
        let notes = sections
            .get("notes")
            .map(|t| t.trim().to_string())
            .unwrap_or_default();

        Some(ParsedSkill {
            skill_id,
            name,
            description,
            category,
            trigger_patterns,
            tools_used,
            tags,
            version,
            author,
            steps,
            success_criteria,
            examples,
            notes,
            source_path: String::new(),
            raw_markdown: content.to_string(),
        })
    }

    /// Parse all `*.md` files in a directory in deterministic sorted filename order.
    pub fn parse_directory(&self, directory: &Path) -> Vec<ParsedSkill> {
        let Ok(entries) = std::fs::read_dir(directory) else {
            return Vec::new();
        };
        let mut paths: Vec<_> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("md"))
            .collect();
        paths.sort();
        paths
            .into_iter()
            .filter_map(|p| self.parse_file(&p))
            .collect()
    }
}

/// Extract `(yaml_frontmatter, body)` if `content` begins with `---\n...\n---\n`.
fn split_frontmatter(content: &str) -> Option<(&str, &str)> {
    let rest = content.strip_prefix("---")?;
    // Allow trailing horizontal whitespace before newline.
    let after_open = if let Some(r) = rest.strip_prefix("\r\n") {
        r
    } else if let Some(r) = rest.strip_prefix('\n') {
        r
    } else {
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if let Some(r) = trimmed.strip_prefix("\r\n") {
            r
        } else {
            trimmed.strip_prefix('\n')?
        }
    };

    let mut offset = 0usize;
    for line in after_open.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        if bare.trim_end_matches([' ', '\t']) == "---" {
            let fm = &after_open[..offset];
            let body = &after_open[offset + line.len()..];
            return Some((fm, body));
        }
        offset += line.len();
    }
    None
}

fn split_sections(body: &str) -> BTreeMap<String, String> {
    let mut sections: BTreeMap<String, String> = BTreeMap::new();
    let mut current_header: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    for line in body.lines() {
        if let Some(title) = parse_markdown_header(line) {
            if let Some(prev) = current_header.take() {
                sections.insert(prev, current_lines.join("\n"));
                current_lines.clear();
            }
            current_header = Some(title.trim().to_ascii_lowercase());
        } else if current_header.is_some() {
            current_lines.push(line);
        }
    }
    if let Some(prev) = current_header {
        sections.insert(prev, current_lines.join("\n"));
    }
    sections
}

fn parse_markdown_header(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 {
        return None;
    }
    let after = &line[hashes..];
    let first = after.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    let title = after.trim();
    if title.is_empty() {
        None
    } else {
        Some(title)
    }
}

fn extract_numbered_items(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digit_len == 0 {
            continue;
        }
        let rest = &trimmed[digit_len..];
        let Some(after_delim) = rest.strip_prefix('.').or_else(|| rest.strip_prefix(')')) else {
            continue;
        };
        if after_delim.starts_with(char::is_whitespace) {
            let item = after_delim.trim();
            if !item.is_empty() {
                out.push(item.to_string());
            }
        }
    }
    out
}

fn extract_examples(text: &str) -> Vec<BTreeMap<String, String>> {
    let mut examples = Vec::new();
    let mut current: BTreeMap<String, String> = BTreeMap::new();

    for line in text.trim().lines() {
        let t = line.trim();
        let lower = t.to_ascii_lowercase();
        if lower.starts_with("user:") {
            if !current.is_empty() {
                examples.push(current);
                current = BTreeMap::new();
            }
            let val = t[5..].trim().trim_matches('"').to_string();
            current.insert("user".to_string(), val);
        } else if lower.starts_with("assistant:") {
            let val = t[10..].trim().trim_matches('"').to_string();
            current.insert("assistant".to_string(), val);
        }
    }
    if !current.is_empty() {
        examples.push(current);
    }
    examples
}

fn get_string(map: &BTreeMap<String, HcirValue>, key: &str) -> Option<String> {
    map.get(key).and_then(hcir_value_to_string)
}

fn get_string_list(map: &BTreeMap<String, HcirValue>, key: &str) -> Vec<String> {
    match map.get(key) {
        Some(HcirValue::List(items)) => items.iter().filter_map(hcir_value_to_string).collect(),
        _ => Vec::new(),
    }
}

fn hcir_value_to_string(v: &HcirValue) -> Option<String> {
    match v {
        HcirValue::Str(s) => Some(s.clone()),
        HcirValue::Int(i) => Some(i.to_string()),
        HcirValue::Bool(b) => Some(b.to_string()),
        HcirValue::Float(f) => Some(f.to_string()),
        _ => None,
    }
}
