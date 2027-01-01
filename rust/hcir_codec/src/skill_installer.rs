//! Pure-Rust filesystem `SkillInstaller` matching `hbllm/hbpkg/installer.py`.
//!
//! Enforces strict traversal/symlink confinement (`HB-101`), reuses [`SkillParser`],
//! and guarantees atomic rollback if secondary capability registration fails.
//! Zero Python, zero PyO3, `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::package::is_safe_package_name;
use crate::skill_md::{ParsedSkill, SkillParser};

/// Validate a safe skill identifier matching `hbllm/hbpkg/installer.py::_is_valid_skill_name`.
pub fn is_valid_skill_name(name: &str) -> bool {
    is_safe_package_name(name)
}

/// Result of attempting to install one `SKILL.md` file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct InstallResult {
    pub name: String,
    pub success: bool,
    pub message: String,
    pub skill_id: String,
    pub source_path: String,
}

impl InstallResult {
    pub fn is_error(&self) -> bool {
        !self.success
    }
}

/// Aggregate result of batch directory installation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BatchInstallResult {
    pub results: Vec<InstallResult>,
}

impl BatchInstallResult {
    pub fn success_count(&self) -> usize {
        self.results.iter().filter(|r| r.success).count()
    }

    pub fn error_count(&self) -> usize {
        self.results.iter().filter(|r| r.is_error()).count()
    }

    pub fn all_success(&self) -> bool {
        self.results.iter().all(|r| r.success)
    }
}

/// Pluggable persistent skill registry port (decoupled from any concrete DB/SQLite).
pub trait SkillRegistryPort {
    fn store_skill(&mut self, skill: &ParsedSkill) -> Result<(), String>;
    fn get_skill(&self, name: &str) -> Option<ParsedSkill>;
    fn remove_skill(&mut self, name: &str) -> bool;
    fn list_skills(&self) -> Vec<ParsedSkill>;
}

/// Pluggable planner-visible capability registration port.
pub trait CapabilityRegistrationPort {
    fn register_skill_capability(&mut self, skill: &ParsedSkill) -> Result<(), String>;
    fn unregister_skill_capability(&mut self, skill_name: &str) -> bool;
}

/// Simple deterministic in-memory skill registry for tests and embedded nodes.
#[derive(Clone, Debug, Default)]
pub struct InMemorySkillRegistry {
    skills: BTreeMap<String, ParsedSkill>,
}

impl InMemorySkillRegistry {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SkillRegistryPort for InMemorySkillRegistry {
    fn store_skill(&mut self, skill: &ParsedSkill) -> Result<(), String> {
        if !is_valid_skill_name(&skill.name) {
            return Err(format!("invalid skill name {:?}", skill.name));
        }
        self.skills.insert(skill.name.clone(), skill.clone());
        Ok(())
    }

    fn get_skill(&self, name: &str) -> Option<ParsedSkill> {
        self.skills.get(name).cloned()
    }

    fn remove_skill(&mut self, name: &str) -> bool {
        self.skills.remove(name).is_some()
    }

    fn list_skills(&self) -> Vec<ParsedSkill> {
        self.skills.values().cloned().collect()
    }
}

/// Discovers, validates, confines, and atomically installs `SKILL.md` files.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkillInstaller {
    parser: SkillParser,
}

impl SkillInstaller {
    pub fn new() -> Self {
        Self {
            parser: SkillParser::new(),
        }
    }

    fn validate_path_confined(path: &Path, allowed_root: Option<&Path>) -> Result<(), String> {
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(format!("path traversal rejected: {}", path.display()));
        }
        let meta = std::fs::symlink_metadata(path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink skill path rejected: {}", path.display()));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "skill path is not a regular file: {}",
                path.display()
            ));
        }
        if let Some(root) = allowed_root {
            let canon_root = root
                .canonicalize()
                .map_err(|e| format!("cannot canonicalize root {}: {e}", root.display()))?;
            let canon_path = path
                .canonicalize()
                .map_err(|e| format!("cannot canonicalize {}: {e}", path.display()))?;
            if !canon_path.starts_with(&canon_root) {
                return Err(format!(
                    "skill path {} escapes allowed root {}",
                    path.display(),
                    root.display()
                ));
            }
        }
        Ok(())
    }

    fn validate_skill(skill: &ParsedSkill) -> Option<String> {
        if !is_valid_skill_name(&skill.name) {
            return Some(format!("Invalid skill name {:?}", skill.name));
        }
        if skill.steps.is_empty() {
            return Some(format!(
                "Skill {:?} must define at least one step",
                skill.name
            ));
        }
        for tool in &skill.tools_used {
            if tool.trim().is_empty() || tool.contains('\0') {
                return Some(format!(
                    "Invalid tool declaration {tool:?} in {:?}",
                    skill.name
                ));
            }
        }
        None
    }

    /// Install a single `SKILL.md` file atomically across skill and capability registries.
    pub fn install_file<'s, 'c>(
        &self,
        path: &Path,
        allowed_root: Option<&Path>,
        skill_registry: Option<&mut (dyn SkillRegistryPort + 's)>,
        capability_registry: Option<&mut (dyn CapabilityRegistrationPort + 'c)>,
    ) -> InstallResult {
        let fallback_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        if skill_registry.is_none() && capability_registry.is_none() {
            return InstallResult {
                name: fallback_name,
                success: false,
                message: "No skill or capability registry configured".to_string(),
                skill_id: String::new(),
                source_path: path.to_string_lossy().into_owned(),
            };
        }
        if let Err(err) = Self::validate_path_confined(path, allowed_root) {
            return InstallResult {
                name: fallback_name,
                success: false,
                message: err,
                skill_id: String::new(),
                source_path: path.to_string_lossy().into_owned(),
            };
        }
        let Some(parsed) = self.parser.parse_file(path) else {
            return InstallResult {
                name: fallback_name,
                success: false,
                message: format!("Failed to parse skill file: {}", path.display()),
                skill_id: String::new(),
                source_path: path.to_string_lossy().into_owned(),
            };
        };
        if let Some(err) = Self::validate_skill(&parsed) {
            return InstallResult {
                name: parsed.name,
                success: false,
                message: err,
                skill_id: parsed.skill_id,
                source_path: path.to_string_lossy().into_owned(),
            };
        }

        let mut stored = false;
        let mut skill_reg = skill_registry;
        if let Some(ref mut reg) = skill_reg {
            if let Err(err) = reg.store_skill(&parsed) {
                return InstallResult {
                    name: parsed.name,
                    success: false,
                    message: format!("store_skill failed: {err}"),
                    skill_id: parsed.skill_id,
                    source_path: path.to_string_lossy().into_owned(),
                };
            }
            stored = true;
        }

        if let Some(cap_reg) = capability_registry {
            if let Err(err) = cap_reg.register_skill_capability(&parsed) {
                // Atomic rollback: remove from skill registry if capability wiring failed.
                if stored {
                    if let Some(ref mut reg) = skill_reg {
                        let _ = reg.remove_skill(&parsed.name);
                    }
                }
                return InstallResult {
                    name: parsed.name,
                    success: false,
                    message: format!("register_skill_capability failed (rolled back): {err}"),
                    skill_id: parsed.skill_id,
                    source_path: path.to_string_lossy().into_owned(),
                };
            }
        }

        InstallResult {
            name: parsed.name,
            success: true,
            message: "installed".to_string(),
            skill_id: parsed.skill_id,
            source_path: path.to_string_lossy().into_owned(),
        }
    }

    /// Install all regular `*.md` files in a directory in deterministic sorted order.
    pub fn install_directory(
        &self,
        dir: &Path,
        mut skill_registry: Option<&mut dyn SkillRegistryPort>,
        mut capability_registry: Option<&mut dyn CapabilityRegistrationPort>,
    ) -> BatchInstallResult {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return BatchInstallResult {
                results: vec![InstallResult {
                    name: dir.to_string_lossy().into_owned(),
                    success: false,
                    message: format!("Skills directory not found: {}", dir.display()),
                    skill_id: String::new(),
                    source_path: dir.to_string_lossy().into_owned(),
                }],
            };
        };
        let mut paths: Vec<_> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
            .collect();
        paths.sort();

        let mut results = Vec::with_capacity(paths.len());
        for p in paths {
            let sr = skill_registry.as_deref_mut();
            let cr = capability_registry.as_deref_mut();
            results.push(self.install_file(&p, Some(dir), sr, cr));
        }
        BatchInstallResult { results }
    }

    /// Uninstall a skill from both registries atomically.
    pub fn uninstall(
        &self,
        name: &str,
        skill_registry: Option<&mut dyn SkillRegistryPort>,
        capability_registry: Option<&mut dyn CapabilityRegistrationPort>,
    ) -> bool {
        let mut removed = false;
        if let Some(reg) = skill_registry {
            removed |= reg.remove_skill(name);
        }
        if let Some(cap) = capability_registry {
            removed |= cap.unregister_skill_capability(name);
        }
        removed
    }
}
