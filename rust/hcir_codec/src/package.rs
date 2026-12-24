//! Pure-Rust `.hbpkg` manifest schema, traversal-safe path/name validation,
//! semver compatibility negotiation, and unknown optional extension preservation
//! matching `hbllm/hbpkg/manifest.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ast::ParseError;

/// Explicit, reviewable sandbox permission scopes requested by `.hbpkg` packages.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionScope {
    ReadFiles,
    WriteFiles,
    ReadHome,
    ExecuteCode,
    Internet,
    Localhost,
    DnsLookup,
    Shell,
    Environment,
    ProcessSpawn,
    SendEmail,
    SendNotification,
    Webhook,
    ReadMemory,
    WriteMemory,
    ReadKnowledge,
    WriteKnowledge,
    InvokeLlm,
    SpawnAgent,
    ModifyGoals,
    ModifySkills,
    Microphone,
    Camera,
    Gpio,
    Mqtt,
}

/// Capability declaration exposed by a package.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityDeclaration {
    pub name: String,
    pub purpose: String,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(default = "default_latency_ms")]
    pub estimated_latency_ms: f64,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub side_effects: Vec<String>,
}

fn default_latency_ms() -> f64 {
    5000.0
}

fn default_confidence() -> f64 {
    0.8
}

/// Distributable `.hbpkg` package manifest preserving unknown optional extensions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HBPkgManifest {
    pub name: String,
    pub version: String,
    #[serde(default = "default_abi_version")]
    pub min_abi_version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capabilities: Vec<CapabilityDeclaration>,
    #[serde(default)]
    pub permissions: Vec<PermissionScope>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    #[serde(default)]
    pub asset_dirs: Vec<String>,
    #[serde(default)]
    pub optional_extensions: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub required_features: Vec<String>,
    #[serde(flatten)]
    pub extra_fields: BTreeMap<String, serde_json::Value>,
}

fn default_abi_version() -> String {
    "1.0.0".to_string()
}

/// Validate a safe package identifier (no traversal, separators, or empty names).
pub fn is_safe_package_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 128 || name == "." || name == ".." || name.contains("..") {
        return false;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Validate a safe relative subpath (rejects absolute paths, Windows drives, `\`, `..`, NUL).
pub fn is_safe_relative_subpath(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        return false;
    }
    // Reject Windows drive prefixes like "C:"
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    raw.split('/').all(|part| part != "..")
}

/// Validate a safe version token (`[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}`).
pub fn is_safe_version(ver: &str) -> bool {
    if ver.is_empty() || ver.len() > 64 {
        return false;
    }
    let mut chars = ver.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '_' | '-'))
}

/// Parsed semantic version `(major, minor, patch)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn parse(s: &str) -> Result<Self, ParseError> {
        let core = s.split(['-', '+']).next().unwrap_or(s);
        let mut parts = core.split('.');
        let major = parts
            .next()
            .and_then(|p| p.parse::<u64>().ok())
            .ok_or_else(|| ParseError::new(format!("Invalid semver major in {s:?}"), 0, 0))?;
        let minor = parts
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .map_err(|_| ParseError::new(format!("Invalid semver minor in {s:?}"), 0, 0))?;
        let patch = parts
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .map_err(|_| ParseError::new(format!("Invalid semver patch in {s:?}"), 0, 0))?;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// Returns `true` if `host_abi` satisfies `min_required` (same major & `>=` minor.patch).
    pub fn is_compatible_with(host_abi: SemVer, min_required: SemVer) -> bool {
        host_abi.major == min_required.major && host_abi >= min_required
    }
}

impl HBPkgManifest {
    /// Parse a canonical JSON `.hbpkg` manifest, validate paths/names/features/semver,
    /// and preserve unknown optional extensions verbatim.
    pub fn parse_json_validated(
        raw: &str,
        host_abi: SemVer,
        supported_features: &[&str],
    ) -> Result<Self, ParseError> {
        let manifest: HBPkgManifest =
            serde_json::from_str(raw).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        manifest.validate(host_abi, supported_features)?;
        Ok(manifest)
    }

    /// Validate manifest invariants without dropping unknown optional extensions.
    pub fn validate(
        &self,
        host_abi: SemVer,
        supported_features: &[&str],
    ) -> Result<(), ParseError> {
        if !is_safe_package_name(&self.name) {
            return Err(ParseError::new(
                format!("Invalid package name {:?}", self.name),
                0,
                0,
            ));
        }
        if !is_safe_version(&self.version) {
            return Err(ParseError::new(
                format!("Invalid package version {:?}", self.version),
                0,
                0,
            ));
        }
        let min_abi = SemVer::parse(&self.min_abi_version)?;
        if !SemVer::is_compatible_with(host_abi, min_abi) {
            return Err(ParseError::new(
                format!(
                    "Incompatible ABI: host {}.{}.{} cannot satisfy required {}.{}.{}",
                    host_abi.major,
                    host_abi.minor,
                    host_abi.patch,
                    min_abi.major,
                    min_abi.minor,
                    min_abi.patch
                ),
                0,
                0,
            ));
        }
        for dir in &self.asset_dirs {
            if !is_safe_relative_subpath(dir) {
                return Err(ParseError::new(
                    format!("Unsafe relative asset_dir {dir:?}"),
                    0,
                    0,
                ));
            }
        }
        for dep in self.dependencies.keys() {
            if !is_safe_package_name(dep) {
                return Err(ParseError::new(
                    format!("Invalid dependency name {dep:?}"),
                    0,
                    0,
                ));
            }
        }
        for feat in &self.required_features {
            if !supported_features.contains(&feat.as_str()) {
                return Err(ParseError::new(
                    format!("Unsupported required feature {feat:?}"),
                    0,
                    0,
                ));
            }
        }
        for cap in &self.capabilities {
            if !cap.estimated_latency_ms.is_finite() || !cap.confidence.is_finite() {
                return Err(ParseError::new(
                    format!("Non-finite numeric field in capability {:?}", cap.name),
                    0,
                    0,
                ));
            }
        }
        Ok(())
    }

    /// Canonical BLAKE3 digest of this manifest (sorted maps via `BTreeMap`).
    pub fn canonical_digest(&self) -> Result<String, ParseError> {
        let bytes = serde_json::to_vec(self).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}
