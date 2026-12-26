//! Pure-Rust `.hbpkg` manifest schema, traversal-safe path/name validation,
//! semver compatibility negotiation, and unknown optional extension preservation
//! matching `hbllm/hbpkg/manifest.py`.

use std::collections::{BTreeMap, BTreeSet};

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

/// Hard resource & security limits enforced during `.hbpkg` quarantine verification.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct QuarantineLimits {
    pub max_bundle_bytes: usize,
    pub max_files: usize,
    pub max_file_bytes: usize,
    pub max_total_uncompressed_bytes: usize,
    /// When `true`, any privileged/executable permission scope is denied.
    pub learned_skills_only: bool,
}

impl Default for QuarantineLimits {
    fn default() -> Self {
        Self {
            max_bundle_bytes: 16 * 1024 * 1024,
            max_files: 512,
            max_file_bytes: 4 * 1024 * 1024,
            max_total_uncompressed_bytes: 32 * 1024 * 1024,
            learned_skills_only: true,
        }
    }
}

fn is_privileged_scope(scope: PermissionScope) -> bool {
    matches!(
        scope,
        PermissionScope::ExecuteCode
            | PermissionScope::Shell
            | PermissionScope::ProcessSpawn
            | PermissionScope::WriteFiles
            | PermissionScope::ReadHome
            | PermissionScope::Environment
            | PermissionScope::Internet
            | PermissionScope::Webhook
            | PermissionScope::InvokeLlm
            | PermissionScope::SpawnAgent
            | PermissionScope::ModifyGoals
            | PermissionScope::ModifySkills
            | PermissionScope::Gpio
            | PermissionScope::Mqtt
    )
}

/// Self-contained `.hbpkg` archive bundle (manifest + relative file contents + symbol map).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HBPkgBundle {
    pub manifest: HBPkgManifest,
    /// Mapping from safe relative subpath -> UTF-8 payload content.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// Package-local symbol IDs mapped into target namespace IDs during import.
    #[serde(default)]
    pub symbol_map: BTreeMap<String, String>,
    #[serde(default)]
    pub optional_extensions: BTreeMap<String, serde_json::Value>,
}

/// Detected conflict during quarantine dry-run import.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ImportConflict {
    pub kind: String,
    pub key: String,
    pub reason: String,
}

/// Non-mutating dry-run verification report before committing an import.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DryRunReport {
    pub package_name: String,
    pub version: String,
    pub bundle_digest: String,
    pub remapped_symbols: BTreeMap<String, String>,
    pub files_to_install: Vec<String>,
    pub conflicts: Vec<ImportConflict>,
    pub quarantine_passed: bool,
}

/// Reversible undo manifest captured atomically on `commit_import`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UndoManifest {
    pub import_id: String,
    pub package_name: String,
    pub installed_files: Vec<String>,
    pub previous_files: BTreeMap<String, Option<String>>,
    pub installed_symbols: Vec<String>,
    pub previous_symbols: BTreeMap<String, Option<String>>,
}

/// Per-package ownership record isolating export & undo strictly to one installation (`D2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PackageOwnership {
    import_id: String,
    namespace_prefix: String,
    owned_files: BTreeSet<String>,
    owned_symbols: BTreeSet<String>,
    optional_extensions: BTreeMap<String, serde_json::Value>,
}

/// Pure-Rust in-memory `.hbpkg` store supporting quarantine checks, symbol remapping,
/// dry-run import, atomic commit, owner-checked undo, and isolated bundle export.
#[derive(Clone, Debug, Default)]
pub struct PackageStore {
    installed_packages: BTreeMap<String, HBPkgManifest>,
    ownership: BTreeMap<String, PackageOwnership>,
    files: BTreeMap<String, String>,
    symbols: BTreeMap<String, String>,
    import_seq: u64,
}

impl PackageStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn files(&self) -> &BTreeMap<String, String> {
        &self.files
    }

    pub fn symbols(&self) -> &BTreeMap<String, String> {
        &self.symbols
    }

    pub fn installed_packages(&self) -> &BTreeMap<String, HBPkgManifest> {
        &self.installed_packages
    }

    /// Validate a bundle in quarantine without mutating store state.
    pub fn verify_in_quarantine(
        &self,
        bundle: &HBPkgBundle,
        host_abi: SemVer,
        supported_features: &[&str],
        limits: &QuarantineLimits,
    ) -> Result<String, ParseError> {
        bundle.manifest.validate(host_abi, supported_features)?;

        let serialized =
            serde_json::to_vec(bundle).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        if serialized.len() > limits.max_bundle_bytes {
            return Err(ParseError::new(
                format!(
                    "Bundle size {} exceeds max_bundle_bytes {}",
                    serialized.len(),
                    limits.max_bundle_bytes
                ),
                0,
                0,
            ));
        }

        if limits.learned_skills_only {
            for scope in &bundle.manifest.permissions {
                if is_privileged_scope(*scope) {
                    return Err(ParseError::new(
                        format!(
                            "Privileged permission scope {scope:?} denied in learned_skills_only quarantine"
                        ),
                        0,
                        0,
                    ));
                }
            }
        }

        if bundle.files.len() > limits.max_files {
            return Err(ParseError::new(
                format!(
                    "File count {} exceeds max_files {}",
                    bundle.files.len(),
                    limits.max_files
                ),
                0,
                0,
            ));
        }

        let mut total_bytes = 0usize;
        for (path, content) in &bundle.files {
            if !is_safe_relative_subpath(path) {
                return Err(ParseError::new(
                    format!("Unsafe bundle file path {path:?}"),
                    0,
                    0,
                ));
            }
            if content.len() > limits.max_file_bytes {
                return Err(ParseError::new(
                    format!(
                        "File {path:?} size {} exceeds max_file_bytes {}",
                        content.len(),
                        limits.max_file_bytes
                    ),
                    0,
                    0,
                ));
            }
            total_bytes = total_bytes.saturating_add(content.len());
            if total_bytes > limits.max_total_uncompressed_bytes {
                return Err(ParseError::new(
                    format!(
                        "Total uncompressed size {total_bytes} exceeds limit {}",
                        limits.max_total_uncompressed_bytes
                    ),
                    0,
                    0,
                ));
            }
        }

        Ok(blake3::hash(&serialized).to_hex().to_string())
    }

    /// Perform a non-mutating dry-run import, computing symbol remappings and conflicts.
    pub fn dry_run_import(
        &self,
        bundle: &HBPkgBundle,
        namespace_prefix: &str,
        host_abi: SemVer,
        supported_features: &[&str],
        limits: &QuarantineLimits,
    ) -> Result<DryRunReport, ParseError> {
        let bundle_digest =
            self.verify_in_quarantine(bundle, host_abi, supported_features, limits)?;
        let mut conflicts = Vec::new();
        let mut remapped_symbols = BTreeMap::new();

        for (local_sym, target_sym) in &bundle.symbol_map {
            let remapped = if namespace_prefix.is_empty() {
                target_sym.clone()
            } else {
                format!("{namespace_prefix}::{target_sym}")
            };
            if let Some(existing) = self.symbols.get(&remapped) {
                if existing != local_sym {
                    conflicts.push(ImportConflict {
                        kind: "symbol_collision".to_string(),
                        key: remapped.clone(),
                        reason: format!("Already mapped to {existing:?}"),
                    });
                }
            }
            remapped_symbols.insert(local_sym.clone(), remapped);
        }

        let mut files_to_install = Vec::with_capacity(bundle.files.len());
        for path in bundle.files.keys() {
            let namespaced = if namespace_prefix.is_empty() {
                path.clone()
            } else {
                format!("{namespace_prefix}/{path}")
            };
            if !is_safe_relative_subpath(&namespaced) {
                return Err(ParseError::new(
                    format!("Unsafe remapped path {namespaced:?}"),
                    0,
                    0,
                ));
            }
            if self.files.contains_key(&namespaced) {
                conflicts.push(ImportConflict {
                    kind: "file_exists".to_string(),
                    key: namespaced.clone(),
                    reason: "File already exists in store".to_string(),
                });
            }
            files_to_install.push(namespaced);
        }

        Ok(DryRunReport {
            package_name: bundle.manifest.name.clone(),
            version: bundle.manifest.version.clone(),
            bundle_digest,
            remapped_symbols,
            files_to_install,
            quarantine_passed: conflicts.is_empty(),
            conflicts,
        })
    }

    /// Commit a validated bundle atomically, returning an `UndoManifest` for reversal.
    pub fn commit_import(
        &mut self,
        bundle: &HBPkgBundle,
        namespace_prefix: &str,
        host_abi: SemVer,
        supported_features: &[&str],
        limits: &QuarantineLimits,
    ) -> Result<UndoManifest, ParseError> {
        let report = self.dry_run_import(
            bundle,
            namespace_prefix,
            host_abi,
            supported_features,
            limits,
        )?;
        if !report.conflicts.is_empty() {
            return Err(ParseError::new(
                format!(
                    "Cannot commit import {:?}: {} conflict(s) detected",
                    bundle.manifest.name,
                    report.conflicts.len()
                ),
                0,
                0,
            ));
        }

        self.import_seq += 1;
        let import_id = format!("import-{}-{}", bundle.manifest.name, self.import_seq);

        let mut previous_files = BTreeMap::new();
        let mut installed_files = Vec::new();
        for (path, content) in &bundle.files {
            let namespaced = if namespace_prefix.is_empty() {
                path.clone()
            } else {
                format!("{namespace_prefix}/{path}")
            };
            previous_files.insert(namespaced.clone(), self.files.get(&namespaced).cloned());
            self.files.insert(namespaced.clone(), content.clone());
            installed_files.push(namespaced);
        }

        let mut previous_symbols = BTreeMap::new();
        let mut installed_symbols = Vec::new();
        for (local_sym, remapped) in &report.remapped_symbols {
            previous_symbols.insert(remapped.clone(), self.symbols.get(remapped).cloned());
            self.symbols.insert(remapped.clone(), local_sym.clone());
            installed_symbols.push(remapped.clone());
        }

        let owned_files: BTreeSet<String> = installed_files.iter().cloned().collect();
        let owned_symbols: BTreeSet<String> = installed_symbols.iter().cloned().collect();
        self.installed_packages
            .insert(bundle.manifest.name.clone(), bundle.manifest.clone());
        self.ownership.insert(
            bundle.manifest.name.clone(),
            PackageOwnership {
                import_id: import_id.clone(),
                namespace_prefix: namespace_prefix.to_string(),
                owned_files,
                owned_symbols,
                optional_extensions: bundle.optional_extensions.clone(),
            },
        );

        Ok(UndoManifest {
            import_id,
            package_name: bundle.manifest.name.clone(),
            installed_files,
            previous_files,
            installed_symbols,
            previous_symbols,
        })
    }

    /// Reverse a previously committed import ONLY if its `import_id` is still the
    /// active installation (rejects double-undo, stale undo, and cross-owner undo, `D2`).
    pub fn undo_import(&mut self, undo: &UndoManifest) -> Result<(), ParseError> {
        let active = self.ownership.get(&undo.package_name).ok_or_else(|| {
            ParseError::new(
                format!("Package {:?} is not currently installed", undo.package_name),
                0,
                0,
            )
        })?;
        if active.import_id != undo.import_id {
            return Err(ParseError::new(
                format!(
                    "Stale or cross-owner undo for {:?}: expected active {:?}, got {:?}",
                    undo.package_name, active.import_id, undo.import_id
                ),
                0,
                0,
            ));
        }
        for path in &undo.installed_files {
            match undo.previous_files.get(path) {
                Some(Some(prev)) => {
                    self.files.insert(path.clone(), prev.clone());
                }
                _ => {
                    self.files.remove(path);
                }
            }
        }
        for sym in &undo.installed_symbols {
            match undo.previous_symbols.get(sym) {
                Some(Some(prev)) => {
                    self.symbols.insert(sym.clone(), prev.clone());
                }
                _ => {
                    self.symbols.remove(sym);
                }
            }
        }
        self.installed_packages.remove(&undo.package_name);
        self.ownership.remove(&undo.package_name);
        Ok(())
    }

    /// Deterministically export ONLY the selected package's owned files, symbols,
    /// and preserved `optional_extensions` (never leaks sibling packages even when
    /// `namespace_prefix` is blank, `D2`).
    pub fn export_bundle(
        &self,
        package_name: &str,
        namespace_prefix: &str,
    ) -> Result<HBPkgBundle, ParseError> {
        let manifest = self
            .installed_packages
            .get(package_name)
            .cloned()
            .ok_or_else(|| {
                ParseError::new(format!("Package {package_name:?} is not installed"), 0, 0)
            })?;
        let own = self.ownership.get(package_name).ok_or_else(|| {
            ParseError::new(
                format!("Ownership record missing for package {package_name:?}"),
                0,
                0,
            )
        })?;
        let eff_prefix = if namespace_prefix.is_empty() {
            own.namespace_prefix.as_str()
        } else {
            namespace_prefix
        };

        let file_prefix = if eff_prefix.is_empty() {
            String::new()
        } else {
            format!("{eff_prefix}/")
        };
        let mut files = BTreeMap::new();
        for owned_path in &own.owned_files {
            if let Some(v) = self.files.get(owned_path) {
                let rel = if file_prefix.is_empty() {
                    owned_path.as_str()
                } else {
                    match owned_path.strip_prefix(&file_prefix) {
                        Some(r) => r,
                        None => continue,
                    }
                };
                files.insert(rel.to_string(), v.clone());
            }
        }

        let sym_prefix = if eff_prefix.is_empty() {
            String::new()
        } else {
            format!("{eff_prefix}::")
        };
        let mut symbol_map = BTreeMap::new();
        for owned_sym in &own.owned_symbols {
            if let Some(local_sym) = self.symbols.get(owned_sym) {
                let rel = if sym_prefix.is_empty() {
                    owned_sym.as_str()
                } else {
                    match owned_sym.strip_prefix(&sym_prefix) {
                        Some(r) => r,
                        None => continue,
                    }
                };
                symbol_map.insert(local_sym.clone(), rel.to_string());
            }
        }

        Ok(HBPkgBundle {
            manifest,
            files,
            symbol_map,
            optional_extensions: own.optional_extensions.clone(),
        })
    }
}
