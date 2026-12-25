//! Explicit config precedence (`defaults < config file < env overrides`)
//! and fail-closed `DeploymentProfile` secret resolution (`G13`).

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_kernel::DeploymentProfile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeConfig {
    pub profile: DeploymentProfile,
    pub tenant_id: String,
    pub workspace_id: String,
    pub principal_id: String,
    pub snapshot_path: PathBuf,
    pub abi_version: String,
    pub max_fuel: u64,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            profile: DeploymentProfile::Local,
            tenant_id: "default".to_string(),
            workspace_id: "main".to_string(),
            principal_id: "operator".to_string(),
            snapshot_path: PathBuf::from("./hbllm_node.snap"),
            abi_version: "1.0.0".to_string(),
            max_fuel: 1_000,
        }
    }
}

pub fn parse_deployment_profile(raw: &str) -> Result<DeploymentProfile, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local" => Ok(DeploymentProfile::Local),
        "embedded" => Ok(DeploymentProfile::Embedded),
        "single_org" | "single-org" => Ok(DeploymentProfile::SingleOrg),
        "cloud" => Ok(DeploymentProfile::Cloud),
        other => Err(format!(
            "unsupported deployment profile {other:?} (expected local|embedded|single_org|cloud)"
        )),
    }
}

/// Resolve the bearer-token MAC secret according to `DeploymentProfile` (`G13`).
/// - `Cloud` / `SingleOrg`: strictly fails closed if `env_secret` is missing, < 16 bytes,
///   or equal to the legacy `"dev-local-secret"` literal.
/// - `Local` / `Embedded`: uses `env_secret` when provided, otherwise provisions and persists
///   an instance-scoped secret at `<data_dir>/.local_auth_secret` on first launch.
pub fn resolve_auth_secret(
    profile: DeploymentProfile,
    env_secret: Option<&str>,
    data_dir: &Path,
) -> Result<String, String> {
    if let Some(raw) = env_secret.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "dev-local-secret" {
            return Err("insecure legacy secret 'dev-local-secret' is rejected".to_string());
        }
        if matches!(
            profile,
            DeploymentProfile::Cloud | DeploymentProfile::SingleOrg
        ) && raw.len() < 16
        {
            return Err(format!(
                "HBLLM_AUTH_SECRET must be >= 16 bytes for {profile:?} profile"
            ));
        }
        return Ok(raw.to_string());
    }
    if matches!(
        profile,
        DeploymentProfile::Cloud | DeploymentProfile::SingleOrg
    ) {
        return Err(format!(
            "HBLLM_AUTH_SECRET is mandatory for {profile:?} profile (fail-closed)"
        ));
    }

    fs::create_dir_all(data_dir).map_err(|e| format!("create data_dir {data_dir:?}: {e}"))?;
    let secret_path = data_dir.join(".local_auth_secret");
    if secret_path.exists() {
        let existing = fs::read_to_string(&secret_path)
            .map_err(|e| format!("read local auth secret {secret_path:?}: {e}"))?;
        let trimmed = existing.trim();
        if trimmed.len() >= 32 {
            return Ok(trimmed.to_string());
        }
        return Err(format!(
            "corrupt or too-short local auth secret at {secret_path:?}"
        ));
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seed = format!(
        "hbllm-local:{}:{}:{}:{:?}",
        std::process::id(),
        nanos,
        data_dir.display(),
        std::thread::current().id()
    );
    let generated = blake3::hash(seed.as_bytes()).to_hex().to_string();
    let mut f = File::create(&secret_path)
        .map_err(|e| format!("create local auth secret {secret_path:?}: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&secret_path, fs::Permissions::from_mode(0o600));
    }
    f.write_all(generated.as_bytes())
        .map_err(|e| format!("write local auth secret {secret_path:?}: {e}"))?;
    f.sync_all()
        .map_err(|e| format!("sync local auth secret {secret_path:?}: {e}"))?;
    Ok(generated)
}

impl NodeConfig {
    pub fn load(config_file: Option<&Path>) -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Some(p) = config_file {
            let raw = fs::read_to_string(p).map_err(|e| format!("read config {p:?}: {e}"))?;
            let overlay: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("parse config {p:?}: {e}"))?;
            if let Some(v) = overlay.get("profile").and_then(|x| x.as_str()) {
                cfg.profile = parse_deployment_profile(v)?;
            }
            if let Some(v) = overlay.get("tenant_id").and_then(|x| x.as_str()) {
                cfg.tenant_id = v.to_string();
            }
            if let Some(v) = overlay.get("workspace_id").and_then(|x| x.as_str()) {
                cfg.workspace_id = v.to_string();
            }
            if let Some(v) = overlay.get("principal_id").and_then(|x| x.as_str()) {
                cfg.principal_id = v.to_string();
            }
            if let Some(v) = overlay.get("snapshot_path").and_then(|x| x.as_str()) {
                cfg.snapshot_path = PathBuf::from(v);
            }
            if let Some(v) = overlay.get("max_fuel").and_then(|x| x.as_u64()) {
                cfg.max_fuel = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_PROFILE") {
            if !v.trim().is_empty() {
                cfg.profile = parse_deployment_profile(&v)?;
            }
        }
        if let Ok(v) = env::var("HBLLM_TENANT_ID") {
            if !v.is_empty() {
                cfg.tenant_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_WORKSPACE_ID") {
            if !v.is_empty() {
                cfg.workspace_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_PRINCIPAL_ID") {
            if !v.is_empty() {
                cfg.principal_id = v;
            }
        }
        if let Ok(v) = env::var("HBLLM_SNAPSHOT_PATH") {
            if !v.is_empty() {
                cfg.snapshot_path = PathBuf::from(v);
            }
        }
        if cfg.tenant_id.is_empty() || cfg.workspace_id.is_empty() || cfg.principal_id.is_empty() {
            return Err("tenant_id, workspace_id, and principal_id must be non-empty".to_string());
        }
        Ok(cfg)
    }
}
