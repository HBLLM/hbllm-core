//! G13, G18, and G19: Deployment-profile identity resolution, reversible legacy
//! tenant-bearing alias mapping with collision quarantine, and narrow audience-bound
//! expiring cross-process delegation tokens with single-use replay protection.

use std::collections::{BTreeMap, BTreeSet};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::authority::{KernelError, Partition, WorkspaceHandle};
use crate::ontology::SymbolId;

// ── G13 · Deployment profiles & identity selection ──────────────────────────

/// Explicit deployment profile. Missing cloud config fails closed and never
/// downgrades to [`DeploymentProfile::Local`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DeploymentProfile {
    Local,
    Embedded,
    SingleOrg,
    Cloud,
}

/// Untrusted selector supplied by a caller at ingress. Treated solely as a
/// hint validated strictly against server-side policy/memberships.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct IdentitySelector {
    pub tenant_id: Option<String>,
    pub workspace_id: Option<String>,
    pub device_id: Option<String>,
}

/// Server-verified workspace membership record.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PrincipalMembership {
    pub principal_id: String,
    pub tenant_id: String,
    pub workspace_id: String,
    pub active: bool,
}

/// Trusted ingress identity resolver producing `(tenant_id, workspace_id, principal_id)`
/// triples for `Host::open` without leaking authority selection into cognitive code.
#[derive(Debug, Default)]
pub struct IdentityAuthority {
    provisioned_device_id: Option<String>,
    single_org_tenant: Option<String>,
    memberships: Vec<PrincipalMembership>,
}

impl IdentityAuthority {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_provisioned_device(mut self, device_id: impl Into<String>) -> Self {
        let id = device_id.into();
        if !id.is_empty() {
            self.provisioned_device_id = Some(id);
        }
        self
    }

    pub fn with_single_org_tenant(mut self, tenant_id: impl Into<String>) -> Self {
        let id = tenant_id.into();
        if !id.is_empty() {
            self.single_org_tenant = Some(id);
        }
        self
    }

    pub fn add_membership(&mut self, membership: PrincipalMembership) {
        if let Some(existing) = self.memberships.iter_mut().find(|m| {
            m.principal_id == membership.principal_id
                && m.tenant_id == membership.tenant_id
                && m.workspace_id == membership.workspace_id
        }) {
            existing.active = membership.active;
        } else {
            self.memberships.push(membership);
        }
    }

    /// Resolve a workspace triple strictly according to `profile` (`G13`).
    pub fn resolve_workspace(
        &self,
        profile: DeploymentProfile,
        authenticated_principal: Option<&str>,
        selector: &IdentitySelector,
    ) -> Result<(String, String, String), KernelError> {
        match profile {
            DeploymentProfile::Local => {
                // Offline local profile provisions an isolated private identity when unconfigured.
                let tenant = selector
                    .tenant_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("local");
                let workspace = selector
                    .workspace_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("default");
                let principal = authenticated_principal
                    .filter(|s| !s.is_empty())
                    .unwrap_or("local_user");
                Ok((
                    tenant.to_string(),
                    workspace.to_string(),
                    principal.to_string(),
                ))
            }
            DeploymentProfile::Embedded => {
                let provisioned = self
                    .provisioned_device_id
                    .as_deref()
                    .ok_or(KernelError::Denied)?;
                if let Some(sel_dev) = selector.device_id.as_deref() {
                    if sel_dev != provisioned {
                        return Err(KernelError::Denied);
                    }
                }
                if let Some(sel_ws) = selector.workspace_id.as_deref() {
                    if sel_ws != provisioned {
                        return Err(KernelError::Denied);
                    }
                }
                if let Some(principal) = authenticated_principal {
                    if principal != provisioned {
                        return Err(KernelError::Denied);
                    }
                }
                Ok((
                    "embedded".to_string(),
                    provisioned.to_string(),
                    provisioned.to_string(),
                ))
            }
            DeploymentProfile::SingleOrg => {
                let principal = authenticated_principal
                    .filter(|s| !s.is_empty())
                    .ok_or(KernelError::Denied)?;
                let org_tenant = self
                    .single_org_tenant
                    .as_deref()
                    .ok_or(KernelError::Denied)?;
                if let Some(sel_t) = selector.tenant_id.as_deref() {
                    if sel_t != org_tenant {
                        return Err(KernelError::Denied);
                    }
                }
                let matches: Vec<&PrincipalMembership> = self
                    .memberships
                    .iter()
                    .filter(|m| m.principal_id == principal && m.tenant_id == org_tenant)
                    .collect();
                if matches.is_empty() {
                    return Err(KernelError::Denied);
                }
                let target_ws = match selector.workspace_id.as_deref().filter(|s| !s.is_empty()) {
                    Some(ws) => {
                        let m = matches
                            .iter()
                            .find(|m| m.workspace_id == ws)
                            .ok_or(KernelError::Denied)?;
                        if !m.active {
                            return Err(KernelError::Denied);
                        }
                        m.workspace_id.clone()
                    }
                    None => {
                        let active: Vec<&&PrincipalMembership> =
                            matches.iter().filter(|m| m.active).collect();
                        match active.as_slice() {
                            [] => return Err(KernelError::Denied),
                            [only] => only.workspace_id.clone(),
                            _ => return Err(KernelError::Conflict),
                        }
                    }
                };
                Ok((org_tenant.to_string(), target_ws, principal.to_string()))
            }
            DeploymentProfile::Cloud => {
                // Cloud NEVER downgrades to Local on missing/invalid auth or selector.
                let principal = authenticated_principal
                    .filter(|s| !s.is_empty())
                    .ok_or(KernelError::Denied)?;
                let matching: Vec<&PrincipalMembership> = self
                    .memberships
                    .iter()
                    .filter(|m| m.principal_id == principal)
                    .collect();
                let active: Vec<&PrincipalMembership> =
                    matching.iter().copied().filter(|m| m.active).collect();

                let sel_t = selector.tenant_id.as_deref().filter(|s| !s.is_empty());
                let sel_w = selector.workspace_id.as_deref().filter(|s| !s.is_empty());

                match (sel_t, sel_w) {
                    (Some(t), Some(w)) => {
                        let entry = matching
                            .iter()
                            .find(|m| m.tenant_id == t && m.workspace_id == w)
                            .ok_or(KernelError::Denied)?;
                        if !entry.active {
                            return Err(KernelError::Denied);
                        }
                        Ok((
                            entry.tenant_id.clone(),
                            entry.workspace_id.clone(),
                            principal.to_string(),
                        ))
                    }
                    (Some(t), None) => {
                        let tenant_active: Vec<&&PrincipalMembership> =
                            active.iter().filter(|m| m.tenant_id == t).collect();
                        match tenant_active.as_slice() {
                            [] => Err(KernelError::Denied),
                            [only] => Ok((
                                only.tenant_id.clone(),
                                only.workspace_id.clone(),
                                principal.to_string(),
                            )),
                            _ => Err(KernelError::Conflict),
                        }
                    }
                    (None, Some(w)) => {
                        let ws_active: Vec<&&PrincipalMembership> =
                            active.iter().filter(|m| m.workspace_id == w).collect();
                        match ws_active.as_slice() {
                            [] => Err(KernelError::Denied),
                            [only] => Ok((
                                only.tenant_id.clone(),
                                only.workspace_id.clone(),
                                principal.to_string(),
                            )),
                            _ => Err(KernelError::Conflict),
                        }
                    }
                    (None, None) => match active.as_slice() {
                        [] => Err(KernelError::Denied),
                        [only] => Ok((
                            only.tenant_id.clone(),
                            only.workspace_id.clone(),
                            principal.to_string(),
                        )),
                        _ => Err(KernelError::Conflict),
                    },
                }
            }
        }
    }
}

// ── G18 · Legacy tenant-bearing alias conversion & quarantine ───────────────

/// Reversible, partition-scoped mapping between legacy tenant-bearing IDs and
/// opaque language-neutral [`SymbolId`]s, with explicit collision quarantine.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LegacyAliasMap {
    forward: BTreeMap<(Partition, String), SymbolId>,
    reverse: BTreeMap<(Partition, SymbolId), BTreeSet<String>>,
    quarantined: BTreeSet<(Partition, String)>,
}

impl LegacyAliasMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a scoped alias. Idempotent for an identical mapping; on collision
    /// with a different [`SymbolId`], quarantines the ambiguous alias and returns
    /// `Err(KernelError::Conflict)`.
    pub fn register_alias(
        &mut self,
        partition: Partition,
        legacy_id: impl Into<String>,
        symbol_id: SymbolId,
    ) -> Result<(), KernelError> {
        let legacy = legacy_id.into();
        if legacy.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        let key = (partition.clone(), legacy.clone());
        if self.quarantined.contains(&key) {
            return Err(KernelError::Conflict);
        }
        if let Some(existing) = self.forward.get(&key).copied() {
            if existing == symbol_id {
                return Ok(());
            }
            // Quarantine ambiguous collision without silently overwriting prior provenance.
            self.quarantined.insert(key.clone());
            self.forward.remove(&key);
            if let Some(set) = self.reverse.get_mut(&(partition.clone(), existing)) {
                set.remove(&legacy);
            }
            return Err(KernelError::Conflict);
        }
        self.forward.insert(key, symbol_id);
        self.reverse
            .entry((partition, symbol_id))
            .or_default()
            .insert(legacy);
        Ok(())
    }

    /// Resolve a legacy ID within `partition`. Returns `Err(KernelError::Conflict)`
    /// if the alias was quarantined due to collision.
    pub fn resolve_symbol(
        &self,
        partition: &Partition,
        legacy_id: &str,
    ) -> Result<Option<SymbolId>, KernelError> {
        let key = (partition.clone(), legacy_id.to_string());
        if self.quarantined.contains(&key) {
            return Err(KernelError::Conflict);
        }
        Ok(self.forward.get(&key).copied())
    }

    /// Return all active legacy aliases mapping to `symbol_id` within `partition`.
    pub fn legacy_aliases_for(&self, partition: &Partition, symbol_id: SymbolId) -> Vec<String> {
        self.reverse
            .get(&(partition.clone(), symbol_id))
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn is_quarantined(&self, partition: &Partition, legacy_id: &str) -> bool {
        self.quarantined
            .contains(&(partition.clone(), legacy_id.to_string()))
    }
}

/// Compatibility guard comparing a historical caller-supplied tenant string against
/// the authenticated [`WorkspaceHandle`] partition (`G18`). Rejects mismatch.
pub fn verify_legacy_tenant_matches(
    ws: &WorkspaceHandle,
    claimed_tenant: &str,
) -> Result<(), KernelError> {
    if ws.partition_clone().tenant_id() != claimed_tenant {
        return Err(KernelError::Denied);
    }
    Ok(())
}

// ── G19 · Audience-bound, expiring, single-use cross-process delegation ─────

/// Ordered delegation scope so narrowing checks are strictly `requested <= parent`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum DelegatedScope {
    ReadOnly = 1,
    Propose = 2,
    Commit = 3,
}

/// Authenticated, audience-bound, expiring, single-use delegation token (`G19`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DelegationToken {
    pub partition: Partition,
    pub scope: DelegatedScope,
    pub audience: String,
    pub purpose: String,
    pub expires_at_ms: u64,
    pub nonce: String,
    mac_hex: String,
}

impl DelegationToken {
    fn canonical_bytes(
        partition: &Partition,
        scope: DelegatedScope,
        audience: &str,
        purpose: &str,
        expires_at_ms: u64,
        nonce: &str,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        let cid = partition.canonical_id();
        for part in [cid.as_str(), audience, purpose, nonce] {
            buf.extend_from_slice(&(part.len() as u64).to_le_bytes());
            buf.extend_from_slice(part.as_bytes());
        }
        buf.push(scope as u8);
        buf.extend_from_slice(&expires_at_ms.to_le_bytes());
        buf
    }

    /// Expose the computed MAC hex string for audit logs (never secret key material).
    pub fn mac_hex(&self) -> &str {
        &self.mac_hex
    }
}

/// Authority issuing and verifying single-use [`DelegationToken`]s with keyed BLAKE3 MACs.
/// Supports optional durable nonce persistence via [`Self::open_persistent`] so consumed
/// nonces remain rejected across process restarts (`Appendix B4`).
pub struct DelegationAuthority {
    signing_key: [u8; 32],
    nonce_path: Option<std::path::PathBuf>,
    consumed_nonces: Mutex<BTreeSet<String>>,
}

impl DelegationAuthority {
    pub fn new(signing_key: [u8; 32]) -> Self {
        Self {
            signing_key,
            nonce_path: None,
            consumed_nonces: Mutex::new(BTreeSet::new()),
        }
    }

    pub fn open_persistent(
        signing_key: [u8; 32],
        nonce_path: impl Into<std::path::PathBuf>,
    ) -> Result<Self, KernelError> {
        let path = nonce_path.into();
        let nonces: BTreeSet<String> = if path.exists() {
            let bytes = std::fs::read(&path).map_err(|e| KernelError::Io(e.to_string()))?;
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?
        } else {
            BTreeSet::new()
        };
        Ok(Self {
            signing_key,
            nonce_path: Some(path),
            consumed_nonces: Mutex::new(nonces),
        })
    }

    fn persist_nonces(path: &std::path::Path, set: &BTreeSet<String>) -> Result<(), KernelError> {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
            }
        }
        let bytes = serde_json::to_vec(set).map_err(|e| KernelError::Codec(e.to_string()))?;
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).map_err(|e| KernelError::Io(e.to_string()))?;
            f.write_all(&bytes)
                .and_then(|()| f.sync_all())
                .map_err(|e| KernelError::Io(e.to_string()))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| KernelError::Io(e.to_string()))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let dir =
                    std::fs::File::open(parent).map_err(|e| KernelError::Io(e.to_string()))?;
                dir.sync_all().map_err(|e| KernelError::Io(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn compute_mac(
        &self,
        partition: &Partition,
        scope: DelegatedScope,
        audience: &str,
        purpose: &str,
        expires_at_ms: u64,
        nonce: &str,
    ) -> String {
        let bytes = DelegationToken::canonical_bytes(
            partition,
            scope,
            audience,
            purpose,
            expires_at_ms,
            nonce,
        );
        blake3::keyed_hash(&self.signing_key, &bytes)
            .to_hex()
            .to_string()
    }

    /// Issue a token whose scope is strictly no broader than `parent_scope`.
    #[allow(clippy::too_many_arguments)]
    pub fn issue(
        &self,
        parent_scope: DelegatedScope,
        requested_scope: DelegatedScope,
        partition: Partition,
        audience: impl Into<String>,
        purpose: impl Into<String>,
        expires_at_ms: u64,
        now_ms: u64,
        nonce: impl Into<String>,
    ) -> Result<DelegationToken, KernelError> {
        if requested_scope > parent_scope {
            return Err(KernelError::Denied);
        }
        let audience = audience.into();
        let purpose = purpose.into();
        let nonce = nonce.into();
        if audience.is_empty() || purpose.is_empty() || nonce.is_empty() {
            return Err(KernelError::InvalidRoles);
        }
        if expires_at_ms <= now_ms {
            return Err(KernelError::Denied);
        }
        let mac_hex = self.compute_mac(
            &partition,
            requested_scope,
            &audience,
            &purpose,
            expires_at_ms,
            &nonce,
        );
        Ok(DelegationToken {
            partition,
            scope: requested_scope,
            audience,
            purpose,
            expires_at_ms,
            nonce,
            mac_hex,
        })
    }

    /// Verify MAC, audience, purpose, expiry, and single-use nonce (`G19`).
    /// Consumes the nonce atomically on success so replays are permanently denied.
    pub fn verify_and_consume(
        &self,
        token: &DelegationToken,
        expected_audience: &str,
        expected_purpose: &str,
        now_ms: u64,
    ) -> Result<Partition, KernelError> {
        if token.audience != expected_audience || token.purpose != expected_purpose {
            return Err(KernelError::Denied);
        }
        if now_ms >= token.expires_at_ms {
            return Err(KernelError::Denied);
        }
        let expected_mac = self.compute_mac(
            &token.partition,
            token.scope,
            &token.audience,
            &token.purpose,
            token.expires_at_ms,
            &token.nonce,
        );
        if expected_mac != token.mac_hex {
            return Err(KernelError::Denied);
        }
        let mut consumed = self.consumed_nonces.lock();
        if let Some(ref path) = self.nonce_path {
            let _lock = crate::store::acquire_snapshot_os_lock(path)?;
            if path.exists() {
                let bytes = std::fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
                let disk_set: BTreeSet<String> = serde_json::from_slice(&bytes)
                    .map_err(|e| KernelError::Codec(e.to_string()))?;
                for n in disk_set {
                    consumed.insert(n);
                }
            }
            if consumed.contains(&token.nonce) {
                return Err(KernelError::Denied);
            }
            let mut next = consumed.clone();
            next.insert(token.nonce.clone());
            Self::persist_nonces(path, &next)?;
            *consumed = next;
        } else if !consumed.insert(token.nonce.clone()) {
            return Err(KernelError::Denied);
        }
        Ok(token.partition.clone())
    }
}
