//! M5/R4 authentication, OIDC claim mapping, and triple-key session registry (`A06`).
//!
//! Enforces strict `(tenant_id, workspace_id, principal_id)` session partitioning,
//! keyed BLAKE3 bearer token MAC verification, expiry, immediate revocation, and
//! explicit admin role checks (zero tenant-only keys).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use hbllm_hcir_kernel::IdentitySelector;
use serde::{Deserialize, Serialize};

static NEXT_AUTH_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Authoritative triple-key session identity (`A06`).
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct SessionKey {
    pub tenant_id: String,
    pub workspace_id: String,
    pub principal_id: String,
}

/// Verified token claims returned by [`AuthService::verify_bearer`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AuthClaims {
    pub token_id: String,
    pub key: SessionKey,
    pub is_admin: bool,
    pub scopes: BTreeSet<String>,
    pub expires_at_ms: u64,
    #[serde(default)]
    pub issued_epoch: u64,
}

/// Sealed, unforgeable proof of authentication & authorization bound to one
/// [`AuthService`] instance and monotonic principal epoch (`B1`).
///
/// ```compile_fail
/// use hbllm_node::VerifiedGrant;
/// let _forged = VerifiedGrant {
///     auth_instance_id: 1,
///     token_id: "fake".into(),
///     key: unreachable!(),
///     is_admin: true,
///     scopes: Default::default(),
///     expires_at_ms: u64::MAX,
///     epoch: 0,
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedGrant {
    auth_instance_id: u64,
    token_id: String,
    key: SessionKey,
    is_admin: bool,
    scopes: BTreeSet<String>,
    expires_at_ms: u64,
    epoch: u64,
}

impl VerifiedGrant {
    pub fn key(&self) -> &SessionKey {
        &self.key
    }

    pub fn token_id(&self) -> &str {
        &self.token_id
    }

    pub fn is_admin(&self) -> bool {
        self.is_admin
    }

    pub fn scopes(&self) -> &BTreeSet<String> {
        &self.scopes
    }

    pub fn expires_at_ms(&self) -> u64 {
        self.expires_at_ms
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AuthError {
    MissingToken,
    MalformedToken,
    InvalidSignature,
    Expired,
    Revoked,
    Forbidden,
    UnboundIdentity,
}

/// Minimal OIDC claim set mapped into kernel `IdentitySelector`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OidcClaims {
    pub iss: String,
    pub sub: String,
    pub tenant_id: String,
    pub workspace_id: String,
    #[serde(default)]
    pub roles: Vec<String>,
}

impl OidcClaims {
    pub fn to_identity_selector(&self) -> Result<IdentitySelector, AuthError> {
        if self.tenant_id.trim().is_empty()
            || self.workspace_id.trim().is_empty()
            || self.sub.trim().is_empty()
        {
            return Err(AuthError::UnboundIdentity);
        }
        Ok(IdentitySelector {
            tenant_id: Some(self.tenant_id.clone()),
            workspace_id: Some(self.workspace_id.clone()),
            device_id: Some(self.sub.clone()),
        })
    }
}

/// Active session entry inside triple-key [`SessionRegistry`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SessionEntry {
    pub session_id: String,
    pub key: SessionKey,
    pub active: bool,
    pub expires_at_ms: u64,
}

/// Persistent auth revocation & session snapshot (zero raw secret persisted).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PersistedAuthState {
    revoked_tokens: BTreeSet<String>,
    revoked_principals: Vec<SessionKey>,
    sessions: Vec<SessionEntry>,
    #[serde(default)]
    revocation_epoch: u64,
    #[serde(default)]
    principal_epochs: Vec<(SessionKey, u64)>,
}

/// Keyed BLAKE3 token authority & triple-key `(tenant, workspace, principal)` session registry.
pub struct AuthService {
    instance_id: u64,
    mac_key: [u8; 32],
    revocation_epoch: u64,
    principal_epochs: BTreeMap<SessionKey, u64>,
    revoked_tokens: BTreeSet<String>,
    revoked_principals: BTreeSet<SessionKey>,
    sessions: BTreeMap<SessionKey, SessionEntry>,
}

impl AuthService {
    pub fn new(secret: &str) -> Self {
        let mac_key = *blake3::hash(secret.as_bytes()).as_bytes();
        Self {
            instance_id: NEXT_AUTH_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            mac_key,
            revocation_epoch: 0,
            principal_epochs: BTreeMap::new(),
            revoked_tokens: BTreeSet::new(),
            revoked_principals: BTreeSet::new(),
            sessions: BTreeMap::new(),
        }
    }

    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub fn revocation_epoch(&self) -> u64 {
        self.revocation_epoch
    }

    pub fn principal_epoch(&self, key: &SessionKey) -> u64 {
        self.principal_epochs.get(key).copied().unwrap_or(0)
    }

    pub fn revoked_principals_list(&self) -> Vec<SessionKey> {
        self.revoked_principals.iter().cloned().collect()
    }

    /// Mint a signed bearer token carrying canonical JSON claims, monotonic principal epoch,
    /// and a keyed BLAKE3 MAC.
    pub fn mint_bearer(&self, claims: &AuthClaims) -> Result<String, AuthError> {
        if claims.key.tenant_id.is_empty()
            || claims.key.workspace_id.is_empty()
            || claims.key.principal_id.is_empty()
        {
            return Err(AuthError::UnboundIdentity);
        }
        let mut stamped = claims.clone();
        stamped.issued_epoch = self.principal_epoch(&claims.key);
        let payload = serde_json::to_string(&stamped).map_err(|_| AuthError::MalformedToken)?;
        let mac = blake3::keyed_hash(&self.mac_key, payload.as_bytes())
            .to_hex()
            .to_string();
        let hex_payload = hex_encode(payload.as_bytes());
        Ok(format!("{hex_payload}.{mac}"))
    }

    /// Verify token signature, expiry, revocation status, and monotonic principal epoch.
    pub fn verify_bearer(&self, token: &str, now_ms: u64) -> Result<AuthClaims, AuthError> {
        let Some((hex_payload, mac)) = token.split_once('.') else {
            return Err(AuthError::MalformedToken);
        };
        let payload_bytes = hex_decode(hex_payload).ok_or(AuthError::MalformedToken)?;
        let expected = blake3::keyed_hash(&self.mac_key, &payload_bytes)
            .to_hex()
            .to_string();
        if expected != mac {
            return Err(AuthError::InvalidSignature);
        }
        let claims: AuthClaims =
            serde_json::from_slice(&payload_bytes).map_err(|_| AuthError::MalformedToken)?;
        if claims.key.tenant_id.is_empty()
            || claims.key.workspace_id.is_empty()
            || claims.key.principal_id.is_empty()
        {
            return Err(AuthError::UnboundIdentity);
        }
        if now_ms > claims.expires_at_ms {
            return Err(AuthError::Expired);
        }
        if self.revoked_tokens.contains(&claims.token_id)
            || self.revoked_principals.contains(&claims.key)
            || claims.issued_epoch < self.principal_epoch(&claims.key)
        {
            return Err(AuthError::Revoked);
        }
        Ok(claims)
    }

    /// Verify a bearer token and mint a sealed [`VerifiedGrant`] bound to this authority.
    pub fn verify_bearer_grant(
        &self,
        token: &str,
        now_ms: u64,
    ) -> Result<VerifiedGrant, AuthError> {
        let claims = self.verify_bearer(token, now_ms)?;
        let cur_epoch = self.principal_epoch(&claims.key);
        if claims.issued_epoch < cur_epoch {
            return Err(AuthError::Revoked);
        }
        Ok(VerifiedGrant {
            auth_instance_id: self.instance_id,
            token_id: claims.token_id,
            key: claims.key,
            is_admin: claims.is_admin,
            scopes: claims.scopes,
            expires_at_ms: claims.expires_at_ms,
            epoch: cur_epoch,
        })
    }

    /// Revalidate that a previously issued [`VerifiedGrant`] still belongs to this
    /// authority, has not expired, has not been revoked, and matches the live epoch.
    pub fn check_grant_live(&self, grant: &VerifiedGrant, now_ms: u64) -> Result<(), AuthError> {
        if grant.auth_instance_id != self.instance_id {
            return Err(AuthError::Forbidden);
        }
        if now_ms > grant.expires_at_ms {
            return Err(AuthError::Expired);
        }
        if self.revoked_tokens.contains(&grant.token_id)
            || self.revoked_principals.contains(&grant.key)
            || grant.epoch < self.principal_epoch(&grant.key)
        {
            return Err(AuthError::Revoked);
        }
        Ok(())
    }

    /// Issue a sealed local grant explicitly bound to this authority's live epoch.
    /// Rejects empty identity fields and currently revoked principals.
    pub fn issue_trusted_local_grant(
        &mut self,
        key: SessionKey,
        scopes: BTreeSet<String>,
        is_admin: bool,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<VerifiedGrant, AuthError> {
        if key.tenant_id.is_empty() || key.workspace_id.is_empty() || key.principal_id.is_empty() {
            return Err(AuthError::UnboundIdentity);
        }
        if self.revoked_principals.contains(&key) {
            return Err(AuthError::Revoked);
        }
        let epoch = self.principal_epoch(&key);
        let tid = format!(
            "local:{}:{}:{epoch}:{now_ms}",
            self.instance_id, key.principal_id
        );
        let expires_at_ms = now_ms.saturating_add(ttl_ms);
        self.sessions
            .entry(key.clone())
            .or_insert_with(|| SessionEntry {
                session_id: format!("sess-local-{epoch}-{now_ms}"),
                key: key.clone(),
                active: true,
                expires_at_ms,
            });
        Ok(VerifiedGrant {
            auth_instance_id: self.instance_id,
            token_id: tid,
            key,
            is_admin,
            scopes,
            expires_at_ms,
            epoch,
        })
    }

    pub fn is_principal_active(&self, key: &SessionKey) -> bool {
        !self.revoked_principals.contains(key)
    }

    pub fn revoke_token(&mut self, token_id: &str) {
        self.revocation_epoch = self.revocation_epoch.saturating_add(1);
        self.revoked_tokens.insert(token_id.to_string());
    }

    pub fn revoke_principal(&mut self, key: SessionKey) {
        self.revocation_epoch = self.revocation_epoch.saturating_add(1);
        let next = self.principal_epoch(&key).saturating_add(1);
        self.principal_epochs.insert(key.clone(), next);
        self.revoked_principals.insert(key.clone());
        if let Some(s) = self.sessions.get_mut(&key) {
            s.active = false;
        }
    }

    pub fn open_session(&mut self, session_id: String, key: SessionKey, expires_at_ms: u64) {
        if self.revoked_principals.remove(&key) {
            // Re-granting advances epoch so previously issued grants remain permanently invalid.
            self.revocation_epoch = self.revocation_epoch.saturating_add(1);
            let next = self.principal_epoch(&key).saturating_add(1);
            self.principal_epochs.insert(key.clone(), next);
        }
        self.sessions.insert(
            key.clone(),
            SessionEntry {
                session_id,
                key,
                active: true,
                expires_at_ms,
            },
        );
    }

    pub fn get_session(&self, key: &SessionKey, now_ms: u64) -> Option<&SessionEntry> {
        let s = self.sessions.get(key)?;
        if s.active && now_ms <= s.expires_at_ms && !self.revoked_principals.contains(key) {
            Some(s)
        } else {
            None
        }
    }

    pub fn require_admin(&self, claims: &AuthClaims) -> Result<(), AuthError> {
        if claims.is_admin {
            Ok(())
        } else {
            Err(AuthError::Forbidden)
        }
    }

    pub fn active_sessions(&self) -> Vec<SessionEntry> {
        self.sessions.values().cloned().collect()
    }

    pub fn revoked_token_count(&self) -> usize {
        self.revoked_tokens.len()
    }

    pub fn revoked_principal_count(&self) -> usize {
        self.revoked_principals.len()
    }

    /// Atomically persist revocations & session metadata under a cross-process OS lock,
    /// loading and merging peer revocations/epochs monotonically BEFORE writing so
    /// concurrent auth writers revoking different principals never overwrite each other (`R03`).
    pub fn save_state_to_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        let _lock = hbllm_hcir_kernel::acquire_file_lock(path)
            .map_err(|e| format!("lock auth state: {e:?}"))?;
        self.load_and_merge_state(path)?;
        let snap = PersistedAuthState {
            revoked_tokens: self.revoked_tokens.clone(),
            revoked_principals: self.revoked_principals.iter().cloned().collect(),
            sessions: self.sessions.values().cloned().collect(),
            revocation_epoch: self.revocation_epoch,
            principal_epochs: self
                .principal_epochs
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        };
        crate::state_persist::write_json_atomic(path, &snap)
    }

    /// Load persisted revocations & sessions, merging revocations and principal epochs
    /// monotonically so a restarted process can never revive a previously revoked token or
    /// principal. Returns the set of principals that are revoked after the merge.
    pub fn load_and_merge_state(&mut self, path: &std::path::Path) -> Result<(), String> {
        if !path.exists() {
            return Ok(());
        }
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let snap: PersistedAuthState = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        self.revocation_epoch = self.revocation_epoch.max(snap.revocation_epoch);
        let snap_epochs: BTreeMap<SessionKey, u64> = snap.principal_epochs.into_iter().collect();
        for tid in snap.revoked_tokens {
            self.revoked_tokens.insert(tid);
        }
        // Merge revocations respecting monotonic per-principal epochs so a strictly newer
        // local re-grant (local_ep > disk_ep) is never overwritten by a stale on-disk revoke,
        // while concurrent revocations of other principals always merge additively (`R03`).
        let revoked_set: BTreeSet<SessionKey> = snap.revoked_principals.into_iter().collect();
        for (p, disk_ep) in &snap_epochs {
            let entry = self.principal_epochs.entry(p.clone()).or_insert(0);
            if *disk_ep > *entry {
                *entry = *disk_ep;
                if revoked_set.contains(p) {
                    self.revoked_principals.insert(p.clone());
                } else {
                    // Strictly newer peer re-grant.
                    self.revoked_principals.remove(p);
                }
            } else if *disk_ep == *entry && revoked_set.contains(p) {
                self.revoked_principals.insert(p.clone());
            }
        }
        for p in revoked_set {
            let disk_ep = snap_epochs.get(&p).copied().unwrap_or(1);
            let local_ep = self.principal_epoch(&p);
            if disk_ep >= local_ep {
                let entry = self.principal_epochs.entry(p.clone()).or_insert(0);
                if *entry < disk_ep {
                    *entry = disk_ep;
                }
                self.revoked_principals.insert(p.clone());
                if let Some(s) = self.sessions.get_mut(&p) {
                    s.active = false;
                }
            }
        }
        for mut s in snap.sessions {
            if self.revoked_principals.contains(&s.key) {
                s.active = false;
            }
            self.sessions.entry(s.key.clone()).or_insert(s);
        }
        Ok(())
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let pair = std::str::from_utf8(&bytes[i..i + 2]).ok()?;
        let val = u8::from_str_radix(pair, 16).ok()?;
        out.push(val);
    }
    Some(out)
}

/// Centralized operation-to-permission contract enforced across HTTP, aliases, MCP,
/// SSE, WebSocket, CLI, FFI, and internal service entrypoints (Changeset 1).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OperationPermission {
    StateRead,
    TurnExecute,
    DocsRead,
    DocsWrite,
    DocsForget,
    GraphRead,
    GraphWrite,
    LearningWrite,
    DeviceActuate,
    ExportData,
    Admin,
    AuditRead,
}

/// Evaluate a sealed [`VerifiedGrant`] against an [`OperationPermission`].
/// Empty scopes fail closed on every non-admin operation.
pub fn require_permission(
    grant: &VerifiedGrant,
    permission: OperationPermission,
) -> Result<(), String> {
    let scopes = grant.scopes();
    let has_any = |allowed: &[&str]| allowed.iter().any(|s| scopes.contains(*s));
    let ok = match permission {
        OperationPermission::Admin | OperationPermission::AuditRead => grant.is_admin(),
        OperationPermission::StateRead | OperationPermission::GraphRead => {
            has_any(&["kb.read", "state.read", "kb.write", "state.write"])
        }
        OperationPermission::DocsRead => has_any(&[
            "docs.read",
            "docs.write",
            "kb.read",
            "kb.write",
            "state.read",
            "state.write",
        ]),
        OperationPermission::DocsWrite => has_any(&["docs.write", "kb.write", "state.write"]),
        OperationPermission::DocsForget => {
            has_any(&["docs.forget", "docs.write", "kb.write", "state.write"])
        }
        OperationPermission::GraphWrite => has_any(&["kb.write", "state.write"]),
        OperationPermission::LearningWrite => {
            has_any(&["learning.write", "kb.write", "state.write"])
        }
        OperationPermission::TurnExecute => {
            has_any(&["turn.execute", "kb.write", "state.write", "kb.read"])
        }
        OperationPermission::DeviceActuate => has_any(&["motor.actuate", "device.actuate"]),
        OperationPermission::ExportData => has_any(&["export.read", "kb.read", "state.read"]),
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "forbidden: grant lacks required permission {permission:?}"
        ))
    }
}

/// Map a canonical HTTP route `(method, canonical_path)` to its required [`OperationPermission`].
pub fn route_permission(method: &str, canonical_path: &str) -> OperationPermission {
    if canonical_path.starts_with("/v1/admin")
        || (canonical_path.starts_with("/interventions/delegations/") && method == "DELETE")
    {
        return OperationPermission::Admin;
    }
    if canonical_path.starts_with("/v1/devices/") && method == "POST" {
        return OperationPermission::DeviceActuate;
    }
    if canonical_path == "/v1/large-io/query" || canonical_path == "/v1/large-io/search" {
        return OperationPermission::DocsRead;
    }
    if canonical_path.starts_with("/v1/large-io/forget")
        || canonical_path.starts_with("/v1/documents/forget")
    {
        return OperationPermission::DocsForget;
    }
    if canonical_path.starts_with("/v1/large-io/") {
        return OperationPermission::DocsWrite;
    }
    if canonical_path.starts_with("/v1/documents")
        || canonical_path.starts_with("/v1/knowledge/ingest")
        || canonical_path.starts_with("/v1/kb/")
    {
        return if method == "GET" {
            OperationPermission::DocsRead
        } else if method == "DELETE" {
            OperationPermission::DocsForget
        } else {
            OperationPermission::DocsWrite
        };
    }
    if canonical_path == "/v1/turn" || canonical_path == "/v1/turn/stream" {
        return OperationPermission::TurnExecute;
    }
    if canonical_path.contains("/export") || canonical_path.contains("/backup") {
        return OperationPermission::ExportData;
    }
    if canonical_path.contains("/learn")
        || canonical_path.contains("/feedback")
        || canonical_path.contains("/promote")
        || canonical_path.contains("/skill")
        || canonical_path.contains("/consolidat")
    {
        return if method == "GET" {
            OperationPermission::StateRead
        } else {
            OperationPermission::LearningWrite
        };
    }
    if canonical_path.starts_with("/sync/") {
        return OperationPermission::GraphWrite;
    }
    if matches!(method, "POST" | "PUT" | "PATCH" | "DELETE") {
        if canonical_path.starts_with("/v1/audio/")
            || canonical_path.starts_with("/v1/vision/")
            || canonical_path.starts_with("/v1/perception/")
        {
            return OperationPermission::TurnExecute;
        }
        return OperationPermission::GraphWrite;
    }
    OperationPermission::StateRead
}
