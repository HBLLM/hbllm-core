//! M5/R4 authentication, OIDC claim mapping, and triple-key session registry (`A06`).
//!
//! Enforces strict `(tenant_id, workspace_id, principal_id)` session partitioning,
//! keyed BLAKE3 bearer token MAC verification, expiry, immediate revocation, and
//! explicit admin role checks (zero tenant-only keys).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_kernel::IdentitySelector;
use serde::{Deserialize, Serialize};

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
}

/// Keyed BLAKE3 token authority & triple-key `(tenant, workspace, principal)` session registry.
pub struct AuthService {
    mac_key: [u8; 32],
    revoked_tokens: BTreeSet<String>,
    revoked_principals: BTreeSet<SessionKey>,
    sessions: BTreeMap<SessionKey, SessionEntry>,
}

impl AuthService {
    pub fn new(secret: &str) -> Self {
        let mac_key = *blake3::hash(secret.as_bytes()).as_bytes();
        Self {
            mac_key,
            revoked_tokens: BTreeSet::new(),
            revoked_principals: BTreeSet::new(),
            sessions: BTreeMap::new(),
        }
    }

    /// Mint a signed bearer token carrying canonical JSON claims and a keyed BLAKE3 MAC.
    pub fn mint_bearer(&self, claims: &AuthClaims) -> Result<String, AuthError> {
        if claims.key.tenant_id.is_empty()
            || claims.key.workspace_id.is_empty()
            || claims.key.principal_id.is_empty()
        {
            return Err(AuthError::UnboundIdentity);
        }
        let payload = serde_json::to_string(claims).map_err(|_| AuthError::MalformedToken)?;
        let mac = blake3::keyed_hash(&self.mac_key, payload.as_bytes())
            .to_hex()
            .to_string();
        let hex_payload = hex_encode(payload.as_bytes());
        Ok(format!("{hex_payload}.{mac}"))
    }

    /// Verify token signature, expiry, and revocation status.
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
        {
            return Err(AuthError::Revoked);
        }
        Ok(claims)
    }

    pub fn is_principal_active(&self, key: &SessionKey) -> bool {
        !self.revoked_principals.contains(key)
    }

    pub fn revoke_token(&mut self, token_id: &str) {
        self.revoked_tokens.insert(token_id.to_string());
    }

    pub fn revoke_principal(&mut self, key: SessionKey) {
        self.revoked_principals.insert(key.clone());
        if let Some(s) = self.sessions.get_mut(&key) {
            s.active = false;
        }
    }

    pub fn open_session(&mut self, session_id: String, key: SessionKey, expires_at_ms: u64) {
        self.revoked_principals.remove(&key);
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

    /// Atomically persist revocations & session metadata (never stores raw MAC secret).
    pub fn save_state_to_file(&self, path: &std::path::Path) -> Result<(), String> {
        let snap = PersistedAuthState {
            revoked_tokens: self.revoked_tokens.clone(),
            revoked_principals: self.revoked_principals.iter().cloned().collect(),
            sessions: self.sessions.values().cloned().collect(),
        };
        crate::state_persist::write_json_atomic(path, &snap)
    }

    /// Load persisted revocations & sessions, merging revocations monotonically so a
    /// restarted process can never revive a previously revoked token or principal.
    pub fn load_and_merge_state(&mut self, path: &std::path::Path) -> Result<(), String> {
        if !path.exists() {
            return Ok(());
        }
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let snap: PersistedAuthState = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        for tid in snap.revoked_tokens {
            self.revoked_tokens.insert(tid);
        }
        for p in snap.revoked_principals {
            self.revoked_principals.insert(p.clone());
            if let Some(s) = self.sessions.get_mut(&p) {
                s.active = false;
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
