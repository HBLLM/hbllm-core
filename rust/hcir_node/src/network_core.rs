//! Pure-Rust Wave 6 runtime boundary primitives:
//! - `CircuitState` + `CircuitBreaker` (`hbllm/network/circuit_breaker.py`).
//! - `CapabilityEntry` + `NetworkCapabilityRegistry` (`hbllm/network/discovery/registry.py`).
//! - `ProviderProvenance` + `PerceptionProviderPort` + `MockPerceptionProvider`
//!   (`hbllm/perception/providers/provider_provenance.py`).
//! - `OutboundHttpPolicy` + `CommandSandboxPolicy` (allowlist & SSRF/argv safety gates).
//!
//! Zero Python, zero PyO3, zero ambient HTTP/shell execution, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

// ═══════════════════════════════════════════════════════════════════════════
// Circuit Breaker (circuit_breaker.py)
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Open,
    HalfOpen,
}

/// Deterministic node circuit breaker with exponential recovery backoff & generation fencing.
#[derive(Clone, Debug)]
pub struct CircuitBreaker {
    pub node_id: String,
    failure_threshold: u32,
    base_recovery_timeout: f64,
    max_recovery_timeout: f64,
    half_open_max_calls: u32,
    state: CircuitState,
    failure_count: u32,
    last_failure_time: f64,
    current_recovery_timeout: f64,
    half_open_calls: u32,
    generation: u64,
    half_open_generation: u64,
    pub total_failures: u64,
    pub total_successes: u64,
    pub stale_ignored: u64,
}

impl CircuitBreaker {
    pub fn new(
        node_id: impl Into<String>,
        failure_threshold: u32,
        recovery_timeout: f64,
        max_recovery_timeout: f64,
        half_open_max_calls: u32,
    ) -> Result<Self, &'static str> {
        if failure_threshold < 1 || half_open_max_calls < 1 {
            return Err("thresholds must be >= 1");
        }
        if !recovery_timeout.is_finite()
            || recovery_timeout < 0.0
            || !max_recovery_timeout.is_finite()
            || max_recovery_timeout < 0.0
        {
            return Err("recovery timeouts must be finite >= 0");
        }
        Ok(Self {
            node_id: node_id.into(),
            failure_threshold,
            base_recovery_timeout: recovery_timeout,
            max_recovery_timeout: max_recovery_timeout.max(recovery_timeout),
            half_open_max_calls,
            state: CircuitState::Closed,
            failure_count: 0,
            last_failure_time: 0.0,
            current_recovery_timeout: recovery_timeout,
            half_open_calls: 0,
            generation: 0,
            half_open_generation: 0,
            total_failures: 0,
            total_successes: 0,
            stale_ignored: 0,
        })
    }

    pub fn state(&self) -> CircuitState {
        self.state
    }

    /// Check whether a call is admitted at `now_sec`; returns `Some(gen)` if permitted.
    pub fn allow_request(&mut self, now_sec: f64) -> Option<u64> {
        match self.state {
            CircuitState::Closed => Some(self.generation),
            CircuitState::Open => {
                if now_sec - self.last_failure_time >= self.current_recovery_timeout {
                    self.state = CircuitState::HalfOpen;
                    self.generation += 1;
                    self.half_open_generation = self.generation;
                    self.half_open_calls = 1;
                    Some(self.generation)
                } else {
                    None
                }
            }
            CircuitState::HalfOpen => {
                if self.half_open_calls < self.half_open_max_calls {
                    self.half_open_calls += 1;
                    Some(self.half_open_generation)
                } else {
                    None
                }
            }
        }
    }

    pub fn record_success(&mut self, gen: u64) {
        if self.state == CircuitState::HalfOpen && gen != self.half_open_generation {
            self.stale_ignored += 1;
            return;
        }
        self.total_successes += 1;
        self.failure_count = 0;
        self.half_open_calls = 0;
        self.current_recovery_timeout = self.base_recovery_timeout;
        if self.state != CircuitState::Closed {
            self.state = CircuitState::Closed;
            self.generation += 1;
        }
    }

    pub fn record_failure(&mut self, gen: u64, now_sec: f64) {
        if self.state == CircuitState::HalfOpen && gen != self.half_open_generation {
            self.stale_ignored += 1;
            return;
        }
        self.total_failures += 1;
        self.last_failure_time = now_sec;
        match self.state {
            CircuitState::Closed => {
                self.failure_count += 1;
                if self.failure_count >= self.failure_threshold {
                    self.state = CircuitState::Open;
                    self.generation += 1;
                }
            }
            CircuitState::HalfOpen => {
                self.state = CircuitState::Open;
                self.half_open_calls = 0;
                self.current_recovery_timeout =
                    (self.current_recovery_timeout * 2.0).min(self.max_recovery_timeout);
                self.generation += 1;
            }
            CircuitState::Open => {}
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Network Capability Discovery Registry (discovery/registry.py)
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub node_id: String,
    pub capability: String,
    pub transport_type: String,
    pub authority_score: i32,
    pub latency_ms: f64,
    pub load: f64,
    pub is_local: bool,
    pub is_reachable: bool,
    pub last_updated: f64,
    pub ttl_seconds: f64,
}

#[derive(Clone, Debug)]
pub struct NetworkCapabilityRegistry {
    default_ttl: f64,
    by_node: BTreeMap<String, Vec<CapabilityEntry>>,
    pub total_evictions: u64,
}

impl NetworkCapabilityRegistry {
    pub fn new(default_ttl: f64) -> Self {
        Self {
            default_ttl: default_ttl.max(1.0),
            by_node: BTreeMap::new(),
            total_evictions: 0,
        }
    }

    /// Replace all capabilities advertised by `node_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        node_id: &str,
        capabilities: &[&str],
        transport_type: &str,
        authority_score: i32,
        latency_ms: f64,
        load: f64,
        is_local: bool,
        now_sec: f64,
        ttl_seconds: Option<f64>,
    ) {
        let ttl = ttl_seconds.unwrap_or(self.default_ttl).max(0.1);
        let entries = capabilities
            .iter()
            .map(|&cap| CapabilityEntry {
                node_id: node_id.to_string(),
                capability: cap.to_string(),
                transport_type: transport_type.to_string(),
                authority_score,
                latency_ms: latency_ms.max(0.0),
                load: load.clamp(0.0, 1.0),
                is_local,
                is_reachable: true,
                last_updated: now_sec,
                ttl_seconds: ttl,
            })
            .collect();
        self.by_node.insert(node_id.to_string(), entries);
    }

    pub fn deregister(&mut self, node_id: &str) -> bool {
        self.by_node.remove(node_id).is_some()
    }

    /// Evict expired entries strictly at `now_sec`.
    pub fn prune_stale(&mut self, now_sec: f64) -> usize {
        let mut evicted = 0usize;
        for entries in self.by_node.values_mut() {
            let before = entries.len();
            entries.retain(|e| now_sec - e.last_updated <= e.ttl_seconds);
            evicted += before - entries.len();
        }
        self.by_node.retain(|_, v| !v.is_empty());
        self.total_evictions += evicted as u64;
        evicted
    }

    /// Resolve non-stale providers for `capability`, preferring local -> lowest latency -> lowest load.
    pub fn lookup(&self, capability: &str, now_sec: f64) -> Vec<&CapabilityEntry> {
        let mut out: Vec<&CapabilityEntry> = self
            .by_node
            .values()
            .flatten()
            .filter(|e| {
                e.capability == capability
                    && e.is_reachable
                    && now_sec - e.last_updated <= e.ttl_seconds
            })
            .collect();
        out.sort_by(|a, b| {
            b.is_local
                .cmp(&a.is_local)
                .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
                .then_with(|| a.load.total_cmp(&b.load))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });
        out
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Perception Provider Provenance & Port (provider_provenance.py)
// ═══════════════════════════════════════════════════════════════════════════

/// Immutable provenance metadata attached to every perception provider output.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderProvenance {
    pub provider: String,
    pub model: String,
    pub version: String,
    pub device: String,
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
}

impl ProviderProvenance {
    pub fn identifier(&self) -> String {
        let mut parts = vec![self.provider.clone()];
        if !self.model.is_empty() {
            parts.push(self.model.clone());
        }
        if !self.version.is_empty() {
            parts.push(format!("v{}", self.version));
        }
        parts.join("/")
    }
}

/// Structured evidence returned by any perception provider implementation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerceptionEvidence {
    pub modality: String,
    pub summary: String,
    pub confidence: f64,
    pub provenance: ProviderProvenance,
}

/// Transport-neutral perception provider contract (audio, vision, ambient, speech).
pub trait PerceptionProviderPort: Send + Sync {
    fn provenance(&self) -> &ProviderProvenance;
    fn infer(&self, raw_bytes: &[u8]) -> Result<PerceptionEvidence, String>;
}

/// Deterministic mock provider for offline pure-Rust integration testing.
pub struct MockPerceptionProvider {
    pub prov: ProviderProvenance,
    pub modality: String,
}

impl PerceptionProviderPort for MockPerceptionProvider {
    fn provenance(&self) -> &ProviderProvenance {
        &self.prov
    }

    fn infer(&self, raw_bytes: &[u8]) -> Result<PerceptionEvidence, String> {
        if raw_bytes.is_empty() {
            return Err("empty perception payload".to_string());
        }
        let digest = blake3::hash(raw_bytes).to_hex()[..8].to_string();
        Ok(PerceptionEvidence {
            modality: self.modality.clone(),
            summary: format!("mock:{digest}"),
            confidence: 0.75,
            provenance: self.prov.clone(),
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Outbound HTTP & Command Sandbox Policies (fail-closed, zero ambient exec)
// ═══════════════════════════════════════════════════════════════════════════

/// Fail-closed outbound HTTP allowlist and SSRF blocker.
///
/// Rejects non-HTTPS schemes outside loopback, trailing-dot bypasses, userinfo spoofing,
/// private/reserved IPv4 & IPv6 literals (incl. IPv4-mapped IPv6, ULA, link-local, CGNAT,
/// decimal/hex/octal obfuscated IPv4), unsafe redirects, and oversized response payloads.
/// Note: live DNS-rebinding defense requires pinning the resolved IP via
/// [`Self::authorize_resolved_ip`] inside the HTTP transport client.
#[derive(Clone, Debug, Default)]
pub struct OutboundHttpPolicy {
    pub allowed_hosts: BTreeSet<String>,
    pub allow_loopback: bool,
}

fn is_restricted_ipv4(ip: std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        // RFC 6598 CGNAT 100.64.0.0/10
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        // TEST-NET / benchmarking ranges
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
}

fn is_restricted_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => is_restricted_ipv4(v4),
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_restricted_ipv4(v4);
            }
            let seg0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                // Unique Local Addresses fc00::/7
                || (seg0 & 0xfe00) == 0xfc00
                // Link-local fe80::/10
                || (seg0 & 0xffc0) == 0xfe80
        }
    }
}

fn looks_like_obfuscated_ipv4(host: &str) -> bool {
    if host.starts_with("0x") || host.parse::<u32>().is_ok() {
        return true;
    }
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() >= 2
        && parts.len() <= 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit() || b == b'x'))
    {
        return parts
            .iter()
            .any(|p| p.starts_with("0x") || (p.len() > 1 && p.starts_with('0')));
    }
    false
}

impl OutboundHttpPolicy {
    pub fn authorize_url(&self, raw_url: &str) -> Result<String, &'static str> {
        let trimmed = raw_url.trim();
        if trimmed.contains(['\r', '\n', '\0']) {
            return Err("control byte in URL denied");
        }
        let lower = trimmed.to_ascii_lowercase();
        let rest = if let Some(r) = lower.strip_prefix("https://") {
            r
        } else if self.allow_loopback {
            lower
                .strip_prefix("http://")
                .ok_or("only https allowed outside loopback")?
        } else {
            return Err("non-https scheme denied");
        };
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        let host_port = authority.rsplit('@').next().unwrap_or("");
        let raw_host = if let Some(bracketed) = host_port.strip_prefix('[') {
            bracketed.split(']').next().unwrap_or("")
        } else {
            host_port.split(':').next().unwrap_or("")
        };
        let host = raw_host.trim_end_matches('.');
        if host.is_empty() {
            return Err("missing host");
        }
        if !self.allow_loopback {
            if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
                return Err("private/loopback SSRF target denied");
            }
            if looks_like_obfuscated_ipv4(host) {
                return Err("obfuscated numeric IP host denied");
            }
            if let Ok(ip) = host.parse::<std::net::IpAddr>() {
                self.authorize_resolved_ip(ip)?;
            }
        }
        if !self.allowed_hosts.contains(host) {
            return Err("host not in outbound allowlist");
        }
        Ok(host.to_string())
    }

    /// Pin & validate a DNS-resolved IP address to defend against DNS rebinding.
    pub fn authorize_resolved_ip(&self, ip: std::net::IpAddr) -> Result<(), &'static str> {
        if !self.allow_loopback && is_restricted_ip(ip) {
            return Err("private/loopback SSRF IP denied");
        }
        Ok(())
    }

    /// Validate an HTTP redirect target against the same strict allowlist & SSRF checks.
    pub fn authorize_redirect(
        &self,
        _from_url: &str,
        to_url: &str,
    ) -> Result<String, &'static str> {
        self.authorize_url(to_url)
    }

    /// Fail-closed HTTP response body size ceiling check.
    pub fn validate_response_size(bytes_len: usize, max_bytes: usize) -> Result<(), &'static str> {
        if bytes_len > max_bytes {
            return Err("response body exceeds max_bytes");
        }
        Ok(())
    }

    /// Available SSRF policy gate that resolves DNS answers and enforces strict IP pinning:
    /// if **ANY** returned A/AAAA answer is restricted (private/loopback/link-local/ULA/
    /// IPv4-mapped IPv6/CGNAT), fails closed so dual-A round-robin DNS rebinding cannot bypass checks.
    ///
    /// Note: no live outbound HTTP/TLS client is currently wired to this gate in `hbllm_node`;
    /// future clients must dial `SocketAddr::new(pinned_ip, port)` without a second DNS lookup
    /// and preserve `host` for TLS SNI / certificate verification and HTTP `Host`.
    pub fn resolve_and_authorize_connect(
        &self,
        raw_url: &str,
        resolver: DnsResolverFn<'_>,
    ) -> Result<AuthorizedConnectTarget, &'static str> {
        let host = self.authorize_url(raw_url)?;
        let lower = raw_url.trim().to_ascii_lowercase();
        let is_https = lower.starts_with("https://");
        let default_port = if is_https { 443 } else { 80 };
        let rest = lower
            .strip_prefix("https://")
            .or_else(|| lower.strip_prefix("http://"))
            .unwrap_or("");
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        let host_port = authority.rsplit('@').next().unwrap_or("");
        let port = if let Some(b) = host_port.strip_prefix('[') {
            let (_, after_bracket) = b.split_once(']').ok_or("malformed ipv6 authority")?;
            if after_bracket.is_empty() {
                default_port
            } else if let Some(p_str) = after_bracket.strip_prefix(':') {
                let p = p_str.parse::<u16>().map_err(|_| "invalid port")?;
                if p == 0 {
                    return Err("invalid port");
                }
                p
            } else {
                return Err("malformed ipv6 authority");
            }
        } else if let Some((_, p_str)) = host_port.split_once(':') {
            if p_str.contains(':') {
                return Err("malformed host:port authority");
            }
            let p = p_str.parse::<u16>().map_err(|_| "invalid port")?;
            if p == 0 {
                return Err("invalid port");
            }
            p
        } else {
            default_port
        };
        let addrs = resolver(&host, port)?;
        if addrs.is_empty() {
            return Err("dns returned no addresses");
        }
        for &ip in &addrs {
            self.authorize_resolved_ip(ip)?;
        }
        Ok(AuthorizedConnectTarget {
            scheme: if is_https { "https" } else { "http" },
            host,
            port,
            pinned_ip: addrs[0],
        })
    }

    /// Re-resolve and validate an entire redirect chain hop-by-hop, rejecting redirect loops,
    /// scheme downgrades (`https` -> `http`), excessive hops, allowlist escapes, and DNS rebinding.
    pub fn follow_and_authorize_redirects(
        &self,
        start_url: &str,
        hops: &[&str],
        max_redirects: usize,
        resolver: DnsResolverFn<'_>,
    ) -> Result<AuthorizedConnectTarget, &'static str> {
        if hops.len() > max_redirects {
            return Err("redirect limit exceeded");
        }
        let mut seen = BTreeSet::new();
        let mut cur_url = start_url.trim().to_ascii_lowercase();
        seen.insert(cur_url.clone());
        let mut target = self.resolve_and_authorize_connect(&cur_url, resolver)?;
        for &next in hops {
            let next_lo = next.trim().to_ascii_lowercase();
            if cur_url.starts_with("https://") && next_lo.starts_with("http://") {
                return Err("https to http redirect downgrade denied");
            }
            if !seen.insert(next_lo.clone()) {
                return Err("redirect loop detected");
            }
            target = self.resolve_and_authorize_connect(&next_lo, resolver)?;
            cur_url = next_lo;
        }
        Ok(target)
    }
}

/// Pluggable DNS resolution callback returning candidate IP addresses for `(host, port)`.
pub type DnsResolverFn<'a> = &'a dyn Fn(&str, u16) -> Result<Vec<std::net::IpAddr>, &'static str>;

/// IP-pinned outbound connection target emitted by [`OutboundHttpPolicy::resolve_and_authorize_connect`].
/// Callers must dial [`Self::socket_addr`] directly to eliminate DNS TOCTOU rebinding and preserve
/// [`Self::tls_server_name`] for TLS SNI / certificate verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AuthorizedConnectTarget {
    pub scheme: &'static str,
    pub host: String,
    pub port: u16,
    pub pinned_ip: std::net::IpAddr,
}

impl AuthorizedConnectTarget {
    /// Pinned socket address to dial directly without performing a second DNS lookup.
    pub fn socket_addr(&self) -> std::net::SocketAddr {
        std::net::SocketAddr::new(self.pinned_ip, self.port)
    }

    /// Original validated hostname to preserve for TLS SNI and certificate verification.
    pub fn tls_server_name(&self) -> &str {
        &self.host
    }

    /// HTTP `Host` header preserving non-default ports and bracketed IPv6 literals.
    pub fn host_header(&self) -> String {
        let default_port = if self.scheme == "https" { 443 } else { 80 };
        let formatted_host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == default_port {
            formatted_host
        } else {
            format!("{formatted_host}:{}", self.port)
        }
    }
}

/// Outcome emitted by a [`PinnedOutboundTransport`] execution step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PinnedHttpOutcome {
    Response { bytes_len: usize },
    Redirect { location: String },
}

/// Reusable outbound transport boundary requiring an [`AuthorizedConnectTarget`].
///
/// Implementors integrating a live HTTP/TLS client MUST:
/// 1. Dial `target.socket_addr()` directly with zero secondary DNS resolution (including retries).
/// 2. Preserve `target.tls_server_name()` for TLS SNI / certificate verification and `target.host_header()`.
/// 3. Enforce `max_response_bytes` incrementally while streaming (never buffer unbounded payloads).
/// 4. Return redirects via [`PinnedHttpOutcome::Redirect`] so [`execute_pinned_request`] re-authorizes
///    every hop before opening the next socket.
pub trait PinnedOutboundTransport {
    fn send_pinned(
        &mut self,
        target: &AuthorizedConnectTarget,
        max_response_bytes: usize,
    ) -> Result<PinnedHttpOutcome, &'static str>;
}

/// Execute an authorized outbound request loop that enforces DNS pinning, redirect revalidation,
/// scheme downgrade blocking, loop detection, hop ceilings, and response-size ceilings.
///
/// Note: no production live HTTP/TLS implementation of [`PinnedOutboundTransport`] ships in
/// `hbllm_node` yet; tests inject fake transports to verify the authorization boundary contract.
pub fn execute_pinned_request(
    policy: &OutboundHttpPolicy,
    start_url: &str,
    max_redirects: usize,
    max_response_bytes: usize,
    resolver: DnsResolverFn<'_>,
    transport: &mut dyn PinnedOutboundTransport,
) -> Result<(AuthorizedConnectTarget, usize), &'static str> {
    let mut seen = BTreeSet::new();
    let mut cur_url = start_url.trim().to_ascii_lowercase();
    seen.insert(cur_url.clone());
    let mut target = policy.resolve_and_authorize_connect(&cur_url, resolver)?;
    let mut hops_used = 0usize;

    loop {
        match transport.send_pinned(&target, max_response_bytes)? {
            PinnedHttpOutcome::Response { bytes_len } => {
                OutboundHttpPolicy::validate_response_size(bytes_len, max_response_bytes)?;
                return Ok((target, bytes_len));
            }
            PinnedHttpOutcome::Redirect { location } => {
                hops_used += 1;
                if hops_used > max_redirects {
                    return Err("redirect limit exceeded");
                }
                let next_lo = location.trim().to_ascii_lowercase();
                if cur_url.starts_with("https://") && next_lo.starts_with("http://") {
                    return Err("https to http redirect downgrade denied");
                }
                if !seen.insert(next_lo.clone()) {
                    return Err("redirect loop detected");
                }
                target = policy.resolve_and_authorize_connect(&next_lo, resolver)?;
                cur_url = next_lo;
            }
        }
    }
}

/// Fail-closed subprocess argv & resource policy (zero ambient shell execution).
///
/// NOTE: Policy validation alone does NOT provide OS-level process isolation
/// (seccomp/namespaces/seatbelt/rlimits); pair with a platform sandbox runner.
#[derive(Clone, Debug)]
pub struct CommandSandboxPolicy {
    pub allowed_binaries: BTreeSet<String>,
    pub max_timeout_ms: u64,
    pub max_args: usize,
}

impl CommandSandboxPolicy {
    pub fn validate_invocation(&self, argv: &[&str], timeout_ms: u64) -> Result<(), &'static str> {
        if argv.is_empty() {
            return Err("empty argv");
        }
        if argv.len() > self.max_args {
            return Err("argv exceeds max_args");
        }
        if timeout_ms == 0 || timeout_ms > self.max_timeout_ms {
            return Err("timeout_ms out of bounds");
        }
        let bin = argv[0];
        if bin.contains('/') || bin.contains('\\') || bin.contains("..") || bin.contains('\0') {
            return Err("binary path traversal rejected");
        }
        if !self.allowed_binaries.contains(bin) {
            return Err("binary not in sandbox allowlist");
        }
        for arg in &argv[1..] {
            if arg.contains('\0') {
                return Err("NUL byte in argv rejected");
            }
        }
        Ok(())
    }
}
