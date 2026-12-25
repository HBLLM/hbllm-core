//! Complete 211-entrypoint HCIR audit registry, RFC 6455 WebSocket handshake,
//! path-template matcher, and required/alias/retired disposition classifier
//! (`entrypoint_matrix.tsv`).
//!
//! Zero external HTTP/SHA1/Base64 crates, zero Python, zero PyO3, `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Architectural disposition of each legacy entrypoint in `entrypoint_matrix.tsv`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EntrypointDisposition {
    /// Required by the pure-Rust HCIR architecture; backed by real stores/ALUs.
    RequiredHcirCore,
    /// Duplicate/legacy path consolidated onto a canonical HCIR endpoint.
    ConsolidatedAlias { canonical: &'static str },
    /// Non-core UI/SaaS/LLM-wrapper route explicitly retired (HTTP `410 Gone`).
    RetiredNonCore { reason: &'static str },
}

/// Summary counts computed directly from [`ALL_211_ENTRYPOINTS`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EntrypointAuditSummary {
    pub total: usize,
    pub required_core: usize,
    pub consolidated_aliases: usize,
    pub retired_non_core: usize,
}

/// Authoritative descriptor for one entrypoint in `entrypoint_matrix.tsv`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EntrypointDescriptor {
    pub entrypoint_id: &'static str,
    pub transport: &'static str,
    pub method: &'static str,
    pub path_or_symbol: &'static str,
    pub auth_required: bool,
    pub admin_only: bool,
    pub domain: &'static str,
    pub disposition: EntrypointDisposition,
}

/// Compute exact architectural disposition counts across all 211 entrypoints.
pub fn entrypoint_audit_summary() -> EntrypointAuditSummary {
    let mut required_core = 0usize;
    let mut consolidated_aliases = 0usize;
    let mut retired_non_core = 0usize;
    for ep in ALL_211_ENTRYPOINTS.iter() {
        match ep.disposition {
            EntrypointDisposition::RequiredHcirCore => required_core += 1,
            EntrypointDisposition::ConsolidatedAlias { .. } => consolidated_aliases += 1,
            EntrypointDisposition::RetiredNonCore { .. } => retired_non_core += 1,
        }
    }
    EntrypointAuditSummary {
        total: ALL_211_ENTRYPOINTS.len(),
        required_core,
        consolidated_aliases,
        retired_non_core,
    }
}

/// Pure-Rust SHA-1 (FIPS 180-4) strictly for RFC 6455 `Sec-WebSocket-Accept`.
pub fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = input.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Pure-Rust RFC 4648 standard Base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Compute RFC 6455 `Sec-WebSocket-Accept` header value from client's `Sec-WebSocket-Key`.
pub fn compute_ws_accept_key(client_key: &str) -> String {
    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut combined = String::with_capacity(client_key.trim().len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    let digest = sha1_digest(combined.as_bytes());
    base64_encode(&digest)
}

/// Match an actual HTTP path against a route template containing `{param}` segments.
/// Returns extracted parameter bindings on match, or `None`.
pub fn match_route_template(template: &str, actual: &str) -> Option<BTreeMap<String, String>> {
    let t_segs: Vec<&str> = template.trim_matches('/').split('/').collect();
    let a_segs: Vec<&str> = actual.trim_matches('/').split('/').collect();
    if t_segs.len() != a_segs.len() {
        return None;
    }
    let mut params = BTreeMap::new();
    for (t, a) in t_segs.iter().zip(a_segs.iter()) {
        if let Some(name) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            if a.is_empty() {
                return None;
            }
            params.insert(name.to_string(), (*a).to_string());
        } else if t != a {
            return None;
        }
    }
    Some(params)
}

/// Find the best matching catalog descriptor for an incoming `(transport, method, path)`.
pub fn find_entrypoint(
    transport: &str,
    method: &str,
    path: &str,
) -> Option<(&'static EntrypointDescriptor, BTreeMap<String, String>)> {
    // Pass 1: exact literal match (prevents `{param}` templates from shadowing literals).
    for ep in ALL_211_ENTRYPOINTS.iter() {
        if ep.transport == transport && ep.method == method && ep.path_or_symbol == path {
            return Some((ep, BTreeMap::new()));
        }
    }
    // Pass 2: parameterized `{var}` template match.
    for ep in ALL_211_ENTRYPOINTS.iter() {
        if ep.transport == transport && ep.method == method && ep.path_or_symbol.contains('{') {
            if let Some(params) = match_route_template(ep.path_or_symbol, path) {
                return Some((ep, params));
            }
        }
    }
    None
}

/// Return a cloned `Vec` of all 211 authoritative entrypoint descriptors.
pub fn all_211_entrypoints() -> Vec<EntrypointDescriptor> {
    ALL_211_ENTRYPOINTS.to_vec()
}

/// Exact static registry of all 211 entrypoints in `reports/migration-progress/entrypoint_matrix.tsv`.
pub static ALL_211_ENTRYPOINTS: [EntrypointDescriptor; 211] = [
    EntrypointDescriptor { entrypoint_id: "GET:/metrics/prometheus:hbllm/serving/api.py:438", transport: "HTTP", method: "GET", path_or_symbol: "/metrics/prometheus", auth_required: false, admin_only: false, domain: "health", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/metrics" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/federation/mailbox:hbllm/serving/api.py:706", transport: "HTTP", method: "POST", path_or_symbol: "/v1/federation/mailbox", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/chat:hbllm/serving/api.py:826", transport: "HTTP", method: "POST", path_or_symbol: "/v1/chat", auth_required: true, admin_only: false, domain: "chat", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/chat/stream:hbllm/serving/api.py:904", transport: "HTTP", method: "POST", path_or_symbol: "/v1/chat/stream", auth_required: true, admin_only: false, domain: "chat", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/turn/stream" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/chat/completions:hbllm/serving/api.py:1092", transport: "HTTP", method: "POST", path_or_symbol: "/v1/chat/completions", auth_required: true, admin_only: false, domain: "chat", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/turn" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/v1/chat/ws:hbllm/serving/api.py:1346", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/v1/chat/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/endpoint:hbllm/serving/deps.py:11", transport: "HTTP", method: "GET", path_or_symbol: "/endpoint", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_deps_test_stub" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/usage:hbllm/serving/optional_routers.py:102", transport: "HTTP", method: "GET", path_or_symbol: "/v1/usage", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "saas_control_plane_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/usage/daily:hbllm/serving/optional_routers.py:108", transport: "HTTP", method: "GET", path_or_symbol: "/v1/usage/daily", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "saas_control_plane_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/billing/plans:hbllm/serving/optional_routers.py:114", transport: "HTTP", method: "GET", path_or_symbol: "/v1/billing/plans", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "saas_control_plane_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/billing:hbllm/serving/optional_routers.py:118", transport: "HTTP", method: "GET", path_or_symbol: "/v1/billing", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "saas_control_plane_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/workflows/templates:hbllm/serving/optional_routers.py:183", transport: "HTTP", method: "GET", path_or_symbol: "/v1/workflows/templates", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/workflows/run:hbllm/serving/optional_routers.py:187", transport: "HTTP", method: "POST", path_or_symbol: "/v1/workflows/run", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/extract/schemas:hbllm/serving/optional_routers.py:203", transport: "HTTP", method: "GET", path_or_symbol: "/v1/extract/schemas", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/extract:hbllm/serving/optional_routers.py:207", transport: "HTTP", method: "POST", path_or_symbol: "/v1/extract", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/classify:hbllm/serving/optional_routers.py:225", transport: "HTTP", method: "POST", path_or_symbol: "/v1/classify", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/agents:hbllm/serving/optional_routers.py:234", transport: "HTTP", method: "POST", path_or_symbol: "/v1/agents", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/kernel/agents/register" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/agents:hbllm/serving/optional_routers.py:247", transport: "HTTP", method: "GET", path_or_symbol: "/v1/agents", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/kernel/agents" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/agents/tools:hbllm/serving/optional_routers.py:252", transport: "HTTP", method: "GET", path_or_symbol: "/v1/agents/tools", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/mcp" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/agents/{agent_id}/run:hbllm/serving/optional_routers.py:258", transport: "HTTP", method: "POST", path_or_symbol: "/v1/agents/{agent_id}/run", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/kernel/agents/delegate" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/agents/tools:hbllm/serving/optional_routers.py:283", transport: "HTTP", method: "POST", path_or_symbol: "/v1/agents/tools", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/mcp" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/detect-language:hbllm/serving/optional_routers.py:297", transport: "HTTP", method: "POST", path_or_symbol: "/v1/detect-language", auth_required: true, admin_only: false, domain: "language", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/translate:hbllm/serving/optional_routers.py:303", transport: "HTTP", method: "POST", path_or_symbol: "/v1/translate", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/languages:hbllm/serving/optional_routers.py:318", transport: "HTTP", method: "GET", path_or_symbol: "/v1/languages", auth_required: true, admin_only: false, domain: "language", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/widget/hbllm-widget.js:hbllm/serving/optional_routers.py:324", transport: "HTTP", method: "GET", path_or_symbol: "/widget/hbllm-widget.js", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "saas_control_plane_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/analyze/lenses:hbllm/serving/optional_routers.py:354", transport: "HTTP", method: "GET", path_or_symbol: "/v1/analyze/lenses", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/analyze:hbllm/serving/optional_routers.py:358", transport: "HTTP", method: "POST", path_or_symbol: "/v1/analyze", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/analyze/quick:hbllm/serving/optional_routers.py:390", transport: "HTTP", method: "POST", path_or_symbol: "/v1/analyze/quick", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_llm_prompt_wrapper_retired_use_hcir_turn" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/xai/traces:hbllm/serving/optional_routers.py:398", transport: "HTTP", method: "GET", path_or_symbol: "/v1/xai/traces", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/executions/{execution_id}" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/xai/trace/{trace_id}:hbllm/serving/optional_routers.py:404", transport: "HTTP", method: "GET", path_or_symbol: "/v1/xai/trace/{trace_id}", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/executions/{execution_id}" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/xai/audit:hbllm/serving/optional_routers.py:411", transport: "HTTP", method: "GET", path_or_symbol: "/v1/xai/audit", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/interventions" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/xai/compliance:hbllm/serving/optional_routers.py:417", transport: "HTTP", method: "GET", path_or_symbol: "/v1/xai/compliance", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/interventions/delegations" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/audio/transcribe:hbllm/serving/routers/audio_router.py:28", transport: "HTTP", method: "POST", path_or_symbol: "/v1/audio/transcribe", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/audio/synthesize:hbllm/serving/routers/audio_router.py:83", transport: "HTTP", method: "POST", path_or_symbol: "/v1/audio/synthesize", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/audio/voices:hbllm/serving/routers/audio_router.py:139", transport: "HTTP", method: "GET", path_or_symbol: "/v1/audio/voices", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/voice/speakers/enroll:hbllm/serving/routers/audio_router.py:160", transport: "HTTP", method: "POST", path_or_symbol: "/studio/voice/speakers/enroll", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_voice_speaker_ui_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/voice/speakers:hbllm/serving/routers/audio_router.py:205", transport: "HTTP", method: "GET", path_or_symbol: "/studio/voice/speakers", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_voice_speaker_ui_retired" } },
    EntrypointDescriptor { entrypoint_id: "DELETE:/studio/voice/speakers/{speaker_id}:hbllm/serving/routers/audio_router.py:229", transport: "HTTP", method: "DELETE", path_or_symbol: "/studio/voice/speakers/{speaker_id}", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_voice_speaker_ui_retired" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/v1/audio/ws:hbllm/serving/routers/audio_router.py:253", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/v1/audio/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/benchmarks/run:hbllm/serving/routers/device_router.py:18", transport: "HTTP", method: "POST", path_or_symbol: "/v1/benchmarks/run", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "offline_cli_benchmark_not_http_api" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/cognitive/telemetry:hbllm/serving/routers/device_router.py:46", transport: "HTTP", method: "GET", path_or_symbol: "/v1/cognitive/telemetry", auth_required: true, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/devices:hbllm/serving/routers/device_router.py:107", transport: "HTTP", method: "GET", path_or_symbol: "/v1/devices", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/devices/{device_id}:hbllm/serving/routers/device_router.py:166", transport: "HTTP", method: "GET", path_or_symbol: "/v1/devices/{device_id}", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/devices/{device_id}/action:hbllm/serving/routers/device_router.py:189", transport: "HTTP", method: "POST", path_or_symbol: "/v1/devices/{device_id}/action", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DELETE:/v1/devices/{device_id}:hbllm/serving/routers/device_router.py:234", transport: "HTTP", method: "DELETE", path_or_symbol: "/v1/devices/{device_id}", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/devices/presence/register:hbllm/serving/routers/device_router.py:246", transport: "HTTP", method: "POST", path_or_symbol: "/v1/devices/presence/register", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/devices/presence/{device_id}/heartbeat:hbllm/serving/routers/device_router.py:279", transport: "HTTP", method: "POST", path_or_symbol: "/v1/devices/presence/{device_id}/heartbeat", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/devices/presence/handoff:hbllm/serving/routers/device_router.py:299", transport: "HTTP", method: "POST", path_or_symbol: "/v1/devices/presence/handoff", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/devices/presence/active:hbllm/serving/routers/device_router.py:341", transport: "HTTP", method: "GET", path_or_symbol: "/v1/devices/presence/active", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/devices/presence/best:hbllm/serving/routers/device_router.py:371", transport: "HTTP", method: "GET", path_or_symbol: "/v1/devices/presence/best", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/v1/synapse/ws:hbllm/serving/routers/device_router.py:398", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/v1/synapse/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/synapse/webrtc/offer:hbllm/serving/routers/device_router.py:477", transport: "HTTP", method: "POST", path_or_symbol: "/v1/synapse/webrtc/offer", auth_required: true, admin_only: false, domain: "devices", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/large-io/ingest:hbllm/serving/routers/large_io_router.py:52", transport: "HTTP", method: "POST", path_or_symbol: "/v1/large-io/ingest", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/large-io/query:hbllm/serving/routers/large_io_router.py:73", transport: "HTTP", method: "POST", path_or_symbol: "/v1/large-io/query", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/large-io/compile:hbllm/serving/routers/large_io_router.py:121", transport: "HTTP", method: "POST", path_or_symbol: "/v1/large-io/compile", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/large-io/discover-math:hbllm/serving/routers/large_io_router.py:186", transport: "HTTP", method: "POST", path_or_symbol: "/v1/large-io/discover-math", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/math/eval:hbllm/serving/routers/large_io_router.py:227", transport: "HTTP", method: "POST", path_or_symbol: "/v1/math/eval", auth_required: true, admin_only: false, domain: "reasoning", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/kernel/agents:hbllm/serving/routers/large_io_router.py:244", transport: "HTTP", method: "GET", path_or_symbol: "/v1/kernel/agents", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/kernel/agents/register:hbllm/serving/routers/large_io_router.py:251", transport: "HTTP", method: "POST", path_or_symbol: "/v1/kernel/agents/register", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/kernel/agents/delegate:hbllm/serving/routers/large_io_router.py:270", transport: "HTTP", method: "POST", path_or_symbol: "/v1/kernel/agents/delegate", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DELETE:/v1/kernel/agents/{agent_id}:hbllm/serving/routers/large_io_router.py:290", transport: "HTTP", method: "DELETE", path_or_symbol: "/v1/kernel/agents/{agent_id}", auth_required: true, admin_only: false, domain: "federation", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/collections:hbllm/serving/routes/evidence.py:133", transport: "HTTP", method: "POST", path_or_symbol: "/collections", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/collections:hbllm/serving/routes/evidence.py:155", transport: "HTTP", method: "GET", path_or_symbol: "/collections", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/collections/{collection_id}/documents:hbllm/serving/routes/evidence.py:180", transport: "HTTP", method: "POST", path_or_symbol: "/collections/{collection_id}/documents", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/collections/{collection_id}/documents/upload:hbllm/serving/routes/evidence.py:245", transport: "HTTP", method: "POST", path_or_symbol: "/collections/{collection_id}/documents/upload", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/collections/{collection_id}/documents" } },
    EntrypointDescriptor { entrypoint_id: "GET:/collections/{collection_id}/documents:hbllm/serving/routes/evidence.py:324", transport: "HTTP", method: "GET", path_or_symbol: "/collections/{collection_id}/documents", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/collections/{collection_id}/query:hbllm/serving/routes/evidence.py:351", transport: "HTTP", method: "POST", path_or_symbol: "/collections/{collection_id}/query", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/collections/{collection_id}/conflicts:hbllm/serving/routes/evidence.py:384", transport: "HTTP", method: "GET", path_or_symbol: "/collections/{collection_id}/conflicts", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/conflicts/{conflict_id}/escalate:hbllm/serving/routes/evidence.py:417", transport: "HTTP", method: "POST", path_or_symbol: "/conflicts/{conflict_id}/escalate", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/executions/{execution_id}:hbllm/serving/routes/evidence.py:493", transport: "HTTP", method: "GET", path_or_symbol: "/executions/{execution_id}", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/evidence:hbllm/serving/routes/evidence_ui.py:543", transport: "HTTP", method: "GET", path_or_symbol: "/evidence", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "legacy_html_ui_belongs_in_web_or_flutter_client" } },
    EntrypointDescriptor { entrypoint_id: "GET:/health:hbllm/serving/routes/health.py:33", transport: "HTTP", method: "GET", path_or_symbol: "/health", auth_required: false, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/health/live:hbllm/serving/routes/health.py:50", transport: "HTTP", method: "GET", path_or_symbol: "/health/live", auth_required: false, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/health/ready:hbllm/serving/routes/health.py:56", transport: "HTTP", method: "GET", path_or_symbol: "/health/ready", auth_required: false, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/metrics:hbllm/serving/routes/health.py:88", transport: "HTTP", method: "GET", path_or_symbol: "/metrics", auth_required: false, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/routing/stats:hbllm/serving/routes/health.py:98", transport: "HTTP", method: "GET", path_or_symbol: "/routing/stats", auth_required: true, admin_only: false, domain: "health", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/interventions:hbllm/serving/routes/interventions.py:70", transport: "HTTP", method: "GET", path_or_symbol: "/interventions", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/interventions/delegations:hbllm/serving/routes/interventions.py:115", transport: "HTTP", method: "GET", path_or_symbol: "/interventions/delegations", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DELETE:/interventions/delegations/{grant_id}:hbllm/serving/routes/interventions.py:143", transport: "HTTP", method: "DELETE", path_or_symbol: "/interventions/delegations/{grant_id}", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/interventions/stream:hbllm/serving/routes/interventions.py:164", transport: "HTTP", method: "GET", path_or_symbol: "/interventions/stream", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/interventions/{intervention_id}:hbllm/serving/routes/interventions.py:225", transport: "HTTP", method: "GET", path_or_symbol: "/interventions/{intervention_id}", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/interventions/{intervention_id}/resolve:hbllm/serving/routes/interventions.py:248", transport: "HTTP", method: "POST", path_or_symbol: "/interventions/{intervention_id}/resolve", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/memory/{session_id}:hbllm/serving/routes/memory.py:168", transport: "HTTP", method: "GET", path_or_symbol: "/memory/{session_id}", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/sync/episodic:hbllm/serving/routes/memory.py:221", transport: "HTTP", method: "POST", path_or_symbol: "/sync/episodic", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/sync/semantic:hbllm/serving/routes/memory.py:310", transport: "HTTP", method: "POST", path_or_symbol: "/sync/semantic", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/feedback:hbllm/serving/routes/memory.py:405", transport: "HTTP", method: "POST", path_or_symbol: "/feedback", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/knowledge/path:hbllm/serving/routes/memory.py:504", transport: "HTTP", method: "GET", path_or_symbol: "/knowledge/path", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/knowledge/stats:hbllm/serving/routes/memory.py:559", transport: "HTTP", method: "GET", path_or_symbol: "/knowledge/stats", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/knowledge/subgraph/{entity}:hbllm/serving/routes/memory.py:581", transport: "HTTP", method: "GET", path_or_symbol: "/knowledge/subgraph/{entity}", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/knowledge/{entity}:hbllm/serving/routes/memory.py:634", transport: "HTTP", method: "GET", path_or_symbol: "/knowledge/{entity}", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/rules:hbllm/serving/routes/memory.py:698", transport: "HTTP", method: "GET", path_or_symbol: "/rules", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/notifications:hbllm/serving/routes/notifications.py:43", transport: "HTTP", method: "GET", path_or_symbol: "/v1/notifications", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_notifications_ui_retired_use_event_bus" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/notifications/all:hbllm/serving/routes/notifications.py:74", transport: "HTTP", method: "GET", path_or_symbol: "/v1/notifications/all", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_notifications_ui_retired_use_event_bus" } },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/notifications/read:hbllm/serving/routes/notifications.py:95", transport: "HTTP", method: "POST", path_or_symbol: "/v1/notifications/read", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_notifications_ui_retired_use_event_bus" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/notifications/stream:hbllm/serving/routes/notifications.py:129", transport: "HTTP", method: "GET", path_or_symbol: "/v1/notifications/stream", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_notifications_ui_retired_use_event_bus" } },
    EntrypointDescriptor { entrypoint_id: "GET:/v1/autonomy/status:hbllm/serving/routes/notifications.py:177", transport: "HTTP", method: "GET", path_or_symbol: "/v1/autonomy/status", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_notifications_ui_retired_use_event_bus" } },
    EntrypointDescriptor { entrypoint_id: "GET:/personalization/profile:hbllm/serving/routes/personalization.py:66", transport: "HTTP", method: "GET", path_or_symbol: "/personalization/profile", auth_required: true, admin_only: false, domain: "personalization", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "PATCH:/personalization/profile:hbllm/serving/routes/personalization.py:85", transport: "HTTP", method: "PATCH", path_or_symbol: "/personalization/profile", auth_required: true, admin_only: false, domain: "personalization", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DELETE:/personalization/profile:hbllm/serving/routes/personalization.py:177", transport: "HTTP", method: "DELETE", path_or_symbol: "/personalization/profile", auth_required: true, admin_only: false, domain: "personalization", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/v1/tasks/propose:hbllm/serving/routes/tasks.py:923", transport: "HTTP", method: "POST", path_or_symbol: "/v1/tasks/propose", auth_required: true, admin_only: false, domain: "reasoning", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/studio/canvas/ws:hbllm/serving/studio/canvas.py:475", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/studio/canvas/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_ui_ws_retired_use_flutter_or_v1_ws" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/canvas/patch:hbllm/serving/studio/canvas.py:695", transport: "HTTP", method: "POST", path_or_symbol: "/studio/canvas/patch", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/canvas/de-render:hbllm/serving/studio/canvas.py:748", transport: "HTTP", method: "POST", path_or_symbol: "/studio/canvas/de-render", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/canvas:hbllm/serving/studio/canvas.py:1075", transport: "HTTP", method: "GET", path_or_symbol: "/studio/canvas", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/notifications:hbllm/serving/studio/cognitive.py:29", transport: "HTTP", method: "GET", path_or_symbol: "/studio/notifications", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/notifications/test:hbllm/serving/studio/cognitive.py:61", transport: "HTTP", method: "POST", path_or_symbol: "/studio/notifications/test", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/habits:hbllm/serving/studio/cognitive.py:99", transport: "HTTP", method: "GET", path_or_symbol: "/studio/habits", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/habits:hbllm/serving/studio/cognitive.py:134", transport: "HTTP", method: "POST", path_or_symbol: "/studio/habits", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/digest:hbllm/serving/studio/cognitive.py:173", transport: "HTTP", method: "GET", path_or_symbol: "/studio/digest", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/digest/generate:hbllm/serving/studio/cognitive.py:195", transport: "HTTP", method: "POST", path_or_symbol: "/studio/digest/generate", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/threads:hbllm/serving/studio/cognitive.py:218", transport: "HTTP", method: "GET", path_or_symbol: "/studio/threads", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/cognitive/state:hbllm/serving/studio/cognitive.py:253", transport: "HTTP", method: "GET", path_or_symbol: "/studio/cognitive/state", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/topology:hbllm/serving/studio/cognitive.py:283", transport: "HTTP", method: "GET", path_or_symbol: "/studio/topology", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/emotion/state:hbllm/serving/studio/emotion.py:21", transport: "HTTP", method: "GET", path_or_symbol: "/api/emotion/state", auth_required: true, admin_only: false, domain: "personalization", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/personalization/profile" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/hcir/workspaces:hbllm/serving/studio/hcir_epistemics.py:72", transport: "HTTP", method: "GET", path_or_symbol: "/studio/hcir/workspaces", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/hcir/tier/{tier_name}:hbllm/serving/studio/hcir_epistemics.py:214", transport: "HTTP", method: "GET", path_or_symbol: "/studio/hcir/tier/{tier_name}", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/epistemics/status:hbllm/serving/studio/hcir_epistemics.py:258", transport: "HTTP", method: "GET", path_or_symbol: "/studio/epistemics/status", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/epistemics/contradictions:hbllm/serving/studio/hcir_epistemics.py:304", transport: "HTTP", method: "GET", path_or_symbol: "/studio/epistemics/contradictions", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/epistemics/contradictions/scan:hbllm/serving/studio/hcir_epistemics.py:344", transport: "HTTP", method: "POST", path_or_symbol: "/studio/epistemics/contradictions/scan", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/execution-os/status:hbllm/serving/studio/hcir_epistemics.py:376", transport: "HTTP", method: "GET", path_or_symbol: "/studio/execution-os/status", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/router/telemetry:hbllm/serving/studio/hcir_epistemics.py:446", transport: "HTTP", method: "GET", path_or_symbol: "/studio/router/telemetry", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/knowledge-graph/entities:hbllm/serving/studio/knowledge_graph.py:25", transport: "HTTP", method: "GET", path_or_symbol: "/api/knowledge-graph/entities", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/knowledge/stats" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/knowledge-graph/stats:hbllm/serving/studio/knowledge_graph.py:53", transport: "HTTP", method: "GET", path_or_symbol: "/api/knowledge-graph/stats", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/knowledge/stats" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/knowledge-graph/neighbors:hbllm/serving/studio/knowledge_graph.py:80", transport: "HTTP", method: "POST", path_or_symbol: "/api/knowledge-graph/neighbors", auth_required: true, admin_only: false, domain: "knowledge", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/knowledge/subgraph/{entity}" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/learning:hbllm/serving/studio/learning.py:30", transport: "HTTP", method: "GET", path_or_symbol: "/studio/learning", auth_required: true, admin_only: false, domain: "reasoning", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/studio/epistemics/status" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/learning/trigger:hbllm/serving/studio/learning.py:132", transport: "HTTP", method: "POST", path_or_symbol: "/studio/learning/trigger", auth_required: true, admin_only: false, domain: "reasoning", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "sleep_consolidate" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/learning/reset_weights:hbllm/serving/studio/learning.py:227", transport: "HTTP", method: "POST", path_or_symbol: "/studio/learning/reset_weights", auth_required: true, admin_only: false, domain: "reasoning", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/studio/epistemics/status" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/memory/stats:hbllm/serving/studio/memory.py:25", transport: "HTTP", method: "GET", path_or_symbol: "/api/memory/stats", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/knowledge/stats" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/memory/browse:hbllm/serving/studio/memory.py:49", transport: "HTTP", method: "POST", path_or_symbol: "/api/memory/browse", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/memory/{session_id}" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/memory/search:hbllm/serving/studio/memory.py:79", transport: "HTTP", method: "POST", path_or_symbol: "/api/memory/search", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/large-io/query" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/memory/forget:hbllm/serving/studio/memory.py:109", transport: "HTTP", method: "POST", path_or_symbol: "/api/memory/forget", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/documents/forget" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/memory/export:hbllm/serving/studio/memory.py:142", transport: "HTTP", method: "GET", path_or_symbol: "/api/memory/export", auth_required: true, admin_only: false, domain: "documents", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/memory/{session_id}" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/studio/motion/ws:hbllm/serving/studio/motion.py:435", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/studio/motion/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_ui_ws_retired_use_flutter_or_v1_ws" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/motion/patch:hbllm/serving/studio/motion.py:656", transport: "HTTP", method: "POST", path_or_symbol: "/studio/motion/patch", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/motion/de-render:hbllm/serving/studio/motion.py:733", transport: "HTTP", method: "POST", path_or_symbol: "/studio/motion/de-render", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/motion/de-render-av:hbllm/serving/studio/motion.py:816", transport: "HTTP", method: "POST", path_or_symbol: "/studio/motion/de-render-av", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/motion/synthesize:hbllm/serving/studio/motion.py:894", transport: "HTTP", method: "POST", path_or_symbol: "/studio/motion/synthesize", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/motion:hbllm/serving/studio/motion.py:1088", transport: "HTTP", method: "GET", path_or_symbol: "/studio/motion", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/correlate:hbllm/serving/studio/multimodal.py:142", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/correlate", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/bind-knowledge:hbllm/serving/studio/multimodal.py:175", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/bind-knowledge", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/verify-beliefs:hbllm/serving/studio/multimodal.py:197", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/verify-beliefs", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/multimodal/recall/concept/{term}:hbllm/serving/studio/multimodal.py:215", transport: "HTTP", method: "GET", path_or_symbol: "/studio/multimodal/recall/concept/{term}", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/multimodal/recall/percept/{node_id}:hbllm/serving/studio/multimodal.py:226", transport: "HTTP", method: "GET", path_or_symbol: "/studio/multimodal/recall/percept/{node_id}", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/learn-visual:hbllm/serving/studio/multimodal.py:240", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/learn-visual", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/learn-speech:hbllm/serving/studio/multimodal.py:285", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/learn-speech", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/dialogue:hbllm/serving/studio/multimodal.py:317", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/dialogue", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/multimodal/curiosity:hbllm/serving/studio/multimodal.py:362", transport: "HTTP", method: "GET", path_or_symbol: "/studio/multimodal/curiosity", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/curiosity/self-teach:hbllm/serving/studio/multimodal.py:382", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/curiosity/self-teach", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/curiosity/resolve:hbllm/serving/studio/multimodal.py:398", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/curiosity/resolve", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/multimodal/synthesize-speech:hbllm/serving/studio/multimodal.py:426", transport: "HTTP", method: "POST", path_or_symbol: "/studio/multimodal/synthesize-speech", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/multimodal/streams:hbllm/serving/studio/multimodal.py:597", transport: "HTTP", method: "GET", path_or_symbol: "/studio/multimodal/streams", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/studio/multimodal/ws:hbllm/serving/studio/multimodal.py:614", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/studio/multimodal/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_ui_ws_retired_use_flutter_or_v1_ws" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/wake-word:hbllm/serving/studio/perception.py:24", transport: "HTTP", method: "GET", path_or_symbol: "/studio/wake-word", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "PUT:/studio/wake-word/config:hbllm/serving/studio/perception.py:58", transport: "HTTP", method: "PUT", path_or_symbol: "/studio/wake-word/config", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/wake-word/toggle:hbllm/serving/studio/perception.py:87", transport: "HTTP", method: "POST", path_or_symbol: "/studio/wake-word/toggle", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/location:hbllm/serving/studio/perception.py:102", transport: "HTTP", method: "GET", path_or_symbol: "/studio/location", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/location/current:hbllm/serving/studio/perception.py:121", transport: "HTTP", method: "GET", path_or_symbol: "/studio/location/current", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/location/geofences:hbllm/serving/studio/perception.py:137", transport: "HTTP", method: "GET", path_or_symbol: "/studio/location/geofences", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/location/geofence:hbllm/serving/studio/perception.py:149", transport: "HTTP", method: "POST", path_or_symbol: "/studio/location/geofence", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "DELETE:/studio/location/geofence/{fence_id}:hbllm/serving/studio/perception.py:193", transport: "HTTP", method: "DELETE", path_or_symbol: "/studio/location/geofence/{fence_id}", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/voice-stream:hbllm/serving/studio/perception.py:212", transport: "HTTP", method: "GET", path_or_symbol: "/studio/voice-stream", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "PUT:/studio/voice-stream/config:hbllm/serving/studio/perception.py:250", transport: "HTTP", method: "PUT", path_or_symbol: "/studio/voice-stream/config", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/persona/profile:hbllm/serving/studio/persona.py:101", transport: "HTTP", method: "GET", path_or_symbol: "/api/persona/profile", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "PUT:/api/persona/override:hbllm/serving/studio/persona.py:121", transport: "HTTP", method: "PUT", path_or_symbol: "/api/persona/override", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/persona/reset:hbllm/serving/studio/persona.py:184", transport: "HTTP", method: "POST", path_or_symbol: "/api/persona/reset", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "DELETE:/api/persona/override:hbllm/serving/studio/persona.py:215", transport: "HTTP", method: "DELETE", path_or_symbol: "/api/persona/override", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/plugins:hbllm/serving/studio/plugins.py:174", transport: "HTTP", method: "GET", path_or_symbol: "/api/plugins", auth_required: true, admin_only: false, domain: "plugins", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/plugins" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/plugins/{plugin_name}/toggle:hbllm/serving/studio/plugins.py:200", transport: "HTTP", method: "POST", path_or_symbol: "/api/plugins/{plugin_name}/toggle", auth_required: true, admin_only: false, domain: "plugins", disposition: EntrypointDisposition::RetiredNonCore { reason: "marketplace_ui_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/plugins/marketplace:hbllm/serving/studio/plugins.py:215", transport: "HTTP", method: "GET", path_or_symbol: "/api/plugins/marketplace", auth_required: true, admin_only: false, domain: "plugins", disposition: EntrypointDisposition::RetiredNonCore { reason: "marketplace_ui_belongs_in_laravel_filament" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/plugins/install:hbllm/serving/studio/plugins.py:226", transport: "HTTP", method: "POST", path_or_symbol: "/api/plugins/install", auth_required: true, admin_only: false, domain: "plugins", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DELETE:/api/plugins/uninstall:hbllm/serving/studio/plugins.py:257", transport: "HTTP", method: "DELETE", path_or_symbol: "/api/plugins/uninstall", auth_required: true, admin_only: false, domain: "plugins", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/rbac/status:hbllm/serving/studio/rbac.py:25", transport: "HTTP", method: "GET", path_or_symbol: "/studio/rbac/status", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/rbac/users:hbllm/serving/studio/rbac.py:62", transport: "HTTP", method: "GET", path_or_symbol: "/studio/rbac/users", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/rbac/assign:hbllm/serving/studio/rbac.py:89", transport: "HTTP", method: "POST", path_or_symbol: "/studio/rbac/assign", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/rbac/revoke:hbllm/serving/studio/rbac.py:142", transport: "HTTP", method: "POST", path_or_symbol: "/studio/rbac/revoke", auth_required: true, admin_only: true, domain: "rbac", disposition: EntrypointDisposition::ConsolidatedAlias { canonical: "/v1/admin/revoke" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/rbac/check:hbllm/serving/studio/rbac.py:181", transport: "HTTP", method: "POST", path_or_symbol: "/studio/rbac/check", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/rbac/audit:hbllm/serving/studio/rbac.py:224", transport: "HTTP", method: "GET", path_or_symbol: "/studio/rbac/audit", auth_required: true, admin_only: false, domain: "rbac", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/studio/sensory/ws:hbllm/serving/studio/sensory.py:438", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/studio/sensory/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_ui_ws_retired_use_flutter_or_v1_ws" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/sensory/patch:hbllm/serving/studio/sensory.py:661", transport: "HTTP", method: "POST", path_or_symbol: "/studio/sensory/patch", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/sensory/de-render:hbllm/serving/studio/sensory.py:712", transport: "HTTP", method: "POST", path_or_symbol: "/studio/sensory/de-render", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/sensory/synthesize:hbllm/serving/studio/sensory.py:803", transport: "HTTP", method: "POST", path_or_symbol: "/studio/sensory/synthesize", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/sensory:hbllm/serving/studio/sensory.py:982", transport: "HTTP", method: "GET", path_or_symbol: "/studio/sensory", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/snn/status:hbllm/serving/studio/snn.py:48", transport: "HTTP", method: "GET", path_or_symbol: "/api/snn/status", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/snn/neuromodulation:hbllm/serving/studio/snn.py:147", transport: "HTTP", method: "GET", path_or_symbol: "/api/snn/neuromodulation", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/snn/stimulate:hbllm/serving/studio/snn.py:161", transport: "HTTP", method: "POST", path_or_symbol: "/api/snn/stimulate", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/api/snn/replay:hbllm/serving/studio/snn.py:200", transport: "HTTP", method: "POST", path_or_symbol: "/api/snn/replay", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/snn/expression:hbllm/serving/studio/snn.py:280", transport: "HTTP", method: "GET", path_or_symbol: "/api/snn/expression", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/snn/comprehension:hbllm/serving/studio/snn.py:357", transport: "HTTP", method: "GET", path_or_symbol: "/api/snn/comprehension", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/api/snn/plasticity:hbllm/serving/studio/snn.py:416", transport: "HTTP", method: "GET", path_or_symbol: "/api/snn/plasticity", auth_required: true, admin_only: false, domain: "retired", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_inspector_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "WEBSOCKET:/studio/audio/ws:hbllm/serving/studio/soundscape.py:453", transport: "WEBSOCKET", method: "GET", path_or_symbol: "/studio/audio/ws", auth_required: true, admin_only: false, domain: "websocket", disposition: EntrypointDisposition::RetiredNonCore { reason: "studio_ui_ws_retired_use_flutter_or_v1_ws" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/audio/patch:hbllm/serving/studio/soundscape.py:673", transport: "HTTP", method: "POST", path_or_symbol: "/studio/audio/patch", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/audio/de-render:hbllm/serving/studio/soundscape.py:729", transport: "HTTP", method: "POST", path_or_symbol: "/studio/audio/de-render", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/audio/synthesize:hbllm/serving/studio/soundscape.py:810", transport: "HTTP", method: "POST", path_or_symbol: "/studio/audio/synthesize", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/audio:hbllm/serving/studio/soundscape.py:1084", transport: "HTTP", method: "GET", path_or_symbol: "/studio/audio", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/voice:hbllm/serving/studio/voice.py:27", transport: "HTTP", method: "GET", path_or_symbol: "/studio/voice", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/voice/voices:hbllm/serving/studio/voice.py:81", transport: "HTTP", method: "GET", path_or_symbol: "/studio/voice/voices", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "GET:/studio/voice/config/{tenant_id}:hbllm/serving/studio/voice.py:97", transport: "HTTP", method: "GET", path_or_symbol: "/studio/voice/config/{tenant_id}", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "PUT:/studio/voice/config:hbllm/serving/studio/voice.py:124", transport: "HTTP", method: "PUT", path_or_symbol: "/studio/voice/config", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "POST:/studio/voice/test:hbllm/serving/studio/voice.py:176", transport: "HTTP", method: "POST", path_or_symbol: "/studio/voice/test", auth_required: true, admin_only: false, domain: "audio", disposition: EntrypointDisposition::RetiredNonCore { reason: "python_studio_dashboard_route_retired" } },
    EntrypointDescriptor { entrypoint_id: "CLI:hbllm.cli", transport: "CLI", method: "CLI", path_or_symbol: "python -m hbllm", auth_required: true, admin_only: false, domain: "cli", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "CLI:hbllm.__main__", transport: "CLI", method: "CLI", path_or_symbol: "python -m hbllm", auth_required: true, admin_only: false, domain: "cli", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "CLI:hbllm.serving.chat", transport: "CLI", method: "CLI", path_or_symbol: "hbllm.serving.chat", auth_required: true, admin_only: false, domain: "cli", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "MCP:hbllm.serving.mcp_server", transport: "MCP", method: "RPC", path_or_symbol: "/mcp", auth_required: true, admin_only: false, domain: "mcp", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "SVC:CognitiveSystemRegistry.process_dialogue", transport: "INTERNAL_SVC", method: "INTERNAL", path_or_symbol: "process_dialogue", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "SVC:CognitiveSystemRegistry.execute_capability", transport: "INTERNAL_SVC", method: "INTERNAL", path_or_symbol: "execute_capability", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "BG:ServingTaskScheduler", transport: "SCHEDULER", method: "INTERNAL", path_or_symbol: "ServingTaskScheduler", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "BG:ProactiveEngine", transport: "PROACTIVE", method: "INTERNAL", path_or_symbol: "SSEChannel/ProactiveEngine", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "NET:MultiAgentCoordinator", transport: "NETWORK", method: "INTERNAL", path_or_symbol: "MultiAgentCoordinator", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "DEV:DeviceBridge", transport: "DEVICE", method: "INTERNAL", path_or_symbol: "device_bridge", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "RT:ExecutiveRuntime.sleep_consolidate", transport: "BACKGROUND", method: "INTERNAL", path_or_symbol: "sleep_consolidate", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
    EntrypointDescriptor { entrypoint_id: "RT:DialogueService.process", transport: "INTERNAL_RT", method: "INTERNAL", path_or_symbol: "DialogueService", auth_required: true, admin_only: false, domain: "internal", disposition: EntrypointDisposition::RequiredHcirCore },
];
