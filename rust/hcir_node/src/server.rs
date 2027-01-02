//! Pure-Rust HTTP/1.1 + SSE + WebSocket frame codec + MCP JSON-RPC 2.0 +
//! OpenAI-compat + Studio + Admin server over `std::net::TcpListener` (`A05`).
//!
//! Zero external HTTP crates, zero Python, zero PyO3, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::SemVer;
use hbllm_hcir_cognition::hbllm_compute::snn_core::{
    extract_audio_signals, AudioPerceptionEnsemble, PerceptionGateDecision,
    PerceptionProcessingLevel, VisualPerceptionEnsemble, VisualSignalExtractor,
};
use hbllm_hcir_cognition::{run_all_section7_experiments, IntegratedRequest, IntegratedRuntime};
use hbllm_hcir_kernel::{Host, Partition, WorkspaceRuntime};
use hbllm_hcir_vm::{
    BranchMode, BusEvent, CapabilityOutcome, CognitiveMode, CognitiveStatus, DeviceDispatchOwner,
    EffectIntent, EpistemicSupport, EventBus, NativeCapabilityRegistry, ResponseClaim,
    ResponsePlan, ScheduledJob, StreamSession, TransportOutcome,
};
use serde::{Deserialize, Serialize};

use crate::auth::{
    require_permission, AuthError, AuthService, OperationPermission, SessionKey, VerifiedGrant,
};
use crate::entrypoints::{
    all_211_entrypoints, compute_ws_accept_key, entrypoint_audit_summary, find_entrypoint,
    EntrypointDisposition,
};
use crate::hcir_handlers::{
    base64_decode, dispatch_catalog_http_real_with_content_type, extract_chat_request,
    InterventionRecord,
};
use crate::large_io::AtomicDocumentStore;
use crate::network::FederationNode;
use crate::plugins::{adapter_disposition_manifest, PluginHost};
use crate::state_persist::{
    partition_snapshot_path, read_json_optional, write_json_atomic, AdminDirectory,
    ScopedWorkspacePort,
};

/// Unambiguous, collision-free snapshot path for `(tenant_id, workspace_id)`.
/// Length-prefixes both fields before BLAKE3 hashing so `(a_b, c)` and `(a, b_c)`
/// or path-traversal strings can never collide or escape `data_dir`.
pub fn workspace_snapshot_path(
    data_dir: &std::path::Path,
    tenant_id: &str,
    workspace_id: &str,
) -> std::path::PathBuf {
    let input = format!(
        "{}:{}:{}:{}",
        tenant_id.len(),
        tenant_id,
        workspace_id.len(),
        workspace_id
    );
    let digest = blake3::hash(input.as_bytes()).to_hex();
    data_dir.join(format!("ws_{}.snap", &digest[..32]))
}

fn parse_json_object(body: &[u8], allow_empty: bool) -> Result<serde_json::Value, &'static str> {
    if body.is_empty() {
        return if allow_empty {
            Ok(serde_json::json!({}))
        } else {
            Err("request body must be valid JSON")
        };
    }
    let val: serde_json::Value =
        serde_json::from_slice(body).map_err(|_| "malformed JSON request body")?;
    if !val.is_object() {
        return Err("JSON body must be an object");
    }
    Ok(val)
}

/// Descriptor exposed by `hbllm-node routes` and `/v1/native-manifest`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RouteDescriptor {
    pub method: &'static str,
    pub path: &'static str,
    pub auth_required: bool,
    pub admin_only: bool,
    pub transport: &'static str,
    pub description: &'static str,
}

/// Authoritative route catalog implemented natively by `NodeServer`.
pub fn route_catalog() -> Vec<RouteDescriptor> {
    vec![
        RouteDescriptor {
            method: "GET",
            path: "/health",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Liveness probe",
        },
        RouteDescriptor {
            method: "GET",
            path: "/ready",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Readiness probe",
        },
        RouteDescriptor {
            method: "GET",
            path: "/metrics",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Prometheus-style metrics",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/native-manifest",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Native crate & adapter capability manifest",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/health",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Authenticated runtime health and cognitive pool telemetry",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/cognition/propose",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Read-only epistemic grounding and candidate action proposal",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/cognition/outcomes",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Idempotent receipt-verified external outcome ingestion",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/teach-construction",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Teach ConstructionGrammar templates directly or via anti_unify_tokens",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/learning/constructions",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "List workspace-learned ConstructionGrammar templates",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/trace",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Verify and persist an ISA v2 instruction_trace node",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/promote-skill",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Promote a provisional skill_candidate with optimistic generation CAS",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/fold-trace",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Fold an ISA v2 trace using active promoted skill nodes",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/resolve-unknown",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Run Pattern F 4-step ConstructionGrammar unknown-span resolution",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/teach-reply",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Admit verified (utterance, response) pair into ExperienceMemory",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/consolidate-experience",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Induce variable-length LCS templates from verified ExperienceMemory",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/experience-feedback",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Record positive/negative feedback on a learned experience episode",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/learning/train-batch",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Atomically ingest verified episodes and constructions as graph nodes",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/tasks/propose",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Task planning and read-only cognitive proposal endpoint",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/turn",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Authoritative durable cognitive turn",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/turn/stream",
            auth_required: true,
            admin_only: false,
            transport: "sse",
            description: "SSE streaming turn with mid-stream revocation",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/ws",
            auth_required: true,
            admin_only: false,
            transport: "ws",
            description: "WebSocket frame endpoint",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/chat/completions",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "OpenAI-compatible pure-HCIR mapping",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/models",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Advertised pure-HCIR model ID",
        },
        RouteDescriptor {
            method: "POST",
            path: "/mcp",
            auth_required: true,
            admin_only: false,
            transport: "jsonrpc",
            description: "MCP JSON-RPC 2.0 server",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/documents",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Atomic staged document publish (G03)",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/documents/forget",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Durable tombstone document forget (G03)",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/graph",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio graph snapshot summary",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/skills",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio skills list",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/snn",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio SNN telemetry",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/studio/traces",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Studio execution traces",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/admin/tenants",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin tenant listing",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/admin/revoke",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin immediate principal revocation",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/admin/interventions",
            auth_required: true,
            admin_only: true,
            transport: "http",
            description: "Admin intervention queue",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/plugins",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Installed plugins & adapter dispositions",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/experiments",
            auth_required: false,
            admin_only: false,
            transport: "http",
            description: "Section 7 UDCL experiment report",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/multimodal/observe",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Universal modality-neutral multimodal observation ingress",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/multimodal/attach",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Guarded delayed naming and cross-modal attachment",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/multimodal/query",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Retrieve concepts by visual, audio, sensor, text, or fused evidence",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/multimodal/hypotheses",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Inspect competing fusion hypotheses with per-modality explanations",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/multimodal/correct",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Guarded superseding correction of concept-form associations",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/multimodal/concepts",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "List concepts with calibrated confidence and prototype counts",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/multimodal/evidence",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Inspect linked multimodal observation evidence records",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/multimodal/relationships",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Query learned concept, form, pronunciation, and lineage relationships",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/video/submit",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Bounded chunked timed-frame video ingestion into typed motion nodes",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/video/status",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Query video stream ingestion status and cancellation flag",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/video/cancel",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Cancel an active or pending video stream job",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/video/events",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Query active motion events (excludes erased streams)",
        },
        RouteDescriptor {
            method: "GET",
            path: "/v1/video/patterns",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Query active ordered motion patterns (excludes erased streams)",
        },
        RouteDescriptor {
            method: "POST",
            path: "/v1/video/erase",
            auth_required: true,
            admin_only: false,
            transport: "http",
            description: "Erase raw frame digests and derived motion nodes for a stream",
        },
    ]
}

fn parse_query_map(query: Option<&str>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(q) = query else {
        return out;
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if !k.is_empty() {
                out.insert(k.to_string(), v.to_string());
            }
        }
    }
    out
}

fn parse_sensor_stimulus(
    obj: &serde_json::Value,
    fallback_id: &str,
    default_clk: &str,
    default_ms: i64,
) -> Result<hbllm_hcir_cognition::RawSensorStimulus, String> {
    let map = obj
        .as_object()
        .ok_or("sensor entry must be a JSON object")?;
    let unit = map
        .get("unit")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .trim();
    if unit.is_empty() {
        return Err("sensor entry requires non-empty unit".to_string());
    }
    let uncertainty = match map.get("uncertainty") {
        None | Some(serde_json::Value::Null) => 0.0,
        Some(v) => v
            .as_f64()
            .ok_or("sensor uncertainty must be finite number")?,
    };
    if !uncertainty.is_finite() || uncertainty < 0.0 {
        return Err("sensor uncertainty must be finite and >= 0".to_string());
    }
    let value = match map.get("value") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let f = v.as_f64().ok_or("sensor value must be numeric or null")?;
            if !f.is_finite() {
                return Err("sensor value must be finite".to_string());
            }
            Some(f)
        }
    };
    let sample_id = map
        .get("sample_id")
        .or_else(|| map.get("obs_id"))
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_id)
        .to_string();
    let sensor_id = map
        .get("sensor_id")
        .or_else(|| map.get("source_id"))
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("sensor")
        .to_string();
    let timestamp_ms = map
        .get("timestamp_ms")
        .or_else(|| map.get("acquisition_ms"))
        .and_then(|x| x.as_i64())
        .unwrap_or(default_ms);
    let reference_frame = map
        .get("reference_frame")
        .and_then(|x| x.as_str())
        .unwrap_or("body")
        .to_string();
    let calibration_rev = map
        .get("calibration_rev")
        .and_then(|x| x.as_u64())
        .unwrap_or(1);
    let clock_domain = map
        .get("clock_domain")
        .and_then(|x| x.as_str())
        .unwrap_or(default_clk)
        .to_string();
    Ok(hbllm_hcir_cognition::RawSensorStimulus {
        sample: hbllm_hcir_cognition::SensorSample {
            sample_id,
            sensor_id,
            value,
            timestamp_ms,
            unit: unit.to_string(),
            reference_frame,
            calibration_rev,
            uncertainty,
        },
        clock_domain,
    })
}

fn parse_multimodal_batch_json(
    v: &serde_json::Value,
    default_event_id: &str,
) -> Result<hbllm_hcir_cognition::MultimodalBatch, String> {
    let event_id = v
        .get("event_id")
        .and_then(|x| x.as_str())
        .unwrap_or(default_event_id);
    let obs_id = v.get("obs_id").and_then(|x| x.as_str()).unwrap_or(event_id);
    let source_id = v
        .get("source_id")
        .and_then(|x| x.as_str())
        .unwrap_or("http");
    let explicit_top_clk = v.get("clock_domain").and_then(|x| x.as_str());
    let explicit_top_ms = v.get("acquisition_ms").and_then(|x| x.as_i64());
    // Phase 4 #32 + A3: deterministic defaults when omitted (NEVER inject server now_ms()!).
    // When neither top-level clock_domain nor acquisition_ms is provided, assign distinct
    // synthetic clock tags per modality+source so unrelated sources do not imply simultaneity.
    let acq_ms = explicit_top_ms.unwrap_or(0);
    let mod_clk = |kind: &str, item_clk: Option<&str>, item_ms: Option<i64>, item_src: &str| {
        if let Some(c) = item_clk {
            c.to_string()
        } else if let Some(c) = explicit_top_clk {
            c.to_string()
        } else if explicit_top_ms.is_some() || item_ms.is_some() {
            "mono".to_string()
        } else {
            format!("unspecified:{kind}:{item_src}")
        }
    };
    let mut batch = hbllm_hcir_cognition::MultimodalBatch {
        event_id: event_id.to_string(),
        schema_version: v
            .get("schema_version")
            .and_then(|x| x.as_str())
            .unwrap_or(hbllm_hcir_cognition::MM_OBS_SCHEMA_VERSION)
            .to_string(),
        provenance: v
            .get("provenance")
            .and_then(|x| x.as_str())
            .unwrap_or("http_ingress")
            .to_string(),
        allowed_use: v
            .get("allowed_use")
            .and_then(|x| x.as_str())
            .unwrap_or("learning")
            .to_string(),
        ..hbllm_hcir_cognition::MultimodalBatch::default()
    };
    if let Some(ab64) = v.get("audio_base64").and_then(|x| x.as_str()) {
        let wav = base64_decode(ab64)?;
        let a_src = v
            .get("audio_source_id")
            .and_then(|x| x.as_str())
            .unwrap_or(source_id);
        let a_ms = v.get("audio_acquisition_ms").and_then(|x| x.as_i64());
        let a_clk = mod_clk(
            "audio",
            v.get("audio_clock_domain").and_then(|x| x.as_str()),
            a_ms,
            a_src,
        );
        batch.audio = Some(hbllm_hcir_cognition::RawAudioStimulus {
            obs_id: v
                .get("audio_obs_id")
                .and_then(|x| x.as_str())
                .unwrap_or(obs_id)
                .to_string(),
            source_id: a_src.to_string(),
            acquisition_ms: a_ms.unwrap_or(acq_ms),
            clock_domain: a_clk,
            wav_bytes: wav,
        });
    }
    if let Some(vb64) = v.get("vision_rgba_base64").and_then(|x| x.as_str()) {
        let rgba = base64_decode(vb64)?;
        let w = v.get("vision_width").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let h = v.get("vision_height").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let v_src = v
            .get("vision_source_id")
            .and_then(|x| x.as_str())
            .unwrap_or(source_id);
        let v_ms = v.get("vision_acquisition_ms").and_then(|x| x.as_i64());
        let v_clk = mod_clk(
            "vision",
            v.get("vision_clock_domain").and_then(|x| x.as_str()),
            v_ms,
            v_src,
        );
        batch.vision = Some(hbllm_hcir_cognition::RawVisionStimulus {
            obs_id: v
                .get("vision_obs_id")
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{obs_id}:v")),
            source_id: v_src.to_string(),
            acquisition_ms: v_ms.unwrap_or(acq_ms),
            clock_domain: v_clk,
            width: w,
            height: h,
            rgba,
        });
    }
    if let Some(s_val) = v.get("sensor") {
        if !s_val.is_null() {
            let s_src = s_val
                .get("sensor_id")
                .or_else(|| s_val.get("source_id"))
                .and_then(|x| x.as_str())
                .unwrap_or("sensor");
            let s_ms = s_val
                .get("timestamp_ms")
                .or_else(|| s_val.get("acquisition_ms"))
                .and_then(|x| x.as_i64());
            let s_clk = mod_clk(
                "sensor",
                s_val.get("clock_domain").and_then(|x| x.as_str()),
                s_ms,
                s_src,
            );
            batch.sensor = Some(parse_sensor_stimulus(
                s_val,
                &format!("{obs_id}:s"),
                &s_clk,
                acq_ms,
            )?);
        }
    }
    if let Some(arr_val) = v.get("sensors") {
        let arr = arr_val
            .as_array()
            .ok_or("sensors field must be a JSON array")?;
        for (i, item) in arr.iter().enumerate() {
            let s_src = item
                .get("sensor_id")
                .or_else(|| item.get("source_id"))
                .and_then(|x| x.as_str())
                .unwrap_or("sensor");
            let s_ms = item
                .get("timestamp_ms")
                .or_else(|| item.get("acquisition_ms"))
                .and_then(|x| x.as_i64());
            let s_clk = mod_clk(
                "sensor",
                item.get("clock_domain").and_then(|x| x.as_str()),
                s_ms,
                s_src,
            );
            batch.sensors.push(parse_sensor_stimulus(
                item,
                &format!("{obs_id}:s{i}"),
                &s_clk,
                acq_ms,
            )?);
        }
    }
    if let Some(txt) = v.get("text").and_then(|x| x.as_str()) {
        let t_src = v
            .get("text_source_id")
            .and_then(|x| x.as_str())
            .unwrap_or(source_id);
        let t_ms = v.get("text_acquisition_ms").and_then(|x| x.as_i64());
        let t_clk = mod_clk(
            "text",
            v.get("text_clock_domain").and_then(|x| x.as_str()),
            t_ms,
            t_src,
        );
        batch.text = Some(hbllm_hcir_cognition::RawTextStimulus {
            obs_id: v
                .get("text_obs_id")
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{obs_id}:t")),
            source_id: t_src.to_string(),
            acquisition_ms: t_ms.unwrap_or(acq_ms),
            clock_domain: t_clk,
            text: txt.to_string(),
            language_tag: v
                .get("language_tag")
                .and_then(|x| x.as_str())
                .unwrap_or("und")
                .to_string(),
            context_key: v
                .get("context_key")
                .and_then(|x| x.as_str())
                .map(str::to_string),
        });
    }
    Ok(batch)
}

fn is_auth_or_policy_err(msg: &str) -> bool {
    msg == "Denied"
        || msg.starts_with("policy_denied")
        || msg.starts_with("self-generated")
        || msg.starts_with("unauthorized")
        || msg.starts_with("forbidden")
}

// ── Minimal RFC 6455 WebSocket Text Frame Codec ─────────────────────────────

/// Encode a single unmasked server-to-client RFC 6455 text frame.
pub fn ws_encode_text_frame(payload: &str) -> Vec<u8> {
    let bytes = payload.as_bytes();
    let mut frame = Vec::with_capacity(bytes.len() + 10);
    frame.push(0x81); // FIN + text opcode
    if bytes.len() < 126 {
        frame.push(bytes.len() as u8);
    } else if bytes.len() <= u16::MAX as usize {
        frame.push(126);
        frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(bytes);
    frame
}

/// Decode a single RFC 6455 text frame (supports both masked client & unmasked server frames).
pub fn ws_decode_text_frame(buf: &[u8]) -> Result<String, &'static str> {
    if buf.len() < 2 {
        return Err("frame too short");
    }
    let opcode = buf[0] & 0x0F;
    if opcode != 0x01 {
        return Err("expected text frame opcode");
    }
    let masked = (buf[1] & 0x80) != 0;
    let len_code = buf[1] & 0x7F;
    let (len, mut offset) = match len_code {
        0..=125 => (len_code as usize, 2),
        126 => {
            if buf.len() < 4 {
                return Err("truncated 16-bit length");
            }
            (u16::from_be_bytes([buf[2], buf[3]]) as usize, 4)
        }
        _ => {
            if buf.len() < 10 {
                return Err("truncated 64-bit length");
            }
            let arr: [u8; 8] = buf[2..10].try_into().map_err(|_| "bad len")?;
            (u64::from_be_bytes(arr) as usize, 10)
        }
    };
    let mask = if masked {
        if buf.len() < offset + 4 {
            return Err("truncated mask key");
        }
        let m = [
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ];
        offset += 4;
        Some(m)
    } else {
        None
    };
    if buf.len() < offset + len {
        return Err("truncated payload");
    }
    let mut data = buf[offset..offset + len].to_vec();
    if let Some(m) = mask {
        for (i, b) in data.iter_mut().enumerate() {
            *b ^= m[i % 4];
        }
    }
    String::from_utf8(data).map_err(|_| "invalid utf-8 payload")
}

// ── Shared Node Server State ────────────────────────────────────────────────

/// Pluggable physical device transport callback registered by the host runtime.
pub type DeviceTransportFn = Arc<dyn Fn(&EffectIntent) -> TransportOutcome + Send + Sync>;

/// Optional deterministic test barrier hook invoked inside M1 commit locks (strictly `failpoints`).
#[cfg(feature = "failpoints")]
pub type PreCommitHookFn = Arc<dyn Fn() + Send + Sync>;

/// Per-partition serialization gate for HTTP handlers sharing one `Host` and snapshot files.
/// Prevents same-process worker threads from racing on `WorkspaceRuntime` handles (`DirtyLocalState`)
/// while preserving full parallelism across different `(tenant_id, workspace_id, principal_id)` keys.
struct PartitionLockTable {
    active: Mutex<BTreeSet<String>>,
    cv: Condvar,
}

impl PartitionLockTable {
    fn new() -> Self {
        Self {
            active: Mutex::new(BTreeSet::new()),
            cv: Condvar::new(),
        }
    }

    fn lock(self: &Arc<Self>, key: &SessionKey) -> PartitionLockGuard {
        let encoded = serde_json::to_vec(&(&key.tenant_id, &key.workspace_id, &key.principal_id))
            .unwrap_or_default();
        let lock_key = blake3::hash(&encoded).to_hex().to_string();
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while guard.contains(&lock_key) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.insert(lock_key.clone());
        PartitionLockGuard {
            table: Arc::clone(self),
            key: lock_key,
        }
    }
}

struct PartitionLockGuard {
    table: Arc<PartitionLockTable>,
    key: String,
}

impl Drop for PartitionLockGuard {
    fn drop(&mut self) {
        let mut guard = self.table.active.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.key);
        self.table.cv.notify_all();
    }
}

fn route_uses_partition_lock(path: &str) -> bool {
    !matches!(
        path,
        "/health"
            | "/v1/health"
            | "/ready"
            | "/metrics"
            | "/v1/native-manifest"
            | "/v1/models"
            | "/v1/experiments"
            | "/v1/plugins"
            | "/v1/admin/revoke"
            | "/v1/video/cancel"
            | "/v1/ws"
    )
}

/// Per-partition stateful SNN media perception gate (`VisualPerceptionEnsemble` +
/// `AudioPerceptionEnsemble` + signal extractors). Strictly scoped per
/// `(tenant_id, workspace_id, principal_id)` and bounded in memory.
struct PartitionMediaGate {
    visual_extractor: VisualSignalExtractor,
    visual_ensemble: VisualPerceptionEnsemble,
    audio_ensemble: AudioPerceptionEnsemble,
    prev_audio_spectrum: Option<Vec<f32>>,
    hydrated: bool,
    telemetry: crate::state_persist::SnnMediaGateTelemetry,
}

impl Default for PartitionMediaGate {
    fn default() -> Self {
        Self {
            visual_extractor: VisualSignalExtractor::new(4),
            visual_ensemble: VisualPerceptionEnsemble::new(),
            audio_ensemble: AudioPerceptionEnsemble::new(),
            prev_audio_spectrum: None,
            hydrated: false,
            telemetry: crate::state_persist::SnnMediaGateTelemetry::default(),
        }
    }
}

impl PartitionMediaGate {
    fn hydrate_if_needed(&mut self, saved: &crate::state_persist::SnnMediaGateTelemetry) {
        if !self.hydrated {
            self.telemetry = saved.clone();
            self.hydrated = true;
        }
    }

    fn gate_vision(&mut self, width: u32, height: u32, rgba: &[u8]) -> PerceptionGateDecision {
        let gray = rgba_to_gray_u8(rgba);
        let sig = self
            .visual_extractor
            .extract_gray(width as usize, height as usize, &gray);
        let dec = self.visual_ensemble.step(
            &sig,
            Some((self.telemetry.visual_frames_gated + 1) as usize),
        );
        self.telemetry.visual_frames_gated += 1;
        if dec.should_process {
            self.telemetry.visual_frames_fired += 1;
            self.telemetry.last_visual_event = Some(format!("{:?}", dec.event_type));
            self.telemetry.last_visual_urgency = dec.urgency;
            if matches!(dec.processing_level, PerceptionProcessingLevel::Urgent) {
                self.telemetry.urgent_events += 1;
            }
        }
        dec
    }

    fn gate_audio_wav(&mut self, wav_bytes: &[u8]) -> PerceptionGateDecision {
        let (sr, samples) = decode_wav_pcm16_f32(wav_bytes);
        let (sig, spec) = extract_audio_signals(&samples, sr, self.prev_audio_spectrum.as_deref());
        if !spec.is_empty() {
            self.prev_audio_spectrum = Some(spec);
        }
        let dec = self.audio_ensemble.step(
            &sig,
            0.05,
            Some((self.telemetry.audio_chunks_gated + 1) as usize),
        );
        self.telemetry.audio_chunks_gated += 1;
        if dec.should_process {
            self.telemetry.audio_chunks_fired += 1;
            self.telemetry.last_audio_event = Some(format!("{:?}", dec.event_type));
            self.telemetry.last_audio_urgency = dec.urgency;
            if matches!(dec.processing_level, PerceptionProcessingLevel::Urgent) {
                self.telemetry.urgent_events += 1;
            }
        }
        dec
    }
}

fn gate_decision_json(dec: &PerceptionGateDecision) -> serde_json::Value {
    serde_json::json!({
        "should_process": dec.should_process,
        "processing_level": format!("{:?}", dec.processing_level),
        "event_type": format!("{:?}", dec.event_type),
        "urgency": dec.urgency,
        "novelty": dec.novelty,
        "channels_fired": dec.channels_fired,
    })
}

fn rgba_to_gray_u8(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|px| {
            ((u32::from(px[0]) * 77 + u32::from(px[1]) * 150 + u32::from(px[2]) * 29) >> 8) as u8
        })
        .collect()
}

fn decode_wav_pcm16_f32(wav: &[u8]) -> (usize, Vec<f32>) {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return (16_000, Vec::new());
    }
    let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]) as usize;
    let mut offset = 12usize;
    while offset + 8 <= wav.len() {
        let id = &wav[offset..offset + 4];
        let size = u32::from_le_bytes([
            wav[offset + 4],
            wav[offset + 5],
            wav[offset + 6],
            wav[offset + 7],
        ]) as usize;
        offset += 8;
        if id == b"data" {
            let end = offset.saturating_add(size).min(wav.len());
            let samples = wav[offset..end]
                .as_chunks::<2>()
                .0
                .iter()
                .take(4096)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect();
            return (sr.max(1), samples);
        }
        offset = offset.saturating_add(size + (size & 1));
    }
    (sr.max(1), Vec::new())
}

fn partition_media_key(key: &SessionKey) -> String {
    let encoded = serde_json::to_vec(&(&key.tenant_id, &key.workspace_id, &key.principal_id))
        .unwrap_or_default();
    blake3::hash(&encoded).to_hex().to_string()
}

pub struct NodeServerState {
    pub auth: Arc<Mutex<AuthService>>,
    pub docs: Mutex<AtomicDocumentStore>,
    pub host: Host,
    pub runtime: Mutex<Option<WorkspaceRuntime>>,
    synced_revocations: Mutex<BTreeMap<SessionKey, u64>>,
    pub requests_served: AtomicU64,
    pub data_dir: std::path::PathBuf,
    pub capabilities: Arc<NativeCapabilityRegistry>,
    pub event_bus: Mutex<EventBus>,
    pub federation: Mutex<FederationNode>,
    pub plugins: Mutex<PluginHost>,
    pub admin_directory: Mutex<AdminDirectory>,
    pub device_owner: Arc<DeviceDispatchOwner>,
    pub device_transport: Mutex<Option<DeviceTransportFn>>,
    pub supported_policy_versions: BTreeSet<String>,
    pub active_policy_version: String,
    pub policy_allows_turns: bool,
    pub supported_schemas: BTreeSet<String>,
    #[cfg(feature = "failpoints")]
    pub pre_commit_hook: Arc<Mutex<Option<PreCommitHookFn>>>,
    pub video_cancel_flags: Arc<Mutex<BTreeMap<String, Arc<std::sync::atomic::AtomicBool>>>>,
    pub video_jobs: Arc<Mutex<BTreeMap<String, serde_json::Value>>>,
    pub inflight_proposals: AtomicUsize,
    pub max_inflight_proposals: usize,
    pub proposal_idem_cache: Mutex<crate::cognition_api::ProposalIdemCache>,
    pub language_pack: Option<Arc<crate::language_pack::LanguagePackStore>>,
    pub language_profiles: &'static BTreeMap<String, hbllm_hcir_codec::LanguageProfileDoc>,
    pub peer_breakers: Mutex<BTreeMap<String, crate::network_core::CircuitBreaker>>,
    pub network_registry: Mutex<crate::network_core::NetworkCapabilityRegistry>,
    pub outbound_http_policy: crate::network_core::OutboundHttpPolicy,
    partition_locks: Arc<PartitionLockTable>,
    snn_media_gates: Mutex<BTreeMap<String, PartitionMediaGate>>,
    seq_counter: AtomicU64,
}

impl NodeServerState {
    /// Fail-closed constructor: returns `Err` if `auth_state.json`, `admin_directory.json`,
    /// or `effects.ledger.json` is unreadable or corrupted (never drops revocations silently).
    pub fn try_new(
        mut auth: AuthService,
        docs: AtomicDocumentStore,
        data_dir: std::path::PathBuf,
    ) -> Result<Self, String> {
        std::fs::create_dir_all(&data_dir).map_err(|e| format!("create data_dir: {e}"))?;
        let auth_path = data_dir.join("auth_state.json");
        auth.load_and_merge_state(&auth_path)?;
        let dir_path = data_dir.join("admin_directory.json");
        let admin_dir = read_json_optional::<AdminDirectory>(&dir_path)?.unwrap_or_default();

        let host = Host::new();
        let mut synced_revocations = BTreeMap::new();
        for p in auth.revoked_principals_list() {
            let ep = auth.principal_epoch(&p);
            let _ = host.revoke(&p.tenant_id, &p.workspace_id, &p.principal_id);
            synced_revocations.insert(p, ep);
        }
        let ledger_path = data_dir.join("effects.ledger.json");
        let device_owner = Arc::new(DeviceDispatchOwner::open(&ledger_path)?);
        let plugins_host = PluginHost::open_or_create(
            data_dir.join("plugins_state.json"),
            SemVer {
                major: 1,
                minor: 0,
                patch: 0,
            },
        )?;
        let language_pack = crate::language_pack::LanguagePackStore::from_env()?.map(Arc::new);
        Ok(Self {
            auth: Arc::new(Mutex::new(auth)),
            docs: Mutex::new(docs),
            host,
            runtime: Mutex::new(None),
            synced_revocations: Mutex::new(synced_revocations),
            requests_served: AtomicU64::new(0),
            data_dir,
            capabilities: Arc::new(NativeCapabilityRegistry::with_all_84()),
            event_bus: Mutex::new(EventBus::new(64)),
            federation: Mutex::new(FederationNode::new("node-local", 64)),
            plugins: Mutex::new(plugins_host),
            admin_directory: Mutex::new(admin_dir),
            device_owner,
            device_transport: Mutex::new(None),
            supported_policy_versions: BTreeSet::from(["node-v1".to_string(), "p1".to_string()]),
            active_policy_version: "node-v1".to_string(),
            policy_allows_turns: true,
            supported_schemas: BTreeSet::from([
                "hcir-schema/1.0".to_string(),
                "hcir.mind.v2".to_string(),
                "node-v1".to_string(),
                "k1".to_string(),
            ]),
            #[cfg(feature = "failpoints")]
            pre_commit_hook: Arc::new(Mutex::new(None)),
            video_cancel_flags: Arc::new(Mutex::new(BTreeMap::new())),
            video_jobs: Arc::new(Mutex::new(BTreeMap::new())),
            inflight_proposals: AtomicUsize::new(0),
            max_inflight_proposals: std::env::var("HBLLM_MAX_INFLIGHT_PROPOSALS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|n| n.max(1))
                .unwrap_or(16),
            proposal_idem_cache: Mutex::new(crate::cognition_api::ProposalIdemCache::default()),
            language_pack,
            language_profiles: hbllm_hcir_codec::LanguageProfileDoc::builtin_profiles(),
            peer_breakers: Mutex::new(BTreeMap::new()),
            network_registry: Mutex::new(crate::network_core::NetworkCapabilityRegistry::new(60.0)),
            outbound_http_policy: crate::network_core::OutboundHttpPolicy::default(),
            partition_locks: Arc::new(PartitionLockTable::new()),
            snn_media_gates: Mutex::new(BTreeMap::new()),
            seq_counter: AtomicU64::new(1),
        })
    }

    /// Gate an outbound peer call through the per-peer [`crate::network_core::CircuitBreaker`].
    /// Returns `Some(generation)` when admitted, `None` when the circuit is open or saturated.
    pub fn allow_peer_request(&self, peer_id: &str, now_sec: f64) -> Option<u64> {
        let mut map = self.peer_breakers.lock().unwrap_or_else(|e| e.into_inner());
        let breaker = map.entry(peer_id.to_string()).or_insert_with(|| {
            crate::network_core::CircuitBreaker::new(peer_id, 3, 5.0, 60.0, 1)
                .expect("valid default circuit breaker parameters")
        });
        breaker.allow_request(now_sec)
    }

    /// Record the outcome of an outbound peer call against its generation-fenced circuit breaker.
    pub fn record_peer_outcome(&self, peer_id: &str, gen: u64, ok: bool, now_sec: f64) {
        let mut map = self.peer_breakers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(breaker) = map.get_mut(peer_id) {
            if ok {
                breaker.record_success(gen);
            } else {
                breaker.record_failure(gen, now_sec);
            }
        }
    }

    /// Authorize an outbound URL against the fail-closed [`crate::network_core::OutboundHttpPolicy`].
    pub fn authorize_outbound_url(&self, raw_url: &str) -> Result<String, &'static str> {
        self.outbound_http_policy.authorize_url(raw_url)
    }

    /// Available SSRF authorization gate returning an IP-pinned outbound target (multi-answer DNS
    /// fail-closed). Not yet wired to a live production HTTP/TLS client transport; callers must dial
    /// `SocketAddr::new(target.pinned_ip, target.port)` without performing a second DNS lookup and
    /// preserve `target.host` for TLS SNI / certificate verification and the HTTP `Host` header.
    pub fn authorize_outbound_connect(
        &self,
        raw_url: &str,
        resolver: crate::network_core::DnsResolverFn<'_>,
    ) -> Result<crate::network_core::AuthorizedConnectTarget, &'static str> {
        self.outbound_http_policy
            .resolve_and_authorize_connect(raw_url, resolver)
    }

    pub fn new(auth: AuthService, docs: AtomicDocumentStore, data_dir: std::path::PathBuf) -> Self {
        Self::try_new(auth, docs, data_dir)
            .unwrap_or_else(|e| panic!("NodeServerState init failed closed: {e}"))
    }

    /// Reload and merge persisted revocations/epochs monotonically from `auth_state.json`
    /// and propagate any newly discovered revocations immediately to the single authoritative
    /// `self.host` so existing `WorkspaceHandle`s, SSE streams, and WS frames are fenced (`B1`).
    pub fn sync_auth_and_host(&self) -> Result<(), String> {
        let auth_path = self.data_dir.join("auth_state.json");
        let revoked_list = {
            let mut auth = self.auth.lock().unwrap_or_else(|e| e.into_inner());
            auth.load_and_merge_state(&auth_path)?;
            auth.revoked_principals_list()
                .into_iter()
                .map(|p| {
                    let ep = auth.principal_epoch(&p);
                    (p, ep)
                })
                .collect::<Vec<_>>()
        };
        let mut synced = self
            .synced_revocations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (p, ep) in revoked_list {
            let prev = synced.get(&p).copied().unwrap_or(0);
            if ep > prev || !synced.contains_key(&p) {
                self.host
                    .revoke(&p.tenant_id, &p.workspace_id, &p.principal_id)
                    .map_err(|e| format!("host revoke sync failed: {e:?}"))?;
                synced.insert(p, ep);
            }
        }
        Ok(())
    }

    /// Verify a bearer token against live merged auth state and return a sealed [`VerifiedGrant`].
    pub fn verify_bearer_grant(
        &self,
        token: &str,
        now_ms: u64,
    ) -> Result<VerifiedGrant, AuthError> {
        if self.sync_auth_and_host().is_err() {
            return Err(AuthError::Forbidden);
        }
        self.auth
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .verify_bearer_grant(token, now_ms)
    }

    /// Revalidate a previously issued [`VerifiedGrant`] against live merged disk auth state.
    pub fn verify_grant_live(&self, grant: &VerifiedGrant, now_ms: u64) -> Result<(), AuthError> {
        if self.sync_auth_and_host().is_err() {
            return Err(AuthError::Forbidden);
        }
        self.auth
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .check_grant_live(grant, now_ms)
    }

    /// Explicit local/offline grant issuance bound to this server's `AuthService` instance
    /// and monotonic principal epoch. Never bypasses revocations.
    pub fn issue_local_grant(
        &self,
        key: SessionKey,
        scopes: BTreeSet<String>,
        is_admin: bool,
        ttl_ms: u64,
    ) -> Result<VerifiedGrant, String> {
        self.sync_auth_and_host()?;
        self.auth
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .issue_trusted_local_grant(key, scopes, is_admin, ttl_ms, now_ms())
            .map_err(|e| format!("{e:?}"))
    }

    /// Immediately revoke a principal in `auth`, persist `auth_state.json` fail-closed,
    /// and advance `GrantEpoch` on the single authoritative `self.host` (`B1`).
    pub fn revoke_principal_now(&self, target: SessionKey) -> Result<(), String> {
        let ep = {
            let mut auth = self.auth.lock().unwrap_or_else(|e| e.into_inner());
            auth.revoke_principal(target.clone());
            auth.save_state_to_file(&self.data_dir.join("auth_state.json"))?;
            auth.principal_epoch(&target)
        };
        self.host
            .revoke(
                &target.tenant_id,
                &target.workspace_id,
                &target.principal_id,
            )
            .map_err(|e| format!("{e:?}"))?;
        self.synced_revocations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(target, ep);
        Ok(())
    }

    /// Single trusted ingress boundary: binds a live, verified [`VerifiedGrant`] into a
    /// sealed [`ScopedWorkspacePort`] on the SINGLE authoritative `self.host` (zero `Host::new()`
    /// self-granting, zero `tenant_id` args on downstream methods; `B1`).
    pub fn open_workspace_for_grant(
        &self,
        grant: &VerifiedGrant,
    ) -> Result<ScopedWorkspacePort, String> {
        self.verify_grant_live(grant, now_ms())
            .map_err(|e| format!("unauthorized: {e:?}"))?;
        let key = grant.key();
        if !self
            .host
            .has_active_grant(&key.tenant_id, &key.workspace_id, &key.principal_id)
        {
            self.host
                .set_access(&key.tenant_id, &key.workspace_id, &key.principal_id, true)
                .map_err(|e| format!("{e:?}"))?;
        }
        let ws_tmp = self
            .host
            .open(&key.tenant_id, &key.workspace_id, &key.principal_id)
            .map_err(|e| format!("{e:?}"))?;
        let partition: Partition = ws_tmp.partition().clone();
        drop(ws_tmp);
        let snap = partition_snapshot_path(&self.data_dir, &partition);
        let (rt, _) = WorkspaceRuntime::open_or_attach(
            self.host.clone(),
            &key.tenant_id,
            &key.workspace_id,
            &key.principal_id,
            &snap,
            vec![],
            &BTreeSet::new(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let newly_registered = {
            let mut dir = self
                .admin_directory
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if dir.partitions.insert(key.clone()) {
                Some(dir.clone())
            } else {
                None
            }
        };
        if let Some(dir_snap) = newly_registered {
            write_json_atomic(&self.data_dir.join("admin_directory.json"), &dir_snap)?;
        }
        Ok(ScopedWorkspacePort::new(
            grant.clone(),
            rt,
            self.commit_auth_verifier(),
        ))
    }

    /// Build a non-optional live-authority verifier closure capturing `auth`,
    /// `auth_state.json`, `pre_commit_hook`, and `policy_allows_turns` without
    /// re-entering `self.host.revoke(...)` under `partition_tx_lock` (`A4`).
    pub(crate) fn commit_auth_verifier(&self) -> crate::state_persist::CommitAuthVerifier {
        let auth = self.auth.clone();
        #[cfg(feature = "failpoints")]
        let hook = self.pre_commit_hook.clone();
        let auth_path = self.data_dir.join("auth_state.json");
        let policy_allows = self.policy_allows_turns;
        Arc::new(move |grant: &VerifiedGrant, perm: OperationPermission| {
            #[cfg(feature = "failpoints")]
            {
                let h = hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some(f) = h {
                    f();
                }
            }
            if !policy_allows {
                return Err(hbllm_hcir_kernel::KernelError::Denied);
            }
            require_permission(grant, perm).map_err(|_| hbllm_hcir_kernel::KernelError::Denied)?;
            let mut guard = auth.lock().unwrap_or_else(|e| e.into_inner());
            if guard.load_and_merge_state(&auth_path).is_err() {
                return Err(hbllm_hcir_kernel::KernelError::Denied);
            }
            guard
                .check_grant_live(grant, now_ms())
                .map_err(|_| hbllm_hcir_kernel::KernelError::Denied)
        })
    }

    /// Read-only admin audit helper inspecting a target partition's persisted operational
    /// state WITHOUT granting or mutating access for that principal on `self.host`.
    pub fn read_operational_for_admin_audit(
        &self,
        admin_grant: &VerifiedGrant,
        target: &SessionKey,
    ) -> Result<crate::state_persist::WorkspaceOperationalState, String> {
        self.verify_grant_live(admin_grant, now_ms())
            .map_err(|e| format!("unauthorized: {e:?}"))?;
        if !admin_grant.is_admin() {
            return Err("admin role required".to_string());
        }
        let ro_host = Host::new();
        ro_host
            .set_access(
                &target.tenant_id,
                &target.workspace_id,
                &target.principal_id,
                true,
            )
            .map_err(|e| format!("{e:?}"))?;
        let ws = ro_host
            .open(
                &target.tenant_id,
                &target.workspace_id,
                &target.principal_id,
            )
            .map_err(|e| format!("{e:?}"))?;
        let snap = partition_snapshot_path(&self.data_dir, ws.partition());
        if !snap.exists() {
            return Ok(crate::state_persist::WorkspaceOperationalState::default());
        }
        let (rt, _) = WorkspaceRuntime::open_or_init(
            ro_host,
            &target.tenant_id,
            &target.workspace_id,
            &target.principal_id,
            &snap,
            vec![],
            &BTreeSet::new(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let exts = rt.optional_extensions().map_err(|e| format!("{e:?}"))?;
        let Some(raw) = exts.get(crate::state_persist::WORKSPACE_STATE_EXT_KEY) else {
            return Ok(crate::state_persist::WorkspaceOperationalState::default());
        };
        serde_json::from_str(raw)
            .map_err(|e| format!("corrupt workspace operational state extension: {e}"))
    }

    /// Atomically persist auth revocations & session metadata to `<data_dir>/auth_state.json`.
    pub fn persist_auth(&self) -> Result<(), String> {
        self.auth
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .save_state_to_file(&self.data_dir.join("auth_state.json"))
    }

    /// Register a real external device transport for `POST /v1/devices/{device_id}/action`.
    /// When unset (`None`), non-simulated device actions fail closed with HTTP `503`.
    pub fn set_device_transport(&self, transport: Option<DeviceTransportFn>) {
        *self
            .device_transport
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = transport;
    }

    /// Revalidate live grant, epoch, permission, and policy inside an M1 commit lock
    /// without re-entering `self.host.revoke(...)` (strict lock ordering; `Phase 5 #37`).
    pub(crate) fn check_in_tx_learning_guard(
        &self,
        grant: &VerifiedGrant,
        perm: OperationPermission,
    ) -> Result<(), hbllm_hcir_kernel::KernelError> {
        #[cfg(feature = "failpoints")]
        {
            let hook = self
                .pre_commit_hook
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(h) = hook {
                h();
            }
        }
        if !self.policy_allows_turns {
            return Err(hbllm_hcir_kernel::KernelError::Denied);
        }
        require_permission(grant, perm).map_err(|_| hbllm_hcir_kernel::KernelError::Denied)?;
        let auth_path = self.data_dir.join("auth_state.json");
        let mut auth = self.auth.lock().unwrap_or_else(|e| e.into_inner());
        if auth.load_and_merge_state(&auth_path).is_err() {
            return Err(hbllm_hcir_kernel::KernelError::Denied);
        }
        auth.check_grant_live(grant, now_ms())
            .map_err(|_| hbllm_hcir_kernel::KernelError::Denied)
    }

    fn next_seq(&self) -> u64 {
        self.seq_counter.fetch_add(1, Ordering::Relaxed)
    }

    // ── 8 Internal Service Entrypoints (`entrypoint_matrix.tsv`) ───────────

    /// 1. `SVC:CognitiveSystemRegistry.process_dialogue`
    pub fn process_dialogue(
        &self,
        grant: &VerifiedGrant,
        req: &IntegratedRequest,
    ) -> Result<hbllm_hcir_cognition::IntegratedReceipt, String> {
        require_permission(grant, OperationPermission::TurnExecute)?;
        if req.text_query.len() > 64 * 1024 || req.snn_stimulus.len() > 4096 {
            return Err("invalid input: request exceeds size limits".to_string());
        }
        // R03: a read-only grant (kb.read only) cannot trigger domain/memory/device side effects.
        if req.memory_update.is_some() || req.cortical_input.is_some() || req.vision_input.is_some()
        {
            require_permission(grant, OperationPermission::GraphWrite)?;
        }
        if req.requested_actuator.is_some() {
            require_permission(grant, OperationPermission::DeviceActuate)?;
        }
        let policy_ver = if req.policy_version.is_empty() {
            self.active_policy_version.as_str()
        } else {
            req.policy_version.as_str()
        };
        let policy_version_ok = self.supported_policy_versions.contains(policy_ver);
        let schema_ok = req.knowledge_version.is_empty()
            || self.supported_schemas.contains(&req.knowledge_version);
        if !policy_version_ok || !schema_ok || !self.policy_allows_turns {
            return Err(format!(
                "denied by policy/schema gate: policy_ok={policy_version_ok} schema_ok={schema_ok} turns_allowed={}",
                self.policy_allows_turns
            ));
        }

        let mut port = self.open_workspace_for_grant(grant)?;
        let now = now_ms();
        let revoked_now = self.verify_grant_live(grant, now).is_err();
        if revoked_now || now > grant.expires_at_ms() {
            return Err("unauthorized: grant revoked or expired".to_string());
        }
        let env = hbllm_hcir_cognition::TrustedVerificationEnv {
            principal: Some(grant.key().principal_id.clone()),
            granted_scopes: grant.scopes().clone(),
            authority_epoch: grant.epoch(),
            grant_expired: false,
            grant_revoked: false,
            now_ms: now,
            deadline_ms: grant.expires_at_ms(),
            policy_version: policy_ver.to_string(),
            policy_allows: self.policy_allows_turns && policy_version_ok,
            schema_version_supported: schema_ok,
            ..hbllm_hcir_cognition::TrustedVerificationEnv::default()
        };
        let guard = || -> Result<(), hbllm_hcir_kernel::KernelError> {
            #[cfg(feature = "failpoints")]
            {
                let hook = self
                    .pre_commit_hook
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(h) = hook {
                    h();
                }
            }
            // Check persisted auth state WITHOUT re-entering `self.host.revoke(...)`,
            // because the caller already holds `partition_tx_lock` (strict lock ordering).
            let auth_path = self.data_dir.join("auth_state.json");
            let mut auth = self.auth.lock().unwrap_or_else(|e| e.into_inner());
            if auth.load_and_merge_state(&auth_path).is_err() {
                return Err(hbllm_hcir_kernel::KernelError::Denied);
            }
            auth.check_grant_live(grant, now_ms())
                .map_err(|_| hbllm_hcir_kernel::KernelError::Denied)
        };
        let result = IntegratedRuntime::new()
            .execute_durable_turn_with_commit_guard(
                port.runtime_mut(),
                req,
                &BTreeSet::new(),
                &env,
                None,
                None,
                None,
                Some(&guard),
            )
            .map_err(|e| format!("{e:?}"));
        // Propagate any newly discovered revocations to `self.host` after `partition_tx_lock` drops.
        let _ = self.sync_auth_and_host();
        result
    }

    /// 2. `SVC:CognitiveSystemRegistry.execute_capability`
    ///
    /// Derives partition scope, live authority snapshot, and granted scopes strictly
    /// from the verified [`VerifiedGrant`] via [`crate::capability_port::NodeScopedCapabilityPort`]
    /// (`W01`, zero hardcoded `VerificationContext` constants, zero process-local fallback maps).
    pub fn execute_capability(
        &self,
        grant: &VerifiedGrant,
        capability_id: &str,
        branch: BranchMode,
        mode: CognitiveMode,
        args: &serde_json::Value,
    ) -> CapabilityOutcome {
        let now = now_ms();
        if let Err(e) = self.verify_grant_live(grant, now) {
            return CapabilityOutcome {
                capability_id: capability_id.to_string(),
                status: CognitiveStatus::Denied,
                class: None,
                failed_stage: Some(hbllm_hcir_vm::VerificationStageKind::ScopeVerifier),
                effects_committed: 0,
                payload: serde_json::json!({"error": format!("unauthorized: {e:?}")}),
                detail: Some(format!("grant validation failed: {e:?}")),
            };
        }
        let transport_opt = self
            .device_transport
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // R1: When concurrent writers share this Host + snapshot file, a losing handle hits
        // `DirtyLocalState` strictly BEFORE committing because the winning thread already
        // advanced `Host::live_rev` past the loser's `last_disk_revision`. Re-opening the
        // workspace handle picks up the fresh committed state so idempotency checks return
        // the clean `Ok` duplicate replay (never retrying external actions!).
        let mut last_outcome = None;
        for attempt in 0..8 {
            let mut ws_port = match self.open_workspace_for_grant(grant) {
                Ok(p) => p,
                Err(e) => {
                    return CapabilityOutcome {
                        capability_id: capability_id.to_string(),
                        status: CognitiveStatus::Denied,
                        class: None,
                        failed_stage: Some(hbllm_hcir_vm::VerificationStageKind::ScopeVerifier),
                        effects_committed: 0,
                        payload: serde_json::json!({"error": e}),
                        detail: Some(format!("workspace open failed: {e}")),
                    };
                }
            };
            let mut cap_port = crate::capability_port::NodeScopedCapabilityPort::new(
                &mut ws_port,
                now,
                self.policy_allows_turns,
                branch == BranchMode::Simulation,
            )
            .with_device_dispatch(Arc::clone(&self.device_owner), transport_opt.clone());
            let out =
                self.capabilities
                    .dispatch_scoped(capability_id, branch, mode, &mut cap_port, args);
            let retryable_stale_handle = attempt < 7
                && out.status == CognitiveStatus::Failed
                && out.effects_committed == 0
                && !matches!(
                    out.class,
                    Some(hbllm_hcir_vm::CapabilityClass::ExternalAction)
                )
                && out
                    .detail
                    .as_deref()
                    .is_some_and(|d| d.contains("DirtyLocalState"));
            if !retryable_stale_handle {
                return out;
            }
            last_outcome = Some(out);
            std::thread::yield_now();
        }
        last_outcome.expect("retry loop executes at least once")
    }

    /// Single trusted reward consumer (`S4`): derives reward amount, policy version,
    /// and evidence digest strictly from the verified persisted `EffectRecord` created
    /// at issuance time. Raw caller-supplied reward deltas are forbidden (private only).
    ///
    /// Note: a durable dispatch request (`Sent`) is distinct from a confirmed physical
    /// effect (`Verified`); only `Verified` operations with persisted issuance decisions
    /// yield positive reward.
    pub fn consume_verified_reward(
        &self,
        grant: &VerifiedGrant,
        operation_id: &str,
    ) -> Result<(bool, f64), String> {
        require_permission(grant, OperationPermission::LearningWrite)?;
        let Some(rec) = self.device_owner.record(operation_id) else {
            return Err(format!("unknown operation_id {operation_id:?}"));
        };
        if rec.state != hbllm_hcir_vm::EffectLifecycleState::Verified {
            return Err(format!(
                "reward denied: operation {operation_id:?} in state {:?} is not Verified",
                rec.state
            ));
        }
        if !rec.reward_emitted {
            return Err("reward has not been issued for this verified operation".into());
        }
        let policy_version = rec
            .reward_policy_version
            .clone()
            .unwrap_or_else(|| hbllm_hcir_vm::REWARD_POLICY_VERSION_V1.to_string());
        let reward_milli = rec
            .reward_decision_milli
            .unwrap_or(hbllm_hcir_vm::VERIFIED_SUCCESS_REWARD_MILLI);
        let reward_delta = reward_milli as f64 / 1000.0;
        let part_key = self
            .open_workspace_for_grant(grant)?
            .workspace()
            .partition()
            .canonical_id();
        let evidence_digest = rec.reward_evidence_digest.clone().unwrap_or_else(|| {
            blake3::hash(
                format!(
                    "{policy_version}|{part_key}|{operation_id}|{}|{}",
                    rec.payload_digest,
                    rec.evidence_id.as_deref().unwrap_or("")
                )
                .as_bytes(),
            )
            .to_hex()
            .to_string()
        });
        self.apply_derived_reward_private(
            grant,
            operation_id,
            &rec,
            &policy_version,
            reward_delta,
            &evidence_digest,
        )
    }

    fn apply_derived_reward_private(
        &self,
        grant: &VerifiedGrant,
        operation_id: &str,
        rec: &hbllm_hcir_vm::EffectRecord,
        policy_version: &str,
        reward_delta: f64,
        evidence_digest: &str,
    ) -> Result<(bool, f64), String> {
        require_permission(grant, OperationPermission::LearningWrite)?;
        if !reward_delta.is_finite() || reward_delta.abs() > 10.0 {
            return Err("derived reward_delta out of bounds [-10.0, 10.0]".into());
        }
        let mut attempt = 0u8;
        let (applied, total, part_key) = loop {
            attempt += 1;
            let mut port = self.open_workspace_for_grant(grant)?;
            let part_key = port.workspace().partition().canonical_id();
            if rec.partition_key != part_key {
                return Err("cross-partition reward consumption denied".into());
            }
            let op_key = rec
                .reward_op_key
                .clone()
                .unwrap_or_else(|| format!("{part_key}:{operation_id}"));
            let ev_owned = evidence_digest.to_string();
            let pv_owned = policy_version.to_string();
            let mut_res = port.mutate_operational_or_noop(move |ops| {
                if let Some(prev_pv) = ops.applied_reward_policy_versions.get(&op_key) {
                    if prev_pv != &pv_owned {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                            "conflict: reward policy_version changed for applied operation"
                                .to_string(),
                        )));
                    }
                }
                if let Some((prev_delta, prev_ev)) = ops.applied_reward_evidence.get(&op_key) {
                    if (prev_delta - reward_delta).abs() > 1e-12 || prev_ev != &ev_owned {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                            "conflict: reward retry with inconsistent amount or evidence"
                                .to_string(),
                        )));
                    }
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                        false,
                        ops.cumulative_verified_reward,
                    ))));
                }
                if ops.applied_reward_ops.contains(&op_key) {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok((
                        false,
                        ops.cumulative_verified_reward,
                    ))));
                }
                let next_total = ops.cumulative_verified_reward + reward_delta;
                if !next_total.is_finite() {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                        "reward aggregate overflow".to_string(),
                    )));
                }
                ops.reward_policy_version = pv_owned.clone();
                ops.applied_reward_ops.insert(op_key.clone());
                ops.applied_reward_evidence
                    .insert(op_key.clone(), (reward_delta, ev_owned));
                ops.applied_reward_policy_versions.insert(op_key, pv_owned);
                ops.cumulative_verified_reward = next_total;
                Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok((
                    true,
                    ops.cumulative_verified_reward,
                ))))
            });
            match mut_res {
                Ok(Ok((applied, total))) => break (applied, total, part_key),
                Ok(Err(e)) => return Err(e),
                Err(e)
                    if attempt < 4
                        && (e.contains("DirtyLocalState") || e.contains("StaleRevision")) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        self.device_owner
            .acknowledge_reward(&part_key, operation_id)?;
        Ok((applied, total))
    }

    /// 3. `BG:ServingTaskScheduler`
    pub fn schedule_task(
        &self,
        grant: &VerifiedGrant,
        job_id: &str,
        payload: serde_json::Value,
    ) -> Result<(), String> {
        require_permission(grant, OperationPermission::GraphWrite)?;
        let key = grant.key();
        let mut port = self.open_workspace_for_grant(grant)?;
        let job = ScheduledJob {
            job_id: format!("{}:{}:{}", key.tenant_id, key.workspace_id, job_id),
            tenant_id: key.tenant_id.clone(),
            principal_id: key.principal_id.clone(),
            due_ms: now_ms(),
            max_retries: 3,
            attempts: 0,
            payload,
            cancelled: false,
            completed: false,
        };
        port.mutate_operational(|ops| ops.scheduler.enqueue(job))
    }

    /// 4. `BG:ProactiveEngine`
    pub fn try_emit_proactive_event(
        &self,
        grant: &VerifiedGrant,
        topic: &str,
        payload: serde_json::Value,
    ) -> Result<usize, String> {
        require_permission(grant, OperationPermission::GraphWrite)?;
        let key = grant.key();
        let seq = self.next_seq();
        let mut port = self.open_workspace_for_grant(grant)?;
        let alert = serde_json::json!({"seq": seq, "topic": topic, "payload": payload});
        port.mutate_operational(|ops| {
            ops.proactive_alerts.push(alert);
            Ok(())
        })?;
        let ev = BusEvent {
            event_id: format!("ev-{seq}"),
            topic: topic.to_string(),
            tenant_id: key.tenant_id.clone(),
            principal_id: key.principal_id.clone(),
            payload,
            sequence: seq,
        };
        Ok(self
            .event_bus
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .publish(ev))
    }

    pub fn emit_proactive_event(
        &self,
        grant: &VerifiedGrant,
        topic: &str,
        payload: serde_json::Value,
    ) -> usize {
        self.try_emit_proactive_event(grant, topic, payload)
            .unwrap_or_else(|e| panic!("emit_proactive_event failed closed: {e}"))
    }

    /// 5. `NET:MultiAgentCoordinator`
    pub fn coordinate_agents(
        &self,
        grant: &VerifiedGrant,
        message: serde_json::Value,
    ) -> Result<usize, String> {
        let mut port = self.open_workspace_for_grant(grant)?;
        port.mutate_operational(|ops| {
            ops.mailboxes.push(message);
            Ok(ops.mailboxes.len())
        })
    }

    /// 6. `DEV:DeviceBridge`
    pub fn dispatch_device_event(
        &self,
        grant: &VerifiedGrant,
        device_id: &str,
        state_patch: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        if device_id.trim().is_empty() {
            return Err("device_id must be non-empty".to_string());
        }
        let mut port = self.open_workspace_for_grant(grant)?;
        port.mutate_operational(|ops| {
            ops.devices
                .insert(device_id.to_string(), state_patch.clone());
            Ok(())
        })?;
        Ok(serde_json::json!({
            "device_id": device_id,
            "workspace": grant.key().workspace_id,
            "state": state_patch,
        }))
    }

    /// 7. `RT:ExecutiveRuntime.sleep_consolidate`
    ///
    /// Drives the real durable [`hbllm_hcir_vm::ExecutiveRuntime`] batch lifecycle
    /// (`begin_run -> record_batch -> finalize_run`) plus [`hbllm_hcir_cognition::induce_repeated_skills`]
    /// over verified `instruction_trace` graph nodes (`W05`). Idempotent across retries
    /// & restarts: unchanged workspace state never double-increments `consolidation_runs`.
    pub fn sleep_consolidate(&self, grant: &VerifiedGrant) -> Result<u64, String> {
        let summary = self.sleep_consolidate_detailed(grant, None, 2, 2)?;
        let port = self.open_workspace_for_grant(grant)?;
        let runs = port.read_operational()?.consolidation_runs;
        let _ = summary;
        Ok(runs)
    }

    /// Detailed sleep consolidation returning input/output/rejected trace counts and
    /// induced provisional candidate skill IDs (`W05`/`P0.2`).
    ///
    /// Ordering guarantee:
    /// 1. Validate `run_id` + `input_digest` (`trace_digest`, `min_support`, `window_len`) —
    ///    conflicting reuse of an existing `run_id` returns `Err(conflict...)`.
    /// 2. Record pending run in `ExecutiveRuntime` (NOT finalized yet).
    /// 3. Commit provisional `skill_node` definitions + `ConsolidationSummary` atomically to
    ///    the workspace snapshot FIRST (re-checking `LearningWrite` inside the lock).
    /// 4. Read the committed `tx_digest` back from the workspace snapshot and ONLY THEN call
    ///    `ExecutiveRuntime::finalize_run`.
    pub fn sleep_consolidate_detailed(
        &self,
        grant: &VerifiedGrant,
        explicit_run_id: Option<&str>,
        min_support: usize,
        window_len: usize,
    ) -> Result<crate::state_persist::ConsolidationSummary, String> {
        self.sleep_consolidate_detailed_inner(grant, explicit_run_id, min_support, window_len, None)
    }

    /// Detailed sleep consolidation with an optional deterministic hook fired strictly
    /// after Step 2 (provisional candidate commit) and before Step 3 (`ExecutiveRuntime::finalize_run`)
    /// for genuine process-crash recovery testing (`S3`).
    pub fn sleep_consolidate_detailed_with_hook(
        &self,
        grant: &VerifiedGrant,
        explicit_run_id: Option<&str>,
        min_support: usize,
        window_len: usize,
        after_commit_before_finalize: &(dyn Fn() + Send + Sync),
    ) -> Result<crate::state_persist::ConsolidationSummary, String> {
        self.sleep_consolidate_detailed_inner(
            grant,
            explicit_run_id,
            min_support,
            window_len,
            Some(after_commit_before_finalize),
        )
    }

    fn sleep_consolidate_detailed_inner(
        &self,
        grant: &VerifiedGrant,
        explicit_run_id: Option<&str>,
        min_support: usize,
        window_len: usize,
        after_commit_before_finalize: Option<&(dyn Fn() + Send + Sync)>,
    ) -> Result<crate::state_persist::ConsolidationSummary, String> {
        if min_support == 0 || window_len == 0 {
            return Err("min_support and window_len must be >= 1".to_string());
        }
        let mut port = self.open_workspace_for_grant(grant)?;
        let snap = port.read_view().snapshot().map_err(|e| format!("{e:?}"))?;
        let mut valid_traces: Vec<hbllm_hcir_codec::InstructionStream> = Vec::new();
        let mut source_trace_versions: Vec<String> = Vec::new();
        let mut rejected_reasons: Vec<String> = Vec::new();
        for node in snap.nodes.values() {
            if node.lifecycle == "ACTIVE" && node.node_type == "instruction_trace" {
                if let Some(raw) = node.properties.get("stream_json") {
                    match serde_json::from_str::<hbllm_hcir_codec::InstructionStream>(raw) {
                        Ok(stream) => {
                            match hbllm_hcir_codec::verify_stream(
                                &stream,
                                hbllm_hcir_codec::StreamLimits::default(),
                            ) {
                                Ok(()) => {
                                    source_trace_versions.push(format!(
                                        "{}@{}",
                                        stream.id,
                                        stream.semantic_digest().unwrap_or_default()
                                    ));
                                    valid_traces.push(stream);
                                }
                                Err(e) => rejected_reasons
                                    .push(format!("{}: invalid_stream: {e:?}", node.id)),
                            }
                        }
                        Err(e) => rejected_reasons.push(format!("{}: parse_error: {e}", node.id)),
                    }
                } else {
                    rejected_reasons.push(format!("{}: missing_stream_json", node.id));
                }
            }
        }
        valid_traces.sort_by(|a, b| a.id.cmp(&b.id));
        source_trace_versions.sort();
        let trace_digest = {
            let mut h = blake3::Hasher::new();
            for t in &valid_traces {
                h.update(t.id.as_bytes());
                h.update(&[0u8]);
                if let Ok(d) = t.semantic_digest() {
                    h.update(d.as_bytes());
                }
            }
            h.finalize().to_hex().to_string()
        };
        let input_digest = blake3::hash(
            format!("{trace_digest}|min_support={min_support}|window_len={window_len}").as_bytes(),
        )
        .to_hex()
        .to_string();
        let run_id = explicit_run_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("sleep_{}", &input_digest[..16]));

        let part_hash = blake3::hash(port.workspace().partition().canonical_id().as_bytes())
            .to_hex()
            .to_string();
        let exec_path = self
            .data_dir
            .join(format!("executive_{}.json", &part_hash[..24]));

        // Pre-check committed workspace receipt for idempotency / parameter conflict / crash recovery.
        if let Some(prev) = port
            .read_operational()?
            .consolidation_history
            .get(&run_id)
            .cloned()
        {
            if !prev.input_digest.is_empty() && prev.input_digest != input_digest {
                return Err(format!(
                    "conflict: consolidation run_id {run_id:?} reused with different inputs or parameters"
                ));
            }
            let mut exec = hbllm_hcir_vm::ExecutiveRuntime::open_or_create(&exec_path)?;
            if exec.run_state(&run_id).is_some_and(|r| !r.promoted) {
                let committed_digests = BTreeSet::from([prev.tx_digest.clone()]);
                let _ = exec.finalize_run(&run_id, &committed_digests)?;
            }
            return Ok(prev);
        }

        let induced =
            hbllm_hcir_cognition::induce_repeated_skills(&valid_traces, min_support, window_len);
        let induced_ids: Vec<String> = induced.iter().map(|s| s.skill_id.clone()).collect();
        let tx_digest =
            blake3::hash(format!("{run_id}:{input_digest}:{}", induced_ids.join(",")).as_bytes())
                .to_hex()
                .to_string();

        // Step 1: persist pending executive run BEFORE committing workspace state (never finalized yet).
        let mut exec = hbllm_hcir_vm::ExecutiveRuntime::open_or_create(&exec_path)?;
        exec.begin_run(&run_id, 1)?;
        exec.record_batch(
            &run_id,
            hbllm_hcir_vm::ConsolidationBatch {
                batch_seq: 1,
                tx_digest: tx_digest.clone(),
            },
        )?;

        // Step 2: commit PROVISIONAL candidate skill nodes + summary atomically in ONE M1 tx.
        let grant_c = grant.clone();
        let verifier = port.auth_verifier();
        let summary_base = crate::state_persist::ConsolidationSummary {
            run_id: run_id.clone(),
            input_trace_count: valid_traces.len(),
            rejected_trace_count: rejected_reasons.len(),
            induced_skill_count: induced_ids.len(),
            induced_skill_ids: induced_ids.clone(),
            tx_digest: tx_digest.clone(),
            state: "Committed".to_string(),
            input_digest: input_digest.clone(),
            rejection_reasons: rejected_reasons,
            provisional: true,
        };
        let trace_versions_json =
            serde_json::to_string(&source_trace_versions).unwrap_or_else(|_| "[]".into());
        let now = now_ms();
        let run_id_tx = run_id.clone();
        let input_digest_tx = input_digest.clone();
        let summary_tx = summary_base.clone();

        let committed_summary = port
            .runtime_mut()
            .transact_graph_and_extension_or_noop(
                crate::state_persist::WORKSPACE_STATE_EXT_KEY,
                move |_base_rev, graph, prev_ext| {
                    verifier(&grant_c, OperationPermission::LearningWrite)?;
                    let mut ops: crate::state_persist::WorkspaceOperationalState = match prev_ext {
                        Some(raw) => serde_json::from_str(raw).map_err(|e| {
                            hbllm_hcir_kernel::KernelError::Codec(format!(
                                "corrupt operational state: {e}"
                            ))
                        })?,
                        None => crate::state_persist::WorkspaceOperationalState::default(),
                    };
                    if let Some(prev) = ops.consolidation_history.get(&run_id_tx) {
                        if !prev.input_digest.is_empty() && prev.input_digest != input_digest_tx {
                            return Err(hbllm_hcir_kernel::KernelError::IdempotencyMismatch);
                        }
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit((
                            None,
                            prev.clone(),
                        )));
                    }
                    // Store every induced skill as a PROVISIONAL candidate pending independent verification.
                    let mut next = graph.clone();
                    for skill in &induced {
                        let mut props = std::collections::HashMap::new();
                        props.insert("skill_id".to_string(), skill.skill_id.clone());
                        props.insert("support".to_string(), skill.support_count.to_string());
                        props.insert(
                            "source_trace_versions".to_string(),
                            trace_versions_json.clone(),
                        );
                        props.insert("semantic_digest".to_string(), skill.semantic_digest.clone());
                        props.insert("input_digest".to_string(), input_digest_tx.clone());
                        props.insert(
                            "status".to_string(),
                            "provisional_pending_verification".to_string(),
                        );
                        if let Ok(sj) = serde_json::to_string(&skill.stream) {
                            props.insert("stream_json".to_string(), sj);
                        }
                        next = next.with_node_added(
                            hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
                                id: format!("skill:cand:{}", skill.skill_id),
                                node_type: "skill_candidate".to_string(),
                                lifecycle: "PROVISIONAL".to_string(),
                                properties: props,
                                created_at: now as f64,
                            },
                        );
                    }
                    *graph = next;
                    if ops.completed_consolidation_runs.insert(run_id_tx.clone()) {
                        ops.consolidation_runs = ops.consolidation_runs.saturating_add(1);
                    }
                    ops.consolidation_history
                        .insert(run_id_tx, summary_tx.clone());
                    ops.last_consolidation = Some(summary_tx.clone());
                    let encoded = serde_json::to_string(&ops)
                        .map_err(|e| hbllm_hcir_kernel::KernelError::Codec(e.to_string()))?;
                    Ok(hbllm_hcir_kernel::TxOutcome::Commit((
                        Some(encoded),
                        summary_tx,
                    )))
                },
            )
            .map_err(|e| format!("{e:?}"))?;

        // Step 3: derive executive finalization strictly from the COMMITTED workspace receipt!
        if let Some(hook) = after_commit_before_finalize {
            hook();
        }
        let persisted_digest = port
            .read_operational()?
            .consolidation_history
            .get(&run_id)
            .map(|s| s.tx_digest.clone())
            .ok_or_else(|| "consolidation summary missing after workspace commit".to_string())?;
        let committed_digests = BTreeSet::from([persisted_digest]);
        let final_state = exec.finalize_run(&run_id, &committed_digests)?;
        let mut out = committed_summary;
        out.state = format!("{final_state:?}");
        Ok(out)
    }

    /// 8. `RT:DialogueService.process`
    pub fn dialogue_process(
        &self,
        grant: &VerifiedGrant,
        idempotency_key: &str,
        text: &str,
    ) -> Result<hbllm_hcir_cognition::IntegratedReceipt, String> {
        let req = IntegratedRequest {
            idempotency_key: idempotency_key.to_string(),
            text_query: text.to_string(),
            ..IntegratedRequest::default()
        };
        self.process_dialogue(grant, &req)
    }
}

/// Bounded worker count and queue depth for `NodeServer`.
pub const SERVER_WORKER_THREADS: usize = 8;
pub const SERVER_QUEUE_CAPACITY: usize = 64;
const STREAM_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Pure-Rust HTTP/1.1 + SSE + RFC 6455 WebSocket loopback/network server handle
/// backed by a bounded 8-worker thread pool with `503` backpressure.
pub struct NodeServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept_handle: Option<thread::JoinHandle<()>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl NodeServer {
    pub fn bind(bind_addr: &str, state: Arc<NodeServerState>) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr).map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener.set_nonblocking(false).map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::sync_channel::<TcpStream>(SERVER_QUEUE_CAPACITY);
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(SERVER_WORKER_THREADS);
        for _ in 0..SERVER_WORKER_THREADS {
            let rx_w = Arc::clone(&shared_rx);
            let st_w = Arc::clone(&state);
            workers.push(thread::spawn(move || loop {
                let conn = {
                    let guard = rx_w.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                match conn {
                    Ok(stream) => {
                        let _ = stream.set_read_timeout(Some(STREAM_IO_TIMEOUT));
                        let _ = stream.set_write_timeout(Some(STREAM_IO_TIMEOUT));
                        let _ = handle_connection(stream, &st_w);
                    }
                    Err(_) => break,
                }
            }));
        }

        let stop_bg = Arc::clone(&stop);
        let accept_handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    if let Err(mpsc::TrySendError::Full(mut full_stream)) = tx.try_send(stream) {
                        let _ = full_stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let _ = write_json(
                            &mut full_stream,
                            503,
                            "Service Unavailable",
                            &serde_json::json!({"error": "server overloaded"}),
                        );
                    } else {
                        // Sent into bounded worker pool.
                    }
                }
            }
            drop(tx);
        });
        Ok(Self {
            addr,
            stop,
            accept_handle: Some(accept_handle),
            workers,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.accept_handle.take() {
            let _ = h.join();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn handle_connection(mut stream: TcpStream, state: &NodeServerState) -> Result<(), String> {
    const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
    const MAX_HEADER_LINE_BYTES: usize = 16 * 1024;
    const MAX_HEADER_COUNT: usize = 128;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(15)));

    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    let req_n = reader
        .by_ref()
        .take((MAX_REQUEST_LINE_BYTES + 1) as u64)
        .read_line(&mut request_line)
        .map_err(|e| e.to_string())?;
    if req_n == 0 {
        return Ok(());
    }
    if req_n > MAX_REQUEST_LINE_BYTES {
        return write_json(
            &mut stream,
            414,
            "URI Too Long",
            &serde_json::json!({"error": "request line exceeds limit"}),
        );
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(
            &mut stream,
            400,
            "Bad Request",
            &serde_json::json!({"error": "bad request"}),
        );
    }
    let method = parts[0];
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target, None),
    };
    let path_lo = path.to_ascii_lowercase();
    if path.contains('\0')
        || path.contains('\\')
        || path_lo.contains("%2e%2e")
        || path_lo.contains("%5c")
        || path.split('/').any(|seg| seg == "..")
    {
        return write_json(
            &mut stream,
            400,
            "Bad Request",
            &serde_json::json!({"error": "unsafe request path"}),
        );
    }

    let mut content_length = 0usize;
    let mut seen_content_length: Option<usize> = None;
    let mut bearer: Option<String> = None;
    let mut upgrade_hdr: Option<String> = None;
    let mut ws_key: Option<String> = None;
    let mut content_type_hdr: Option<String> = None;
    let mut header_count = 0usize;
    loop {
        let mut line = String::new();
        let hn = reader
            .by_ref()
            .take((MAX_HEADER_LINE_BYTES + 1) as u64)
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        if hn == 0 {
            break;
        }
        if hn > MAX_HEADER_LINE_BYTES {
            return write_json(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                &serde_json::json!({"error": "header line exceeds limit"}),
            );
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return write_json(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                &serde_json::json!({"error": "too many request headers"}),
            );
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "transfer-encoding" {
                return write_json(
                    &mut stream,
                    501,
                    "Not Implemented",
                    &serde_json::json!({"error": "transfer-encoding not supported"}),
                );
            } else if kl == "content-length" {
                let parsed = match val.parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": "invalid content-length header"}),
                        );
                    }
                };
                if let Some(prev) = seen_content_length {
                    if prev != parsed {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": "conflicting content-length headers"}),
                        );
                    }
                }
                seen_content_length = Some(parsed);
                content_length = parsed;
            } else if kl == "content-type" {
                content_type_hdr = Some(val.to_string());
            } else if kl == "authorization" {
                if let Some(tok) = val
                    .strip_prefix("Bearer ")
                    .or_else(|| val.strip_prefix("bearer "))
                {
                    bearer = Some(tok.trim().to_string());
                }
            } else if kl == "upgrade" {
                upgrade_hdr = Some(val.to_ascii_lowercase());
            } else if kl == "sec-websocket-key" {
                ws_key = Some(val.to_string());
            }
        }
    }
    if bearer.is_none() {
        if let Some(q) = query {
            for kv in q.split('&') {
                if let Some(tok) = kv.strip_prefix("token=") {
                    if !tok.is_empty() {
                        bearer = Some(tok.to_string());
                    }
                }
            }
        }
    }

    if content_length > 16 * 1024 * 1024 {
        return write_json(
            &mut stream,
            413,
            "Payload Too Large",
            &serde_json::json!({"error": "body too large"}),
        );
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    state.requests_served.fetch_add(1, Ordering::Relaxed);

    let verify_auth = |require_admin: bool| -> Result<VerifiedGrant, (u16, &'static str)> {
        let Some(tok) = bearer.as_deref() else {
            return Err((401, "missing bearer token"));
        };
        let grant = state
            .verify_bearer_grant(tok, now_ms())
            .map_err(|e| match e {
                AuthError::Revoked => (401, "token revoked"),
                AuthError::Expired => (401, "token expired"),
                _ => (401, "unauthorized"),
            })?;
        if require_admin && !grant.is_admin() {
            return Err((403, "admin role required"));
        }
        Ok(grant)
    };

    // Real RFC 6455 WebSocket upgrade on `/v1/ws` and required catalog WS routes;
    // retired Studio WS routes return HTTP `410 Gone` after auth.
    let ws_ep = find_entrypoint("WEBSOCKET", "GET", path).map(|(ep, _)| ep);
    let is_ws_route = path == "/v1/ws" || ws_ep.is_some();
    if is_ws_route && method == "GET" {
        let claims = match verify_auth(false) {
            Ok(c) => c,
            Err((code, msg)) => {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
        };
        if let Some(ep) = ws_ep {
            if let EntrypointDisposition::RetiredNonCore { reason } = ep.disposition {
                return write_json(
                    &mut stream,
                    410,
                    "Gone",
                    &serde_json::json!({
                        "error": "endpoint_retired",
                        "disposition": "retired_non_core",
                        "entrypoint_id": ep.entrypoint_id,
                        "path": ep.path_or_symbol,
                        "reason": reason,
                    }),
                );
            }
        }
        if upgrade_hdr.as_deref() == Some("websocket") {
            let Some(key_hdr) = ws_key.as_deref() else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "missing Sec-WebSocket-Key"}),
                );
            };
            let accept = compute_ws_accept_key(key_hdr);
            let handshake = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            stream
                .write_all(handshake.as_bytes())
                .map_err(|e| e.to_string())?;
            stream.flush().map_err(|e| e.to_string())?;
            let _ = handle_ws_session(&mut stream, &mut reader, state, path, &claims);
            return Ok(());
        }
        return write_json(
            &mut stream,
            426,
            "Upgrade Required",
            &serde_json::json!({"error": "websocket upgrade required"}),
        );
    }

    // Serialize same-partition HTTP handlers inside this process so concurrent worker
    // threads sharing `state.host` never trigger transient `DirtyLocalState` failures
    // (cross-tenant/principal traffic stays fully parallel; control/cancel/revoke routes
    // bypass the gate so live revocation and video cancellation remain immediate).
    let _partition_guard = if route_uses_partition_lock(path) {
        verify_auth(false)
            .ok()
            .map(|c| state.partition_locks.lock(c.key()))
    } else {
        None
    };

    match (method, path) {
        ("GET", "/health") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({
                "status": "ok",
                "runtime": "pure-rust",
                "python_required": false,
                "protocol_version": "1.0",
                "mode": "native_only"
            }),
        ),
        ("GET", "/v1/health") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::cognition_api::handle_v1_health(state, &grant);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/cognition/propose") | ("POST", "/v1/tasks/propose") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply =
                crate::cognition_api::handle_cognition_propose(state, &grant, &payload, now_ms());
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/cognition/outcomes") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply =
                crate::cognition_api::handle_cognition_outcome(state, &grant, &payload, now_ms());
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/teach-construction") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_teach_construction(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("GET", "/v1/learning/constructions") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_list_constructions(state, &grant);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/trace") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_record_trace(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/promote-skill") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_promote_skill(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/fold-trace") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_fold_trace(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/resolve-unknown") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_resolve_unknown(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/teach-reply") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_teach_reply(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/consolidate-experience") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_consolidate_experience(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/experience-feedback") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_experience_feedback(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("POST", "/v1/learning/train-batch") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let payload = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let reply = crate::learning_api::handle_train_batch(state, &grant, &payload);
            write_raw(
                &mut stream,
                reply.code,
                reply.reason,
                reply.content_type,
                &reply.body,
            )
        }
        ("GET", "/ready") => {
            write_json(&mut stream, 200, "OK", &serde_json::json!({"ready": true}))
        }
        ("GET", "/metrics") => {
            let count = state.requests_served.load(Ordering::Relaxed);
            let docs = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .index_doc_count();
            let body = format!(
                "hbllm_requests_total {count}\nhbllm_indexed_spans {docs}\nhbllm_python_required 0\n"
            );
            write_raw(&mut stream, 200, "OK", "text/plain; version=0.0.4", &body)
        }
        ("GET", "/v1/native-manifest") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::json!({
                "runtime": "hbllm-node",
                "python_required": false,
                "llm_dependency": "none",
                "routes": route_catalog(),
                "entrypoint_count": all_211_entrypoints().len(),
                "entrypoint_audit": entrypoint_audit_summary(),
                "adapters": adapter_disposition_manifest(),
            }),
        ),
        ("GET", "/v1/models") => {
            if let Err((code, msg)) = verify_auth(false) {
                return write_json(
                    &mut stream,
                    code,
                    "AUTH_ERROR",
                    &serde_json::json!({"error": msg}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"data": [{"id": "hbllm-hcir-pure-rust", "object": "model"}]}),
            )
        }
        ("GET", "/v1/experiments") => write_json(
            &mut stream,
            200,
            "OK",
            &serde_json::to_value(run_all_section7_experiments(42)).unwrap_or_default(),
        ),
        ("POST", "/v1/turn") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let req: IntegratedRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e.to_string()}),
                    )
                }
            };
            let receipt = match state.process_dialogue(&claims, &req) {
                Ok(r) => r,
                Err(e) if e.starts_with("forbidden:") => {
                    return write_json(
                        &mut stream,
                        403,
                        "Forbidden",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) if e.starts_with("unauthorized:") => {
                    return write_json(
                        &mut stream,
                        401,
                        "Unauthorized",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => {
                    return write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"receipt": receipt, "durable": true}),
            )
        }
        ("POST", "/v1/turn/stream") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let payload = match parse_json_object(&body, true) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let req = extract_chat_request(&payload, "stream");
            if let Err(e) = require_permission(&claims, OperationPermission::TurnExecute) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            // S7: Flush headers + ordered `id: 1 / event: started` onto the TCP wire BEFORE
            // entering `process_dialogue` so clients observe incremental delivery while
            // computation is still executing!
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let started_ev = format!(
                "id: 1\nevent: started\ndata: {}\n\n",
                serde_json::json!({
                    "idempotency_key": req.idempotency_key,
                    "streaming_mode": "incremental_wire",
                })
            );
            if stream.write_all(hdr.as_bytes()).is_err()
                || stream.write_all(started_ev.as_bytes()).is_err()
                || stream.flush().is_err()
            {
                return Ok(());
            }
            let receipt = match state.process_dialogue(&claims, &req) {
                Ok(r) => r,
                Err(e) => {
                    let err_ev = format!(
                        "id: 2\nevent: error\ndata: {}\n\n",
                        serde_json::json!({"error": e})
                    );
                    let _ = stream.write_all(err_ev.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
            };
            if state.verify_grant_live(&claims, now_ms()).is_err() {
                let rev_ev = "id: 2\nevent: revoked\ndata: {\"error\":\"grant_revoked_before_delivery\"}\n\n";
                let _ = stream.write_all(rev_ev.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }
            let plan = ResponsePlan::build(
                &receipt.turn.idempotency_key,
                &receipt.turn.receipt_digest,
                CognitiveStatus::Ok,
                vec![
                    ResponseClaim {
                        text: format!(
                            "receipt={} rev={}",
                            receipt.turn.receipt_digest, receipt.turn.revision_after
                        ),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![receipt.integrated_digest.clone()],
                        uncertainty: None,
                    },
                    ResponseClaim {
                        text: format!("status={:?}", receipt.turn.action_status),
                        support: EpistemicSupport::Entailed,
                        polarity: "true".into(),
                        unit: None,
                        citations: vec![receipt.turn.receipt_digest.clone()],
                        uncertainty: None,
                    },
                ],
                format!("{:?}", receipt.turn.action_status),
            )?;
            let mut session = StreamSession::new(plan);
            let mut ev_id = 2u64;
            while let Some(chunk) = {
                let ok = state.verify_grant_live(&claims, now_ms()).is_ok();
                session.next_chunk(ok)
            } {
                if chunk.is_final && chunk.terminal_status == Some(CognitiveStatus::Denied) {
                    let rev_ev = format!(
                        "id: {ev_id}\nevent: revoked\ndata: {{\"error\":\"grant_revoked_mid_stream\"}}\n\n"
                    );
                    let _ = stream.write_all(rev_ev.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
                let ev = format!(
                    "id: {ev_id}\nevent: chunk\ndata: {}\n\n",
                    serde_json::to_string(&chunk).unwrap_or_default()
                );
                ev_id += 1;
                if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                    return Ok(());
                }
            }
            // Final grant liveness verification before emitting terminal metadata!
            if state.verify_grant_live(&claims, now_ms()).is_err() {
                let rev_ev = format!(
                    "id: {ev_id}\nevent: revoked\ndata: {{\"error\":\"grant_revoked_before_done\"}}\n\n"
                );
                let _ = stream.write_all(rev_ev.as_bytes());
                let _ = stream.flush();
                return Ok(());
            }
            let done_ev = format!(
                "id: {ev_id}\nevent: done\ndata: {}\n\n",
                serde_json::json!({
                    "complete": true,
                    "idempotency_key": receipt.turn.idempotency_key,
                    "revision_after": receipt.turn.revision_after,
                })
            );
            let _ = stream.write_all(done_ev.as_bytes());
            let _ = stream.flush();
            Ok(())
        }
        ("POST", "/mcp") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let req = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let (http_code, rpc_resp) =
                crate::mcp_handler::handle_mcp_request(state, &claims, &req, now_ms());
            write_json(&mut stream, http_code, "OK", &rpc_resp)
        }
        ("POST", "/v1/documents") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::DocsWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let doc_id = v.get("doc_id").and_then(|x| x.as_str()).unwrap_or("");
            let spans: Vec<String> = v
                .get("spans")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            match state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .scoped(port.workspace())
                .publish(doc_id, None, spans, vec![], None)
            {
                Ok(gen) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "generation": gen}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/documents/forget") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::DocsForget) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let doc_id = v.get("doc_id").and_then(|x| x.as_str()).unwrap_or("");
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            match state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .scoped(port.workspace())
                .forget(doc_id)
            {
                Ok(removed) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "forgotten": true, "removed": removed}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/multimodal/observe") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let batch = match parse_multimodal_batch_json(&v, "") {
                Ok(b) => b,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            if !hbllm_hcir_cognition::is_permitted_for_learning(
                &batch.allowed_use,
                &batch.provenance,
            ) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({
                        "error": format!(
                            "policy_denied: allowed_use={:?} provenance={:?} cannot reinforce beliefs",
                            batch.allowed_use, batch.provenance
                        )
                    }),
                );
            }
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            let res = hbllm_hcir_cognition::MultimodalCycleLearner::observe_batch_fused(
                port.runtime_mut(),
                &batch,
                &hbllm_hcir_cognition::MultimodalLearnerConfig::default(),
                Some(&guard),
            );
            let _ = state.sync_auth_and_host();
            match res {
                Ok(out) => {
                    let was_replayed = out.replayed;
                    let mut body_val = serde_json::to_value(out).unwrap_or_default();
                    if batch.vision.is_some() || batch.audio.is_some() {
                        let persisted_prev = port
                            .read_operational()
                            .map(|o| o.snn_media_gate)
                            .unwrap_or_default();
                        let (mut gate_obj, snap_tel) = {
                            let gate_key = partition_media_key(claims.key());
                            let mut gates = state
                                .snn_media_gates
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            if gates.len() >= 256 && !gates.contains_key(&gate_key) {
                                if let Some(first_k) = gates.keys().next().cloned() {
                                    gates.remove(&first_k);
                                }
                            }
                            let mg = gates.entry(gate_key).or_default();
                            mg.hydrate_if_needed(&persisted_prev);
                            let mut gate_obj = serde_json::Map::new();
                            if !was_replayed {
                                if let Some(ref vis) = batch.vision {
                                    let dec = mg.gate_vision(vis.width, vis.height, &vis.rgba);
                                    gate_obj.insert("visual".into(), gate_decision_json(&dec));
                                }
                                if let Some(ref aud) = batch.audio {
                                    let dec = mg.gate_audio_wav(&aud.wav_bytes);
                                    gate_obj.insert("audio".into(), gate_decision_json(&dec));
                                }
                            }
                            (gate_obj, mg.telemetry.clone())
                        };
                        // Preserve strict replay no-op: persist only on fresh observations.
                        if !was_replayed {
                            let persisted = port
                                .update_snn_media_gate(OperationPermission::LearningWrite, snap_tel)
                                .is_ok();
                            gate_obj.insert("persisted".into(), serde_json::Value::Bool(persisted));
                        } else {
                            gate_obj.insert("replayed_noop".into(), serde_json::Value::Bool(true));
                        }
                        if let Some(obj) = body_val.as_object_mut() {
                            obj.insert("snn_gate".into(), serde_json::Value::Object(gate_obj));
                        }
                    }
                    write_json(&mut stream, 200, "OK", &body_val)
                }
                Err(e) if is_auth_or_policy_err(&e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e)
                    if e.contains("idempotency_conflict")
                        || e.contains("idempotency_evicted")
                        || e.contains("replay_target_inactive")
                        || e.contains("obs_id_conflict") =>
                {
                    write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/multimodal/attach") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let event_id = v.get("event_id").and_then(|x| x.as_str()).unwrap_or("");
            let concept_id = v.get("concept_id").and_then(|x| x.as_str()).unwrap_or("");
            let written_form = v.get("written_form").and_then(|x| x.as_str());
            let lang = v
                .get("language_tag")
                .and_then(|x| x.as_str())
                .unwrap_or("und");
            let ctx = v.get("context_key").and_then(|x| x.as_str());
            let prov = v
                .get("provenance")
                .and_then(|x| x.as_str())
                .unwrap_or("http_attach");
            let allowed_use = v
                .get("allowed_use")
                .and_then(|x| x.as_str())
                .unwrap_or("naming");
            if !hbllm_hcir_cognition::is_permitted_for_learning(allowed_use, prov) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({
                        "error": format!(
                            "policy_denied: allowed_use={allowed_use:?} provenance={prov:?} cannot attach to concept"
                        )
                    }),
                );
            }
            let source_id = v
                .get("source_id")
                .and_then(|x| x.as_str())
                .unwrap_or("http");
            let clk = v
                .get("clock_domain")
                .and_then(|x| x.as_str())
                .unwrap_or("mono");
            // Phase 4 #32/#33: deterministic default timestamp when omitted (never now_ms()!).
            let acq_ms = v
                .get("acquisition_ms")
                .and_then(|x| x.as_i64())
                .unwrap_or(0);
            let vis = match v.get("vision_rgba_base64").and_then(|x| x.as_str()) {
                Some(b64) => match base64_decode(b64) {
                    Ok(rgba) => Some(hbllm_hcir_cognition::RawVisionStimulus {
                        obs_id: v
                            .get("vision_obs_id")
                            .and_then(|x| x.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("{event_id}:v")),
                        source_id: v
                            .get("vision_source_id")
                            .and_then(|x| x.as_str())
                            .unwrap_or(source_id)
                            .to_string(),
                        acquisition_ms: v
                            .get("vision_acquisition_ms")
                            .and_then(|x| x.as_i64())
                            .unwrap_or(acq_ms),
                        clock_domain: v
                            .get("vision_clock_domain")
                            .and_then(|x| x.as_str())
                            .unwrap_or(clk)
                            .to_string(),
                        width: v.get("vision_width").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                        height: v.get("vision_height").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                        rgba,
                    }),
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": e}),
                        )
                    }
                },
                None => None,
            };
            let spk = match v.get("spoken_base64").and_then(|x| x.as_str()) {
                Some(b64) => match base64_decode(b64) {
                    Ok(wav_bytes) => Some(hbllm_hcir_cognition::RawAudioStimulus {
                        obs_id: v
                            .get("spoken_obs_id")
                            .and_then(|x| x.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("{event_id}:a")),
                        source_id: v
                            .get("spoken_source_id")
                            .and_then(|x| x.as_str())
                            .unwrap_or(source_id)
                            .to_string(),
                        acquisition_ms: v
                            .get("spoken_acquisition_ms")
                            .and_then(|x| x.as_i64())
                            .unwrap_or(acq_ms),
                        clock_domain: v
                            .get("spoken_clock_domain")
                            .and_then(|x| x.as_str())
                            .unwrap_or(clk)
                            .to_string(),
                        wav_bytes,
                    }),
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": e}),
                        )
                    }
                },
                None => None,
            };
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            let attach_meta = hbllm_hcir_cognition::AttachmentMeta {
                source_id,
                clock_domain: clk,
                acquisition_ms: acq_ms,
                allowed_use,
            };
            let res = hbllm_hcir_cognition::MultimodalCycleLearner::attach_to_concept_guarded(
                port.runtime_mut(),
                event_id,
                concept_id,
                vis.as_ref(),
                written_form,
                spk.as_ref(),
                lang,
                ctx,
                prov,
                &attach_meta,
                Some(&guard),
            );
            let _ = state.sync_auth_and_host();
            match res {
                Ok((cid, replayed)) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"concept_id": cid, "replayed": replayed}),
                ),
                Err(e) if is_auth_or_policy_err(&e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e)
                    if e.contains("idempotency_conflict")
                        || e.contains("idempotency_evicted")
                        || e.contains("replay_target_inactive")
                        || e.contains("obs_id_conflict") =>
                {
                    write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/multimodal/query") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let rv = port.read_view();
            let qid = v
                .get("query_id")
                .and_then(|x| x.as_str())
                .unwrap_or("http-q");
            let modality = v
                .get("modality")
                .and_then(|x| x.as_str())
                .unwrap_or("fused");
            let cfg = hbllm_hcir_cognition::MultimodalLearnerConfig::default();
            let res: Result<serde_json::Value, String> = match modality {
                "text" => {
                    let surface = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                    let ctx = v.get("context_key").and_then(|x| x.as_str());
                    hbllm_hcir_cognition::MultimodalCycleLearner::query_text_only(
                        &rv, qid, surface, ctx,
                    )
                    .map(|p| serde_json::to_value(p).unwrap_or_default())
                }
                "visual" => {
                    let b64 = v
                        .get("vision_rgba_base64")
                        .and_then(|x| x.as_str())
                        .unwrap_or("");
                    let w = v.get("vision_width").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                    let h = v.get("vision_height").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                    base64_decode(b64).and_then(|rgba| {
                        hbllm_hcir_cognition::MultimodalCycleLearner::query_visual(
                            &rv, qid, &rgba, w, h, &cfg,
                        )
                        .map(|p| serde_json::to_value(p).unwrap_or_default())
                    })
                }
                "audio" => {
                    let b64 = v.get("audio_base64").and_then(|x| x.as_str()).unwrap_or("");
                    base64_decode(b64).and_then(|wav| {
                        hbllm_hcir_cognition::MultimodalCycleLearner::query_audio_only(
                            &rv, qid, &wav, &cfg,
                        )
                        .map(|p| serde_json::to_value(p).unwrap_or_default())
                    })
                }
                "audio_unnamed" => {
                    let b64 = v.get("audio_base64").and_then(|x| x.as_str()).unwrap_or("");
                    base64_decode(b64).and_then(|wav| {
                        hbllm_hcir_cognition::MultimodalCycleLearner::query_unnamed_audio(
                            &rv, qid, &wav, &cfg,
                        )
                        .map(|p| serde_json::to_value(p).unwrap_or_default())
                    })
                }
                "sensor" => match v.get("sensor") {
                    Some(s_val) => parse_sensor_stimulus(s_val, qid, "mono", 0).and_then(|s| {
                        hbllm_hcir_cognition::MultimodalCycleLearner::query_sensor_only(
                            &rv, qid, &s.sample,
                        )
                        .map(|p| serde_json::to_value(p).unwrap_or_default())
                    }),
                    None => Err("sensor field required for modality=sensor".to_string()),
                },
                "fused" => parse_multimodal_batch_json(&v, qid).and_then(|batch| {
                    let hyps = hbllm_hcir_cognition::MultimodalCycleLearner::inspect_hypotheses(
                        &rv, &batch, &cfg,
                    )?;
                    let top = hyps.first();
                    let second = hyps.get(1);
                    let ambiguous = top.is_some_and(|t| {
                        t.total_score >= cfg.fusion_admit_threshold
                            && second.is_some_and(|s| {
                                t.total_score - s.total_score < cfg.ambiguity_margin
                            })
                    });
                    let accepted =
                        top.filter(|t| t.total_score >= cfg.fusion_admit_threshold && !ambiguous);
                    Ok(serde_json::json!({
                        "query_id": qid,
                        "modality": "fused",
                        "concept_id": accepted.map(|h| h.concept_id.clone()),
                        "confidence": accepted.map(|h| h.total_score).unwrap_or(0.0),
                        "abstained": accepted.is_none(),
                        "ambiguous": ambiguous,
                        "hypotheses": hyps,
                    }))
                }),
                other => Err(format!("unsupported query modality {other:?}")),
            };
            match res {
                Ok(out) => write_json(&mut stream, 200, "OK", &out),
                Err(e)
                    if e.contains("idempotency_conflict")
                        || e.contains("idempotency_evicted")
                        || e.contains("replay_target_inactive")
                        || e.contains("obs_id_conflict") =>
                {
                    write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/multimodal/hypotheses") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let batch = match parse_multimodal_batch_json(&v, "hyp-inspect") {
                Ok(b) => b,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let rv = port.read_view();
            match hbllm_hcir_cognition::MultimodalCycleLearner::inspect_hypotheses(
                &rv,
                &batch,
                &hbllm_hcir_cognition::MultimodalLearnerConfig::default(),
            ) {
                Ok(hyps) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({"hypotheses": hyps, "count": hyps.len()}),
                ),
                Err(e)
                    if e.contains("idempotency_conflict")
                        || e.contains("idempotency_evicted")
                        || e.contains("replay_target_inactive")
                        || e.contains("obs_id_conflict") =>
                {
                    write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("POST", "/v1/multimodal/correct") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let form_surface = v.get("form_surface").and_then(|x| x.as_str()).unwrap_or("");
            let old_cid = v
                .get("old_concept_id")
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let new_cid = v
                .get("new_concept_id")
                .and_then(|x| x.as_str())
                .unwrap_or("");
            if form_surface.is_empty() || old_cid.is_empty() || new_cid.is_empty() {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "form_surface, old_concept_id, and new_concept_id required"}),
                );
            }
            let ctx = v.get("context_key").and_then(|x| x.as_str());
            let reason = v
                .get("reason")
                .and_then(|x| x.as_str())
                .unwrap_or("explicit_correction");
            let prov = v
                .get("provenance")
                .and_then(|x| x.as_str())
                .unwrap_or("http_correct");
            let skill_id = v.get("dependent_skill_id").and_then(|x| x.as_str());
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            let res = hbllm_hcir_cognition::MultimodalCycleLearner::correct_name_binding_guarded(
                port.runtime_mut(),
                form_surface,
                old_cid,
                new_cid,
                ctx,
                reason,
                prov,
                skill_id,
                Some(&guard),
            );
            let _ = state.sync_auth_and_host();
            match res {
                Ok(()) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &serde_json::json!({
                        "corrected": true,
                        "form_surface": form_surface,
                        "old_concept_id": old_cid,
                        "new_concept_id": new_cid,
                    }),
                ),
                Err(e) if is_auth_or_policy_err(&e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e)
                    if e.contains("idempotency_conflict")
                        || e.contains("idempotency_evicted")
                        || e.contains("replay_target_inactive")
                        || e.contains("obs_id_conflict") =>
                {
                    write_json(
                        &mut stream,
                        409,
                        "Conflict",
                        &serde_json::json!({"error": e}),
                    )
                }
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("GET", "/v1/multimodal/concepts") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let include_inactive = qp
                .get("include_inactive")
                .is_some_and(|v| v == "true" || v == "1");
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let mut items = Vec::new();
            for node in snap.nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_CONCEPT) {
                if !include_inactive && node.lifecycle != hbllm_hcir_cognition::VALIDITY_ACTIVE {
                    continue;
                }
                if let Ok(rec) = hbllm_hcir_cognition::node_to_concept(node) {
                    let cid = hbllm_hcir_cognition::concept_node_id(&rec.concept_id);
                    let forms: Vec<serde_json::Value> =
                        hbllm_hcir_cognition::lookup_forms_for_concept(&snap, &cid)
                            .into_iter()
                            .map(|f| {
                                serde_json::json!({
                                    "form_id": f.form_id,
                                    "modality": f.modality,
                                    "surface": f.surface,
                                    "language_tag": f.language_tag,
                                    "script_tag": f.script_tag,
                                })
                            })
                            .collect();
                    items.push(serde_json::json!({
                        "concept_id": cid,
                        "lifecycle": node.lifecycle,
                        "confidence": rec.confidence,
                        "provisional": rec.provisional,
                        "member_count": rec.member_count,
                        "visual_count": rec.visual_count,
                        "audio_count": rec.audio_count,
                        "sensor_count": rec.sensor_count,
                        "visual_prototype_count": rec.visual_prototypes.len().max(usize::from(!rec.visual_prototype.is_empty())),
                        "audio_prototype_count": rec.audio_prototypes.len().max(usize::from(!rec.audio_prototype.is_empty())),
                        "sensor_unit": rec.sensor_unit,
                        "sensor_mean": rec.sensor_mean,
                        "sensor_uncertainty": rec.sensor_uncertainty,
                        "independent_sources": rec.independent_sources,
                        "contradiction_count": rec.contradiction_count,
                        "prediction_hits": rec.prediction_hits,
                        "prediction_total": rec.prediction_total,
                        "merged_into": rec.merged_into,
                        "split_from": rec.split_from,
                        "forms": forms,
                    }));
                }
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"concepts": items, "count": items.len()}),
            )
        }
        ("GET", "/v1/multimodal/evidence") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let include_inactive = qp
                .get("include_inactive")
                .is_some_and(|v| v == "true" || v == "1");
            let filter_cid = qp
                .get("concept_id")
                .map(|c| hbllm_hcir_cognition::concept_node_id(c));
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let is_active_concept = |cid: &str| {
                snap.get_node(cid)
                    .is_some_and(|n| n.lifecycle == hbllm_hcir_cognition::VALIDITY_ACTIVE)
            };
            if let Some(ref cid) = filter_cid {
                if !include_inactive && !is_active_concept(cid) {
                    return write_json(
                        &mut stream,
                        200,
                        "OK",
                        &serde_json::json!({"evidence": [], "count": 0}),
                    );
                }
            }
            let active_obs_set: BTreeSet<String> = snap
                .edges
                .values()
                .filter(|e| e.edge_type == hbllm_hcir_cognition::EDGE_TYPE_OBSERVED_AS)
                .filter(|e| {
                    include_inactive
                        || e.properties
                            .get("validity_state")
                            .map(String::as_str)
                            .unwrap_or(hbllm_hcir_cognition::VALIDITY_ACTIVE)
                            == hbllm_hcir_cognition::VALIDITY_ACTIVE
                })
                .filter(|e| {
                    e.targets
                        .first()
                        .is_some_and(|t| include_inactive || is_active_concept(t))
                })
                .filter(|e| {
                    filter_cid.as_ref().is_none_or(|cid| {
                        e.targets.first().map(String::as_str) == Some(cid.as_str())
                    })
                })
                .filter_map(|e| e.sources.first().cloned())
                .collect();
            let mut records = Vec::new();
            for node in snap.nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_OBSERVATION) {
                if !active_obs_set.contains(&node.id) {
                    continue;
                }
                if !include_inactive && node.lifecycle != hbllm_hcir_cognition::VALIDITY_ACTIVE {
                    continue;
                }
                if let Ok(rec) = hbllm_hcir_cognition::node_to_observation(node) {
                    records.push(serde_json::json!({
                        "obs_id": rec.obs_id,
                        "source_id": rec.source_id,
                        "modality": rec.modality,
                        "acquisition_ms": rec.acquisition_ms,
                        "clock_domain": rec.clock_domain,
                        "unit": rec.unit,
                        "uncertainty": rec.uncertainty,
                        "sensor_value": rec.sensor_value,
                        "payload_digest": rec.payload_digest,
                        "allowed_use": rec.allowed_use,
                    }));
                }
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"evidence": records, "count": records.len()}),
            )
        }
        ("GET", "/v1/multimodal/relationships") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let include_inactive = qp
                .get("include_inactive")
                .is_some_and(|v| v == "true" || v == "1");
            let filter_cid = qp
                .get("concept_id")
                .map(|c| hbllm_hcir_cognition::concept_node_id(c));
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let mut edges = Vec::new();
            for e in snap.edges.values() {
                if !matches!(
                    e.edge_type.as_str(),
                    hbllm_hcir_cognition::EDGE_TYPE_NAMED_BY
                        | hbllm_hcir_cognition::EDGE_TYPE_OBSERVED_AS
                        | hbllm_hcir_cognition::EDGE_TYPE_CO_OCCURS_WITH
                        | hbllm_hcir_cognition::EDGE_TYPE_MERGED_INTO
                        | hbllm_hcir_cognition::EDGE_TYPE_SPLIT_FROM
                        | hbllm_hcir_cognition::EDGE_TYPE_HAS_PRONUNCIATION
                        | hbllm_hcir_cognition::EDGE_TYPE_SUPERSEDES
                        | hbllm_hcir_cognition::EDGE_TYPE_DEPENDS_ON
                ) {
                    continue;
                }
                if !include_inactive {
                    if e.properties
                        .get("validity_state")
                        .map(String::as_str)
                        .unwrap_or(hbllm_hcir_cognition::VALIDITY_ACTIVE)
                        != hbllm_hcir_cognition::VALIDITY_ACTIVE
                    {
                        continue;
                    }
                    let touches_inactive_concept =
                        e.sources.iter().chain(e.targets.iter()).any(|id| {
                            id.starts_with("concept:")
                                && snap.get_node(id).is_some_and(|n| {
                                    n.lifecycle != hbllm_hcir_cognition::VALIDITY_ACTIVE
                                })
                        });
                    if touches_inactive_concept {
                        continue;
                    }
                }
                if let Some(ref cid) = filter_cid {
                    let touches =
                        e.sources.iter().any(|s| s == cid) || e.targets.iter().any(|t| t == cid);
                    if !touches {
                        continue;
                    }
                }
                edges.push(serde_json::json!({
                    "id": e.id,
                    "edge_type": e.edge_type,
                    "sources": e.sources,
                    "targets": e.targets,
                    "weight": e.weight,
                    "properties": e.properties,
                }));
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"relationships": edges, "count": edges.len()}),
            )
        }
        ("POST", "/v1/video/submit") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let stream_id = match v.get("stream_id").and_then(|x| x.as_str()) {
                Some(s) if !s.trim().is_empty() && s.len() <= 256 => s.to_string(),
                _ => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": "non-empty stream_id string (<=256 bytes) required"}),
                    )
                }
            };
            let frames_arr = match v.get("frames").and_then(|x| x.as_array()) {
                Some(a) => a,
                None => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": "frames array required"}),
                    )
                }
            };
            if frames_arr.len() > hbllm_hcir_cognition::MAX_DEFAULT_FRAMES {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "frames array exceeds max bound"}),
                );
            }
            let mut frames = Vec::with_capacity(frames_arr.len());
            for (fi, fv) in frames_arr.iter().enumerate() {
                let b64 = match fv.get("rgba_base64").and_then(|x| x.as_str()) {
                    Some(s) => s,
                    None => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": format!("frame {fi} missing rgba_base64")}),
                        )
                    }
                };
                let width_u64 = match fv.get("width").and_then(|x| x.as_u64()) {
                    Some(n) if n > 0 && n <= hbllm_hcir_cognition::MAX_DEFAULT_DIM as u64 => n,
                    _ => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": format!("frame {fi} invalid or missing width")}),
                        )
                    }
                };
                let height_u64 = match fv.get("height").and_then(|x| x.as_u64()) {
                    Some(n) if n > 0 && n <= hbllm_hcir_cognition::MAX_DEFAULT_DIM as u64 => n,
                    _ => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": format!("frame {fi} invalid or missing height")}),
                        )
                    }
                };
                let pts_ms = match fv.get("pts_ms") {
                    None => (fi as i64).saturating_mul(100),
                    Some(pv) => match pv.as_i64() {
                        Some(n) => n,
                        None => {
                            return write_json(
                                &mut stream,
                                400,
                                "Bad Request",
                                &serde_json::json!({"error": format!("frame {fi} pts_ms must be integer")}),
                            )
                        }
                    },
                };
                let frame_seq = match fv.get("frame_seq") {
                    None => fi as u64,
                    Some(sv) => match sv.as_u64() {
                        Some(n) => n,
                        None => {
                            return write_json(
                                &mut stream,
                                400,
                                "Bad Request",
                                &serde_json::json!({"error": format!("frame {fi} frame_seq must be unsigned integer")}),
                            )
                        }
                    },
                };
                let rgba = match base64_decode(b64) {
                    Ok(b) => b,
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": e}),
                        )
                    }
                };
                let kf_opt = fv.get("keyframe").and_then(|x| x.as_bool());
                frames.push(hbllm_hcir_cognition::VideoFramePixel {
                    pts_ms,
                    frame_seq,
                    keyframe: kf_opt.unwrap_or(false),
                    discontinuity: fv
                        .get("discontinuity")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false),
                    width: width_u64 as u32,
                    height: height_u64 as u32,
                    rgba,
                    keyframe_state: hbllm_hcir_cognition::KeyframeState::from_option(kf_opt),
                    ..Default::default()
                });
            }
            let parse_str_list_strict = |key: &str| -> Result<Vec<String>, String> {
                match v.get(key) {
                    None => Ok(Vec::new()),
                    Some(x) => {
                        let arr = x
                            .as_array()
                            .ok_or_else(|| format!("{key} must be array of strings"))?;
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item
                                .as_str()
                                .ok_or_else(|| format!("{key} elements must be strings"))?;
                            out.push(s.to_string());
                        }
                        Ok(out)
                    }
                }
            };
            let audio_obs_refs = match parse_str_list_strict("audio_obs_refs") {
                Ok(a) => a,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let sensor_obs_refs = match parse_str_list_strict("sensor_obs_refs") {
                Ok(a) => a,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let packet = hbllm_hcir_cognition::VideoClipPacket {
                stream_id: stream_id.clone(),
                source_clock: v
                    .get("source_clock")
                    .and_then(|x| x.as_str())
                    .unwrap_or("mono")
                    .to_string(),
                source_id: v
                    .get("source_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("http_video")
                    .to_string(),
                allowed_use: v
                    .get("allowed_use")
                    .and_then(|x| x.as_str())
                    .unwrap_or("learning")
                    .to_string(),
                provenance: v
                    .get("provenance")
                    .and_then(|x| x.as_str())
                    .unwrap_or("http_video")
                    .to_string(),
                audio_obs_refs,
                sensor_obs_refs,
                finalize_stream: v
                    .get("finalize_stream")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(true),
                frames,
                ..Default::default()
            };
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let job_key = format!(
                "{}:{}",
                port.workspace().partition().canonical_id(),
                stream_id
            );
            let sess = hbllm_hcir_cognition::VideoStreamSession::new(
                hbllm_hcir_cognition::VideoStreamConfig::default(),
            );
            let pre_cancelled = state
                .video_cancel_flags
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&job_key)
                .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst));
            if pre_cancelled {
                sess.cancel();
            } else {
                state
                    .video_cancel_flags
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(job_key.clone(), sess.cancel_handle());
            }
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            let res = sess.ingest_clip(port.runtime_mut(), &packet, Some(&guard));
            let _ = state.sync_auth_and_host();
            match res {
                Ok(rep) => {
                    let status_str = match rep.job_state {
                        hbllm_hcir_cognition::VideoJobState::Running => "running",
                        hbllm_hcir_cognition::VideoJobState::Completed => "completed",
                        hbllm_hcir_cognition::VideoJobState::Cancelled => "cancelled",
                        hbllm_hcir_cognition::VideoJobState::CancellationRequested => {
                            "cancellation_requested"
                        }
                        hbllm_hcir_cognition::VideoJobState::Erased => "erased",
                        hbllm_hcir_cognition::VideoJobState::Failed => "failed",
                        hbllm_hcir_cognition::VideoJobState::Pending => "pending",
                    };
                    let snn_visual_gate = {
                        let persisted_prev = port
                            .read_operational()
                            .map(|o| o.snn_media_gate)
                            .unwrap_or_default();
                        let (fired, urgent, last_event, snap_tel) = {
                            let gate_key = partition_media_key(claims.key());
                            let mut gates = state
                                .snn_media_gates
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            if gates.len() >= 256 && !gates.contains_key(&gate_key) {
                                if let Some(first_k) = gates.keys().next().cloned() {
                                    gates.remove(&first_k);
                                }
                            }
                            let mg = gates.entry(gate_key).or_default();
                            mg.hydrate_if_needed(&persisted_prev);
                            let mut fired = 0u64;
                            let mut urgent = 0u64;
                            let mut last_event: Option<String> = None;
                            if rep.frames_processed > 0 {
                                for f in &packet.frames {
                                    let dec = mg.gate_vision(f.width, f.height, &f.rgba);
                                    if dec.should_process {
                                        fired += 1;
                                        last_event = Some(format!("{:?}", dec.event_type));
                                        if matches!(
                                            dec.processing_level,
                                            PerceptionProcessingLevel::Urgent
                                        ) {
                                            urgent += 1;
                                        }
                                    }
                                }
                            }
                            (fired, urgent, last_event, mg.telemetry.clone())
                        };
                        let persisted = if rep.frames_processed > 0 {
                            port.update_snn_media_gate(OperationPermission::LearningWrite, snap_tel)
                                .is_ok()
                        } else {
                            false
                        };
                        serde_json::json!({
                            "frames_evaluated": packet.frames.len(),
                            "frames_fired": fired,
                            "urgent_frames": urgent,
                            "last_event": last_event,
                            "persisted": persisted,
                        })
                    };
                    // P0.5 #2: Bounded job summary (zero raw pattern cached in memory!), evict handle on terminal!
                    let summary = serde_json::json!({
                        "stream_id": rep.stream_id,
                        "status": status_str,
                        "stream_generation": rep.stream_generation,
                        "scene_generation": rep.scene_generation,
                        "frames_processed": rep.frames_processed,
                        "frames_deduplicated": rep.frames_deduplicated,
                        "cuts_detected": rep.cuts_detected,
                        "track_count": rep.tracks.len(),
                        "event_count": rep.events.len(),
                        "pattern_id": rep.pattern.as_ref().map(|p| &p.pattern_id),
                        "snn_visual_gate": snn_visual_gate,
                    });
                    if matches!(
                        rep.job_state,
                        hbllm_hcir_cognition::VideoJobState::Completed
                            | hbllm_hcir_cognition::VideoJobState::Cancelled
                            | hbllm_hcir_cognition::VideoJobState::Erased
                            | hbllm_hcir_cognition::VideoJobState::Failed
                    ) {
                        state
                            .video_cancel_flags
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&job_key);
                    }
                    let mut jobs_g = state.video_jobs.lock().unwrap_or_else(|e| e.into_inner());
                    if jobs_g.len() >= 256 {
                        if let Some(first_k) = jobs_g.keys().next().cloned() {
                            jobs_g.remove(&first_k);
                        }
                    }
                    jobs_g.insert(job_key, summary.clone());
                    drop(jobs_g);
                    write_json(&mut stream, 200, "OK", &summary)
                }
                Err(hbllm_hcir_cognition::VideoError::Cancelled) => {
                    state
                        .video_cancel_flags
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&job_key);
                    let summary =
                        serde_json::json!({"stream_id": stream_id, "status": "cancelled"});
                    state
                        .video_jobs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(job_key, summary.clone());
                    write_json(&mut stream, 409, "Conflict", &summary)
                }
                Err(hbllm_hcir_cognition::VideoError::Conflict(e)) => write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": e}),
                ),
                Err(hbllm_hcir_cognition::VideoError::InvalidState(e)) => write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": e}),
                ),
                Err(hbllm_hcir_cognition::VideoError::UnknownJob(e)) => write_json(
                    &mut stream,
                    404,
                    "Not Found",
                    &serde_json::json!({"error": e}),
                ),
                Err(hbllm_hcir_cognition::VideoError::PolicyDenied(e)) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e.to_string()}),
                ),
            }
        }
        ("GET", "/v1/video/status") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let stream_id = qp.get("stream_id").map(String::as_str).unwrap_or("");
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let job_key = format!(
                "{}:{}",
                port.workspace().partition().canonical_id(),
                stream_id
            );
            // P0.5 #2: Derive status from DURABLE state first (never return stale cache after erase/restart!).
            let job = hbllm_hcir_cognition::get_stream_state(port.runtime(), stream_id)
                .ok()
                .flatten()
                .map(|st| {
                    serde_json::json!({
                        "stream_id": st.stream_id,
                        "status": st.job_state,
                        "stream_generation": st.stream_generation,
                        "scene_generation": st.scene_generation,
                        "legacy_sealed": st.legacy_sealed,
                    })
                })
                .or_else(|| {
                    state
                        .video_jobs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&job_key)
                        .cloned()
                });
            match job {
                Some(j) => write_json(&mut stream, 200, "OK", &j),
                None => write_json(
                    &mut stream,
                    404,
                    "Not Found",
                    &serde_json::json!({"error": "unknown stream_id"}),
                ),
            }
        }
        ("POST", "/v1/video/cancel") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let stream_id = v.get("stream_id").and_then(|x| x.as_str()).unwrap_or("");
            if stream_id.is_empty() {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "stream_id required"}),
                );
            }
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let job_key = format!(
                "{}:{}",
                port.workspace().partition().canonical_id(),
                stream_id
            );
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            // P0.5 #1: Check durable terminal state BEFORE signaling active handle!
            let durable_terminal =
                hbllm_hcir_cognition::get_stream_state(port.runtime(), stream_id)
                    .ok()
                    .flatten()
                    .is_some_and(|st| {
                        matches!(
                            st.job_state,
                            hbllm_hcir_cognition::VideoJobState::Completed
                                | hbllm_hcir_cognition::VideoJobState::Erased
                        )
                    });
            let cached_status = state
                .video_jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&job_key)
                .and_then(|j| j.get("status").and_then(|s| s.as_str()).map(String::from));
            if durable_terminal || matches!(cached_status.as_deref(), Some("completed" | "erased"))
            {
                return write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": "cannot cancel completed or erased stream"}),
                );
            }
            let active_handle = state
                .video_cancel_flags
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&job_key)
                .cloned();
            let res = hbllm_hcir_cognition::cancel_stream_job(
                port.runtime_mut(),
                stream_id,
                Some(&guard),
            );
            let _ = state.sync_auth_and_host();
            if res.is_ok() {
                if let Some(h) = &active_handle {
                    h.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }
            match res {
                Ok(_) => {
                    let out = serde_json::json!({"stream_id": stream_id, "status": "cancelled"});
                    state
                        .video_jobs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(job_key, out.clone());
                    write_json(&mut stream, 200, "OK", &out)
                }
                Err(hbllm_hcir_cognition::VideoError::UnknownJob(_)) if active_handle.is_some() => {
                    let out = serde_json::json!({"stream_id": stream_id, "status": "cancellation_requested"});
                    state
                        .video_jobs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(job_key, out.clone());
                    write_json(&mut stream, 200, "OK", &out)
                }
                Err(hbllm_hcir_cognition::VideoError::UnknownJob(e)) => write_json(
                    &mut stream,
                    404,
                    "Not Found",
                    &serde_json::json!({"error": e}),
                ),
                Err(hbllm_hcir_cognition::VideoError::InvalidState(e)) => write_json(
                    &mut stream,
                    409,
                    "Conflict",
                    &serde_json::json!({"error": e}),
                ),
                Err(hbllm_hcir_cognition::VideoError::PolicyDenied(e)) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e.to_string()}),
                ),
            }
        }
        ("GET", "/v1/video/patterns") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let filter_sid = qp.get("stream_id").map(String::as_str);
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let patterns = hbllm_hcir_cognition::list_active_motion_patterns(&snap, filter_sid);
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"patterns": patterns, "count": patterns.len()}),
            )
        }
        ("GET", "/v1/video/events") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let qp = parse_query_map(query);
            let filter_sid = qp.get("stream_id").map(String::as_str);
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let events = hbllm_hcir_cognition::list_active_motion_events(&snap, filter_sid);
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"events": events, "count": events.len()}),
            )
        }
        ("POST", "/v1/video/erase") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::LearningWrite) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let stream_id = v.get("stream_id").and_then(|x| x.as_str()).unwrap_or("");
            if stream_id.is_empty() {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "stream_id required"}),
                );
            }
            let mut port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let guard =
                || state.check_in_tx_learning_guard(&claims, OperationPermission::LearningWrite);
            let res = hbllm_hcir_cognition::erase_stream_evidence(
                port.runtime_mut(),
                stream_id,
                Some(&guard),
            );
            let _ = state.sync_auth_and_host();
            match res {
                Ok(erased_nodes) => {
                    let job_key = format!(
                        "{}:{}",
                        port.workspace().partition().canonical_id(),
                        stream_id
                    );
                    state
                        .video_cancel_flags
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&job_key);
                    state
                        .video_jobs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            job_key,
                            serde_json::json!({"stream_id": stream_id, "status": "erased"}),
                        );
                    write_json(
                        &mut stream,
                        200,
                        "OK",
                        &serde_json::json!({"stream_id": stream_id, "erased_nodes": erased_nodes}),
                    )
                }
                Err(hbllm_hcir_cognition::VideoError::PolicyDenied(e)) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                ),
                Err(e) => write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": e.to_string()}),
                ),
            }
        }
        ("GET", "/v1/studio/graph") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("workspace unavailable: {e}")}),
                    );
                }
            };
            let rv = port.read_view();
            if let Err(e) = port.verify_disk_healthy() {
                return write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            let node_count = match rv.node_count() {
                Ok(n) => n,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    );
                }
            };
            let edge_count = match rv.edge_count() {
                Ok(n) => n,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    );
                }
            };
            let revision = match port.runtime().tx_revision() {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    );
                }
            };
            let doc_count = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .read_scoped(&rv)
                .doc_count();
            let summary = serde_json::json!({
                "node_count": node_count,
                "edge_count": edge_count,
                "revision": revision,
                "doc_count": doc_count,
            });
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "graph": summary, "items": [summary]}),
            )
        }
        ("GET", "/v1/studio/skills") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let skills = match port.active_skills() {
                Ok(s) => s,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let items: Vec<serde_json::Value> = skills
                .into_iter()
                .map(|s| {
                    serde_json::json!({
                        "skill_id": s.skill_id,
                        "base_generation": s.base_generation,
                        "active": s.active,
                        "negative_evidence_count": s.negative_evidence_count,
                        "dependencies": s.dependencies,
                    })
                })
                .collect();
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "count": items.len(), "items": items}),
            )
        }
        ("GET", "/v1/studio/snn") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            if let Err(e) = require_permission(&claims, OperationPermission::StateRead) {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e}),
                );
            }
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let replay_count = port.durable_replay_count().unwrap_or(0);
            let media_gate = serde_json::to_value(&ops.snn_media_gate).unwrap_or_default();
            let telemetry = serde_json::json!({
                "durable_turns": replay_count,
                "total_reward": ops.feedback_gate.total_reward,
                "rule_updates": ops.feedback_gate.rule_updates,
                "promotion_count": ops.feedback_gate.promotion_count,
                "diagnostic_observations": ops.feedback_gate.diagnostic_observations,
                "receipt_inbox_seen": ops.receipt_inbox.seen_count(),
                "consolidation_runs": ops.consolidation_runs,
                "media_gate": media_gate,
            });
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "telemetry": telemetry, "items": [telemetry]}),
            )
        }
        ("GET", "/v1/studio/traces") => {
            let claims = match verify_auth(false) {
                Ok(c) => c,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let port = match state.open_workspace_for_grant(&claims) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    );
                }
            };
            let mailbox_count = ops.mailboxes.len();
            let mut items = ops.proactive_alerts;
            for iv in ops.interventions.into_values() {
                items.push(serde_json::to_value(iv).unwrap_or_default());
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({
                    "endpoint": path,
                    "mailbox_count": mailbox_count,
                    "count": items.len(),
                    "items": items
                }),
            )
        }
        ("GET", "/v1/plugins") => {
            let grant = match verify_auth(false) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let installed = match state
                .plugins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .list_installed_for_namespace_checked(&grant.key().tenant_id)
            {
                Ok(list) => list,
                Err(pe) => {
                    return write_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &serde_json::json!({"error": pe.to_string(), "stage": pe.stage}),
                    );
                }
            };
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({
                    "adapters": adapter_disposition_manifest(),
                    "plugin_groups": crate::plugins::all_41_plugin_groups(),
                    "installed": installed,
                }),
            )
        }
        ("GET", "/v1/admin/tenants") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let mut map: BTreeMap<String, (BTreeSet<String>, BTreeSet<String>)> = BTreeMap::new();
            for s in state
                .auth
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_sessions()
            {
                let entry = map.entry(s.key.tenant_id).or_default();
                entry.0.insert(s.key.workspace_id);
                entry.1.insert(s.key.principal_id);
            }
            for k in state
                .admin_directory
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .partitions
                .iter()
            {
                let entry = map.entry(k.tenant_id.clone()).or_default();
                entry.0.insert(k.workspace_id.clone());
                entry.1.insert(k.principal_id.clone());
            }
            let items: Vec<serde_json::Value> = map
                .into_iter()
                .map(|(tenant_id, (workspaces, principals))| {
                    serde_json::json!({
                        "tenant_id": tenant_id,
                        "workspaces": workspaces,
                        "principals": principals,
                    })
                })
                .collect();
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "count": items.len(), "items": items}),
            )
        }
        ("GET", "/v1/admin/interventions") => {
            let admin_grant = match verify_auth(true) {
                Ok(g) => g,
                Err((code, msg)) => {
                    return write_json(
                        &mut stream,
                        code,
                        "Error",
                        &serde_json::json!({"error": msg}),
                    );
                }
            };
            let keys: Vec<SessionKey> = state
                .admin_directory
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .partitions
                .iter()
                .cloned()
                .collect();
            let mut items: Vec<InterventionRecord> = Vec::new();
            for k in keys {
                match state.read_operational_for_admin_audit(&admin_grant, &k) {
                    Ok(ops) => items.extend(ops.interventions.into_values()),
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            500,
                            "Internal Server Error",
                            &serde_json::json!({"error": e}),
                        );
                    }
                }
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"endpoint": path, "items": items}),
            )
        }
        ("POST", "/v1/admin/revoke") => {
            if let Err((code, msg)) = verify_auth(true) {
                return write_json(
                    &mut stream,
                    code,
                    "Error",
                    &serde_json::json!({"error": msg}),
                );
            }
            let v = match parse_json_object(&body, false) {
                Ok(v) => v,
                Err(msg) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": msg}),
                    )
                }
            };
            let key = SessionKey {
                tenant_id: v
                    .get("tenant_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                workspace_id: v
                    .get("workspace_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                principal_id: v
                    .get("principal_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
            };
            if let Err(e) = state.revoke_principal_now(key.clone()) {
                return write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            write_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"revoked": true, "key": key}),
            )
        }
        _ => {
            if let Some((ep, path_params)) = find_entrypoint("HTTP", method, path) {
                let claims_opt = if ep.auth_required {
                    match verify_auth(ep.admin_only) {
                        Ok(c) => Some(c),
                        Err((code, msg)) => {
                            return write_json(
                                &mut stream,
                                code,
                                "Error",
                                &serde_json::json!({"error": msg}),
                            );
                        }
                    }
                } else {
                    None
                };
                if let (Some(ref c), Some(param_tid)) = (&claims_opt, path_params.get("tenant_id"))
                {
                    if param_tid != &c.key().tenant_id && !c.is_admin() {
                        return write_json(
                            &mut stream,
                            403,
                            "Forbidden",
                            &serde_json::json!({"error": "cross-tenant access denied"}),
                        );
                    }
                }
                let reply = dispatch_catalog_http_real_with_content_type(
                    state,
                    ep,
                    path_params,
                    query,
                    claims_opt.as_ref(),
                    content_type_hdr.as_deref(),
                    &body,
                    now_ms(),
                );
                return write_raw(
                    &mut stream,
                    reply.code,
                    reply.reason,
                    reply.content_type,
                    &reply.body,
                );
            }
            write_json(
                &mut stream,
                404,
                "Not Found",
                &serde_json::json!({"error": "not found"}),
            )
        }
    }
}

fn handle_ws_session(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    state: &NodeServerState,
    path: &str,
    grant: &VerifiedGrant,
) -> Result<(), String> {
    let key = grant.key();
    let conn_id = state.next_seq();
    let mut frame_seq: u64 = 0;
    let mut cancelled_ids: BTreeSet<String> = BTreeSet::new();
    loop {
        let mut hdr = [0u8; 2];
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        if state.verify_grant_live(grant, now_ms()).is_err() {
            let err_frame = ws_encode_text_frame(
                &serde_json::json!({"path": path, "type": "error", "code": "unauthorized", "error": "grant revoked or expired", "transport": "ws"})
                    .to_string(),
            );
            let _ = stream.write_all(&err_frame);
            let _ = stream.write_all(&[0x88, 0x00]);
            let _ = stream.flush();
            break;
        }
        let opcode = hdr[0] & 0x0F;
        if opcode == 0x08 {
            let _ = stream.write_all(&[0x88, 0x00]);
            let _ = stream.flush();
            break;
        }
        frame_seq = frame_seq.saturating_add(1);
        if frame_seq > 1024 {
            let bp = ws_encode_text_frame(
                &serde_json::json!({"path": path, "type": "error", "code": "backpressure", "error": "session frame limit exceeded"})
                    .to_string(),
            );
            let _ = stream.write_all(&bp);
            let _ = stream.flush();
            break;
        }
        let masked = (hdr[1] & 0x80) != 0;
        let len_code = hdr[1] & 0x7F;
        let ext_len = match len_code {
            0..=125 => len_code as usize,
            126 => {
                let mut b = [0u8; 2];
                reader.read_exact(&mut b).map_err(|e| e.to_string())?;
                u16::from_be_bytes(b) as usize
            }
            _ => {
                let mut b = [0u8; 8];
                reader.read_exact(&mut b).map_err(|e| e.to_string())?;
                u64::from_be_bytes(b) as usize
            }
        };
        if ext_len > 1024 * 1024 {
            let bp = ws_encode_text_frame(
                &serde_json::json!({"path": path, "type": "error", "code": "payload_too_large", "max_bytes": 1024 * 1024})
                    .to_string(),
            );
            let _ = stream.write_all(&bp);
            let _ = stream.flush();
            break;
        }
        let mut full = Vec::with_capacity(2 + 8 + 4 + ext_len);
        full.extend_from_slice(&hdr);
        if len_code == 126 {
            full.extend_from_slice(&(ext_len as u16).to_be_bytes());
        } else if len_code == 127 {
            full.extend_from_slice(&(ext_len as u64).to_be_bytes());
        }
        let rest_len = (if masked { 4 } else { 0 }) + ext_len;
        let mut rest = vec![0u8; rest_len];
        if rest_len > 0 {
            reader.read_exact(&mut rest).map_err(|e| e.to_string())?;
        }
        full.extend_from_slice(&rest);
        // RFC 6455 Ping -> Pong
        if opcode == 0x09 {
            let _ = stream.write_all(&[0x8A, 0x00]);
            let _ = stream.flush();
            continue;
        }
        // RFC 6455 Binary frame -> explicit ack with BLAKE3 digest (audio/sensor stream)
        if opcode == 0x02 {
            let payload_off = full.len() - ext_len;
            let raw_bytes = if masked {
                let mask_start = payload_off - 4;
                let mask = &full[mask_start..payload_off];
                full[payload_off..]
                    .iter()
                    .enumerate()
                    .map(|(i, b)| b ^ mask[i % 4])
                    .collect::<Vec<u8>>()
            } else {
                full[payload_off..].to_vec()
            };
            let digest = blake3::hash(&raw_bytes).to_hex().to_string();
            let ack = ws_encode_text_frame(
                &serde_json::json!({
                    "path": path,
                    "type": "binary_ack",
                    "seq": frame_seq,
                    "bytes": raw_bytes.len(),
                    "blake3": digest,
                    "transport": "ws",
                })
                .to_string(),
            );
            stream.write_all(&ack).map_err(|e| e.to_string())?;
            stream.flush().map_err(|e| e.to_string())?;
            continue;
        }
        if let Ok(text) = ws_decode_text_frame(&full) {
            if let Ok(cmd) = serde_json::from_str::<serde_json::Value>(&text) {
                let op = cmd
                    .get("op")
                    .or_else(|| cmd.get("type"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                match op {
                    "turn" => {
                        let q = cmd.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        // Unique per-frame request identity when caller omits idempotency_key (`W03`).
                        let ikey = cmd
                            .get("idempotency_key")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| {
                                let h = blake3::hash(
                                    format!("{conn_id}:{frame_seq}:{}:{q}", now_ms()).as_bytes(),
                                )
                                .to_hex();
                                format!("ws:{conn_id}:{frame_seq}:{}", &h[..8])
                            });
                        if cancelled_ids.contains(&ikey) {
                            let cframe = ws_encode_text_frame(
                                &serde_json::json!({"path": path, "type": "cancelled", "request_id": ikey, "transport": "ws"})
                                    .to_string(),
                            );
                            stream.write_all(&cframe).map_err(|e| e.to_string())?;
                            stream.flush().map_err(|e| e.to_string())?;
                            continue;
                        }
                        let partial = ws_encode_text_frame(
                            &serde_json::json!({
                                "path": path,
                                "op": "turn",
                                "type": "partial",
                                "seq": frame_seq,
                                "request_id": ikey,
                                "status": "processing",
                                "transport": "ws",
                            })
                            .to_string(),
                        );
                        stream.write_all(&partial).map_err(|e| e.to_string())?;
                        stream.flush().map_err(|e| e.to_string())?;

                        let final_json = match state.dialogue_process(grant, &ikey, q) {
                            Ok(rcpt) => serde_json::json!({
                                "path": path,
                                "op": "turn",
                                "type": "final",
                                "seq": frame_seq,
                                "request_id": ikey,
                                "tenant_id": key.tenant_id,
                                "workspace_id": key.workspace_id,
                                "receipt": rcpt,
                                "transport": "ws",
                            }),
                            Err(e) => serde_json::json!({
                                "path": path,
                                "op": "turn",
                                "type": "error",
                                "request_id": ikey,
                                "error": e,
                                "transport": "ws",
                            }),
                        };
                        let frame = ws_encode_text_frame(&final_json.to_string());
                        stream.write_all(&frame).map_err(|e| e.to_string())?;
                        stream.flush().map_err(|e| e.to_string())?;
                    }
                    "cancel" => {
                        let rid = cmd
                            .get("request_id")
                            .or_else(|| cmd.get("idempotency_key"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !rid.is_empty() && cancelled_ids.len() < 256 {
                            cancelled_ids.insert(rid.clone());
                        }
                        let frame = ws_encode_text_frame(
                            &serde_json::json!({"path": path, "type": "cancelled", "request_id": rid, "transport": "ws"})
                                .to_string(),
                        );
                        stream.write_all(&frame).map_err(|e| e.to_string())?;
                        stream.flush().map_err(|e| e.to_string())?;
                    }
                    "ping" => {
                        let frame = ws_encode_text_frame(
                            &serde_json::json!({"path": path, "op": "pong", "type": "pong", "seq": frame_seq, "transport": "ws"})
                                .to_string(),
                        );
                        stream.write_all(&frame).map_err(|e| e.to_string())?;
                        stream.flush().map_err(|e| e.to_string())?;
                    }
                    other => {
                        let frame = ws_encode_text_frame(
                            &serde_json::json!({
                                "path": path,
                                "type": "error",
                                "code": "unsupported_op",
                                "op": other,
                                "transport": "ws",
                            })
                            .to_string(),
                        );
                        stream.write_all(&frame).map_err(|e| e.to_string())?;
                        stream.flush().map_err(|e| e.to_string())?;
                    }
                }
            } else {
                let frame = ws_encode_text_frame(
                    &serde_json::json!({
                        "path": path,
                        "type": "error",
                        "code": "invalid_json",
                        "transport": "ws",
                    })
                    .to_string(),
                );
                stream.write_all(&frame).map_err(|e| e.to_string())?;
                stream.flush().map_err(|e| e.to_string())?;
            }
        } else {
            break;
        }
    }
    Ok(())
}

fn write_json(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    val: &serde_json::Value,
) -> Result<(), String> {
    let body = serde_json::to_string(val).map_err(|e| e.to_string())?;
    write_raw(stream, code, reason, "application/json", &body)
}

fn write_raw(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

// ── STATE-014 · ScopedEmotionState (CU-022) ─────────────────────────────────

/// Scoped emotion state entry keyed strictly by triple-key `SessionKey`.
/// Returns `None` when unloaded (never fabricates a shared global neutral default).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmotionEntry {
    pub label: String,
    pub valence: f64,
    pub arousal: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ScopedEmotionState {
    entries: std::collections::BTreeMap<SessionKey, EmotionEntry>,
}

impl ScopedEmotionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(
        &mut self,
        key: SessionKey,
        label: impl Into<String>,
        valence: f64,
        arousal: f64,
    ) -> Result<(), &'static str> {
        if !valence.is_finite() || !arousal.is_finite() {
            return Err("valence and arousal must be finite");
        }
        self.entries.insert(
            key,
            EmotionEntry {
                label: label.into(),
                valence: valence.clamp(-1.0, 1.0),
                arousal: arousal.clamp(0.0, 1.0),
            },
        );
        Ok(())
    }

    pub fn get(&self, key: &SessionKey) -> Option<&EmotionEntry> {
        self.entries.get(key)
    }

    pub fn export_entries(&self) -> Vec<(SessionKey, EmotionEntry)> {
        self.entries
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn import_entries(&mut self, rows: Vec<(SessionKey, EmotionEntry)>) {
        self.entries = rows.into_iter().collect();
    }
}
