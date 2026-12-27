//! W04 device presence leases, generation-aware heartbeats, capability-based
//! selection, and single-owner acknowledged session handoff.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::auth::VerifiedGrant;
use crate::hcir_handlers::HttpReply;
use crate::server::NodeServerState;

pub const DEFAULT_LEASE_TTL_MS: u64 = 30_000;

/// Persistent workspace-scoped client device presence lease (`W04`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevicePresenceRecord {
    pub device_id: String,
    pub device_type: String,
    pub capabilities: BTreeSet<String>,
    pub current_session_id: Option<String>,
    pub generation: u64,
    pub lease_ttl_ms: u64,
    pub lease_expires_at_ms: u64,
    pub last_heartbeat_ms: u64,
    pub active: bool,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

fn open_port(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<crate::state_persist::ScopedWorkspacePort, HttpReply> {
    state.open_workspace_for_grant(grant).map_err(|e| {
        HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        )
    })
}

pub fn handle_presence_register(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
    now_ms: u64,
) -> HttpReply {
    let Some(dev_id) = payload
        .get("device_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "missing device_id"}),
        );
    };
    let dev_type = payload
        .get("device_type")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let caps: BTreeSet<String> = payload
        .get("capabilities")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let ttl = payload
        .get("lease_ttl_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_LEASE_TTL_MS)
        .clamp(1_000, 300_000);
    let session_id = payload
        .get("current_session_id")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let did = dev_id.to_string();
    match port.mutate_operational(move |ops| {
        let next_gen = ops
            .device_presence
            .get(&did)
            .map_or(1, |prev| prev.generation.saturating_add(1));
        let rec = DevicePresenceRecord {
            device_id: did.clone(),
            device_type: dev_type,
            capabilities: caps,
            current_session_id: session_id,
            generation: next_gen,
            lease_ttl_ms: ttl,
            lease_expires_at_ms: now_ms.saturating_add(ttl),
            last_heartbeat_ms: now_ms,
            active: true,
            metadata: BTreeMap::new(),
        };
        ops.device_presence.insert(did, rec.clone());
        Ok(rec)
    }) {
        Ok(rec) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "status": "registered",
                "device_id": rec.device_id,
                "generation": rec.generation,
                "lease_expires_at_ms": rec.lease_expires_at_ms,
                "device": rec,
            }),
        ),
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        ),
    }
}

pub fn handle_presence_heartbeat(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    device_id: &str,
    payload: &serde_json::Value,
    now_ms: u64,
) -> HttpReply {
    let expected_gen = payload.get("generation").and_then(|v| v.as_u64());
    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let did = device_id.to_string();
    match port.mutate_operational(move |ops| {
        let Some(rec) = ops.device_presence.get_mut(&did) else {
            return Ok(Err((404u16, "device not registered".to_string())));
        };
        if !rec.active || now_ms > rec.lease_expires_at_ms {
            rec.active = false;
            return Ok(Err((409u16, "device lease expired".to_string())));
        }
        if let Some(eg) = expected_gen {
            if eg != rec.generation {
                return Ok(Err((
                    409u16,
                    format!("stale presence generation {eg} != {}", rec.generation),
                )));
            }
        }
        rec.last_heartbeat_ms = now_ms;
        rec.lease_expires_at_ms = now_ms.saturating_add(rec.lease_ttl_ms);
        rec.generation = rec.generation.saturating_add(1);
        Ok(Ok(rec.clone()))
    }) {
        Ok(Ok(rec)) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "status": "ok",
                "device_id": rec.device_id,
                "generation": rec.generation,
                "lease_expires_at_ms": rec.lease_expires_at_ms,
            }),
        ),
        Ok(Err((code, msg))) => HttpReply::json(
            code,
            if code == 404 { "Not Found" } else { "Conflict" },
            &serde_json::json!({"error": msg}),
        ),
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        ),
    }
}

pub fn handle_presence_active(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    now_ms: u64,
) -> HttpReply {
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let ops = match port.read_operational() {
        Ok(o) => o,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    let active: Vec<serde_json::Value> = ops
        .device_presence
        .values()
        .filter(|d| d.active && now_ms <= d.lease_expires_at_ms)
        .map(|d| {
            let age_s = now_ms.saturating_sub(d.last_heartbeat_ms) as f64 / 1000.0;
            serde_json::json!({
                "device_id": d.device_id,
                "device_type": d.device_type,
                "capabilities": d.capabilities,
                "generation": d.generation,
                "lease_expires_at_ms": d.lease_expires_at_ms,
                "age_seconds": (age_s * 10.0).round() / 10.0,
                "is_active": true,
                "current_session_id": d.current_session_id,
            })
        })
        .collect();
    let count = active.len();
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({"devices": active, "count": count}),
    )
}

pub fn handle_presence_best(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    qparams: &BTreeMap<String, String>,
    now_ms: u64,
) -> HttpReply {
    let req_caps: Vec<String> = qparams
        .get("capabilities")
        .map(|s| {
            s.split(',')
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let ops = match port.read_operational() {
        Ok(o) => o,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    let best = ops
        .device_presence
        .values()
        .filter(|d| {
            d.active
                && now_ms <= d.lease_expires_at_ms
                && req_caps.iter().all(|c| d.capabilities.contains(c))
        })
        .max_by_key(|d| (d.lease_expires_at_ms, d.generation));
    match best {
        Some(d) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "device_id": d.device_id,
                "device_type": d.device_type,
                "capabilities": d.capabilities,
                "generation": d.generation,
                "current_session_id": d.current_session_id,
            }),
        ),
        None => HttpReply::json(
            404,
            "Not Found",
            &serde_json::json!({"error": "no matching active device found"}),
        ),
    }
}

pub fn handle_presence_handoff(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
    now_ms: u64,
) -> HttpReply {
    let (Some(sid), Some(from_id), Some(to_id)) = (
        payload.get("session_id").and_then(|v| v.as_str()),
        payload.get("from_device").and_then(|v| v.as_str()),
        payload.get("to_device").and_then(|v| v.as_str()),
    ) else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "session_id, from_device, and to_device required"}),
        );
    };
    let ack = payload
        .get("ack")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ack {
        return HttpReply::json(
            409,
            "Conflict",
            &serde_json::json!({"error": "handoff requires explicit target acknowledgement (ack: true)"}),
        );
    }
    if from_id == to_id {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "from_device and to_device must differ"}),
        );
    }
    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let sid_s = sid.to_string();
    let f_s = from_id.to_string();
    let t_s = to_id.to_string();
    match port.mutate_operational(move |ops| {
        let Some(from_rec) = ops.device_presence.get(&f_s).cloned() else {
            return Ok(Err("from_device not found".to_string()));
        };
        let Some(to_rec) = ops.device_presence.get(&t_s).cloned() else {
            return Ok(Err("to_device not found".to_string()));
        };
        if !from_rec.active || now_ms > from_rec.lease_expires_at_ms {
            return Ok(Err("from_device lease expired".to_string()));
        }
        if !to_rec.active || now_ms > to_rec.lease_expires_at_ms {
            return Ok(Err("to_device lease expired".to_string()));
        }
        if from_rec.current_session_id.as_deref() != Some(sid_s.as_str()) {
            return Ok(Err(
                "from_device does not hold active authority for session_id".to_string(),
            ));
        }
        if let Some(f) = ops.device_presence.get_mut(&f_s) {
            f.current_session_id = None;
            f.generation = f.generation.saturating_add(1);
        }
        if let Some(t) = ops.device_presence.get_mut(&t_s) {
            t.current_session_id = Some(sid_s.clone());
            t.generation = t.generation.saturating_add(1);
            t.lease_expires_at_ms = now_ms.saturating_add(t.lease_ttl_ms);
        }
        let from_gen = ops
            .device_presence
            .get(&f_s)
            .map(|d| d.generation)
            .unwrap_or(0);
        let to_gen = ops
            .device_presence
            .get(&t_s)
            .map(|d| d.generation)
            .unwrap_or(0);
        Ok(Ok((from_gen, to_gen)))
    }) {
        Ok(Ok((from_gen, to_gen))) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "status": "handed_off",
                "handoff_ack": true,
                "session_id": sid,
                "from_device": from_id,
                "to_device": to_id,
                "from_generation": from_gen,
                "to_generation": to_gen,
            }),
        ),
        Ok(Err(msg)) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": msg})),
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        ),
    }
}
