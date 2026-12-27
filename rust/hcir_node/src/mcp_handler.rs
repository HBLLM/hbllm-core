//! Canonical pure-Rust MCP JSON-RPC 2.0 handler (`W03`).
//!
//! Aligns `initialize`, `tools/list`, `resources/list`, `prompts/list`, and
//! `tools/call` with `hbllm/serving/mcp_server.py` (zero hardcoded tenant IDs:
//! partition identity derives strictly from the verified live [`VerifiedGrant`]).

use std::collections::BTreeMap;

use hbllm_hcir_cognition::{FeedbackOutcome, PendingIntent};
use hbllm_hcir_vm::{BranchMode, CognitiveMode};

use crate::auth::{require_permission, OperationPermission, VerifiedGrant};
use crate::server::NodeServerState;

/// Canonical historical HBLLM MCP tool schemas matching `hbllm/serving/mcp_server.py`.
pub fn canonical_hbllm_tools() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "name": "hbllm_chat",
            "description": "Execute a durable scoped cognitive turn through the pure-Rust HCIR pipeline.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "session_id": {"type": "string", "default": "default"},
                    "idempotency_key": {"type": "string"}
                },
                "required": ["text"]
            }
        }),
        serde_json::json!({
            "name": "hbllm_memory_query",
            "description": "Search scoped workspace memories (isolated from document store).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "memory_type": {"type": "string", "default": "all"},
                    "top_k": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }),
        serde_json::json!({
            "name": "hbllm_memory_store",
            "description": "Persist a scoped memory node inside the cap_mem namespace.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "content": {"type": "string"},
                    "label": {"type": "string"},
                    "idempotency_key": {"type": "string"}
                },
                "required": ["content"]
            }
        }),
        serde_json::json!({
            "name": "hbllm_identity_get",
            "description": "Read active scoped preferences and emotion state for this grant.",
            "inputSchema": {"type": "object", "properties": {}}
        }),
        serde_json::json!({
            "name": "hbllm_identity_set",
            "description": "Persist a scoped preference key/value for this grant.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"}
                },
                "required": ["key", "value"]
            }
        }),
        serde_json::json!({
            "name": "hbllm_plan",
            "description": "Validate and topologically order a symbolic DAG plan proposal.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "steps": {"type": "array"}
                }
            }
        }),
        serde_json::json!({
            "name": "hbllm_feedback",
            "description": "Submit closed-loop feedback through the learning feedback gate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "outcome_id": {"type": "string"},
                    "reward": {"type": "number"},
                    "source_id": {"type": "string"},
                    "intent": {"type": "object"}
                },
                "required": ["outcome_id", "reward"]
            }
        }),
        serde_json::json!({
            "name": "hbllm_health",
            "description": "Return pure-Rust HCIR runtime health and capability inventory summary.",
            "inputSchema": {"type": "object", "properties": {}}
        }),
    ]
}

fn jsonrpc_ok(id: serde_json::Value, result: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn jsonrpc_err(id: serde_json::Value, code: i64, message: impl Into<String>) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message.into()},
    })
}

/// Dispatch one authenticated MCP JSON-RPC 2.0 request.
pub fn handle_mcp_request(
    state: &NodeServerState,
    claims: &VerifiedGrant,
    req: &serde_json::Value,
    now_ms: u64,
) -> (u16, serde_json::Value) {
    let id = req.get("id").cloned().unwrap_or(serde_json::json!(null));
    if let Err(e) = state.verify_grant_live(claims, now_ms) {
        return (401, jsonrpc_err(id, -32001, format!("unauthorized: {e:?}")));
    }
    let rpc_method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    match rpc_method {
        "initialize" => (
            200,
            jsonrpc_ok(
                id,
                serde_json::json!({
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "hbllm-node", "version": "0.1.0"},
                    "capabilities": {
                        "tools": {"listChanged": false},
                        "resources": {"listChanged": false},
                        "prompts": {"listChanged": false},
                    },
                }),
            ),
        ),
        "resources/list" => (
            200,
            jsonrpc_ok(
                id,
                serde_json::json!({
                    "resources": [{
                        "uri": "hcir://workspace/summary",
                        "name": "Scoped Workspace Summary",
                        "mimeType": "application/json",
                    }]
                }),
            ),
        ),
        "prompts/list" => (
            200,
            jsonrpc_ok(
                id,
                serde_json::json!({
                    "prompts": [
                        {
                            "name": "grounded_inquiry",
                            "description": "Ask a grounded question against active workspace claims.",
                            "arguments": [{"name": "question", "required": true}]
                        },
                        {
                            "name": "plan_goal",
                            "description": "Propose a dependency-ordered plan DAG for a goal.",
                            "arguments": [{"name": "goal", "required": true}]
                        }
                    ]
                }),
            ),
        ),
        "tools/list" => {
            let mut tools = canonical_hbllm_tools();
            let hbllm_tool_count = tools.len();
            let mut capability_count = 0usize;
            for name in state.capabilities.names() {
                if name == "code.python_ast" {
                    continue;
                }
                capability_count += 1;
                let mode = state
                    .capabilities
                    .preferred_mode(name)
                    .unwrap_or(CognitiveMode::ReadOnly);
                tools.push(serde_json::json!({
                    "name": name,
                    "description": "Pure-Rust HCIR capability",
                    "available": true,
                    "default_mode": mode,
                    "inputSchema": {"type": "object"},
                }));
            }
            let count = tools.len();
            (
                200,
                jsonrpc_ok(
                    id,
                    serde_json::json!({
                        "tools": tools,
                        "count": count,
                        "hbllm_tool_count": hbllm_tool_count,
                        "capability_count": capability_count,
                    }),
                ),
            )
        }
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or_default();
            let Some(name) = params
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            else {
                return (200, jsonrpc_err(id, -32602, "missing tool name"));
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));

            // Recheck live authority immediately before tool execution.
            if let Err(e) = state.verify_grant_live(claims, now_ms) {
                return (401, jsonrpc_err(id, -32001, format!("unauthorized: {e:?}")));
            }

            let out = match name {
                "hcir_health" | "hbllm_health" => serde_json::json!({
                    "status": "ok",
                    "runtime": "pure-rust",
                    "python_required": false,
                    "capabilities": state.capabilities.len(),
                }),
                "hbllm_chat" => {
                    let Some(text) = args.get("text").and_then(|v| v.as_str()) else {
                        return (
                            200,
                            jsonrpc_err(id, -32602, "hbllm_chat requires string text"),
                        );
                    };
                    let mut chat_obj = serde_json::json!({
                        "text": text,
                        "session_id": args.get("session_id").cloned().unwrap_or(serde_json::json!("default")),
                    });
                    if let Some(ik) = args.get("idempotency_key").and_then(|v| v.as_str()) {
                        chat_obj
                            .as_object_mut()
                            .unwrap()
                            .insert("idempotency_key".into(), serde_json::json!(ik));
                    }
                    let req = crate::hcir_handlers::extract_chat_request(&chat_obj, "mcp-chat");
                    match state.process_dialogue(claims, &req) {
                        Ok(receipt) => serde_json::json!({"ok": true, "receipt": receipt}),
                        Err(e) => serde_json::json!({"isError": true, "error": e}),
                    }
                }
                "hbllm_memory_query" => {
                    let rep =
                        crate::collection_handlers::handle_memory_search(state, claims, &args);
                    serde_json::from_str(&rep.body).unwrap_or(serde_json::Value::Null)
                }
                "hbllm_memory_store" => {
                    let mem_id = args
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            let h = blake3::hash(args.to_string().as_bytes()).to_hex();
                            format!("mcp_{}", &h[..12])
                        });
                    let mut cap_args = args.clone();
                    if let Some(obj) = cap_args.as_object_mut() {
                        obj.entry("id".to_string())
                            .or_insert_with(|| serde_json::json!(mem_id));
                        if let Some(c) = obj.get("content").cloned() {
                            obj.entry("value".to_string()).or_insert(c);
                        }
                    }
                    let res = state.execute_capability(
                        claims,
                        "memory.store",
                        BranchMode::Live,
                        CognitiveMode::Execute,
                        &cap_args,
                    );
                    serde_json::to_value(res).unwrap_or_default()
                }
                "hbllm_identity_get" => {
                    let rep = crate::collection_handlers::handle_profile_get(
                        state,
                        claims,
                        &BTreeMap::new(),
                    );
                    serde_json::from_str(&rep.body).unwrap_or(serde_json::Value::Null)
                }
                "hbllm_identity_set" => {
                    if let Err(e) = require_permission(claims, OperationPermission::GraphWrite) {
                        return (200, jsonrpc_err(id, -32001, e));
                    }
                    let (Some(k), Some(v)) = (
                        args.get("key").and_then(|x| x.as_str()),
                        args.get("value").and_then(|x| x.as_str()),
                    ) else {
                        return (
                            200,
                            jsonrpc_err(id, -32602, "hbllm_identity_set requires key and value"),
                        );
                    };
                    match state.open_workspace_for_grant(claims).and_then(|mut port| {
                        port.set_preference(k, v, BTreeMap::new())
                            .map_err(|e| format!("{e:?}"))
                    }) {
                        Ok(entry) => serde_json::to_value(entry).unwrap_or_default(),
                        Err(e) => serde_json::json!({"isError": true, "error": e}),
                    }
                }
                "hbllm_plan" => {
                    let res = state.execute_capability(
                        claims,
                        "planning.expand",
                        BranchMode::Live,
                        CognitiveMode::Propose,
                        &args,
                    );
                    serde_json::to_value(res).unwrap_or_default()
                }
                "hbllm_feedback" => {
                    let intent = args
                        .get("intent")
                        .cloned()
                        .and_then(|v| serde_json::from_value::<PendingIntent>(v).ok());
                    let outcome = match serde_json::from_value::<FeedbackOutcome>(args) {
                        Ok(o) => o,
                        Err(e) => return (200, jsonrpc_err(id, -32602, e.to_string())),
                    };
                    match state
                        .open_workspace_for_grant(claims)
                        .and_then(|mut port| port.admit_feedback(intent, &outcome))
                    {
                        Ok((disp, reward)) => {
                            serde_json::json!({"disposition": disp, "total_reward": reward})
                        }
                        Err(e) => serde_json::json!({"isError": true, "error": e}),
                    }
                }
                _ => {
                    let manifest_mode = state
                        .capabilities
                        .preferred_mode(name)
                        .unwrap_or(CognitiveMode::ReadOnly);
                    let mode = match params.get("mode").and_then(|v| v.as_str()) {
                        Some("read_only") => CognitiveMode::ReadOnly,
                        Some("propose") => CognitiveMode::Propose,
                        Some("execute") => {
                            if matches!(manifest_mode, CognitiveMode::Execute) {
                                CognitiveMode::Execute
                            } else {
                                manifest_mode
                            }
                        }
                        Some("learn") => {
                            if matches!(manifest_mode, CognitiveMode::Learn) {
                                CognitiveMode::Learn
                            } else {
                                manifest_mode
                            }
                        }
                        _ => manifest_mode,
                    };
                    let branch = match params.get("branch").and_then(|v| v.as_str()) {
                        Some("simulation") => BranchMode::Simulation,
                        Some("replay") => BranchMode::Replay,
                        Some("training") => BranchMode::Training,
                        _ => BranchMode::Live,
                    };
                    let res = state.execute_capability(claims, name, branch, mode, &args);
                    serde_json::to_value(res).unwrap_or_default()
                }
            };
            (200, jsonrpc_ok(id, out))
        }
        _ => (
            200,
            jsonrpc_err(id, -32601, format!("method not found: {rpc_method}")),
        ),
    }
}
