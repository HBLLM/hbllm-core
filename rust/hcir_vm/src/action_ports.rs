//! Pure-Rust action risk classification, confirmation gating, tool registry,
//! and transport-neutral `ActionPort` traits matching `hbllm/actions/`.
//!
//! Zero ambient shell/HTTP execution, zero Python, `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Risk assessment for a proposed external action.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RiskAssessment {
    pub action: String,
    pub tier: u8,
    pub reason: String,
    pub requires_confirmation: bool,
    pub auto_approve: bool,
}

/// Classifies actions into Tiers 0..=3 matching `hbllm/actions/confirmation.py`.
#[derive(Clone, Debug)]
pub struct ActionRiskClassifier {
    tier_map: BTreeMap<String, u8>,
    auto_approve_tier: u8,
}

impl Default for ActionRiskClassifier {
    fn default() -> Self {
        Self::new(BTreeMap::new(), 1)
    }
}

impl ActionRiskClassifier {
    pub fn new(custom_overrides: BTreeMap<String, u8>, auto_approve_tier: u8) -> Self {
        let defaults = [
            ("read", 0u8),
            ("query", 0),
            ("search", 0),
            ("list", 0),
            ("get", 0),
            ("status", 0),
            ("check", 0),
            ("light.on", 1),
            ("light.off", 1),
            ("volume.set", 1),
            ("notification.send", 1),
            ("thermostat.set_temp", 2),
            ("blinds.open", 2),
            ("file.create", 2),
            ("lock.unlock", 3),
            ("lock.lock", 3),
            ("file.delete", 3),
            ("shell.execute", 3),
            ("system.shutdown", 3),
            ("system.restart", 3),
        ];
        let mut tier_map: BTreeMap<String, u8> = defaults
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for (k, v) in custom_overrides {
            tier_map.insert(k, v.min(3));
        }
        Self {
            tier_map,
            auto_approve_tier: auto_approve_tier.min(3),
        }
    }

    /// Classify `action` using an explicit `hour_of_day` (`0..=23`) for determinism.
    pub fn classify(&self, action: &str, hour_of_day: u8) -> RiskAssessment {
        let mut tier = self
            .tier_map
            .get(action)
            .copied()
            .or_else(|| {
                let mut best: Option<(usize, u8)> = None;
                for (pat, &t) in &self.tier_map {
                    if action.starts_with(pat) && best.is_none_or(|(len, _)| pat.len() > len) {
                        best = Some((pat.len(), t));
                    }
                }
                best.map(|(_, t)| t)
            })
            .unwrap_or(2);

        if tier >= 2 && !(7..22).contains(&hour_of_day) {
            tier = (tier + 1).min(3);
        }
        let auto_approve = tier <= self.auto_approve_tier;
        let reason = match tier {
            0 => "safe read-only operation",
            1 => "low-risk reversible operation",
            2 => "medium-risk state-changing operation",
            _ => "high-risk security-critical operation",
        }
        .to_string();
        RiskAssessment {
            action: action.to_string(),
            tier,
            reason,
            requires_confirmation: !auto_approve,
            auto_approve,
        }
    }
}

/// Recorded decision emitted by [`ConfirmationGate`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConfirmationDecision {
    pub action: String,
    pub tier: u8,
    pub approved: bool,
    pub reason: String,
}

/// Deterministic confirmation gate with full audit trail and fail-closed timeout denial.
#[derive(Clone, Debug, Default)]
pub struct ConfirmationGate {
    classifier: ActionRiskClassifier,
    audit_log: Vec<ConfirmationDecision>,
}

impl ConfirmationGate {
    pub fn new(classifier: ActionRiskClassifier) -> Self {
        Self {
            classifier,
            audit_log: Vec::new(),
        }
    }

    pub fn evaluate(
        &mut self,
        action: &str,
        hour_of_day: u8,
        explicit_user_approval: Option<bool>,
    ) -> ConfirmationDecision {
        let assess = self.classifier.classify(action, hour_of_day);
        let (approved, reason) = if assess.auto_approve {
            (true, format!("auto-approved (tier {})", assess.tier))
        } else {
            match explicit_user_approval {
                Some(true) => (true, "explicitly approved by principal".to_string()),
                Some(false) => (false, "denied by principal".to_string()),
                None => (
                    false,
                    "timed out awaiting confirmation (fail closed)".to_string(),
                ),
            }
        };
        let dec = ConfirmationDecision {
            action: action.to_string(),
            tier: assess.tier,
            approved,
            reason,
        };
        self.audit_log.push(dec.clone());
        dec
    }

    pub fn audit_log(&self) -> &[ConfirmationDecision] {
        &self.audit_log
    }
}

/// Result returned by a registered tool invocation (`tool_registry.py`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool: String,
    pub success: bool,
    pub output: String,
    pub error: String,
}

/// Transport-neutral tool handler trait.
pub trait ToolHandler: Send + Sync {
    fn call(&self, args: &serde_json::Value) -> Result<String, String>;
}

struct RegisteredTool {
    description: String,
    available: bool,
    unavailable_reason: String,
    handler: Box<dyn ToolHandler>,
}

/// Runtime tool registry with availability lifecycle management.
#[derive(Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, RegisteredTool>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        handler: Box<dyn ToolHandler>,
    ) {
        self.tools.insert(
            name.into(),
            RegisteredTool {
                description: description.into(),
                available: true,
                unavailable_reason: String::new(),
                handler,
            },
        );
    }

    pub fn unregister(&mut self, name: &str) -> bool {
        self.tools.remove(name).is_some()
    }

    pub fn set_availability(&mut self, name: &str, available: bool, reason: impl Into<String>) {
        if let Some(t) = self.tools.get_mut(name) {
            t.available = available;
            t.unavailable_reason = if available {
                String::new()
            } else {
                reason.into()
            };
        }
    }

    pub fn available_tools(&self) -> Vec<String> {
        self.tools
            .iter()
            .filter(|(_, t)| t.available)
            .map(|(k, _)| k.clone())
            .collect()
    }

    pub fn describe(&self, name: &str) -> Option<&str> {
        self.tools.get(name).map(|t| t.description.as_str())
    }

    pub fn invoke(&self, name: &str, args: &serde_json::Value) -> ToolResult {
        let Some(t) = self.tools.get(name) else {
            return ToolResult {
                tool: name.to_string(),
                success: false,
                output: String::new(),
                error: format!("Unknown tool: {name}"),
            };
        };
        if !t.available {
            return ToolResult {
                tool: name.to_string(),
                success: false,
                output: String::new(),
                error: format!("Tool '{name}' is unavailable: {}", t.unavailable_reason),
            };
        }
        match t.handler.call(args) {
            Ok(output) => ToolResult {
                tool: name.to_string(),
                success: true,
                output,
                error: String::new(),
            },
            Err(error) => ToolResult {
                tool: name.to_string(),
                success: false,
                output: String::new(),
                error,
            },
        }
    }
}

/// Authorized idempotent external action request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRequest {
    pub idempotency_key: String,
    pub tenant_id: String,
    pub action: String,
    pub payload: serde_json::Value,
    pub hour_of_day: u8,
}

/// Transport-neutral external action execution port.
pub trait ActionPort {
    fn execute_authorized(
        &mut self,
        req: &ActionRequest,
        explicit_approval: Option<bool>,
    ) -> ToolResult;
}

/// Deterministic mock transport enforcing confirmation gating and idempotency.
#[derive(Clone, Debug, Default)]
pub struct MockActionTransport {
    pub gate: ConfirmationGate,
    pub executed_keys: BTreeMap<String, ToolResult>,
}

impl ActionPort for MockActionTransport {
    fn execute_authorized(
        &mut self,
        req: &ActionRequest,
        explicit_approval: Option<bool>,
    ) -> ToolResult {
        if let Some(prev) = self.executed_keys.get(&req.idempotency_key) {
            return prev.clone();
        }
        let dec = self
            .gate
            .evaluate(&req.action, req.hour_of_day, explicit_approval);
        let res = if !dec.approved {
            ToolResult {
                tool: req.action.clone(),
                success: false,
                output: String::new(),
                error: format!("blocked by confirmation gate: {}", dec.reason),
            }
        } else {
            ToolResult {
                tool: req.action.clone(),
                success: true,
                output: format!("simulated:{}", req.action),
                error: String::new(),
            }
        };
        self.executed_keys
            .insert(req.idempotency_key.clone(), res.clone());
        res
    }
}
