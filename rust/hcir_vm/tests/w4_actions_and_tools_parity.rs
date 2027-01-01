//! Wave 4 parity tests for `hbllm/actions/` (`confirmation.py`, `tool_registry.py`, `ActionPort`).

use std::collections::BTreeMap;

use hbllm_hcir_vm::{
    ActionPort, ActionRequest, ActionRiskClassifier, ConfirmationGate, MockActionTransport,
    ToolHandler, ToolRegistry,
};

struct EchoTool;
impl ToolHandler for EchoTool {
    fn call(&self, args: &serde_json::Value) -> Result<String, String> {
        Ok(args
            .get("msg")
            .and_then(|v| v.as_str())
            .unwrap_or("ok")
            .to_string())
    }
}

#[test]
fn w4_action_risk_classifier_confirmation_gate_and_idempotent_transport() {
    let clf = ActionRiskClassifier::new(
        BTreeMap::from([
            ("thermostat.set_temp".to_string(), 2),
            ("lock.unlock".to_string(), 3),
        ]),
        1,
    );
    assert_eq!(clf.classify("read.file", 12).tier, 0);
    assert!(clf.classify("read.file", 12).auto_approve);
    // Night-hour escalation: Tier 2 thermostat escalates to Tier 3 at 23:00.
    assert_eq!(clf.classify("thermostat.set_temp", 12).tier, 2);
    assert_eq!(clf.classify("thermostat.set_temp", 23).tier, 3);
    assert_eq!(clf.classify("lock.unlock", 12).tier, 3);
    assert!(clf.classify("unknown.action", 12).requires_confirmation);

    let mut gate = ConfirmationGate::new(clf);
    assert!(gate.evaluate("read.file", 12, None).approved);
    // Timeout (None) on Tier 3 fails closed.
    assert!(!gate.evaluate("shell.execute", 12, None).approved);
    assert!(gate.evaluate("shell.execute", 12, Some(true)).approved);
    assert_eq!(gate.audit_log().len(), 3);

    // Custom override works.
    let custom = ActionRiskClassifier::new(BTreeMap::from([("sensor.ping".to_string(), 0)]), 0);
    assert!(custom.classify("sensor.ping", 2).auto_approve);

    // MockActionTransport enforces confirmation + idempotency.
    let mut transport = MockActionTransport::default();
    let req = ActionRequest {
        idempotency_key: "idem-1".into(),
        tenant_id: "t1".into(),
        action: "lock.unlock".into(),
        payload: serde_json::json!({"door": "front"}),
        hour_of_day: 14,
    };
    let denied = transport.execute_authorized(&req, None);
    assert!(!denied.success);
    // Same idempotency key returns exact prior decision without re-executing.
    let replay = transport.execute_authorized(&req, Some(true));
    assert_eq!(replay, denied);

    let req2 = ActionRequest {
        idempotency_key: "idem-2".into(),
        ..req
    };
    assert!(transport.execute_authorized(&req2, Some(true)).success);
}

#[test]
fn w4_tool_registry_lifecycle_and_availability_gating() {
    let mut reg = ToolRegistry::new();
    reg.register("echo", "echoes msg", Box::new(EchoTool));
    assert_eq!(reg.describe("echo"), Some("echoes msg"));
    assert_eq!(reg.available_tools(), vec!["echo"]);
    assert_eq!(
        reg.invoke("echo", &serde_json::json!({"msg": "hello"}))
            .output,
        "hello"
    );

    reg.set_availability("echo", false, "maintenance");
    assert!(reg.available_tools().is_empty());
    let down = reg.invoke("echo", &serde_json::json!({"msg": "hello"}));
    assert!(!down.success && down.error.contains("maintenance"));

    assert!(!reg.invoke("missing", &serde_json::json!({})).success);
    assert!(reg.unregister("echo"));
    assert!(!reg.unregister("echo"));
}
