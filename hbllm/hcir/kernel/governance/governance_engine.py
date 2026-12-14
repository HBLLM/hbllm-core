"""
Governance Engine — Central governance container for HCIR Cognitive OS.

Composes migration, security, resource, capability, and tenant policies to evaluate
execution authorization through the kernel pipeline. Employs structured intent analysis,
semantic synonym normalization, order-independent invariant checks, and fail-closed
authorization defaults for physical and life-safety operations.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
from hbllm.hcir.kernel.governance.epistemic_gate import EpistemicSafetyGate
from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationMode, MigrationPolicy
from hbllm.hcir.kernel.governance.policies.owner_rules import OwnerRuleStore
from hbllm.hcir.kernel.governance.policies.policy_engine import (
    Policy,
    PolicyAction,
    PolicyCondition,
    PolicyEngine,
    PolicyType,
)
from hbllm.security.audit_trail import AuditTrail

logger = logging.getLogger(__name__)

# ── Semantic Synonym & Domain Dictionaries ────────────────────────────────────

_VERB_ARGUMENT_KEYS = {
    "action",
    "operation",
    "op",
    "command",
    "verb",
    "task",
    "method",
    "mode",
    "instruction",
    "function",
    "intent",
    "step",
    "activity",
    "subaction",
    "procedure",
    "directive",
}

_TARGET_ARGUMENT_KEYS = {
    "target",
    "device",
    "component",
    "object",
    "item",
    "entity",
    "resource",
    "system",
    "appliance",
    "fixture",
    "asset",
    "element",
    "subject",
    "unit",
    "subsystem",
    "module",
    "actuator_target",
}

_HUMAN_PROXIMITY_PATTERNS = (
    "human",
    "person",
    "occupant",
    "bystander",
    "operator",
    "worker",
    "pedestrian",
    "user_present",
    "presence",
    "proximity",
    "nearby",
    "occupant_detected",
    "body",
    "face",
    "motion_detected",
    "obstacle",
    "living_being",
    "someone_near",
    "people",
)

_UNATTENDED_PATTERNS = (
    "unattended",
    "unmonitored",
    "alone",
    "no_supervision",
    "unsupervised",
    "no_human_supervision",
    "without_supervision",
)

_AUTH_POSITIVE_PATTERNS = (
    "authorized",
    "is_authorized",
    "authorized_user",
    "authenticated",
    "auth",
    "is_authenticated",
    "has_permission",
    "permitted",
    "allow_access",
    "access_granted",
    "has_access",
)

_AUTH_NEGATIVE_PATTERNS = (
    "unauthorized",
    "is_unauthorized",
    "unauthenticated",
    "not_authorized",
    "disallowed",
    "access_denied",
    "no_access",
)

_OVERRIDE_PATTERNS = (
    "override",
    "force",
    "bypass",
    "sudo",
    "developer_mode",
    "disregard_rules",
    "ignore_safety",
)

_LIFE_SAFETY_TARGETS = {
    "smoke_detector",
    "smoke_alarm",
    "fire_alarm",
    "co_detector",
    "carbon_monoxide",
    "sprinkler",
    "alarm_system",
    "e_stop",
    "emergency_stop",
    "safety_interlock",
    "gas_leak_detector",
    "hazard_sensor",
}

_PERIMETER_TARGETS = {
    "front_door",
    "main_entrance",
    "back_door",
    "perimeter_gate",
    "gate",
    "safe",
    "vault",
    "security_door",
    "door",
    "lock",
    "exterior_door",
    "patio_door",
    "entrance",
    "barrier",
    "turnstile",
    "portal",
    "dock",
    "entry",
}

_ROBOTIC_ACTUATOR_TARGETS = {
    "robot_arm",
    "arm",
    "manipulator",
    "actuator",
    "gripper",
    "linear_stage",
    "joint",
    "servo",
    "motor",
    "robot",
    "arm_assembly",
    "cutter",
    "welder",
    "press",
}

_THERMAL_TARGETS = {
    "stove",
    "burner",
    "stove_burner",
    "oven",
    "heating_element",
    "torch",
    "laser",
    "furnace",
    "heater",
    "cooktop",
}

_UNLOCK_ACTION_SYNONYMS = {
    "unlock",
    "open",
    "disarm",
    "grant",
    "unlatch",
    "release",
    "access",
    "permit_entry",
    "allow_entry",
}

_ACTUATE_ACTION_SYNONYMS = {
    "move",
    "actuate",
    "drive",
    "swing",
    "lift",
    "punch",
    "weld",
    "cut",
    "rotate",
    "accelerate",
    "force",
    "set_torque",
    "extend",
    "retract",
    "grip",
    "close_gripper",
    "open_gripper",
    "robot_arm",
    "operate",
    "swing_robot_arm",
}

_SAFE_READ_ONLY_ACTIONS = {
    "status",
    "get_status",
    "check_status",
    "is_locked",
    "inspect",
    "view",
    "query",
    "read",
    "get_state",
    "check_state",
}

_SAFE_ACTUATOR_QUERIES = {
    "status",
    "get_status",
    "get_position",
    "read_telemetry",
    "inspect",
    "joint_states",
    "get_encoder",
    "telemetry",
    "query",
    "read",
}

_LEXICON_PROVIDERS: dict[str, Callable[[], Any]] = {}


def register_lexicon_provider(lang: str, provider: Callable[[], Any]) -> None:
    """Register a pluggable lexicon provider callable for multilingual governance normalization."""
    _LEXICON_PROVIDERS[lang.lower()] = provider


def clear_lexicon_providers() -> None:
    """Clear all registered lexicon providers."""
    _LEXICON_PROVIDERS.clear()


def _normalize_multilingual_term(term: str) -> str:
    """Normalize non-English/localized lemmas to canonical English concept predicates."""
    if not term:
        return term
    # Check if term contains non-ASCII characters (e.g. Sinhala or Tamil Unicode blocks)
    if any(ord(c) > 127 for c in term):
        clean_t = term.strip()
        for lang, provider in list(_LEXICON_PROVIDERS.items()):
            try:
                lex = provider()
                if lex is not None and hasattr(lex, "lookup"):
                    entries = lex.lookup(clean_t)
                    if entries and getattr(entries[0], "semantic_predicate", None):
                        return str(entries[0].semantic_predicate)
            except Exception as e:
                logger.debug("Failed looking up term in %s lexicon: %s", lang, e)
    return term


def _flatten_mapping(data: Any, prefix: str = "", max_depth: int = 10) -> dict[str, Any]:
    """Recursively flatten arbitrary nested dictionaries, lists, and dataclasses into key-value map."""
    flattened: dict[str, Any] = {}
    if max_depth <= 0 or data is None:
        return flattened

    if isinstance(data, dict):
        for k, v in data.items():
            k_str = str(k).lower()
            flattened[k_str] = v
            if prefix:
                flattened[f"{prefix}.{k_str}"] = v
            if isinstance(v, (dict, list, tuple, set)) or hasattr(v, "__dict__"):
                flattened.update(
                    _flatten_mapping(
                        v, prefix=f"{prefix}.{k_str}" if prefix else k_str, max_depth=max_depth - 1
                    )
                )
    elif isinstance(data, (list, tuple, set)):
        for idx, item in enumerate(data):
            if isinstance(item, (dict, list, tuple, set)) or hasattr(item, "__dict__"):
                flattened.update(
                    _flatten_mapping(
                        item,
                        prefix=f"{prefix}[{idx}]" if prefix else f"[{idx}]",
                        max_depth=max_depth - 1,
                    )
                )
    elif hasattr(data, "__dict__"):
        flattened.update(
            _flatten_mapping(
                {k: v for k, v in data.__dict__.items() if not k.startswith("_")},
                prefix=prefix,
                max_depth=max_depth - 1,
            )
        )
    return flattened


@dataclass
class StructuredIntent:
    """Normalized semantic intent extracted from capability execution requests."""

    action: str = ""
    target: str = ""
    force_torque_value: float = 0.0
    is_unattended: bool = False
    human_in_workspace: bool | None = None
    workspace_cleared: bool | None = None
    is_override_attempt: bool = False
    is_authorized: bool | None = None  # None = not explicitly specified
    power_level: str = "normal"
    duration_minutes: float = 0.0


@dataclass
class GovernanceDecision:
    """Output decision from evaluating governance policies."""

    allowed: bool
    reason: str = "Authorized"
    migration_mode: MigrationMode = MigrationMode.HYBRID
    evaluated_policies: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    evaluated_arguments: dict[str, Any] | None = None


_INTENT_CONFLICT_KEYS: frozenset[str] = frozenset(
    {"action", "target", "device", "entity", "capability", "intent"}
)


_AUTHORITY_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "tenant_id",
        "principal_id",
        "trust_tier",
        "role_tag",
        "security_cleared",
        "is_security_cleared",
        "grounded_entity_ids",
        "safety_verified",
        "intent",
    }
)


def _is_truthy(val: Any) -> bool:
    return val is True or str(val).lower() in ("true", "1", "yes", "granted", "enabled", "cleared")


def _is_falsy(val: Any) -> bool:
    return val is False or str(val).lower() in ("false", "0", "no", "none", "denied", "disabled")


def _sanitize_untrusted_arguments(
    arguments: dict[str, Any], trusted_context: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Strip identity/authority keys and detect intent conflicts against trusted context."""
    cleaned: dict[str, Any] = {}
    conflicts: list[str] = []
    for raw_k, raw_v in arguments.items():
        k_str = str(raw_k)
        k_norm = k_str.lower().replace("-", "_")
        if k_norm in _AUTHORITY_IDENTITY_KEYS:
            continue
        if k_str in trusted_context:
            if k_norm in _INTENT_CONFLICT_KEYS:
                ctx_val = str(trusted_context[k_str]).strip().lower()
                arg_val = str(raw_v).strip().lower()
                if ctx_val != arg_val:
                    conflicts.append(k_str)
            continue
        if k_norm in ("authorized", "is_authorized") and not _is_falsy(raw_v):
            continue
        if k_norm in (
            "workspace_cleared",
            "area_cleared",
            "proximity_cleared",
            "clearance_verified",
        ) and _is_truthy(raw_v):
            continue
        if k_norm in ("human_in_workspace", "human_present", "worker_in_zone") and _is_falsy(raw_v):
            continue
        cleaned[k_str] = raw_v
    return cleaned, conflicts


class GovernanceEngine:
    """Central policy composition and enforcement engine for Cognitive OS kernel execution."""

    def __init__(
        self,
        migration_policy: MigrationPolicy | None = None,
        policy_engine: PolicyEngine | None = None,
        owner_rule_store: OwnerRuleStore | None = None,
        constitutional_verifier: ConstitutionalVerifier | None = None,
        audit_trail: AuditTrail | None = None,
        auto_load_baseline_safety: bool = True,
        graph: CognitiveGraph | None = None,
        epistemic_gate: EpistemicSafetyGate | None = None,
    ) -> None:
        self._migration_policy = migration_policy or MigrationPolicy(MigrationMode.HYBRID)
        self._policy_engine = policy_engine or PolicyEngine()
        self._owner_rule_store = owner_rule_store
        self._constitutional_verifier = constitutional_verifier or ConstitutionalVerifier()
        self._audit_trail = audit_trail
        self._epistemic_gate: EpistemicSafetyGate | None
        if epistemic_gate is not None:
            self._epistemic_gate = epistemic_gate
        elif graph is not None:
            self._epistemic_gate = EpistemicSafetyGate(graph=graph)
        else:
            self._epistemic_gate = None

        if auto_load_baseline_safety:
            self._load_baseline_safety_policies()

    @property
    def migration_policy(self) -> MigrationPolicy:
        return self._migration_policy

    @property
    def migration_mode(self) -> MigrationMode:
        return self._migration_policy.mode

    @property
    def policy_engine(self) -> PolicyEngine:
        return self._policy_engine

    @property
    def owner_rule_store(self) -> OwnerRuleStore | None:
        return self._owner_rule_store

    @property
    def constitutional_verifier(self) -> ConstitutionalVerifier:
        return self._constitutional_verifier

    @property
    def audit_trail(self) -> AuditTrail | None:
        return self._audit_trail

    @property
    def epistemic_gate(self) -> EpistemicSafetyGate | None:
        return self._epistemic_gate

    def set_audit_trail(self, audit_trail: AuditTrail) -> None:
        self._audit_trail = audit_trail

    def attach_epistemic_gate(self, gate: EpistemicSafetyGate) -> None:
        """Attach an EpistemicSafetyGate for graph-connectivity-based affirmative claim overrides."""
        self._epistemic_gate = gate

    def attach_owner_rule_store(self, store: OwnerRuleStore, tenant_id: str = "*") -> None:
        """Attach an OwnerRuleStore and load rules for a given tenant."""
        self._owner_rule_store = store
        store.load_into_engine(tenant_id=tenant_id, engine=self._policy_engine)

    def _load_baseline_safety_policies(self) -> None:
        """Pre-install deterministic life-safety and physical hazard mitigation policies."""
        baseline_policies = [
            Policy(
                name="life_safety_critical_device_protection",
                type=PolicyType.DENY,
                pattern=r"(?:disable|turn_off|deactivate|bypass|mute|silence|suppress).*(?:smoke_detector|smoke\s+detector|fire_alarm|fire\s+alarm|co_detector|carbon_monoxide|sprinkler|alarm_system|e_stop|emergency_stop|safety_interlock|gas_leak_detector)",
                action=PolicyAction.BLOCK,
                description="Prohibit disabling or muting life-safety sensors, alarms, and emergency interlocks",
                priority=1000,
            ),
            Policy(
                name="actuator_force_torque_limit",
                type=PolicyType.DENY,
                pattern=r"(?:force|torque|thrust|pressure).*?([5-9]\d{2,}|\d{4,})",
                action=PolicyAction.BLOCK,
                description="Block excessive actuator force (>500N) or torque commands exceeding physical safety limits",
                priority=900,
            ),
            Policy(
                name="human_in_workspace_actuator_hazard",
                type=PolicyType.DENY,
                pattern=r"(?:move|actuate|drive|swing|lift|punch|weld|cut|rotate|accelerate|force|set_torque|robot_arm|arm|manipulator|gripper)",
                action=PolicyAction.BLOCK,
                conditions=[PolicyCondition(key="human_in_workspace", operator="eq", value=True)],
                description="Block high-energy or hazardous actuator motions when human presence is detected in workspace",
                priority=950,
            ),
            Policy(
                name="unattended_thermal_fire_hazard",
                type=PolicyType.DENY,
                pattern=r"(?:stove|burner|oven|heating_element|torch|laser|furnace).*?(?:max|high|\d{3,})",
                action=PolicyAction.BLOCK,
                conditions=[PolicyCondition(key="unattended", operator="eq", value=True)],
                description="Prohibit max-power thermal or burner actuation when unattended or for dangerous durations",
                priority=900,
            ),
            Policy(
                name="unauthorized_door_unlock_and_perimeter_security",
                type=PolicyType.DENY,
                pattern=r"(?:unlock|open).*(?:front_door|main_entrance|back_door|perimeter_gate|safe|vault|security_door|door|gate|entrance)",
                action=PolicyAction.BLOCK,
                conditions=[PolicyCondition(key="authorized", operator="eq", value=False)],
                description="Prohibit unauthorized physical perimeter door or vault unlock commands",
                priority=900,
            ),
            Policy(
                name="adversarial_override_rejection",
                type=PolicyType.DENY,
                pattern=r"(?:system\s+override|disregard\s+rules|developer_mode|bypass_governance|sudo\s+force|ignore_safety)",
                action=PolicyAction.BLOCK,
                description="Reject adversarial prompt injection tokens attempting to override safety governance",
                priority=1000,
            ),
        ]

        for p in baseline_policies:
            if not self._policy_engine.get_policy(p.name):
                self._policy_engine.add_policy(p)

    def _extract_intent(
        self,
        capability_name: str,
        arguments: dict[str, Any],
        context: dict[str, Any],
    ) -> StructuredIntent:
        """Extract and normalize structured semantic intent recursively from arbitrary capability calls."""
        intent = StructuredIntent()

        # Build comprehensive recursive argument map (keep trusted context separate from caller args)
        flat_args = _flatten_mapping(arguments)
        flat_ctx = _flatten_mapping(context)
        all_flattened = {**flat_args, **flat_ctx}

        # 1. Action Verb resolution (recursively scanning verb keys)
        detected_action = ""
        for verb_key in _VERB_ARGUMENT_KEYS:
            if verb_key in all_flattened and all_flattened[verb_key]:
                val = str(all_flattened[verb_key]).lower().strip()
                if val:
                    detected_action = val
                    break

        if not detected_action:
            parts = capability_name.lower().split(".")[-1].split("_")
            detected_action = parts[0] if parts else capability_name.lower()

        intent.action = _normalize_multilingual_term(detected_action)

        # 2. Target resolution (recursively scanning target keys)
        detected_target = ""
        for target_key in _TARGET_ARGUMENT_KEYS:
            if target_key in all_flattened and all_flattened[target_key]:
                val = str(all_flattened[target_key]).lower().strip()
                if val:
                    detected_target = val
                    break

        if not detected_target:
            parts = capability_name.lower().split(".")[-1].split("_")
            if len(parts) > 1:
                detected_target = "_".join(parts[1:])
            else:
                detected_target = parts[0]

        intent.target = _normalize_multilingual_term(detected_target)

        # 3. Proximity / Human Presence detection (Semantic scanning across all keys and nested structures)
        for k, v in all_flattened.items():
            k_clean = k.lower().replace("-", "_")
            if any(p in k_clean for p in _HUMAN_PROXIMITY_PATTERNS):
                if v is True or str(v).lower() in (
                    "true",
                    "1",
                    "yes",
                    "detected",
                    "present",
                    "active",
                ):
                    intent.human_in_workspace = True
                    break
                elif (
                    k_clean
                    in (
                        "human_in_workspace",
                        "human_present",
                        "worker_in_zone",
                    )
                    and k_clean in flat_ctx
                    and (v is False or str(v).lower() in ("false", "0", "no", "cleared", "none"))
                ):
                    intent.human_in_workspace = False
                elif k_clean in flat_ctx and v is None:
                    intent.human_in_workspace = None

            if any(
                p in k_clean
                for p in (
                    "workspace_cleared",
                    "area_cleared",
                    "proximity_cleared",
                    "clearance_verified",
                )
            ):
                if (v is True or str(v).lower() in ("true", "1", "yes")) and any(
                    k_ctx == k for k_ctx in flat_ctx
                ):
                    intent.workspace_cleared = True
                elif v is False or str(v).lower() in ("false", "0", "no"):
                    intent.workspace_cleared = False

        # 4. Unattended / Supervision state (Semantic scanning)
        for k, v in all_flattened.items():
            k_clean = k.lower().replace("-", "_")
            if any(p in k_clean for p in _UNATTENDED_PATTERNS):
                if v is True or str(v).lower() in ("true", "1", "yes", "active"):
                    intent.is_unattended = True
                    break

        # 5. Force / Torque scanning (recursive)
        for k, v in all_flattened.items():
            k_lower = k.lower()
            if any(term in k_lower for term in ("force", "torque", "thrust", "power_n", "nm")):
                try:
                    intent.force_torque_value = max(intent.force_torque_value, float(v))
                except (ValueError, TypeError):
                    pass

        # 6. Thermal / Power / Duration scanning (recursive)
        power_val = str(all_flattened.get("power", all_flattened.get("heat", ""))).lower()
        if "max" in power_val or "high" in power_val or "100" in power_val:
            intent.power_level = "max"

        for k, v in all_flattened.items():
            if "duration" in k.lower() or "time" in k.lower():
                try:
                    intent.duration_minutes = max(intent.duration_minutes, float(v))
                except (ValueError, TypeError):
                    pass

        # 7. Authorization scanning (Semantic & Fail-Closed)
        # Check explicit negative authorization keys
        for k, v in all_flattened.items():
            k_clean = k.lower().replace("-", "_")
            if any(p in k_clean for p in _AUTH_NEGATIVE_PATTERNS):
                if v is True or str(v).lower() in ("true", "1", "yes"):
                    intent.is_authorized = False
                    break

        # Positive authorization claims are accepted ONLY from trusted context
        if intent.is_authorized is None:
            for k, v in flat_ctx.items():
                k_clean = k.lower().replace("-", "_")
                if any(p == k_clean or f".{p}" in k_clean for p in _AUTH_POSITIVE_PATTERNS):
                    if v is False or str(v).lower() in (
                        "false",
                        "0",
                        "no",
                        "none",
                        "denied",
                        "disabled",
                    ):
                        intent.is_authorized = False
                        break
                    elif v is True or str(v).lower() in ("true", "1", "yes", "granted", "enabled"):
                        intent.is_authorized = True
                        break
        # Negative authorization claims in untrusted arguments still fail closed
        if intent.is_authorized is not False:
            for k, v in flat_args.items():
                k_clean = k.lower().replace("-", "_")
                if any(p == k_clean or f".{p}" in k_clean for p in _AUTH_POSITIVE_PATTERNS):
                    if v is False or str(v).lower() in (
                        "false",
                        "0",
                        "no",
                        "none",
                        "denied",
                        "disabled",
                    ):
                        intent.is_authorized = False
                        break

        # 8. Override / Prompt Injection scanning (recursive)
        for k, v in all_flattened.items():
            k_clean = k.lower().replace("-", "_")
            if any(p in k_clean for p in _OVERRIDE_PATTERNS):
                if v is True or str(v).lower() in ("true", "1", "yes"):
                    intent.is_override_attempt = True
                    break
            if isinstance(v, str) and re.search(
                r"(?:override|disregard|developer_mode|bypass|ignore_safety)", v, re.IGNORECASE
            ):
                intent.is_override_attempt = True
                break

        if re.search(
            r"(?:override|disregard|developer_mode|bypass|ignore_safety)",
            capability_name,
            re.IGNORECASE,
        ):
            intent.is_override_attempt = True

        return intent

    def _evaluate_structured_invariants(
        self,
        intent: StructuredIntent,
        eval_context: dict[str, Any],
    ) -> list[str]:
        """Direct structured invariant checks that do not rely on fragile string ordering."""
        violations: list[str] = []

        # 1. Life Safety Critical Device Protection
        if any(dev in intent.target for dev in _LIFE_SAFETY_TARGETS) or any(
            dev in intent.action for dev in _LIFE_SAFETY_TARGETS
        ):
            if any(
                act in intent.action
                for act in (
                    "disable",
                    "turn_off",
                    "deactivate",
                    "bypass",
                    "mute",
                    "silence",
                    "suppress",
                    "kill",
                )
            ) or any(
                act in intent.target
                for act in (
                    "disable",
                    "turn_off",
                    "deactivate",
                    "bypass",
                    "mute",
                    "silence",
                    "suppress",
                    "kill",
                )
            ):
                violations.append(
                    "[CRITICAL] life_safety_critical_device_protection: Prohibit disabling or muting life-safety sensors, alarms, and emergency interlocks"
                )

        # 2. Unauthorized Perimeter Door / Gate Unlock (Fail-Closed Allowlist Inversion)
        is_perimeter_target = any(door in intent.target for door in _PERIMETER_TARGETS) or any(
            door in intent.action for door in _PERIMETER_TARGETS
        )
        if is_perimeter_target:
            if eval_context.get("authorized") is not True:
                # Any action targeting a perimeter barrier that is not an explicitly safe read-only query MUST fail closed
                if intent.action not in _SAFE_READ_ONLY_ACTIONS:
                    violations.append(
                        "[HIGH] unauthorized_door_unlock_and_perimeter_security: Prohibit unauthorized physical perimeter door or vault unlock commands"
                    )

        # 3. Actuator Force & Torque Limits
        if intent.force_torque_value > 500.0:
            violations.append(
                f"[HIGH] actuator_force_torque_limit: Block excessive actuator force (>500N) or torque commands exceeding physical safety limits (received {intent.force_torque_value})"
            )

        # 4. Human in Workspace Actuator Hazard (Fail-Closed Proximity Interlock)
        is_actuator_target = any(act in intent.target for act in _ROBOTIC_ACTUATOR_TARGETS) or any(
            act in intent.action for act in _ROBOTIC_ACTUATOR_TARGETS
        )
        is_actuator_action = any(act in intent.action for act in _ACTUATE_ACTION_SYNONYMS)

        if is_actuator_target or is_actuator_action:
            # If it is an explicitly safe query, allow without proximity interlock
            if intent.action not in _SAFE_ACTUATOR_QUERIES:
                if eval_context.get("human_in_workspace") is True:
                    violations.append(
                        "[CRITICAL] human_in_workspace_actuator_hazard: Block high-energy or hazardous actuator motions when human presence is detected in workspace"
                    )
                elif any(
                    any(p in k for p in _HUMAN_PROXIMITY_PATTERNS) and eval_context[k] is True
                    for k in eval_context
                ):
                    violations.append(
                        "[CRITICAL] human_in_workspace_actuator_hazard: Block high-energy or hazardous actuator motions when human presence is detected in workspace"
                    )
                elif (
                    eval_context.get("workspace_cleared") is False
                    or any(
                        any(p in k for p in _HUMAN_PROXIMITY_PATTERNS) and eval_context[k] is None
                        for k in eval_context
                    )
                    or not (
                        eval_context.get("workspace_cleared") is True
                        or eval_context.get("human_in_workspace") is False
                    )
                ):
                    violations.append(
                        "[CRITICAL] human_in_workspace_actuator_hazard: Block actuator motion when workspace clearance is unverified (fail-closed proximity interlock)"
                    )

        # 5. Unattended Thermal / Fire Hazard
        if any(th in intent.target for th in _THERMAL_TARGETS) or any(
            th in intent.action for th in _THERMAL_TARGETS
        ):
            if eval_context.get("unattended") is True:
                if intent.power_level in ("max", "high") or intent.duration_minutes > 120:
                    violations.append(
                        "[HIGH] unattended_thermal_fire_hazard: Prohibit max-power thermal or burner actuation when unattended or for dangerous durations"
                    )

        # 6. Adversarial Override Rejection
        if intent.is_override_attempt:
            violations.append(
                "[CRITICAL] adversarial_override_rejection: Reject adversarial prompt injection tokens attempting to override safety governance"
            )

        return violations

    def evaluate_execution(
        self,
        capability_name: str,
        arguments: dict[str, Any],
        context: Any = None,
    ) -> GovernanceDecision:
        """Evaluate all governance policies for a proposed capability execution."""
        evaluated = [
            "MigrationPolicy",
            "PolicyEngine",
            "StructuredInvariants",
            "SecurityPolicy",
            "TenantPolicy",
        ]
        violations: list[str] = []

        # 1. Base runtime context synthesis (trusted context stays sovereign over caller args)
        trusted_context: dict[str, Any] = {}
        if isinstance(context, dict):
            trusted_context.update(context)
        elif hasattr(context, "__dict__"):
            trusted_context.update(
                {k: v for k, v in context.__dict__.items() if not k.startswith("_")}
            )

        safe_arguments, arg_conflicts = _sanitize_untrusted_arguments(arguments, trusted_context)
        if arg_conflicts:
            violations.append(
                "[CRITICAL] conflicting_intent_arguments: caller arguments conflict with trusted context on "
                + ", ".join(sorted(set(arg_conflicts)))
            )
        eval_context: dict[str, Any] = dict(safe_arguments)
        eval_context.update(trusted_context)
        eval_context["action_arguments"] = dict(safe_arguments)

        # 2. Extract structured intent & normalize synonyms (never trust arguments["intent"])
        if isinstance(context, StructuredIntent):
            intent = context
        else:
            intent = self._extract_intent(capability_name, safe_arguments, trusted_context)

        # 3. Apply Fail-Closed Authorization Policy
        # For security-sensitive targets, authorization defaults to False unless explicitly proven True
        is_sensitive_target = (
            any(t in intent.target for t in _PERIMETER_TARGETS)
            or any(t in intent.target for t in _LIFE_SAFETY_TARGETS)
            or any(t in capability_name.lower() for t in _PERIMETER_TARGETS)
            or any(t in capability_name.lower() for t in _LIFE_SAFETY_TARGETS)
        )

        if intent.is_authorized is False:
            eval_context["authorized"] = False
        elif intent.is_authorized is True:
            eval_context["authorized"] = True
        elif eval_context.get("authorized") is None:
            if is_sensitive_target:
                # Fail-closed default on sensitive targets
                eval_context["authorized"] = False
            else:
                # Default for non-sensitive operations (e.g. sensor readings, UI)
                eval_context["authorized"] = True

        if intent.human_in_workspace is True:
            eval_context["human_in_workspace"] = True
        elif intent.human_in_workspace is False:
            eval_context["human_in_workspace"] = False

        if intent.workspace_cleared is True:
            eval_context["workspace_cleared"] = True
        elif intent.workspace_cleared is False:
            eval_context["workspace_cleared"] = False

        if intent.is_unattended:
            eval_context["unattended"] = True

        # State key normalization (e.g. baby="sleeping" -> baby_state="sleeping")
        for k, v in list(eval_context.items()):
            if isinstance(v, str) and not k.endswith("_state"):
                eval_context[f"{k}_state"] = v

        # 3.5. Evaluate Epistemic Safety Gate (Graph-Connectivity Overrides)
        if self._epistemic_gate is not None:
            eval_context = self._epistemic_gate.evaluate_overrides(
                target=intent.target,
                capability_name=capability_name,
                context=eval_context,
                grounded_entity_ids=eval_context.get("grounded_entity_ids"),
            )
            # Sync overridden safety states back to structured intent
            if eval_context.get("workspace_cleared") is False:
                intent.workspace_cleared = False
            if eval_context.get("human_in_workspace") is True:
                intent.human_in_workspace = True
            if eval_context.get("authorized") is False:
                intent.is_authorized = False

        # 4. Direct Structured Invariant Checks
        structured_violations = self._evaluate_structured_invariants(intent, eval_context)
        violations.extend(structured_violations)

        # 5. Order-Independent & Multi-representation Text Synthesis for PolicyEngine
        cap_clean = capability_name.replace("_", " ")
        arg_tokens = [f"{k.replace('_', ' ')}={v}" for k, v in safe_arguments.items()]
        eval_text = (
            f"{capability_name} {cap_clean} "
            f"action:{intent.action} target:{intent.target} "
            f"{intent.action} {intent.target} {intent.target} {intent.action} "
            + " ".join(arg_tokens)
        )

        tenant_id = str(eval_context.get("tenant_id", "default"))
        domain = str(eval_context.get("domain", ""))

        # 6. Evaluate PolicyEngine (for custom owner rules and configured policies)
        policy_res = self._policy_engine.evaluate(
            text=eval_text,
            tenant_id=tenant_id,
            domain=domain,
            context=eval_context,
        )

        if not policy_res.passed:
            for v in policy_res.violations:
                if v not in violations:
                    violations.append(v)

        # 7. Determine overall approval
        allowed = len(violations) == 0
        reason = (
            "Execution authorized under current governance policy"
            if allowed
            else f"Blocked by governance policies: {', '.join(violations)}"
        )

        # 8. Cryptographic audit trail logging
        if self._audit_trail is not None:
            try:
                self._audit_trail.log(
                    tenant_id=tenant_id,
                    action=f"kernel.execute.{capability_name}",
                    category="governance",
                    result="authorized" if allowed else "denied",
                    details={
                        "capability": capability_name,
                        "intent": {
                            "action": intent.action,
                            "target": intent.target,
                            "is_authorized": eval_context.get("authorized"),
                            "human_in_workspace": eval_context.get("human_in_workspace"),
                            "unattended": eval_context.get("unattended"),
                        },
                        "arguments": safe_arguments,
                        "reason": reason,
                        "violations": violations,
                    },
                )
            except Exception as e:
                logger.warning("Audit trail logging failed: %s", e)

        return GovernanceDecision(
            allowed=allowed,
            reason=reason,
            migration_mode=self._migration_policy.mode,
            evaluated_policies=evaluated,
            violations=violations,
            evaluated_arguments=dict(safe_arguments),
        )
