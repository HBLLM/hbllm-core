"""Domain-neutral, strictly proposal-only task endpoint (HBWEB-001..009, 012; ADLI-F01..F05).

Exposes ``POST /v1/tasks/propose`` for external control planes (e.g. Agentic Web SaaS)
to request structured, Pure-HCIR, evidence-linked cognitive proposals with:
- ADLI-F01: Explicit fail-closed read-only cognitive execution with zero unrestricted fallback.
- ADLI-F02: Authenticated tenant, site, principal, actor, and verified delegation binding.
- ADLI-F03: Trusted server-side capability resolution and strict supported JSON Schema validation.
- ADLI-F04: Deadline/step/cancel propagation, honest Python telemetry vs native memory enforcement,
  and strict output-byte enforcement on every response path (including cached replays).
- ADLI-F05: Order-independent, provenance/scope/expiry/identity-validated evidence grounding with
  explicit ``needs_review`` on ambiguous or contradictory evidence.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import threading
import time
import tracemalloc
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from hbllm.hcir.kernel.normative import DelegationGrant
from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
from hbllm.serving.auth import extract_principal_context, require_authenticated_tenant

router = APIRouter()

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STORE_OVERRIDE: TaskIdempotencyStore | None = None
_DEFAULT_STORE: TaskIdempotencyStore | None = None
_MAX_FUTURE_SKEW = timedelta(minutes=5)
_MAX_REGEX_LEN = 256

_SUPPORTED_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        "title",
        "description",
        "default",
        "type",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "items",
        "minItems",
        "maxItems",
        "uniqueItems",
        "properties",
        "required",
        "additionalProperties",
        "minProperties",
        "maxProperties",
    }
)
_VALID_JSON_TYPES: frozenset[str] = frozenset(
    {"string", "integer", "number", "boolean", "array", "object", "null"}
)


@dataclass(frozen=True)
class TrustedCapabilityDefinition:
    """Server-side authoritative capability definition and schema."""

    capability_id: str
    version: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    goal_tags: tuple[str, ...] = ()
    tenant_scope: str = "*"


_CAP_LOCK = threading.RLock()
_TRUSTED_CAPABILITIES: dict[tuple[str, str, str], TrustedCapabilityDefinition] = {}


def register_trusted_capability(defn: TrustedCapabilityDefinition) -> None:
    """Register a server-trusted capability definition for ``/v1/tasks/propose``."""
    scope = str(defn.tenant_scope or "*").strip() or "*"
    cap_id = str(defn.capability_id).strip()
    version = str(defn.version).strip()
    if not cap_id or not version:
        raise ValueError("capability_id and version must be non-empty")
    schema_ok, schema_err = _validate_json_schema_definition(defn.input_schema)
    if not schema_ok:
        raise ValueError(f"Invalid capability schema for {cap_id}@{version}: {schema_err}")
    with _CAP_LOCK:
        _TRUSTED_CAPABILITIES[(scope, cap_id, version)] = defn


def load_trusted_capabilities_from_file(path: str | Path, *, replace: bool = True) -> int:
    """Load and atomically register validated trusted capability definitions from a JSON file.

    Accepts either a JSON list of definitions or ``{"capabilities": [...]}``.
    Rejects duplicate JSON keys, non-finite constants, duplicate capability entries, and
    malformed/unsupported schemas without mutating the registry. When ``replace=True``
    (default), atomically replaces the entire snapshot so removed entries are revoked.
    """
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")

    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant not allowed: {token}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key not allowed: {k}")
            obj[k] = v
        return obj

    loaded = json.loads(
        raw_text,
        parse_constant=_reject_non_finite,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if isinstance(loaded, dict):
        items = loaded.get("capabilities")
    else:
        items = loaded
    if not isinstance(items, list):
        raise ValueError("Trusted capabilities manifest must be a list or {'capabilities': [...]}")

    staged: dict[tuple[str, str, str], TrustedCapabilityDefinition] = {}
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {idx} must be a JSON object")
        cap_id = str(entry.get("capability_id", "")).strip()
        version = str(entry.get("version", "")).strip()
        if not cap_id or not version:
            raise ValueError(f"Manifest entry {idx} missing capability_id or version")
        tenant_scope = str(entry.get("tenant_scope", "*") or "*").strip() or "*"
        key = (tenant_scope, cap_id, version)
        if key in staged:
            raise ValueError(f"Duplicate capability definition: {tenant_scope}/{cap_id}@{version}")
        description = str(entry.get("description", "") or "")
        raw_tags = entry.get("goal_tags", [])
        if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
            raise ValueError(f"Manifest entry {idx} has invalid goal_tags")
        schema = entry.get("input_schema", {})
        schema_ok, schema_err = _validate_json_schema_definition(schema)
        if not schema_ok:
            raise ValueError(f"Manifest entry {cap_id}@{version} invalid schema: {schema_err}")
        staged[key] = TrustedCapabilityDefinition(
            capability_id=cap_id,
            version=version,
            input_schema=schema,
            description=description,
            goal_tags=tuple(raw_tags),
            tenant_scope=tenant_scope,
        )

    with _CAP_LOCK:
        if replace:
            _TRUSTED_CAPABILITIES.clear()
        _TRUSTED_CAPABILITIES.update(staged)
    return len(staged)


def revoke_trusted_capability(tenant_scope: str, capability_id: str, version: str) -> bool:
    """Explicitly revoke a registered trusted capability definition."""
    scope = str(tenant_scope or "*").strip() or "*"
    key = (scope, str(capability_id).strip(), str(version).strip())
    with _CAP_LOCK:
        return _TRUSTED_CAPABILITIES.pop(key, None) is not None


def clear_trusted_capabilities() -> None:
    """Clear registered trusted capabilities (isolated tests only)."""
    with _CAP_LOCK:
        _TRUSTED_CAPABILITIES.clear()


def resolve_trusted_capability(
    tenant_id: str, capability_id: str, version: str
) -> TrustedCapabilityDefinition | None:
    """Resolve exact tenant-scoped or global trusted capability definition."""
    with _CAP_LOCK:
        return _TRUSTED_CAPABILITIES.get(
            (tenant_id, capability_id, version)
        ) or _TRUSTED_CAPABILITIES.get(("*", capability_id, version))


def _get_idempotency_store() -> TaskIdempotencyStore:
    global _DEFAULT_STORE
    if _STORE_OVERRIDE is not None:
        return _STORE_OVERRIDE
    if _DEFAULT_STORE is None:
        data_dir = Path(os.environ.get("HBLLM_DATA_DIR", "data"))
        _DEFAULT_STORE = TaskIdempotencyStore(data_dir / "task_idempotency.db")
    return _DEFAULT_STORE


def set_task_idempotency_store(store: TaskIdempotencyStore | None) -> None:
    """Inject a custom durable idempotency store (isolated tests or custom deployments)."""
    global _STORE_OVERRIDE
    _STORE_OVERRIDE = store


def _clear_task_run_cache() -> None:
    """Clear idempotency records in the active store (isolated unit tests only)."""
    _get_idempotency_store().clear_all()


def _safe_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2}


def _parse_iso_utc(raw: str) -> datetime | None:
    s = raw.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_non_negative_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _validate_json_schema_definition(schema: Any) -> tuple[bool, str]:
    """Validate that *schema* is well-formed and uses only supported JSON Schema constraints."""
    if not isinstance(schema, dict):
        return False, "malformed_capability_schema"
    for key in schema:
        if key not in _SUPPORTED_SCHEMA_KEYWORDS:
            return False, "unsupported_schema_constraint"

    if "type" in schema:
        t = schema["type"]
        if isinstance(t, str):
            if t not in _VALID_JSON_TYPES:
                return False, "malformed_capability_schema"
        elif isinstance(t, list) and t and all(isinstance(x, str) for x in t):
            if any(x not in _VALID_JSON_TYPES for x in t):
                return False, "malformed_capability_schema"
        else:
            return False, "malformed_capability_schema"

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            return False, "malformed_capability_schema"

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        if num_kw in schema and not _is_finite_number(schema[num_kw]):
            return False, "malformed_capability_schema"
    if "multipleOf" in schema and float(schema["multipleOf"]) <= 0.0:
        return False, "malformed_capability_schema"
    if (
        "minimum" in schema
        and "maximum" in schema
        and float(schema["minimum"]) > float(schema["maximum"])
    ):
        return False, "malformed_capability_schema"
    if (
        "exclusiveMinimum" in schema
        and "exclusiveMaximum" in schema
        and float(schema["exclusiveMinimum"]) >= float(schema["exclusiveMaximum"])
    ):
        return False, "malformed_capability_schema"

    for int_kw in (
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    ):
        if int_kw in schema and not _is_non_negative_int(schema[int_kw]):
            return False, "malformed_capability_schema"
    if (
        "minLength" in schema
        and "maxLength" in schema
        and schema["minLength"] > schema["maxLength"]
    ):
        return False, "malformed_capability_schema"
    if "minItems" in schema and "maxItems" in schema and schema["minItems"] > schema["maxItems"]:
        return False, "malformed_capability_schema"
    if (
        "minProperties" in schema
        and "maxProperties" in schema
        and schema["minProperties"] > schema["maxProperties"]
    ):
        return False, "malformed_capability_schema"

    if "pattern" in schema:
        pat = schema["pattern"]
        if not isinstance(pat, str) or len(pat) > _MAX_REGEX_LEN:
            return False, "malformed_capability_schema"
        try:
            re.compile(pat)
        except re.error:
            return False, "malformed_capability_schema"

    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        return False, "malformed_capability_schema"

    if "items" in schema:
        ok, err = _validate_json_schema_definition(schema["items"])
        if not ok:
            return False, err

    if "required" in schema:
        req = schema["required"]
        if (
            not isinstance(req, list)
            or not all(isinstance(k, str) and bool(k) for k in req)
            or len(set(req)) != len(req)
        ):
            return False, "malformed_capability_schema"

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            return False, "malformed_capability_schema"
        for k, sub in props.items():
            if not isinstance(k, str) or not k:
                return False, "malformed_capability_schema"
            ok, err = _validate_json_schema_definition(sub)
            if not ok:
                return False, err

    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if isinstance(ap, bool):
            pass
        elif isinstance(ap, dict):
            ok, err = _validate_json_schema_definition(ap)
            if not ok:
                return False, err
        else:
            return False, "malformed_capability_schema"

    return True, "ok"


def _matches_single_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if isinstance(value, bool):
        return False
    if expected == "integer":
        return isinstance(value, int)
    if expected == "number":
        return isinstance(value, (int, float)) and math.isfinite(float(value))
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _json_equal(a: Any, b: Any) -> bool:
    # Avoid Python's True == 1 / False == 0 conflation.
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _validate_json_value(
    value: Any, schema: dict[str, Any], path: str = "$"
) -> tuple[bool, list[str]]:
    """Validate *value* against a pre-validated supported JSON Schema dict."""
    errors: list[str] = []

    if isinstance(value, float) and not math.isfinite(value):
        return False, [path]

    if "type" in schema:
        t = schema["type"]
        allowed = [t] if isinstance(t, str) else list(t)
        if not any(_matches_single_json_type(value, cand) for cand in allowed):
            return False, [path]

    if "const" in schema and not _json_equal(value, schema["const"]):
        return False, [path]

    if "enum" in schema and not any(_json_equal(value, opt) for opt in schema["enum"]):
        return False, [path]

    if not isinstance(value, bool) and isinstance(value, (int, float)):
        fv = float(value)
        if not math.isfinite(fv):
            return False, [path]
        if "minimum" in schema and fv < float(schema["minimum"]):
            errors.append(path)
        if "maximum" in schema and fv > float(schema["maximum"]):
            errors.append(path)
        if "exclusiveMinimum" in schema and fv <= float(schema["exclusiveMinimum"]):
            errors.append(path)
        if "exclusiveMaximum" in schema and fv >= float(schema["exclusiveMaximum"]):
            errors.append(path)
        if "multipleOf" in schema:
            step = float(schema["multipleOf"])
            ratio = fv / step
            if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
                errors.append(path)

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(path)
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(path)
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(path)

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(path)
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(path)
        if schema.get("uniqueItems"):
            seen: list[str] = []
            for item in value:
                try:
                    fp = _canonical_json(item)
                except ValueError:
                    errors.append(path)
                    break
                if fp in seen:
                    errors.append(path)
                    break
                seen.append(fp)
        if "items" in schema:
            for idx, item in enumerate(value):
                ok, sub_err = _validate_json_value(item, schema["items"], f"{path}[{idx}]")
                if not ok:
                    errors.extend(sub_err)

    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(path)
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(path)
        props = schema.get("properties", {})
        for req_key in schema.get("required", ()):
            if req_key not in value:
                errors.append(f"{path}.{req_key}")
        for k, v in value.items():
            sub_path = f"{path}.{k}"
            if k in props:
                ok, sub_err = _validate_json_value(v, props[k], sub_path)
                if not ok:
                    errors.extend(sub_err)
            elif "additionalProperties" in schema:
                ap = schema["additionalProperties"]
                if ap is False:
                    errors.append(sub_path)
                elif isinstance(ap, dict):
                    ok, sub_err = _validate_json_value(v, ap, sub_path)
                    if not ok:
                        errors.extend(sub_err)

    return len(errors) == 0, sorted(set(errors))


class FactEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1, max_length=128)
    entity_id: str = Field(..., min_length=1, max_length=128)
    field: str = Field(..., min_length=1, max_length=128)
    value: Any = None
    unit: str = Field(default="", max_length=64)
    source_ref: str = Field(default="", max_length=256)
    revision: str = Field(default="", max_length=128)
    observed_at: str = Field(default="", max_length=64)
    expires_at: str = Field(default="", max_length=64)
    site_scope: str = Field(default="", max_length=128)
    visibility: Literal["buyer_visible", "owner_only", "internal"] = "buyer_visible"


class TaskSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mapping_version: str = Field(default="", max_length=128)
    policy_version: str = Field(default="", max_length=128)
    workflow_version: str = Field(default="", max_length=128)
    workflow_state: str = Field(default="", max_length=128)
    facts: list[FactEnvelope] = Field(default_factory=list, max_length=64)


class AllowedCapabilityRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=128)
    version: str = Field(default="1", max_length=32)
    schema_ref: str = Field(default="", max_length=128)
    description: str = Field(default="", max_length=512)
    goal_tags: list[str] = Field(default_factory=list, max_length=16)
    input_schema: dict[str, Any] = Field(default_factory=dict)


class TaskBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wall_ms: int = Field(default=1500, ge=50, le=5000)
    max_steps: int = Field(default=150, ge=1, le=500)
    max_output_bytes: int = Field(default=8192, ge=512, le=32768)
    max_memory_kb: int | None = Field(default=None, ge=64, le=524288)


class TaskProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0"] = "1.0"
    run_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, max_length=128)
    agent_id: str = Field(..., min_length=1, max_length=128)
    conversation_id: str = Field(..., min_length=1, max_length=128)
    site_scope: str = Field(..., min_length=1, max_length=128)
    actor_ref: str = Field(default="", max_length=128)
    mode: Literal["proposal_only"] = "proposal_only"
    provider: Literal["hcir", "pure-hcir"] = "pure-hcir"
    goal: str = Field(..., min_length=1, max_length=256)
    message: str = Field(..., min_length=1, max_length=8192)
    snapshot: TaskSnapshot = Field(default_factory=TaskSnapshot)
    allowed_capabilities: list[AllowedCapabilityRef] = Field(default_factory=list, max_length=32)
    budget: TaskBudget = Field(default_factory=TaskBudget)


class ProposedAction(BaseModel):
    capability_id: str
    capability_version: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TaskUsage(BaseModel):
    wall_ms: int
    steps: int
    python_alloc_peak_kb: int = 0
    native_memory_enforced: bool = False
    external_model_tokens: Literal[0] = 0


class TaskProposalResponse(BaseModel):
    contract_version: Literal["1.0"] = "1.0"
    run_id: str
    status: Literal[
        "proposed",
        "clarify",
        "unsupported",
        "needs_review",
        "budget_exceeded",
        "stale_evidence",
        "error",
    ]
    provider_used: Literal["pure-hcir"] = "pure-hcir"
    confidence: float | None = None
    proposal: ProposedAction | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    requires_review: bool = False
    side_effects_executed: Literal[False] = False
    observed_versions: dict[str, str] = Field(default_factory=dict)
    trace_id: str
    usage: TaskUsage


def _match_capabilities(
    req: TaskProposalRequest,
    buyer_facts: list[FactEnvelope],
) -> tuple[AllowedCapabilityRef | None, str, int]:
    """Domain-blind semantic/schema matching over declared AllowedCapabilityRefs."""
    goal_tokens = _tokenize(req.goal)
    msg_tokens = _tokenize(req.message)
    fact_tokens = {tok for f in buyer_facts for tok in _tokenize(f.field)}
    query_tokens = goal_tokens | msg_tokens

    scored: list[tuple[float, AllowedCapabilityRef]] = []
    steps = 0
    for cap in req.allowed_capabilities:
        steps += 1
        if steps > req.budget.max_steps:
            return None, "step_budget_exceeded", steps
        cap_id_tokens = _tokenize(cap.id)
        tag_tokens = {t for tag in cap.goal_tags for t in _tokenize(tag)}
        desc_tokens = _tokenize(cap.description)
        schema_props = (
            cap.input_schema.get("properties", {}) if isinstance(cap.input_schema, dict) else {}
        )
        schema_tokens = (
            {tok for k in schema_props for tok in _tokenize(str(k))}
            if isinstance(schema_props, dict)
            else set()
        )

        score = 0.0
        if req.goal.strip().lower() == cap.id.strip().lower():
            score += 5.0
        if req.goal.strip().lower() in {t.strip().lower() for t in cap.goal_tags}:
            score += 4.0
        score += 2.0 * len(goal_tokens & (cap_id_tokens | tag_tokens))
        score += 1.0 * len(msg_tokens & (cap_id_tokens | tag_tokens | desc_tokens))
        score += 0.5 * len(fact_tokens & schema_tokens)
        score += 0.25 * len(query_tokens & schema_tokens)
        if score > 0.0:
            scored.append((score, cap))

    if not scored:
        return None, "no_matching_capability", steps
    scored.sort(key=lambda item: (-item[0], item[1].id, item[1].version))
    if len(scored) >= 2 and (scored[0][0] - scored[1][0]) < 0.05:
        return None, "ambiguous_capability_match", steps
    return scored[0][1], "matched", steps


def _fact_canonical_payload(fact: FactEnvelope) -> str:
    return _canonical_json(
        {
            "entity_id": fact.entity_id,
            "field": fact.field,
            "value": fact.value,
            "unit": fact.unit,
            "source_ref": fact.source_ref,
            "revision": fact.revision,
            "observed_at": fact.observed_at,
            "expires_at": fact.expires_at,
            "site_scope": fact.site_scope,
            "visibility": fact.visibility,
        }
    )


def _validate_snapshot_evidence(
    facts: list[FactEnvelope],
    site_scope: str,
    now_utc: datetime,
) -> tuple[list[FactEnvelope], list[str], str]:
    """Validate fact identity uniqueness, scope, provenance, and timestamps.

    Returns ``(buyer_visible_facts, error_evidence_ids, status_code)``.
    """
    seen_by_id: dict[str, str] = {}
    for fact in facts:
        try:
            payload = _fact_canonical_payload(fact)
        except ValueError:
            return [], [fact.fact_id], "invalid_fact_provenance"
        prev = seen_by_id.get(fact.fact_id)
        if prev is not None and prev != payload:
            return [], [fact.fact_id], "duplicate_fact_id_conflict"
        seen_by_id[fact.fact_id] = payload

    buyer_facts: list[FactEnvelope] = []
    for fact in sorted(facts, key=lambda f: f.fact_id):
        if fact.visibility != "buyer_visible":
            continue
        if fact.site_scope and fact.site_scope.strip() != site_scope:
            return [], [fact.fact_id], "fact_scope_mismatch"
        if not fact.source_ref.strip() or not fact.revision.strip() or not fact.observed_at.strip():
            return [], [fact.fact_id], "invalid_fact_provenance"
        obs_dt = _parse_iso_utc(fact.observed_at)
        if obs_dt is None or obs_dt > (now_utc + _MAX_FUTURE_SKEW):
            return [], [fact.fact_id], "invalid_fact_provenance"
        if fact.expires_at.strip():
            exp_dt = _parse_iso_utc(fact.expires_at)
            if exp_dt is None or exp_dt < obs_dt:
                return [], [fact.fact_id], "invalid_fact_provenance"
        buyer_facts.append(fact)

    return buyer_facts, [], "ok"


def _ground_arguments(
    schema: dict[str, Any],
    buyer_facts: list[FactEnvelope],
    now_utc: datetime,
) -> tuple[dict[str, Any], list[str], list[str], list[str], str]:
    """Order-independent argument grounding and full JSON Schema validation."""
    props = schema.get("properties", {}) if isinstance(schema.get("properties"), dict) else {}
    required = [str(k) for k in (schema.get("required") or [])]

    args: dict[str, Any] = {}
    used_evidence: set[str] = set()
    missing_fields: set[str] = set()
    invalid_fields: set[str] = set()
    conflict_ids: set[str] = set()
    stale_hit = False
    ambiguous_entity = False

    by_field: dict[str, list[FactEnvelope]] = {}
    for fact in buyer_facts:
        by_field.setdefault(fact.field, []).append(fact)

    candidate_fields = sorted(set(props.keys()) | set(required))
    for arg_name in candidate_fields:
        candidates = sorted(by_field.get(arg_name, []), key=lambda f: f.fact_id)
        if not candidates:
            if arg_name in required:
                missing_fields.add(arg_name)
            continue

        fresh: list[FactEnvelope] = []
        for fact in candidates:
            exp_raw = fact.expires_at.strip()
            if exp_raw:
                exp_dt = _parse_iso_utc(exp_raw)
                if exp_dt is None or exp_dt < now_utc:
                    continue
            fresh.append(fact)

        if not fresh:
            stale_hit = True
            if arg_name in required:
                missing_fields.add(arg_name)
            continue

        # Order-independent conflict detection over canonical (value, unit) and entity_id.
        fingerprints: set[str] = set()
        entity_ids: set[str] = set()
        for fact in fresh:
            try:
                fp = _canonical_json({"value": fact.value, "unit": fact.unit})
            except ValueError:
                invalid_fields.add(arg_name)
                break
            fingerprints.add(fp)
            entity_ids.add(fact.entity_id)

        if len(fingerprints) > 1:
            conflict_ids.update(f.fact_id for f in fresh)
            continue
        if len(entity_ids) > 1:
            ambiguous_entity = True
            conflict_ids.update(f.fact_id for f in fresh)
            continue

        chosen = fresh[0]  # All fresh candidates share identical (value, unit, entity_id).
        args[arg_name] = chosen.value
        used_evidence.update(f.fact_id for f in fresh)

    if conflict_ids:
        code = "ambiguous_evidence_entity" if ambiguous_entity else "contradictory_evidence"
        return args, sorted(conflict_ids), sorted(missing_fields), sorted(invalid_fields), code

    if stale_hit:
        return args, sorted(used_evidence), sorted(missing_fields), sorted(invalid_fields), "stale"

    if missing_fields:
        return (
            args,
            sorted(used_evidence),
            sorted(missing_fields),
            sorted(invalid_fields),
            "missing_required",
        )

    if invalid_fields:
        return (
            args,
            sorted(used_evidence),
            [],
            sorted(invalid_fields),
            "invalid_schema",
        )

    # Full supported JSON Schema validation against the assembled argument object.
    full_schema = dict(schema)
    if "type" not in full_schema and ("properties" in full_schema or "required" in full_schema):
        full_schema["type"] = "object"
    ok, schema_errors = _validate_json_value(args, full_schema, path="$")
    if not ok:
        cleaned = [e.removeprefix("$.") for e in schema_errors]
        return args, sorted(used_evidence), [], sorted(set(cleaned)), "invalid_schema"

    # Double-check required fields cannot be missing from validated args.
    unresolved_req = sorted(k for k in required if k not in args)
    if unresolved_req:
        return args, sorted(used_evidence), unresolved_req, [], "missing_required"

    return args, sorted(used_evidence), [], [], "ok"


def _enforce_output_budget(resp: TaskProposalResponse, max_bytes: int) -> TaskProposalResponse:
    encoded = resp.model_dump_json().encode("utf-8")
    if len(encoded) <= max_bytes:
        return resp
    compact = TaskProposalResponse(
        contract_version="1.0",
        run_id=resp.run_id,
        status="budget_exceeded",
        provider_used="pure-hcir",
        confidence=None,
        proposal=None,
        evidence_refs=[],
        reason_codes=["output_budget_exceeded"],
        missing_fields=[],
        requires_review=True,
        side_effects_executed=False,
        observed_versions=resp.observed_versions,
        trace_id=resp.trace_id,
        usage=resp.usage,
    )
    if len(compact.model_dump_json().encode("utf-8")) <= max_bytes:
        return compact
    # Strip optional metadata to guarantee strict byte ceiling even at minimal budgets.
    minimal = compact.model_copy(
        update={
            "run_id": compact.run_id[:32],
            "observed_versions": {},
            "reason_codes": ["output_budget_exceeded"],
            "trace_id": compact.trace_id[:16],
        }
    )
    return minimal


def _resolve_authenticated_scope(
    api_req: Request,
    req: TaskProposalRequest,
) -> tuple[str, Any, str]:
    """Bind tenant, site, principal, and actor (with verified delegation) strictly to auth."""
    auth_tenant = require_authenticated_tenant(api_req)
    principal = extract_principal_context(api_req)
    req_state = getattr(api_req, "state", None)

    if principal.auth_method in ("none", "dev_local") or principal.principal_id.strip().lower() in (
        "",
        "anonymous",
    ):
        raise HTTPException(status_code=401, detail="verified_principal_required")

    if req.tenant_id is not None and req.tenant_id.strip() and req.tenant_id.strip() != auth_tenant:
        raise HTTPException(status_code=403, detail="tenant_scope_mismatch")

    bound_site = getattr(req_state, "site_scope", None)
    allowed_sites = getattr(req_state, "authorized_site_scopes", None)
    if not bound_site and allowed_sites is None:
        raise HTTPException(status_code=403, detail="missing_authenticated_site_scope")
    if bound_site and str(bound_site).strip() != req.site_scope:
        raise HTTPException(status_code=403, detail="site_scope_mismatch")
    if allowed_sites is not None and req.site_scope not in set(allowed_sites):
        raise HTTPException(status_code=403, detail="site_scope_unauthorized")

    auth_actor = str(getattr(req_state, "actor_ref", "") or "").strip()
    if not auth_actor:
        cand = str(principal.principal_id or "").strip()
        if cand and cand.lower() not in ("default", "anonymous"):
            auth_actor = cand
    if not auth_actor:
        raise HTTPException(status_code=403, detail="missing_authenticated_actor")

    req_actor = req.actor_ref.strip()
    if not req_actor or req_actor == auth_actor:
        return auth_tenant, principal, auth_actor

    # Acting on behalf of another actor requires verified delegation.
    delegated_refs = getattr(req_state, "delegated_actor_refs", None)
    if delegated_refs is not None and req_actor in set(delegated_refs):
        return auth_tenant, principal, req_actor

    grants = getattr(req_state, "delegation_grants", None)
    if isinstance(grants, (list, tuple)):
        for grant in grants:
            if isinstance(grant, DelegationGrant) and grant.matches(
                principal.principal_id,
                f"act_as:{req_actor}",
                req.site_scope,
            ):
                return auth_tenant, principal, req_actor

    raise HTTPException(status_code=403, detail="actor_delegation_required")


@router.post("/v1/tasks/propose", response_model=TaskProposalResponse)
async def propose_task(api_req: Request, req: TaskProposalRequest) -> TaskProposalResponse:
    """Return a strictly proposal-only, evidence-linked, budget-enforced Pure-HCIR response."""
    t0 = time.monotonic()
    auth_tenant, principal, effective_actor = _resolve_authenticated_scope(api_req, req)
    principal_id = str(principal.principal_id).strip()

    store = _get_idempotency_store()
    if not store.check_or_bind_conversation(
        tenant_id=auth_tenant,
        site_scope=req.site_scope,
        conversation_id=req.conversation_id,
        actor_ref=effective_actor,
    ):
        raise HTTPException(status_code=403, detail="conversation_actor_mismatch")

    payload_digest = hashlib.sha256(
        json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    idem_state, cached_resp = store.reserve_or_get(
        tenant_id=auth_tenant,
        site_scope=req.site_scope,
        run_id=req.run_id,
        payload_digest=payload_digest,
        principal_id=principal_id,
        actor_ref=effective_actor,
    )
    if idem_state == "forbidden":
        raise HTTPException(status_code=403, detail="idempotency_scope_mismatch")
    if idem_state == "conflict":
        raise HTTPException(status_code=409, detail="run_id_payload_conflict")
    if idem_state == "completed" and cached_resp is not None:
        return _enforce_output_budget(
            TaskProposalResponse.model_validate(cached_resp),
            req.budget.max_output_bytes,
        )
    if idem_state == "in_progress":
        raise HTTPException(status_code=409, detail="run_id_in_progress")

    observed_versions = {
        "mapping_version": req.snapshot.mapping_version,
        "policy_version": req.snapshot.policy_version,
        "workflow_version": req.snapshot.workflow_version,
    }
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    now_utc = datetime.now(timezone.utc)
    deadline_mono = t0 + (req.budget.wall_ms / 1000.0)
    cancel_event = threading.Event()

    track_mem = req.budget.max_memory_kb is not None
    was_tracing = tracemalloc.is_tracing()
    if track_mem and not was_tracing:
        tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0] if track_mem else 0

    try:
        status: Literal[
            "proposed",
            "clarify",
            "unsupported",
            "needs_review",
            "budget_exceeded",
            "stale_evidence",
            "error",
        ]
        proposal: ProposedAction | None = None
        evidence_refs: list[str] = []
        missing_fields: list[str] = []
        reason_codes: list[str] = ["proposal_only_boundary"]
        confidence: float | None = None
        requires_review = True
        steps = 0

        buyer_facts, ev_err_ids, ev_status = _validate_snapshot_evidence(
            req.snapshot.facts, req.site_scope, now_utc
        )
        steps += len(req.snapshot.facts)
        if steps > req.budget.max_steps:
            status = "budget_exceeded"
            reason_codes.append("step_budget_exceeded")
        elif ev_status != "ok":
            status = "needs_review"
            evidence_refs = ev_err_ids
            reason_codes.append(ev_status)
        else:
            matched_cap, match_reason, match_steps = _match_capabilities(req, buyer_facts)
            steps += match_steps
            if match_reason == "step_budget_exceeded" or steps > req.budget.max_steps:
                status = "budget_exceeded"
                reason_codes.append("step_budget_exceeded")
            elif match_reason == "no_matching_capability":
                status = "unsupported"
                reason_codes.append("no_matching_capability")
            elif match_reason == "ambiguous_capability_match":
                status = "clarify"
                reason_codes.append("ambiguous_capability_match")
            else:
                assert matched_cap is not None
                trusted = resolve_trusted_capability(
                    auth_tenant, matched_cap.id, matched_cap.version
                )
                if trusted is None:
                    status = "unsupported"
                    reason_codes.append("untrusted_capability_definition")
                else:
                    schema_ok, schema_err = _validate_json_schema_definition(trusted.input_schema)
                    caller_schema = matched_cap.input_schema
                    if not schema_ok:
                        status = "error"
                        reason_codes.append(schema_err)
                    elif caller_schema and (
                        _canonical_json(caller_schema) != _canonical_json(trusted.input_schema)
                    ):
                        status = "unsupported"
                        reason_codes.append("capability_schema_mismatch")
                    else:
                        args, evidence_refs, missing_fields, invalid_fields, ground_status = (
                            _ground_arguments(trusted.input_schema, buyer_facts, now_utc)
                        )
                        steps += 1
                        if steps > req.budget.max_steps:
                            status = "budget_exceeded"
                            reason_codes.append("step_budget_exceeded")
                        elif ground_status in (
                            "contradictory_evidence",
                            "ambiguous_evidence_entity",
                        ):
                            status = "needs_review"
                            reason_codes.append(ground_status)
                        elif ground_status == "stale":
                            status = "stale_evidence"
                            reason_codes.append("expired_fact_evidence")
                        elif ground_status == "invalid_schema":
                            status = "clarify"
                            missing_fields = invalid_fields
                            reason_codes.append("argument_schema_validation_failed")
                        elif ground_status == "missing_required":
                            status = "clarify"
                            reason_codes.append("missing_required_fields")
                        else:
                            # ADLI-F01: Explicitly fail closed if read_only pathway is unavailable.
                            from hbllm.serving.cognitive_registry import get_cognitive_registry
                            from hbllm.serving.state import _state

                            registry = _state.get("cognitive_registry") or get_cognitive_registry()
                            proc_fn = getattr(registry, "process_dialogue", None)
                            if proc_fn is None:
                                status = "unsupported"
                                reason_codes.append("read_only_pathway_unavailable")
                            else:
                                sig = inspect.signature(proc_fn)
                                params = sig.parameters
                                if "read_only" not in params:
                                    status = "unsupported"
                                    reason_codes.append("read_only_pathway_unavailable")
                                else:
                                    remaining_s = max(0.01, deadline_mono - time.monotonic())
                                    call_kw: dict[str, Any] = {
                                        "session_id": f"{req.site_scope}:{effective_actor}:{req.conversation_id}",
                                        "principal": principal,
                                        "read_only": True,
                                    }
                                    if "deadline_mono" in params:
                                        call_kw["deadline_mono"] = deadline_mono
                                    if "max_steps" in params:
                                        call_kw["max_steps"] = max(1, req.budget.max_steps - steps)
                                    if "cancel_event" in params:
                                        call_kw["cancel_event"] = cancel_event
                                    try:
                                        res = await asyncio.wait_for(
                                            proc_fn(auth_tenant, req.message, **call_kw),
                                            timeout=remaining_s,
                                        )
                                        runtime_steps = getattr(res, "steps_executed", None)
                                        if isinstance(runtime_steps, int) and runtime_steps >= 0:
                                            steps += runtime_steps
                                        else:
                                            steps += 1
                                        turn_status = str(getattr(res, "turn_status", "") or "")
                                        if (
                                            turn_status == "budget_exceeded"
                                            or steps > req.budget.max_steps
                                        ):
                                            status = "budget_exceeded"
                                            reason_codes.append("step_budget_exceeded")
                                            proposal = None
                                        elif turn_status == "cancelled":
                                            status = "error"
                                            reason_codes.append("request_cancelled")
                                            proposal = None
                                        else:
                                            confidence = _safe_confidence(
                                                getattr(res, "confidence", None)
                                            )
                                            if bool(getattr(res, "pending_intervention", False)):
                                                status = "needs_review"
                                                reason_codes.append(
                                                    "cognitive_intervention_requested"
                                                )
                                            elif bool(getattr(res, "is_success", False)):
                                                proposal = ProposedAction(
                                                    capability_id=trusted.capability_id,
                                                    capability_version=trusted.version,
                                                    arguments=args,
                                                )
                                                status = "proposed"
                                                reason_codes.append("pure_hcir_proposal_generated")
                                                requires_review = (
                                                    confidence is None or confidence < 0.8
                                                )
                                            else:
                                                status = "clarify"
                                                reason_codes.append(
                                                    "unresolved_requires_clarification"
                                                )
                                    except (TimeoutError, asyncio.TimeoutError):
                                        cancel_event.set()
                                        status = "budget_exceeded"
                                        reason_codes.append("wall_budget_exceeded")
                                        proposal = None
                                    except asyncio.CancelledError:
                                        cancel_event.set()
                                        raise
                                    except PermissionError:
                                        status = "unsupported"
                                        reason_codes.append("read_only_pathway_unavailable")
                                        proposal = None
                                    except RuntimeError as exc:
                                        status = "error"
                                        if "read_only_violation" in str(exc):
                                            reason_codes.append("read_only_isolation_violated")
                                        else:
                                            reason_codes.append("native_runtime_unavailable")
                                        proposal = None
                                    except Exception:
                                        status = "error"
                                        reason_codes.append("native_runtime_unavailable")
                                        proposal = None

        python_alloc_peak_kb = 0
        if track_mem:
            _, mem_peak = tracemalloc.get_traced_memory()
            python_alloc_peak_kb = max(0, int((mem_peak - mem_before) / 1024))
            if (
                req.budget.max_memory_kb is not None
                and python_alloc_peak_kb > req.budget.max_memory_kb
            ):
                status = "budget_exceeded"
                proposal = None
                reason_codes.append("python_alloc_budget_exceeded")

        wall_ms = max(0, int((time.monotonic() - t0) * 1000))
        resp = TaskProposalResponse(
            contract_version="1.0",
            run_id=req.run_id,
            status=status,
            provider_used="pure-hcir",
            confidence=confidence,
            proposal=proposal,
            evidence_refs=evidence_refs,
            reason_codes=reason_codes,
            missing_fields=missing_fields,
            requires_review=requires_review,
            side_effects_executed=False,
            observed_versions=observed_versions,
            trace_id=trace_id,
            usage=TaskUsage(
                wall_ms=wall_ms,
                steps=steps,
                python_alloc_peak_kb=python_alloc_peak_kb,
                native_memory_enforced=False,
                external_model_tokens=0,
            ),
        )
        resp = _enforce_output_budget(resp, req.budget.max_output_bytes)
        completed_ok = store.complete(
            tenant_id=auth_tenant,
            site_scope=req.site_scope,
            run_id=req.run_id,
            payload_digest=payload_digest,
            response=resp.model_dump(mode="json"),
            principal_id=principal_id,
            actor_ref=effective_actor,
        )
        if not completed_ok:
            raise HTTPException(
                status_code=409,
                detail="Task proposal completion rejected by CAS; reservation no longer in_progress",
            )
        return resp
    except BaseException:
        cancel_event.set()
        # /v1/tasks/propose is strictly read-only (side_effects_executed=False), so
        # cancelling/failing it releases the incomplete reservation for safe retry (F04).
        store.release_incomplete(
            tenant_id=auth_tenant,
            site_scope=req.site_scope,
            run_id=req.run_id,
            payload_digest=payload_digest,
            principal_id=principal_id,
            actor_ref=effective_actor,
        )
        raise
    finally:
        cancel_event.set()
        if track_mem and not was_tracing:
            tracemalloc.stop()
