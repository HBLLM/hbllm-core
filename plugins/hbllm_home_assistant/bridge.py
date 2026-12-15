"""Home Assistant REST + MQTT bridge, ADR 009 action gating, and sensory grounding."""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import math
import os
import threading
import time
import urllib.parse
import uuid
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.sensory import SensoryToSymbolicDeRenderer
from hbllm.hcir.kernel.normative import (
    DelegationGrant,
    NormativeEvaluator,
    PrincipalContext,
)
from hbllm.hcir.nodes import EvidenceNode, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, TrustTier
from hbllm.network.messages import Message, MessageType
from hbllm.plugin.sdk import HBLLMPlugin, subscribe
from plugins.hbllm_home_assistant.home_pack import capability_for_ha_service

HAHttpTransport = Callable[[str, str, dict[str, Any] | None, dict[str, str], float], Any]

_WORKSPACE_LOCKS_GUARD = threading.Lock()
_WORKSPACE_ACTION_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)


def _default_http_transport(
    method: str,
    url: str,
    body: dict[str, Any] | None,
    headers: dict[str, str],
    timeout_s: float,
) -> Any:
    """Perform a scheme-validated HTTP/HTTPS JSON request using stdlib ``http.client``."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported Home Assistant URL scheme/host: {url!r}")
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    req_headers = dict(headers)
    payload_bytes: bytes | None = None
    if body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(parsed.netloc, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.netloc, timeout=timeout_s)
    )
    try:
        conn.request(method.upper(), path, body=payload_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"Home Assistant HTTP {resp.status}: {raw}")
        return json.loads(raw) if raw.strip() else {}
    finally:
        conn.close()


@dataclass(frozen=True)
class HomeAssistantConfig:
    """Configuration for connecting HBLLM to a Home Assistant instance."""

    base_url: str
    token: str
    tenant_id: str
    owner_id: str
    jurisdiction: str = "LK"
    timeout_s: float = 10.0
    scene_id: str = "home_main"

    @classmethod
    def from_env(
        cls,
        *,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> HomeAssistantConfig:
        return cls(
            base_url=os.environ.get("HA_BASE_URL", "http://127.0.0.1:8123").rstrip("/"),
            token=os.environ.get("HA_TOKEN", ""),
            tenant_id=tenant_id or os.environ.get("HA_TENANT_ID", "home_default"),
            owner_id=owner_id or os.environ.get("HA_OWNER_ID", "owner"),
            jurisdiction=os.environ.get("HA_JURISDICTION", "LK"),
        )


@dataclass(frozen=True)
class HomeActionOutcome:
    """Result of a normatively gated Home Assistant service call."""

    allowed: bool
    decision: str
    capability: str
    entity_id: str
    service: str
    reason: str
    audit_node_id: str | None
    ha_response: Any = None
    action_status: str = "denied"
    reconciliation_required: bool = False
    idempotency_key: str = ""


@dataclass(frozen=True)
class HomeSyncOutcome:
    """Result of syncing Home Assistant or MQTT states into HCIR + manual verification."""

    numeric_channels: int
    discrete_events: int
    committed_ops: int
    contradictions: tuple[dict[str, Any], ...] = ()


def _infer_modality_from_ha(entity_id: str, unit: str) -> ModalitySource:
    u = unit.strip().lower()
    eid = entity_id.strip().lower()
    if u in ("°c", "c", "°f", "f", "k") or "temp" in eid or "thermostat" in eid:
        return ModalitySource.THERMAL
    if u in ("v", "mv", "a", "ma", "w", "kw", "kwh", "wh", "hz", "%") and any(
        tok in eid for tok in ("volt", "amp", "watt", "power", "battery", "inverter", "solar")
    ):
        return ModalitySource.ELECTRICAL
    if any(tok in eid for tok in ("smoke", "gas", "co2", "voc")):
        return ModalitySource.CHEMICAL
    return ModalitySource.ENVIRONMENTAL_SENSOR


def _channel_name_from_entity(entity_id: str) -> str:
    raw = entity_id.split(".", 1)[1] if "." in entity_id else entity_id
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw.lower()).strip("_")


class HomeAssistantBridge:
    """Bridges Home Assistant REST/MQTT state into HBLLM with ADR 009 governance."""

    def __init__(
        self,
        config: HomeAssistantConfig,
        system: Any,
        *,
        transport: HAHttpTransport | None = None,
    ) -> None:
        self.config = config
        self.system = system
        self._transport: HAHttpTransport = transport or _default_http_transport
        self._evaluator = NormativeEvaluator()
        self._sensory_derender = SensoryToSymbolicDeRenderer()
        self._knowledge_bridge = MultimodalKnowledgeBridge()
        self._action_lock = threading.RLock()

    def _resolve_audit_workspace(self) -> tuple[Any, Any]:
        tw = getattr(self.system, "tiered_workspace", None)
        if tw is not None and getattr(tw, "persistent", None) is not None:
            return tw.persistent, getattr(tw, "system_grant", None)
        return self.system.workspace, None

    def _lock_for_audit_workspace(self, audit_ws: Any) -> threading.RLock:
        with _WORKSPACE_LOCKS_GUARD:
            try:
                lock = _WORKSPACE_ACTION_LOCKS.get(audit_ws)
                if lock is None:
                    lock = threading.RLock()
                    _WORKSPACE_ACTION_LOCKS[audit_ws] = lock
                return lock
            except TypeError:
                return self._action_lock

    @staticmethod
    def _outcome_from_existing_record(
        *,
        existing_record: Any,
        action_node_id: str,
        intent_digest: str,
        eff_idem_key: str,
        capability: str,
        entity_id: str,
        service: str,
        default_decision: str,
        default_reason: str,
    ) -> HomeActionOutcome | None:
        if existing_record is None or not isinstance(existing_record.properties, Mapping):
            return None
        rec_props = existing_record.properties
        if str(rec_props.get("payload_digest", "")) != intent_digest:
            return HomeActionOutcome(
                allowed=False,
                decision="deny",
                capability=capability,
                entity_id=entity_id,
                service=service,
                reason="Conflicting request parameters for existing idempotency_key",
                audit_node_id=action_node_id,
                ha_response=None,
                action_status="idempotency_conflict",
                idempotency_key=eff_idem_key,
            )
        prev_status = str(rec_props.get("action_status", ""))
        if prev_status == "dispatched":
            return HomeActionOutcome(
                allowed=True,
                decision=str(rec_props.get("decision", default_decision)),
                capability=capability,
                entity_id=entity_id,
                service=service,
                reason=str(rec_props.get("reason", default_reason)),
                audit_node_id=action_node_id,
                ha_response=copy.deepcopy(rec_props.get("ha_response")),
                action_status="dispatched",
                idempotency_key=eff_idem_key,
            )
        if prev_status in ("intent_authorized", "reconciliation_required"):
            return HomeActionOutcome(
                allowed=True,
                decision=str(rec_props.get("decision", default_decision)),
                capability=capability,
                entity_id=entity_id,
                service=service,
                reason=(
                    "Previous execution attempt is in-flight or requires reconciliation; "
                    "refusing duplicate dispatch"
                ),
                audit_node_id=action_node_id,
                ha_response=None,
                action_status="reconciliation_required",
                reconciliation_required=True,
                idempotency_key=eff_idem_key,
            )
        return None

    def _commit_audit(
        self,
        *,
        capability: str,
        entity_id: str,
        principal: PrincipalContext,
        decision: str,
        reason: str,
        phase: str = "decision",
        idempotency_key: str = "",
        payload_digest: str = "",
        node_id: str | None = None,
        action_status: str = "",
        canonical_request: Mapping[str, Any] | None = None,
        ha_response: Any = None,
        create_only: bool = False,
    ) -> str:
        eff_node_id = node_id or f"ha_audit_{uuid.uuid4().hex[:12]}"
        props: dict[str, Any] = {
            "capability": capability,
            "entity_id": entity_id,
            "principal_id": principal.principal_id,
            "trust_tier": int(principal.effective_trust_tier()),
            "decision": decision,
            "reason": reason,
            "phase": phase,
            "idempotency_key": idempotency_key,
            "payload_digest": payload_digest,
            "action_status": action_status or phase,
        }
        if canonical_request is not None:
            props["canonical_request"] = copy.deepcopy(dict(canonical_request))
        if ha_response is not None:
            props["ha_response"] = copy.deepcopy(ha_response)
        node = EvidenceNode(
            id=eff_node_id,
            claim_id=f"{capability}:{entity_id}",
            source_uri=f"homeassistant://{entity_id}",
            scope=Scope(tenant_id=self.config.tenant_id),
            provenance=Provenance(
                created_by="plugin_home_assistant",
                source_node="home_assistant_bridge",
            ),
            lifecycle=NodeLifecycle.OBSERVED,
            properties=props,
        )
        op = TransactionOperation(
            op=TransactionOp.ADD_NODE if create_only else TransactionOp.UPSERT_NODE,
            node_id=node.id,
            node_data=node.model_dump(),
        )
        audit_ws, grant = self._resolve_audit_workspace()
        res = (
            audit_ws.commit_operations(
                [op],
                author="plugin_home_assistant",
                grant=grant,
                tenant_id=self.config.tenant_id,
            )
            if grant is not None
            else audit_ws.commit_operations(
                [op],
                author="plugin_home_assistant",
                tenant_id=self.config.tenant_id,
            )
        )
        if not getattr(res, "is_committed", False):
            raise RuntimeError(f"HA audit commit rejected: {getattr(res, 'error', '')}")
        return eff_node_id

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _canonicalize_action_request(
        domain: str,
        service: str,
        entity_id: str,
        service_data: Mapping[str, Any] | None,
    ) -> tuple[str, str, str, dict[str, Any], str]:
        dom = domain.strip()
        svc = service.strip()
        eid = entity_id.strip()
        if not dom or not svc or not eid:
            raise ValueError("Home Assistant domain, service, and entity_id must be non-empty")
        if eid in {"*", "all"} or "," in eid or "*" in eid:
            raise ValueError(f"Wildcard or multi-target entity_id rejected: {eid!r}")

        forbidden_selectors = {"area_id", "device_id", "floor_id", "label_id", "target"}
        canonical_payload: dict[str, Any] = {"entity_id": eid}
        if service_data:
            for raw_k, raw_v in service_data.items():
                key = str(raw_k)
                if key in forbidden_selectors:
                    raise ValueError(
                        f"Broad/conflicting Home Assistant target selector '{key}' rejected"
                    )
                if key == "entity_id":
                    if not isinstance(raw_v, str) or raw_v.strip() != eid:
                        raise ValueError(
                            f"service_data['entity_id'] ({raw_v!r}) conflicts with authorized entity_id {eid!r}"
                        )
                    continue
                canonical_payload[key] = raw_v

        payload_digest = hashlib.sha256(
            json.dumps(
                canonical_payload, sort_keys=True, separators=(",", ":"), default=repr
            ).encode("utf-8")
        ).hexdigest()
        return dom, svc, eid, canonical_payload, payload_digest

    def execute_device_action(
        self,
        *,
        domain: str,
        service: str,
        entity_id: str,
        principal: PrincipalContext,
        service_data: Mapping[str, Any] | None = None,
        delegations: Sequence[DelegationGrant] = (),
        runtime_context: Mapping[str, Any] | None = None,
        source_provenance: Provenance | None = None,
        loud: bool = False,
        idempotency_key: str = "",
    ) -> HomeActionOutcome:
        """Gate a canonicalized Home Assistant service call through ``NormativeEvaluator`` with pre-dispatch durable audit."""
        try:
            dom, svc, eid, canonical_payload, payload_digest = self._canonicalize_action_request(
                domain, service, entity_id, service_data
            )
        except ValueError as exc:
            capability = capability_for_ha_service(
                domain or "unknown", service or "unknown", loud=loud
            )
            audit_id = self._commit_audit(
                capability=capability,
                entity_id=str(entity_id),
                principal=principal,
                decision="deny",
                reason=str(exc),
                phase="rejected_canonicalization",
            )
            return HomeActionOutcome(
                allowed=False,
                decision="deny",
                capability=capability,
                entity_id=str(entity_id),
                service=str(service),
                reason=str(exc),
                audit_node_id=audit_id,
                action_status="denied",
            )

        capability = capability_for_ha_service(dom, svc, loud=loud, service_data=canonical_payload)
        tw = getattr(self.system, "tiered_workspace", None)
        gov_ws = tw if tw is not None else getattr(self.system, "workspace", None)
        verdict = self._evaluator.evaluate_action(
            gov_ws,
            capability=capability,
            target=eid,
            params=canonical_payload,
            principal=principal,
            jurisdiction=self.config.jurisdiction,
            runtime_context=runtime_context,
            delegations=delegations,
            source_provenance=source_provenance,
        )

        if not verdict.allowed:
            audit_id = self._commit_audit(
                capability=capability,
                entity_id=eid,
                principal=principal,
                decision=verdict.decision.value,
                reason=verdict.reason,
                phase="denied",
                payload_digest=payload_digest,
            )
            return HomeActionOutcome(
                allowed=False,
                decision=verdict.decision.value,
                capability=capability,
                entity_id=eid,
                service=svc,
                reason=verdict.reason,
                audit_node_id=audit_id,
                ha_response=None,
                action_status="denied",
            )

        eff_idem_key = str(idempotency_key or "").strip() or uuid.uuid4().hex
        intent_digest = hashlib.sha256(
            json.dumps(
                {
                    "domain": dom,
                    "service": svc,
                    "entity_id": eid,
                    "payload": canonical_payload,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        frozen_request = {
            "domain": dom,
            "service": svc,
            "entity_id": eid,
            "payload": copy.deepcopy(canonical_payload),
        }
        action_node_id = (
            "ha_action_"
            + hashlib.sha256(
                json.dumps(
                    [self.config.tenant_id, principal.principal_id, eff_idem_key],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:24]
        )

        audit_ws, _ = self._resolve_audit_workspace()
        ws_lock = self._lock_for_audit_workspace(audit_ws)
        with ws_lock:
            existing_record = audit_ws.get_node(action_node_id)
            prior_outcome = self._outcome_from_existing_record(
                existing_record=existing_record,
                action_node_id=action_node_id,
                intent_digest=intent_digest,
                eff_idem_key=eff_idem_key,
                capability=capability,
                entity_id=eid,
                service=svc,
                default_decision=verdict.decision.value,
                default_reason=verdict.reason,
            )
            if prior_outcome is not None:
                return prior_outcome

            try:
                intent_audit_id = self._commit_audit(
                    capability=capability,
                    entity_id=eid,
                    principal=principal,
                    decision=verdict.decision.value,
                    reason=verdict.reason,
                    phase="intent_authorized",
                    idempotency_key=eff_idem_key,
                    payload_digest=intent_digest,
                    node_id=action_node_id,
                    action_status="intent_authorized",
                    canonical_request=frozen_request,
                    create_only=True,
                )
            except Exception as exc:
                raced_outcome = self._outcome_from_existing_record(
                    existing_record=audit_ws.get_node(action_node_id),
                    action_node_id=action_node_id,
                    intent_digest=intent_digest,
                    eff_idem_key=eff_idem_key,
                    capability=capability,
                    entity_id=eid,
                    service=svc,
                    default_decision=verdict.decision.value,
                    default_reason=verdict.reason,
                )
                if raced_outcome is not None:
                    return raced_outcome
                return HomeActionOutcome(
                    allowed=False,
                    decision="deny",
                    capability=capability,
                    entity_id=eid,
                    service=svc,
                    reason=f"Pre-dispatch durable audit failed: {exc}",
                    audit_node_id=None,
                    ha_response=None,
                    action_status="rejected_pre_dispatch",
                    idempotency_key=eff_idem_key,
                )

        url = f"{self.config.base_url.rstrip('/')}/api/services/{dom}/{svc}"
        try:
            resp = self._transport(
                "POST",
                url,
                copy.deepcopy(canonical_payload),
                self._auth_headers(),
                self.config.timeout_s,
            )
        except Exception as exc:
            recon_audit_id: str | None = intent_audit_id
            try:
                recon_audit_id = self._commit_audit(
                    capability=capability,
                    entity_id=eid,
                    principal=principal,
                    decision=verdict.decision.value,
                    reason=f"Transport indeterminate/failed: {exc}",
                    phase="reconciliation_required",
                    idempotency_key=eff_idem_key,
                    payload_digest=intent_digest,
                    node_id=action_node_id,
                    action_status="reconciliation_required",
                    canonical_request=frozen_request,
                )
            except Exception as audit_exc:
                recon_audit_id = action_node_id or intent_audit_id
                return HomeActionOutcome(
                    allowed=True,
                    decision=verdict.decision.value,
                    capability=capability,
                    entity_id=eid,
                    service=svc,
                    reason=(
                        f"Transport failed ({exc}) and reconciliation audit commit failed "
                        f"({audit_exc})"
                    ),
                    audit_node_id=recon_audit_id,
                    ha_response=None,
                    action_status="reconciliation_required",
                    reconciliation_required=True,
                    idempotency_key=eff_idem_key,
                )
            return HomeActionOutcome(
                allowed=True,
                decision=verdict.decision.value,
                capability=capability,
                entity_id=eid,
                service=svc,
                reason=f"Transport failure requires reconciliation: {exc}",
                audit_node_id=recon_audit_id or intent_audit_id,
                ha_response=None,
                action_status="reconciliation_required",
                reconciliation_required=True,
                idempotency_key=eff_idem_key,
            )

        try:
            post_audit_id = self._commit_audit(
                capability=capability,
                entity_id=eid,
                principal=principal,
                decision=verdict.decision.value,
                reason=verdict.reason,
                phase="dispatched",
                idempotency_key=eff_idem_key,
                payload_digest=intent_digest,
                node_id=action_node_id,
                action_status="dispatched",
                canonical_request=frozen_request,
                ha_response=resp,
            )
        except Exception as exc:
            return HomeActionOutcome(
                allowed=True,
                decision=verdict.decision.value,
                capability=capability,
                entity_id=eid,
                service=svc,
                reason=f"Post-dispatch audit commit failed after effect: {exc}",
                audit_node_id=intent_audit_id,
                ha_response=resp,
                action_status="reconciliation_required",
                reconciliation_required=True,
                idempotency_key=eff_idem_key,
            )

        return HomeActionOutcome(
            allowed=True,
            decision=verdict.decision.value,
            capability=capability,
            entity_id=eid,
            service=svc,
            reason=verdict.reason,
            audit_node_id=post_audit_id,
            ha_response=resp,
            action_status="dispatched",
            idempotency_key=eff_idem_key,
        )

    def fetch_states(self) -> list[dict[str, Any]]:
        """Fetch current entity states via Home Assistant ``GET /api/states``."""
        url = f"{self.config.base_url.rstrip('/')}/api/states"
        raw = self._transport("GET", url, None, self._auth_headers(), self.config.timeout_s)
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, Mapping)]

    def ingest_ha_states(
        self,
        states: Sequence[Mapping[str, Any]],
        *,
        scene_id: str | None = None,
        verify_against_manuals: bool = True,
    ) -> HomeSyncOutcome:
        """De-render Home Assistant states into HCIR and verify against ingested manuals."""
        resolved_scene = scene_id or self.config.scene_id
        now_s = time.time()
        signals_1d: dict[str, list[float]] = {}
        channels: dict[str, SensoryChannelSpec] = {}
        discrete_events: list[DiscreteSensorReading] = []

        for st in states:
            entity_id = str(st.get("entity_id", "")).strip()
            if not entity_id:
                continue
            attrs = st.get("attributes") if isinstance(st.get("attributes"), Mapping) else {}
            unit = str((attrs or {}).get("unit_of_measurement", "") or "")
            raw_val = st.get("state")
            ch_id = _channel_name_from_entity(entity_id)

            numeric_val: float | None = None
            if raw_val is not None and not isinstance(raw_val, bool):
                try:
                    parsed = float(str(raw_val))
                    if math.isfinite(parsed):
                        numeric_val = parsed
                except (TypeError, ValueError):
                    numeric_val = None

            if numeric_val is not None:
                modality = _infer_modality_from_ha(entity_id, unit)
                signals_1d[ch_id] = [numeric_val, numeric_val]
                channels[ch_id] = SensoryChannelSpec(
                    channel_id=ch_id,
                    modality=modality,
                    unit=unit,
                    sample_rate_hz=1.0,
                )
            elif raw_val is not None:
                discrete_events.append(
                    DiscreteSensorReading(
                        channel_id=ch_id,
                        state_value=str(raw_val),
                        prev_value="unknown",
                        timestamp_s=now_s,
                        modality=ModalitySource.DISCRETE,
                    )
                )

        if not signals_1d and not discrete_events:
            return HomeSyncOutcome(0, 0, 0, ())

        pkt = SensoryPacket(
            signals_1d=signals_1d,
            discrete_events=discrete_events,
            channels=channels,
            timestamp_s=now_s,
        )
        ws = self.system.workspace
        res = self._sensory_derender.de_render(
            pkt,
            tenant_id=self.config.tenant_id,
            scene_id=resolved_scene,
        )
        committed_ops = 0
        if res.operations:
            commit = ws.commit_operations(
                res.operations,
                author="plugin_home_assistant",
                tenant_id=self.config.tenant_id,
            )
            if not commit.is_committed:
                raise RuntimeError(f"HA state commit rejected: {getattr(commit, 'error', '')}")
            committed_ops = len(res.operations)

        contradictions: list[dict[str, Any]] = []
        if verify_against_manuals:
            self._knowledge_bridge.commit_scene_to_book_knowledge(
                ws, tenant_id=self.config.tenant_id, scene_id=resolved_scene
            )
            checks = self._knowledge_bridge.commit_book_verification(
                ws, tenant_id=self.config.tenant_id, scene_id=resolved_scene
            )
            for chk in checks:
                if chk.verdict == "contradicts":
                    contradictions.append(
                        {
                            "belief_id": chk.belief_id,
                            "statement": chk.statement,
                            "verdict": chk.verdict,
                            "measured_value": chk.measured_value,
                        }
                    )

        return HomeSyncOutcome(
            numeric_channels=len(signals_1d),
            discrete_events=len(discrete_events),
            committed_ops=committed_ops,
            contradictions=tuple(contradictions),
        )

    def sync_states_to_workspace(
        self,
        *,
        scene_id: str | None = None,
        verify_against_manuals: bool = True,
    ) -> HomeSyncOutcome:
        """Fetch live states from Home Assistant REST API and ingest into HCIR."""
        states = self.fetch_states()
        return self.ingest_ha_states(
            states, scene_id=scene_id, verify_against_manuals=verify_against_manuals
        )

    def ingest_mqtt_payload(
        self,
        *,
        topic: str,
        payload: str | bytes | Mapping[str, Any],
        scene_id: str | None = None,
        verify_against_manuals: bool = True,
    ) -> HomeSyncOutcome:
        """Normalize an MQTT telemetry payload into Home Assistant state objects and ingest."""
        base_name = _channel_name_from_entity(topic.replace("/", "_")) or "mqtt_sensor"
        data: Any = payload
        if isinstance(payload, bytes):
            data = payload.decode("utf-8", errors="replace")
        if isinstance(data, str):
            stripped = data.strip()
            try:
                data = json.loads(stripped)
            except ValueError:
                data = stripped

        synthetic_states: list[dict[str, Any]] = []
        if isinstance(data, Mapping):
            unit = str(data.get("unit", "") or "")
            if "value" in data:
                synthetic_states.append(
                    {
                        "entity_id": f"sensor.{base_name}",
                        "state": data["value"],
                        "attributes": {"unit_of_measurement": unit},
                    }
                )
            else:
                for k, v in data.items():
                    if k == "unit":
                        continue
                    synthetic_states.append(
                        {
                            "entity_id": f"sensor.{base_name}_{_channel_name_from_entity(str(k))}",
                            "state": v,
                            "attributes": {"unit_of_measurement": unit},
                        }
                    )
        else:
            is_num = False
            try:
                is_num = math.isfinite(float(str(data)))
            except (TypeError, ValueError):
                is_num = False
            dom = "sensor" if is_num else "binary_sensor"
            synthetic_states.append(
                {
                    "entity_id": f"{dom}.{base_name}",
                    "state": data,
                    "attributes": {},
                }
            )

        return self.ingest_ha_states(
            synthetic_states,
            scene_id=scene_id,
            verify_against_manuals=verify_against_manuals,
        )


def _principal_from_payload(payload: Mapping[str, Any]) -> PrincipalContext:
    """Reconstruct a fail-closed ``PrincipalContext`` from a bus message payload."""
    raw_tier = payload.get("trust_tier", int(TrustTier.UNTRUSTED))
    try:
        tier = TrustTier(int(raw_tier))
    except (TypeError, ValueError):
        tier = TrustTier.UNTRUSTED
    pid = str(payload.get("principal_id", "") or "").strip() or "anonymous"
    role = str(payload.get("role_tag", "") or "").strip() or "unknown"
    auth_method = str(payload.get("auth_method", "none") or "none").strip()
    try:
        auth_conf = float(payload.get("auth_confidence", 0.0))
    except (TypeError, ValueError):
        auth_conf = 0.0
    if auth_method == "none" or auth_conf <= 0.0 or pid == "anonymous":
        tier = TrustTier.UNTRUSTED
    return PrincipalContext(
        principal_id=pid,
        role_tag=role,
        trust_tier=tier,
        auth_method=auth_method,
        auth_confidence=auth_conf,
    )


class HomeAssistantPlugin(HBLLMPlugin):
    """Declarative ``HBLLMPlugin`` exposing Home Assistant & MQTT topics on ``MessageBus``."""

    def __init__(
        self,
        bridge: HomeAssistantBridge,
        *,
        node_id: str = "plugin_home_assistant",
        trusted_command_sources: frozenset[str] = frozenset(),
        trusted_sensor_sources: frozenset[str] = frozenset(),
        principal_resolver: Callable[[Message], PrincipalContext] | None = None,
        allow_unverified_payload_principal: bool = False,
    ) -> None:
        super().__init__(
            node_id=node_id,
            capabilities=["home.control", "home.sensor_sync", "home.mqtt"],
        )
        self.bridge = bridge
        self._trusted_command_sources = frozenset(trusted_command_sources)
        self._trusted_sensor_sources = frozenset(trusted_sensor_sources)
        self._principal_resolver = principal_resolver
        self._allow_unverified_payload_principal = allow_unverified_payload_principal

    def _resolve_command_principal(self, message: Message) -> PrincipalContext:
        bound_uid = str(getattr(message, "user_id", "") or "").strip()
        if self._principal_resolver is not None:
            resolved = self._principal_resolver(message)
            if bound_uid and bound_uid != "default" and resolved.principal_id != bound_uid:
                return PrincipalContext(
                    principal_id=bound_uid,
                    role_tag="unverified",
                    trust_tier=TrustTier.UNTRUSTED,
                    auth_method="principal_mismatch",
                    auth_confidence=0.0,
                )
            return resolved

        if not self._allow_unverified_payload_principal:
            return PrincipalContext(
                principal_id=bound_uid or "anonymous",
                role_tag="unverified",
                trust_tier=TrustTier.UNTRUSTED,
                auth_method="missing_principal_resolver",
                auth_confidence=0.0,
            )

        p = message.payload or {}
        is_verified_channel = bool(getattr(message, "is_security_cleared", False)) and (
            not self._trusted_command_sources
            or message.source_node_id in self._trusted_command_sources
        )
        if not is_verified_channel:
            return PrincipalContext(
                principal_id=bound_uid or "anonymous",
                role_tag="unverified",
                trust_tier=TrustTier.UNTRUSTED,
                auth_method="unverified_bus_payload",
                auth_confidence=0.0,
            )

        base = _principal_from_payload(p)
        if bound_uid:
            if base.principal_id not in ("anonymous", bound_uid):
                return PrincipalContext(
                    principal_id=bound_uid,
                    role_tag="unverified",
                    trust_tier=TrustTier.UNTRUSTED,
                    auth_method="principal_mismatch",
                    auth_confidence=0.0,
                )
            return PrincipalContext(
                principal_id=bound_uid,
                role_tag=base.role_tag,
                trust_tier=base.trust_tier,
                auth_method=base.auth_method,
                auth_confidence=base.auth_confidence,
            )
        return base

    @subscribe("home.command")
    async def on_home_command(self, message: Message) -> None:
        p = message.payload or {}
        if not message.tenant_id or message.tenant_id != self.bridge.config.tenant_id:
            resp = Message(
                type=MessageType.RESPONSE,
                source_node_id=self.node_id,
                tenant_id=self.bridge.config.tenant_id,
                correlation_id=message.correlation_id or message.id,
                topic="home.command.result",
                payload={
                    "allowed": False,
                    "decision": "deny",
                    "capability": "",
                    "entity_id": str(p.get("entity_id", "")),
                    "service": str(p.get("service", "")),
                    "reason": "Tenant mismatch on home.command",
                    "audit_node_id": None,
                },
            )
            await self.publish("home.command.result", resp)
            return

        principal = self._resolve_command_principal(message)
        idem_key = (
            str(p.get("idempotency_key", "") or "").strip()
            or (f"msg:{message.id}" if message.id else "")
            or (f"corr:{message.correlation_id}" if message.correlation_id else "")
        )
        outcome = self.bridge.execute_device_action(
            domain=str(p.get("domain", "")),
            service=str(p.get("service", "")),
            entity_id=str(p.get("entity_id", "")),
            principal=principal,
            service_data=p.get("service_data")
            if isinstance(p.get("service_data"), Mapping)
            else None,
            runtime_context=p.get("runtime_context")
            if isinstance(p.get("runtime_context"), Mapping)
            else None,
            loud=bool(p.get("loud", False)),
            idempotency_key=idem_key,
        )
        resp = Message(
            type=MessageType.RESPONSE,
            source_node_id=self.node_id,
            tenant_id=self.bridge.config.tenant_id,
            correlation_id=message.correlation_id or message.id,
            topic="home.command.result",
            payload={
                "allowed": outcome.allowed,
                "decision": outcome.decision,
                "action_status": outcome.action_status,
                "reconciliation_required": outcome.reconciliation_required,
                "idempotency_key": outcome.idempotency_key,
                "capability": outcome.capability,
                "entity_id": outcome.entity_id,
                "service": outcome.service,
                "reason": outcome.reason,
                "audit_node_id": outcome.audit_node_id,
            },
        )
        await self.publish("home.command.result", resp)

    @subscribe("home.sensor.sync")
    async def on_sensor_sync(self, message: Message) -> None:
        if not message.tenant_id or message.tenant_id != self.bridge.config.tenant_id:
            return
        if (
            not self._trusted_sensor_sources
            or message.source_node_id not in self._trusted_sensor_sources
        ):
            return
        p = message.payload or {}
        scene_id = str(p.get("scene_id", "") or "") or None
        verify = bool(p.get("verify_against_manuals", True))
        if isinstance(p.get("states"), Sequence):
            sync = self.bridge.ingest_ha_states(
                p["states"], scene_id=scene_id, verify_against_manuals=verify
            )
        else:
            sync = self.bridge.sync_states_to_workspace(
                scene_id=scene_id, verify_against_manuals=verify
            )
        ev = Message(
            type=MessageType.EVENT,
            source_node_id=self.node_id,
            tenant_id=self.bridge.config.tenant_id,
            correlation_id=message.correlation_id or message.id,
            topic="home.sensor.synced",
            payload={
                "numeric_channels": sync.numeric_channels,
                "discrete_events": sync.discrete_events,
                "committed_ops": sync.committed_ops,
                "contradictions": list(sync.contradictions),
            },
        )
        await self.publish("home.sensor.synced", ev)

    @subscribe("home.mqtt.message")
    async def on_mqtt_message(self, message: Message) -> None:
        if not message.tenant_id or message.tenant_id != self.bridge.config.tenant_id:
            return
        if (
            not self._trusted_sensor_sources
            or message.source_node_id not in self._trusted_sensor_sources
        ):
            return
        p = message.payload or {}
        sync = self.bridge.ingest_mqtt_payload(
            topic=str(p.get("mqtt_topic", "home/sensor")),
            payload=p.get("mqtt_payload", {}),
            scene_id=str(p.get("scene_id", "") or "") or None,
            verify_against_manuals=bool(p.get("verify_against_manuals", True)),
        )
        ev = Message(
            type=MessageType.EVENT,
            source_node_id=self.node_id,
            tenant_id=self.bridge.config.tenant_id,
            correlation_id=message.correlation_id or message.id,
            topic="home.sensor.synced",
            payload={
                "numeric_channels": sync.numeric_channels,
                "discrete_events": sync.discrete_events,
                "committed_ops": sync.committed_ops,
                "contradictions": list(sync.contradictions),
            },
        )
        await self.publish("home.sensor.synced", ev)
