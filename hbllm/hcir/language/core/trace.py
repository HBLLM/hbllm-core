"""Sanitized End-to-End Turn Trace & Claim-Level Observability (LICC-032 / ADR 0023).

Provides deterministic, zero-LLM observability across parsing, grounding,
evidence verification, response planning, native Rust/Python path attribution,
bounded latency/RSS measurement, PII/secret redaction, and retention controls.
"""

from __future__ import annotations

import hashlib
import re
import resource
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api[_-]?key|token|auth(?:orization)?)\s*[:=]\s*(['\"]?)[^\s,'\";]+\2"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_SK_KEY_RE = re.compile(r"\b(?:sk|ghp|xox[baprs]|AKIA)[-_A-Za-z0-9]{10,}\b")


def redact_sensitive_content(text: str) -> str:
    """Redact credentials, API keys, bearer tokens, and email PII from trace payloads."""
    if not text:
        return ""
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", text)
    cleaned = _SK_KEY_RE.sub("[SECRET_REDACTED]", cleaned)
    cleaned = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[EMAIL_REDACTED]", cleaned)
    return cleaned


def current_peak_rss_kb() -> int:
    """Return process peak resident set size in KiB across macOS and Linux."""
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return max(0, raw // 1024)
    return max(0, raw)


class NativeModeViolationError(RuntimeError):
    """Raised when an external LLM call is attempted under strict native-only enforcement."""


class NativeExecutionAuditor:
    """Scoped auditor verifying zero external LLM invocations during Pure-HCIR evaluation."""

    _active_stack: list[NativeExecutionAuditor] = []

    def __init__(self, *, strict: bool = True) -> None:
        self.strict = strict
        self.external_llm_calls: int = 0
        self.providers_attempted: list[str] = []

    @classmethod
    def record_external_call(cls, provider: str) -> None:
        for auditor in cls._active_stack:
            auditor.external_llm_calls += 1
            auditor.providers_attempted.append(provider)
            if auditor.strict:
                raise NativeModeViolationError(
                    f"External LLM provider '{provider}' blocked in strict Pure-HCIR native mode"
                )

    @classmethod
    def current_calls(cls) -> int:
        if not cls._active_stack:
            return 0
        return cls._active_stack[-1].external_llm_calls

    @contextmanager
    def scope(self) -> Iterator[NativeExecutionAuditor]:
        self._active_stack.append(self)
        try:
            yield self
        finally:
            if self._active_stack and self._active_stack[-1] is self:
                self._active_stack.pop()
            elif self in self._active_stack:
                self._active_stack.remove(self)


@dataclass(frozen=True)
class ClaimEvalOutcome:
    """Per-claim verification record decoupling operational turn success from semantic truth."""

    claim_id: str
    subject: str
    relation: str
    obj: str
    truth_state: str = "true"
    supported: bool = True
    verified: bool = True
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnTrace:
    """Sanitized end-to-end cognitive trace for a single language turn."""

    trace_id: str
    tenant_id: str
    session_id: str
    speaker_id: str
    input_language: str
    redacted_input: str
    parse_candidates_count: int = 0
    parse_status: str = "complete"
    ambiguity_count: int = 0
    grounding_ambiguity: float = 0.0
    evidence_ids: tuple[str, ...] = ()
    claim_outcomes: tuple[ClaimEvalOutcome, ...] = ()
    response_plan_id: str | None = None
    verifier_passed: bool | None = None
    committed_node_ids: tuple[str, ...] = ()
    native_path: str = "native_hcir"
    external_llm_calls: int = 0
    latency_ms: float = 0.0
    peak_rss_kb: int = 0
    calibration_confidence: float = 0.0
    correction_events: int = 0
    operational_success: bool = True
    semantic_correct: bool | None = None
    error_detail: str = ""
    timestamp: float = field(default_factory=time.time)

    @staticmethod
    def build_id(tenant_id: str, session_id: str, text: str, seq: int = 0) -> str:
        digest = hashlib.blake2b(
            f"{tenant_id}|{session_id}|{seq}|{text}".encode("utf-8", errors="replace"),
            digest_size=10,
        ).hexdigest()
        return f"trace_{digest}"


class TurnTraceStore:
    """Bounded, tenant-scoped turn trace ring buffer with retention & purge controls."""

    def __init__(
        self,
        *,
        max_traces: int = 512,
        retention_seconds: float | None = None,
    ) -> None:
        self.max_traces = max(1, int(max_traces))
        self.retention_seconds = retention_seconds
        self._traces: list[TurnTrace] = []
        self._seq: int = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def record(self, trace: TurnTrace) -> TurnTrace:
        if self.retention_seconds is not None and self.retention_seconds >= 0:
            cutoff = time.time() - self.retention_seconds
            self._traces = [t for t in self._traces if t.timestamp >= cutoff]
        self._traces.append(trace)
        if len(self._traces) > self.max_traces:
            overflow = len(self._traces) - self.max_traces
            del self._traces[:overflow]
        return trace

    def list_traces(
        self,
        *,
        tenant_id: str | None = None,
        session_id: str | None = None,
    ) -> list[TurnTrace]:
        if self.retention_seconds is not None and self.retention_seconds >= 0:
            cutoff = time.time() - self.retention_seconds
            self._traces = [t for t in self._traces if t.timestamp >= cutoff]
        out: list[TurnTrace] = []
        for t in self._traces:
            if tenant_id is not None and t.tenant_id != tenant_id:
                continue
            if session_id is not None and t.session_id != session_id:
                continue
            out.append(t)
        return out

    def purge(
        self,
        *,
        tenant_id: str | None = None,
        session_id: str | None = None,
        before_timestamp: float | None = None,
    ) -> int:
        before_count = len(self._traces)
        kept: list[TurnTrace] = []
        for t in self._traces:
            match_tenant = tenant_id is None or t.tenant_id == tenant_id
            match_session = session_id is None or t.session_id == session_id
            match_time = before_timestamp is None or t.timestamp <= before_timestamp
            if match_tenant and match_session and match_time:
                continue
            kept.append(t)
        self._traces = kept
        return before_count - len(kept)
