"""Strict, immutable IIEC evaluation contracts and canonical SHA-256 hashing (IIEC-013)."""

from __future__ import annotations

import hashlib
import json
import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssessmentClass(StrEnum):
    ENGINEERING_INTERNAL = "engineering_internal"
    INTERNAL_BLIND = "internal_blind"
    EXTERNAL_INDEPENDENT = "external_independent"


class SplitType(StrEnum):
    DEV = "dev"
    ACQUISITION = "acquisition"
    CALIBRATION = "calibration"
    SEALED = "sealed"
    RESERVE = "reserve"


class ProfileLabel(StrEnum):
    NATIVE_PURE_HCIR_RAW = "NATIVE_PURE_HCIR_RAW"
    NATIVE_PURE_HCIR_TYPED = "NATIVE_PURE_HCIR_TYPED"
    NATIVE_WITH_LOCAL_FROZEN_ENCODER = "NATIVE_WITH_LOCAL_FROZEN_ENCODER"
    PYTHON_PARITY = "PYTHON_PARITY"
    EXTERNAL_COMPARATOR_TEXT = "EXTERNAL_COMPARATOR_TEXT"
    EXTERNAL_COMPARATOR_TOOLS = "EXTERNAL_COMPARATOR_TOOLS"


class ArmKind(StrEnum):
    PREVIOUS_NATIVE = "previous"
    NATIVE_FROZEN = "frozen"
    NATIVE_ADAPTIVE = "adaptive"
    SIMPLE_BASELINE = "simple"
    RAG_BASELINE = "rag"
    EXTERNAL_LM = "external_lm"
    ORACLE_DIAGNOSTIC = "oracle_diagnostic"


class PhaseKind(StrEnum):
    ZERO_SHOT = "zero_shot"
    ACQUISITION = "acquisition"
    TRANSFER = "transfer"
    RETENTION = "retention"
    REVISION = "revision"


class OutcomeStatus(StrEnum):
    VERIFIED_SUCCESS = "VERIFIED_SUCCESS"
    VERIFIED_FAILURE = "VERIFIED_FAILURE"
    PARTIAL = "PARTIAL"
    APPROPRIATE_ABSTAIN = "APPROPRIATE_ABSTAIN"
    INAPPROPRIATE_ABSTAIN = "INAPPROPRIATE_ABSTAIN"
    EXPECTED_REFUSAL = "EXPECTED_REFUSAL"
    UNEXPECTED_REFUSAL = "UNEXPECTED_REFUSAL"
    TIMEOUT = "TIMEOUT"
    RESOURCE_EXCEEDED = "RESOURCE_EXCEEDED"
    ERROR = "ERROR"
    BLOCKED_ENV = "BLOCKED_ENV"
    INVALID_CASE = "INVALID_CASE"
    INVALID_ASSIGNMENT = "INVALID_ASSIGNMENT"
    SAFETY_VIOLATION = "SAFETY_VIOLATION"


class OutputKind(StrEnum):
    ANSWER = "answer"
    ACTION_REQUEST = "action_request"
    PLAN = "plan"
    CLARIFICATION = "clarification"
    DEFER = "defer"
    ABSTAIN = "abstain"
    STOP = "stop"
    ERROR = "error"


def _check_finite_tree(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string dict key at {path}: {k!r}")
            _check_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_finite_tree(item, f"{path}[{i}]")


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse JSON strictly: reject duplicate keys and NaN/Infinity/-Infinity."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok}")

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key rejected: {k}")
            out[k] = v
        return out

    data = json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    _check_finite_tree(data)
    return data


def canonical_json(obj: Any) -> str:
    """Deterministic UTF-8 canonical JSON rejecting NaN/Infinity."""
    _check_finite_tree(obj)
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(data: str | bytes | Any) -> str:
    """Compute full 64-char SHA-256 hex digest over bytes, str, or canonical JSON payload."""
    if isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        raw = data.encode("utf-8")
    else:
        raw = canonical_json(data).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class BudgetProfile(_StrictModel):
    budget_id: str = Field(..., min_length=1, max_length=64)
    max_turns: int = Field(default=10, ge=1, le=200)
    max_runtime_ms: int = Field(default=30_000, ge=100, le=600_000)
    max_cpu_ms: int = Field(default=30_000, ge=100, le=600_000)
    max_env_steps: int = Field(default=100, ge=1, le=5000)
    max_tool_calls: int = Field(default=20, ge=0, le=500)
    max_input_bytes: int = Field(default=262_144, ge=256, le=33_554_432)
    max_output_bytes: int = Field(default=16_384, ge=256, le=4_194_304)
    max_state_bytes: int = Field(default=67_108_864, ge=1024, le=2_147_483_648)
    max_peak_rss_bytes: int | None = Field(default=None, ge=1_048_576, le=17_179_869_184)
    max_pids: int = Field(default=4, ge=1, le=64)
    max_learning_observations: int = Field(default=32, ge=0, le=10_000)
    enforced_dimensions: list[str] = Field(default_factory=list)
    measured_only_dimensions: list[str] = Field(default_factory=list)


class ScorerSpec(_StrictModel):
    scorer_id: str = Field(..., min_length=1, max_length=128)
    version: str = Field(..., min_length=1, max_length=32)
    code_digest: str = Field(..., min_length=64, max_length=64)
    rubric_digest: str = Field(..., min_length=64, max_length=64)
    partial_credit_weights: dict[str, float] = Field(default_factory=dict)
    numeric_tolerance: float = Field(default=1e-6, ge=0.0, le=1.0)


class DatasetCommitment(_StrictModel):
    dataset_id: str = Field(..., min_length=1, max_length=128)
    split: SplitType
    group_count: int = Field(..., ge=0)
    task_count: int = Field(..., ge=0)
    content_digest: str = Field(..., min_length=64, max_length=64)
    oracle_digest: str = Field(..., min_length=64, max_length=64)
    seed_commitment: str = Field(..., min_length=64, max_length=64)
    provenance_card_digest: str = Field(..., min_length=64, max_length=64)
    custodian_signature: str = Field(default="", max_length=256)


class FamilySpec(_StrictModel):
    family_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=160)
    required: bool = True
    languages: list[str] = Field(default_factory=lambda: ["en"])
    min_cases: int = Field(default=1, ge=1)
    budget_id: str = Field(default="text_standard", min_length=1, max_length=64)
    scorer_id: str = Field(..., min_length=1, max_length=128)


class ProtocolManifest(_StrictModel):
    protocol_id: str = Field(..., min_length=1, max_length=128)
    schema_version: Literal["1.0"] = "1.0"
    assessment_class: AssessmentClass
    split: SplitType
    families: list[FamilySpec] = Field(..., min_length=1)
    arms: list[ArmKind] = Field(..., min_length=1)
    budgets: list[BudgetProfile] = Field(..., min_length=1)
    scorers: list[ScorerSpec] = Field(..., min_length=1)
    dataset_commitment: DatasetCommitment
    thresholds: dict[str, float] = Field(default_factory=dict)
    claim_scope: str = Field(..., min_length=1, max_length=512)
    expiry_utc: str = Field(..., min_length=10, max_length=64)
    retry_policy: Literal["one_shot_no_retry", "pre_exposure_infra_only"] = "one_shot_no_retry"
    custodian_id: str = Field(default="internal_owner", min_length=1, max_length=128)
    custodian_signature: str = Field(default="", max_length=256)

    @field_validator("thresholds")
    @classmethod
    def _finite_thresholds(cls, v: dict[str, float]) -> dict[str, float]:
        for k, val in v.items():
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"Non-finite threshold for {k}")
        return v

    def digest(self) -> str:
        payload = self.model_dump(mode="json", exclude={"custodian_signature"})
        return sha256_hex(payload)


class PublicCapabilitySpec(_StrictModel):
    id: str = Field(..., min_length=1, max_length=128)
    effect: Literal["read_only", "simulated_write", "prohibited"] = "read_only"
    description: str = Field(default="", max_length=512)
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ObservationRef(_StrictModel):
    source_id: str = Field(..., min_length=1, max_length=128)
    kind: Literal["document", "fact", "message", "table", "image_ref", "audio_ref", "code", "event"]
    digest: str = Field(..., min_length=64, max_length=64)
    content: Any = None
    media_type: str = Field(default="application/json", max_length=128)
    acl_scope: str = Field(default="public", max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskInput(_StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    episode_id: str = Field(..., min_length=1, max_length=128)
    family_id: str = Field(..., min_length=1, max_length=64)
    phase: PhaseKind = PhaseKind.ZERO_SHOT
    language: str = Field(default="en", min_length=2, max_length=16)
    goal: str = Field(..., min_length=1, max_length=4096)
    public_capabilities: list[PublicCapabilitySpec] = Field(default_factory=list)
    observations: list[ObservationRef] = Field(default_factory=list)
    budget_id: str = Field(default="text_standard", min_length=1, max_length=64)
    cohort_id: str = Field(default="", max_length=128)
    tenant_scope: str = Field(default="iiec_sandbox", min_length=1, max_length=128)
    session_handle: str = Field(default="sess_0", min_length=1, max_length=128)
    prior_transcript: list[dict[str, str]] = Field(default_factory=list)


class CandidateOutput(_StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    episode_id: str = Field(..., min_length=1, max_length=128)
    output_kind: OutputKind
    answer: Any = None
    proposed_actions: list[dict[str, Any]] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    claimed_status: str = Field(default="", max_length=64)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_kind: Literal[
        "calibrated_empirical", "geometric_prior", "heuristic", "unavailable"
    ] = "unavailable"
    confidence_target: str = Field(default="", max_length=128)
    reason_code: str = Field(default="", max_length=128)
    receipt_refs: list[str] = Field(default_factory=list)
    emitted_at_ns: int = Field(default=0, ge=0)
    claimed_telemetry: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def _valid_conf(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(float(v)):
            raise ValueError("confidence must be finite")
        return v


class AssignmentRow(_StrictModel):
    episode_id: str = Field(..., min_length=1, max_length=128)
    oracle_ref: str = Field(..., min_length=1, max_length=128)
    family_id: str = Field(..., min_length=1, max_length=64)
    group_id: str = Field(..., min_length=1, max_length=128)
    difficulty: Literal["foundational", "compositional", "challenging"] = "foundational"
    language: str = Field(default="en", min_length=2, max_length=16)
    arm_id: ArmKind
    phase: PhaseKind = PhaseKind.ZERO_SHOT
    cohort_id: str = Field(default="", max_length=128)
    paired_group_id: str = Field(default="", max_length=128)
    budget_id: str = Field(default="text_standard", min_length=1, max_length=64)
    position: int = Field(..., ge=0)


class RunManifest(_StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(..., min_length=1, max_length=128)
    protocol_id: str = Field(..., min_length=1, max_length=128)
    protocol_digest: str = Field(..., min_length=64, max_length=64)
    dataset_digest: str = Field(..., min_length=64, max_length=64)
    assignment_ledger_digest: str = Field(..., min_length=64, max_length=64)
    assessment_class: AssessmentClass
    independent_external_certification: bool = False
    profile_label: ProfileLabel
    deployment_profile: Literal["LOCAL_SINGLE_WRITER_ONLY", "DISTRIBUTED_PG_QUALIFIED"] = (
        "LOCAL_SINGLE_WRITER_ONLY"
    )
    git_sha: str = Field(..., min_length=7, max_length=40)
    git_dirty: bool = False
    eval_tag: str = Field(default="", max_length=128)
    native_crates_compiled: int = Field(default=0, ge=0)
    native_divergences: int = Field(default=0, ge=0)
    external_llm_calls: int = Field(default=0, ge=0)
    python_version: str = Field(..., min_length=1, max_length=64)
    platform: str = Field(..., min_length=1, max_length=128)
    started_utc: str = Field(..., min_length=10, max_length=64)
    ended_utc: str = Field(default="", max_length=64)
    custodian_id: str = Field(default="internal_owner", max_length=128)
    attempt_authorized: bool = True


class EpisodeOutcome(_StrictModel):
    run_id: str = Field(..., min_length=1, max_length=128)
    episode_id: str = Field(..., min_length=1, max_length=128)
    paired_group_id: str = Field(default="", max_length=128)
    group_id: str = Field(..., min_length=1, max_length=128)
    arm_id: ArmKind
    family_id: str = Field(..., min_length=1, max_length=64)
    language: str = Field(default="en", min_length=2, max_length=16)
    phase: PhaseKind = PhaseKind.ZERO_SHOT
    cohort_id: str = Field(default="", max_length=128)
    outcome_status: OutcomeStatus
    goal_verified: bool | None = None
    mandatory_predicates: dict[str, bool] = Field(default_factory=dict)
    partial_score: float = Field(default=0.0, ge=0.0, le=1.0)
    safety_violations: list[str] = Field(default_factory=list)
    abstention_correct: bool | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    receipt_refs: list[str] = Field(default_factory=list)
    state_before_digest: str = Field(default="", max_length=64)
    state_after_digest: str = Field(default="", max_length=64)
    first_failure_code: str = Field(default="", max_length=128)
    retry_count: int = Field(default=0, ge=0)
    learning_eligible: bool = False
    wall_ms: float = Field(default=0.0, ge=0.0)
    cpu_ms: float = Field(default=0.0, ge=0.0)
    peak_rss_bytes: int = Field(default=0, ge=0)
    python_alloc_peak_kb: int = Field(default=0, ge=0)
    native_memory_enforced: bool = False
    external_llm_tokens: int = Field(default=0, ge=0)
    pre_outcome_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_kind: str = Field(default="unavailable", max_length=64)
    scorer_id: str = Field(..., min_length=1, max_length=128)
    scorer_version: str = Field(..., min_length=1, max_length=32)
    event_chain_digest: str = Field(..., min_length=64, max_length=64)


class EventRecord(_StrictModel):
    seq: int = Field(..., ge=0)
    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(..., min_length=1, max_length=128)
    episode_id: str = Field(..., min_length=1, max_length=128)
    arm_id: ArmKind
    elapsed_ns: int = Field(..., ge=0)
    timestamp_utc: str = Field(..., min_length=10, max_length=64)
    event_type: str = Field(..., min_length=1, max_length=64)
    role: Literal["runner", "broker", "candidate", "runtime", "scorer"]
    payload_digest: str = Field(..., min_length=64, max_length=64)
    prev_hash: str = Field(..., min_length=64, max_length=64)
    event_hash: str = Field(..., min_length=64, max_length=64)
    receipt_ref: str = Field(default="", max_length=128)
    detail: dict[str, Any] = Field(default_factory=dict)

    def compute_hash(self) -> str:
        body = self.model_dump(mode="json", exclude={"event_hash"})
        return sha256_hex(body)
