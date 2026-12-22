"""HCIR Large-Scale Output Compiler — Artifact DAG, Verification & Targeted Repair (Phase P3).

Constructs 50k–1M+ token outputs incrementally as verified HCIR artifact graphs:
- P3-A: Topological DAG of ``GoalNode``, ``ConstraintNode``, and section/module ``ConceptNode``s
  serialized cleanly to Markdown, Python, JSON, HTML, or multi-file outputs.
- P3-C: Bounded per-unit ``SynthesisContext`` (<= 8k tokens), concurrent wave synthesis,
  out-of-core ``ISpanStore`` persistence, and transactional checkpoint/resume.
- P3-D: Post-write contract & external verifier validation with localized targeted repair
  (clean upstream/sibling units are never regenerated).

Zero LLM dependencies in core runtime.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sys
import threading
import uuid
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.graph import (
    BeliefNode,
    ConceptNode,
    GoalNode,
    HCIREdge,
    HCIREdgeType,
    HCIRNode,
)
from hbllm.hcir.nodes import GoalLifecycle
from hbllm.hcir.planning.contract_registry import (
    ContractKind,
    ContractRegistry,
    ContractViolation,
)
from hbllm.hcir.reasoning.evidence_bundle import EvidenceBundle
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
)
from hbllm.hcir.reasoning.operators.contradiction import ContradictionOperator
from hbllm.hcir.stores.span_store import ISpanStore, ingest_text
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_MAX_DPO_PAIR_CHARS = 8192


class ArtifactFormat(StrEnum):
    """Supported output serialization & structural validation formats."""

    MARKDOWN = "markdown"
    PYTHON = "python"
    JSON = "json"
    HTML = "html"
    TEXT = "text"


class UnitStatus(StrEnum):
    """Lifecycle states of an artifact unit inside an ``ArtifactBlueprint`` DAG."""

    PENDING = "pending"
    DRAFTED = "drafted"
    VERIFIED = "verified"
    REPAIRING = "repairing"
    FAILED = "failed"


@dataclass(frozen=True)
class ArtifactUnitSpec:
    """Declarative specification for one unit (module, chapter, file, or section) in the DAG."""

    unit_id: str
    title: str
    ordinal: int
    artifact_format: ArtifactFormat = ArtifactFormat.MARKDOWN
    dependencies: tuple[str, ...] = ()
    target_tokens_est: int = 512
    exported_symbols: tuple[str, ...] = ()
    exported_types: tuple[str, ...] = ()
    api_endpoints: tuple[str, ...] = ()
    required_claims: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    spec_text: str = ""
    file_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def spec_digest(self) -> str:
        payload = json.dumps(
            {
                "unit_id": self.unit_id,
                "title": self.title,
                "ordinal": self.ordinal,
                "format": self.artifact_format.value,
                "deps": list(self.dependencies),
                "target_tokens": self.target_tokens_est,
                "syms": list(self.exported_symbols),
                "types": list(self.exported_types),
                "apis": list(self.api_endpoints),
                "claims": list(self.required_claims),
                "spec": self.spec_text,
                "file_path": self.file_path,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ArtifactBlueprint:
    """DAG blueprint of artifact units, ordering, and target output specification."""

    blueprint_id: str
    tenant_id: str
    doc_id: str
    title: str
    units: tuple[ArtifactUnitSpec, ...]
    target_format: ArtifactFormat = ArtifactFormat.MARKDOWN
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesisContext:
    """Strictly bounded synthesis envelope passed to a unit synthesizer (<= 8k tokens)."""

    blueprint_id: str
    tenant_id: str
    unit: ArtifactUnitSpec
    contract_slice: str
    upstream_exports: dict[str, tuple[str, ...]]
    seam_tail: str
    evidence_brief: str
    prior_violations: tuple[ContractViolation, ...] = ()
    prior_attempt_content: str = ""
    attempt_number: int = 1
    max_context_tokens: int = 8192


@dataclass(frozen=True)
class RepairAttemptRecord:
    """Bounded rejected-attempt record captured during targeted repair for DPO preference datasets."""

    attempt_number: int
    rejected_content: str
    violation_reasons: tuple[str, ...] = ()


def _format_bounded_prompt_context(ctx: SynthesisContext, *, max_chars: int = 4096) -> str:
    """Render a deterministic bounded prompt representation of ``SynthesisContext``."""
    parts = [
        f"Unit: {ctx.unit.unit_id} ({ctx.unit.title})",
        f"Format: {ctx.unit.artifact_format.value}",
    ]
    if ctx.unit.spec_text:
        parts.append(f"Spec: {ctx.unit.spec_text.strip()}")
    if ctx.contract_slice:
        parts.append(f"Contracts:\n{ctx.contract_slice.strip()}")
    if ctx.upstream_exports:
        exp = ", ".join(
            f"{dep}:[{','.join(syms)}]"
            for dep, syms in sorted(ctx.upstream_exports.items())
            if syms
        )
        if exp:
            parts.append(f"Upstream exports: {exp}")
    if ctx.evidence_brief:
        parts.append(f"Evidence:\n{ctx.evidence_brief.strip()}")
    return "\n\n".join(parts)[:max_chars]


_VERIFIER_ATTESTATION_KEY_ID = "output_compiler_authority_v2"
_AUTHORITY_CAP = object()
_VERIFY_RESULT_MARKER = "__HBLLM_VERIFY_RESULT__="
_ORACLE_RECEIPT_PREFIX = "__HBLLM_ORACLE_RECEIPT__"


def _derive_attestation_key() -> tuple[str, bytes]:
    """Use configured durable signing key when set; otherwise ephemeral local secret."""
    raw = os.environ.get("HBLLM_VERIFIER_ATTESTATION_KEY", "").strip()
    if raw:
        digest = hashlib.sha256(raw.encode("utf-8")).digest()
        return f"{_VERIFIER_ATTESTATION_KEY_ID}_env", digest
    return _VERIFIER_ATTESTATION_KEY_ID, _EPHEMERAL_ATTESTATION_KEY


_EPHEMERAL_ATTESTATION_KEY: bytes = secrets.token_bytes(32)


class _VerifierAttestationAuthority:
    """Internal signing authority tracking authorized independent verification runs (CU-R12)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._authorized_runs: dict[str, tuple[str, str, str, str]] = {}

    def authorize_run(
        self,
        *,
        verifier_id: str,
        artifact_digest: str,
        spec_digest: str,
        test_manifest_digest: str,
    ) -> str:
        run_id = f"vrun_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._authorized_runs[run_id] = (
                verifier_id,
                artifact_digest,
                spec_digest,
                test_manifest_digest,
            )
        return run_id

    def consume_run(
        self,
        *,
        run_id: str,
        verifier_id: str,
        artifact_digest: str,
        spec_digest: str,
        test_manifest_digest: str,
    ) -> bool:
        expected = (verifier_id, artifact_digest, spec_digest, test_manifest_digest)
        with self._lock:
            recorded = self._authorized_runs.pop(run_id, None)
        return recorded == expected


_ATTESTATION_AUTHORITY = _VerifierAttestationAuthority()


_APPROVED_SUBSTANTIVE_PROFILES = frozenset({"os_sandbox_isolated", "container_isolated"})
_APPROVED_SUBSTANTIVE_ORACLES = frozenset({"host_independent_oracle"})


@dataclass(frozen=True)
class OracleTestCase:
    """Host-evaluated independent oracle test case (CU-R12).

    Expected outputs stay strictly inside the host process; the sandboxed
    candidate runner only invokes ``entrypoint(*args, **kwargs)`` and returns
    raw observed JSON outputs.
    """

    case_id: str
    entrypoint: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    expected: Any = None


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _sign_verification_evidence(
    *,
    run_id: str,
    verifier_id: str,
    profile: str,
    oracle_kind: str,
    artifact_digest: str,
    spec_digest: str,
    test_manifest_digest: str,
    tests_executed: int,
    assertions_passed: int,
    passed: bool,
    evidence_digest: str,
) -> tuple[str, str]:
    key_id, key = _derive_attestation_key()
    msg = (
        f"{run_id}|{verifier_id}|{profile}|{oracle_kind}|{artifact_digest}|{spec_digest}|"
        f"{test_manifest_digest}|{tests_executed}|{assertions_passed}|{int(passed)}|{evidence_digest}"
    ).encode()
    return key_id, hmac.new(key, msg, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class SemanticVerificationEvidence:
    """Authority-attested independent verification evidence for ``substantive_verified=True`` (CU-R12)."""

    verifier_id: str
    artifact_digest: str
    spec_digest: str
    tests_executed: int
    assertions_passed: int
    oracle_kind: str
    passed: bool
    run_id: str = ""
    profile: str = "sandbox_subprocess"
    test_manifest_digest: str = ""
    attestation_key_id: str = ""
    signature: str = ""
    evidence_digest: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_digest:
            raw = (
                f"{self.verifier_id}:{self.artifact_digest}:{self.spec_digest}:"
                f"{self.test_manifest_digest}:{self.tests_executed}:{self.assertions_passed}:"
                f"{self.oracle_kind}:{self.passed}"
            )
            object.__setattr__(
                self, "evidence_digest", hashlib.sha256(raw.encode("utf-8")).hexdigest()
            )

    @classmethod
    def issue_attested(
        cls,
        *,
        verifier_id: str,
        artifact_digest: str,
        spec_digest: str,
        tests_executed: int,
        assertions_passed: int,
        oracle_kind: str,
        passed: bool,
        profile: str = "sandbox_subprocess",
        test_manifest_digest: str = "",
        run_id: str = "",
        _authority_token: object | None = None,
    ) -> SemanticVerificationEvidence:
        if _authority_token is not _AUTHORITY_CAP:
            raise PermissionError("Unauthorized SemanticVerificationEvidence attestation attempt")
        eff_run_id = run_id or _ATTESTATION_AUTHORITY.authorize_run(
            verifier_id=verifier_id,
            artifact_digest=artifact_digest,
            spec_digest=spec_digest,
            test_manifest_digest=test_manifest_digest,
        )
        raw = (
            f"{verifier_id}:{artifact_digest}:{spec_digest}:"
            f"{test_manifest_digest}:{tests_executed}:{assertions_passed}:{oracle_kind}:{passed}"
        )
        ev_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        key_id, sig = _sign_verification_evidence(
            run_id=eff_run_id,
            verifier_id=verifier_id,
            profile=profile,
            oracle_kind=oracle_kind,
            artifact_digest=artifact_digest,
            spec_digest=spec_digest,
            test_manifest_digest=test_manifest_digest,
            tests_executed=tests_executed,
            assertions_passed=assertions_passed,
            passed=passed,
            evidence_digest=ev_digest,
        )
        return cls(
            verifier_id=verifier_id,
            artifact_digest=artifact_digest,
            spec_digest=spec_digest,
            tests_executed=tests_executed,
            assertions_passed=assertions_passed,
            oracle_kind=oracle_kind,
            passed=passed,
            run_id=eff_run_id,
            profile=profile,
            test_manifest_digest=test_manifest_digest,
            attestation_key_id=key_id,
            signature=sig,
            evidence_digest=ev_digest,
        )

    def is_valid_for(self, *, content_hash: str, spec_digest: str) -> bool:
        if self.passed is not True:
            return False
        if not self.verifier_id.strip() or not self.run_id.strip():
            return False
        if not self.test_manifest_digest.strip():
            return False
        if self.oracle_kind in ("", "self_declared_noop"):
            return False
        if (
            isinstance(self.tests_executed, bool)
            or not isinstance(self.tests_executed, int)
            or isinstance(self.assertions_passed, bool)
            or not isinstance(self.assertions_passed, int)
        ):
            return False
        if self.tests_executed < 1 or self.assertions_passed != self.tests_executed:
            return False
        if self.artifact_digest != content_hash or self.spec_digest != spec_digest:
            return False
        expected_ev_digest = hashlib.sha256(
            (
                f"{self.verifier_id}:{self.artifact_digest}:{self.spec_digest}:"
                f"{self.test_manifest_digest}:{self.tests_executed}:{self.assertions_passed}:"
                f"{self.oracle_kind}:{self.passed}"
            ).encode()
        ).hexdigest()
        if not hmac.compare_digest(self.evidence_digest, expected_ev_digest):
            return False
        active_key_id, _ = _derive_attestation_key()
        if self.attestation_key_id != active_key_id or not self.signature:
            return False
        _, expected_sig = _sign_verification_evidence(
            run_id=self.run_id,
            verifier_id=self.verifier_id,
            profile=self.profile,
            oracle_kind=self.oracle_kind,
            artifact_digest=self.artifact_digest,
            spec_digest=self.spec_digest,
            test_manifest_digest=self.test_manifest_digest,
            tests_executed=self.tests_executed,
            assertions_passed=self.assertions_passed,
            passed=self.passed,
            evidence_digest=self.evidence_digest,
        )
        if self.profile not in _APPROVED_SUBSTANTIVE_PROFILES:
            return False
        if self.oracle_kind not in _APPROVED_SUBSTANTIVE_ORACLES:
            return False
        if not hmac.compare_digest(self.signature, expected_sig):
            return False
        return True


class IndependentExecutionVerifier:
    """Runs isolated candidate code + separate oracle driver inside OS subprocess sandbox (CU-R12).

    NEVER executes synthesized code in-process. Isolates candidate stdout/exit
    from the host oracle receipt channel using an unpredictable per-run nonce
    and fails closed if the OS sandbox is unavailable unless explicitly opted
    into ``allow_local_dev_profile=True``.
    """

    verifies_semantics = True

    def __init__(
        self,
        *,
        verifier_id: str,
        test_code: str = "",
        cases: Sequence[OracleTestCase] = (),
        oracle_kind: str = "sandboxed_python_oracle",
        timeout_s: float = 5.0,
        max_memory_mb: int = 128,
        max_cpu_seconds: int = 3,
        max_output_bytes: int = 256 * 1024,
        strict_isolation: bool = True,
        allow_local_dev_profile: bool = False,
    ) -> None:
        has_code = isinstance(test_code, str) and bool(test_code.strip())
        eff_cases = tuple(cases)
        if not has_code and not eff_cases:
            raise ValueError("IndependentExecutionVerifier requires non-empty test_code or cases")
        self._verifier_id = verifier_id
        self._test_code = test_code
        if eff_cases:
            seen_case_ids: set[str] = set()
            pinned_cases: list[OracleTestCase] = []
            for c in eff_cases:
                cid = str(c.case_id or "").strip()
                if not cid or cid in seen_case_ids:
                    raise ValueError(f"Duplicate or empty OracleTestCase.case_id: {c.case_id!r}")
                seen_case_ids.add(cid)
                pinned_cases.append(
                    OracleTestCase(
                        case_id=cid,
                        entrypoint=str(c.entrypoint),
                        args=copy.deepcopy(tuple(c.args)),
                        kwargs=copy.deepcopy(dict(c.kwargs)),
                        expected=copy.deepcopy(c.expected),
                    )
                )
            self._cases: tuple[OracleTestCase, ...] = tuple(pinned_cases)
            manifest_raw = json.dumps(
                [
                    {
                        "case_id": c.case_id,
                        "entrypoint": c.entrypoint,
                        "args": list(c.args),
                        "kwargs": c.kwargs,
                        "expected": c.expected,
                    }
                    for c in self._cases
                ],
                sort_keys=True,
                separators=(",", ":"),
            )
            self._test_manifest_digest = hashlib.sha256(manifest_raw.encode("utf-8")).hexdigest()
            self._oracle_kind = (
                "host_independent_oracle"
                if oracle_kind == "sandboxed_python_oracle"
                else oracle_kind
            )
        else:
            if oracle_kind in _APPROVED_SUBSTANTIVE_ORACLES:
                raise ValueError(
                    "Legacy test_code verifier cannot claim an approved substantive "
                    "oracle_kind; supply structured oracle_cases instead"
                )
            self._cases = ()
            self._test_manifest_digest = hashlib.sha256(test_code.encode("utf-8")).hexdigest()
            self._oracle_kind = "legacy_single_interpreter_structural"
        self._timeout_s = max(0.5, min(float(timeout_s), 30.0))
        self._max_memory_mb = max(32, min(int(max_memory_mb), 512))
        self._max_cpu_seconds = max(1, min(int(max_cpu_seconds), 15))
        self._max_output_bytes = max(1024, min(int(max_output_bytes), 4 * 1024 * 1024))
        self._strict_isolation = bool(strict_isolation)
        self._allow_local_dev_profile = bool(allow_local_dev_profile)
        self.last_evidence: SemanticVerificationEvidence | None = None

    @property
    def test_manifest_digest(self) -> str:
        return self._test_manifest_digest

    def verify(
        self, spec: ArtifactUnitSpec, content: str, context: SynthesisContext
    ) -> list[ContractViolation]:
        del context
        self.last_evidence = None
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        spec_dig = spec.spec_digest()
        from hbllm.hcir.kernel.subprocess_sandbox import _has_unshare, run_sandboxed_python

        has_os_jail = (
            _has_unshare()
            if sys.platform != "darwin"
            else (shutil.which("sandbox-exec") is not None)
        )
        if self._strict_isolation and not has_os_jail and not self._allow_local_dev_profile:
            return [
                ContractViolation(
                    contract_id=self._verifier_id,
                    kind=ContractKind.INVARIANT,
                    unit_id=spec.unit_id,
                    severity="HARD",
                    reason="Approved OS sandbox unavailable for untrusted verification",
                    repair_hint="Run in an environment with unshare/sandbox-exec or enable trusted profile.",
                )
            ]

        eff_strict = self._strict_isolation and has_os_jail
        profile_name = "os_sandbox_isolated" if eff_strict else "local_dev_audit_hook"
        run_id = _ATTESTATION_AUTHORITY.authorize_run(
            verifier_id=self._verifier_id,
            artifact_digest=content_hash,
            spec_digest=spec_dig,
            test_manifest_digest=self._test_manifest_digest,
        )
        run_nonce = secrets.token_hex(16)
        receipt_prefix = f"{_ORACLE_RECEIPT_PREFIX}_{run_nonce}="

        if self._cases:
            return self._verify_two_domain_cases(
                spec=spec,
                content=content,
                content_hash=content_hash,
                spec_dig=spec_dig,
                run_id=run_id,
                receipt_prefix=receipt_prefix,
                profile_name=profile_name,
                eff_strict=eff_strict,
                run_sandboxed_python=run_sandboxed_python,
            )

        # Driver isolates candidate stdout & sys.exit() from the oracle receipt channel.
        driver = (
            "import io as _drv_io, json as _drv_json, sys as _drv_sys, traceback as _drv_tb\n"
            f"_drv_max_out = {int(self._max_output_bytes)}\n"
            "class _DrvBoundedOut(_drv_io.StringIO):\n"
            "    def __init__(self, cap):\n"
            "        super().__init__()\n"
            "        self._cap = cap\n"
            "        self._used = 0\n"
            "    def write(self, s):\n"
            "        n = len(str(s).encode('utf-8', errors='replace'))\n"
            "        self._used += n\n"
            "        if self._used > self._cap:\n"
            "            raise BufferError(f'Sandbox output limit exceeded ({self._cap} bytes)')\n"
            "        return super().write(s)\n"
            "_drv_real_out = _drv_sys.stdout\n"
            "_drv_real_sys_out = _drv_sys.__stdout__\n"
            "_drv_cand_out = _DrvBoundedOut(_drv_max_out)\n"
            "_drv_sys.stdout = _drv_cand_out\n"
            "_drv_sys.__stdout__ = _drv_cand_out\n"
            f"_drv_cand_src = {content!r}\n"
            f"_drv_oracle_src = {self._test_code!r}\n"
            f"_drv_manifest = {self._test_manifest_digest!r}\n"
            f"_drv_receipt_prefix = {receipt_prefix!r}\n"
            "_drv_cand_ns = {'__name__': '__hbllm_candidate__'}\n"
            "try:\n"
            "    exec(compile(_drv_cand_src, '<candidate>', 'exec'), _drv_cand_ns)\n"
            "except BaseException as _drv_cex:\n"
            "    _drv_sys.stdout = _drv_real_out\n"
            "    _drv_sys.__stdout__ = _drv_real_sys_out\n"
            "    _drv_sys.stderr.write(f'Candidate failed or exited early: {type(_drv_cex).__name__}: {_drv_cex}\\n')\n"
            "    _drv_sys.exit(2)\n"
            "_drv_oracle_out = _DrvBoundedOut(_drv_max_out)\n"
            "_drv_sys.stdout = _drv_oracle_out\n"
            "_drv_sys.__stdout__ = _drv_oracle_out\n"
            "_drv_oracle_ns = {\n"
            "    k: v for k, v in _drv_cand_ns.items()\n"
            "    if not (k.startswith('__') and k.endswith('__'))\n"
            "}\n"
            "_drv_oracle_ns['__name__'] = '__hbllm_oracle__'\n"
            "_drv_oracle_ns['_hbllm_json'] = _drv_json\n"
            "try:\n"
            "    exec(compile(_drv_oracle_src, '<oracle>', 'exec'), _drv_oracle_ns)\n"
            "except BaseException as _drv_oex:\n"
            "    _drv_sys.stdout = _drv_real_out\n"
            "    _drv_sys.__stdout__ = _drv_real_sys_out\n"
            "    _drv_tb.print_exc(file=_drv_sys.stderr)\n"
            "    _drv_sys.exit(3)\n"
            "_drv_raw_out = _drv_oracle_out.getvalue()\n"
            "_drv_marker = None\n"
            "for _drv_line in reversed(_drv_raw_out.splitlines()):\n"
            f"    if _drv_line.startswith({_VERIFY_RESULT_MARKER!r}):\n"
            "        try:\n"
            f"            _drv_parsed = _drv_json.loads(_drv_line[{len(_VERIFY_RESULT_MARKER)}: ])\n"
            "            if isinstance(_drv_parsed, dict):\n"
            "                _drv_marker = _drv_parsed\n"
            "                break\n"
            "        except Exception:\n"
            "            break\n"
            "_drv_sys.stdout = _drv_real_out\n"
            "_drv_sys.__stdout__ = _drv_real_sys_out\n"
            "_drv_real_out.write(\n"
            "    _drv_receipt_prefix + _drv_json.dumps({\n"
            "        'cand_exit': 'ok',\n"
            "        'oracle_exit': 'ok',\n"
            "        'manifest_digest': _drv_manifest,\n"
            "        'marker': _drv_marker,\n"
            "    }) + '\\n'\n"
            ")\n"
            "_drv_real_out.flush()\n"
        )
        res = _run_coro_sync(
            run_sandboxed_python(
                driver,
                timeout=self._timeout_s,
                max_memory_mb=self._max_memory_mb,
                max_cpu_seconds=self._max_cpu_seconds,
                max_output_bytes=self._max_output_bytes,
                allow_network=False,
                allow_filesystem=False,
                allow_subprocess=False,
                strict_isolation=eff_strict,
                strict_rlimits=False if sys.platform == "darwin" else None,
            )
        )
        if not res.success:
            err_detail = res.stderr.strip() or f"sandbox_status={res.status}"
            _ATTESTATION_AUTHORITY.consume_run(
                run_id=run_id,
                verifier_id=self._verifier_id,
                artifact_digest=content_hash,
                spec_digest=spec_dig,
                test_manifest_digest=self._test_manifest_digest,
            )
            self.last_evidence = SemanticVerificationEvidence.issue_attested(
                verifier_id=self._verifier_id,
                artifact_digest=content_hash,
                spec_digest=spec_dig,
                tests_executed=1,
                assertions_passed=0,
                oracle_kind=self._oracle_kind,
                passed=False,
                profile=profile_name,
                test_manifest_digest=self._test_manifest_digest,
                run_id=run_id,
                _authority_token=_AUTHORITY_CAP,
            )
            return [
                ContractViolation(
                    contract_id=self._verifier_id,
                    kind=ContractKind.INVARIANT,
                    unit_id=spec.unit_id,
                    severity="HARD",
                    reason=f"Sandboxed independent test failed: {err_detail}",
                    repair_hint="Fix implementation so isolated oracle assertions pass.",
                )
            ]

        receipt_payload: dict[str, Any] | None = None
        for line in reversed((res.stdout or "").splitlines()):
            if line.startswith(receipt_prefix):
                try:
                    parsed = json.loads(line[len(receipt_prefix) :])
                    if isinstance(parsed, dict):
                        receipt_payload = parsed
                        break
                except json.JSONDecodeError:
                    break

        marker_payload = (
            receipt_payload.get("marker")
            if receipt_payload
            and receipt_payload.get("cand_exit") == "ok"
            and receipt_payload.get("oracle_exit") == "ok"
            and receipt_payload.get("manifest_digest") == self._test_manifest_digest
            and isinstance(receipt_payload.get("marker"), dict)
            else None
        )
        tests_exec = marker_payload.get("tests_executed") if marker_payload else None
        asserts_ok = marker_payload.get("assertions_passed") if marker_payload else None
        valid_counts = (
            isinstance(tests_exec, int)
            and not isinstance(tests_exec, bool)
            and isinstance(asserts_ok, int)
            and not isinstance(asserts_ok, bool)
            and tests_exec >= 1
            and asserts_ok == tests_exec
        )
        authorized_ok = _ATTESTATION_AUTHORITY.consume_run(
            run_id=run_id,
            verifier_id=self._verifier_id,
            artifact_digest=content_hash,
            spec_digest=spec_dig,
            test_manifest_digest=self._test_manifest_digest,
        )
        if not valid_counts or not authorized_ok:
            self.last_evidence = SemanticVerificationEvidence.issue_attested(
                verifier_id=self._verifier_id,
                artifact_digest=content_hash,
                spec_digest=spec_dig,
                tests_executed=0,
                assertions_passed=0,
                oracle_kind=self._oracle_kind,
                passed=False,
                profile=profile_name,
                test_manifest_digest=self._test_manifest_digest,
                run_id=run_id,
                _authority_token=_AUTHORITY_CAP,
            )
            return [
                ContractViolation(
                    contract_id=self._verifier_id,
                    kind=ContractKind.INVARIANT,
                    unit_id=spec.unit_id,
                    severity="HARD",
                    reason="Isolated oracle did not emit valid nonce-bound receipt",
                    repair_hint="Ensure candidate completes cleanly and oracle emits positive __HBLLM_VERIFY_RESULT__ counts.",
                )
            ]

        assert isinstance(tests_exec, int) and isinstance(asserts_ok, int)
        self.last_evidence = SemanticVerificationEvidence.issue_attested(
            verifier_id=self._verifier_id,
            artifact_digest=content_hash,
            spec_digest=spec_dig,
            tests_executed=tests_exec,
            assertions_passed=asserts_ok,
            oracle_kind=self._oracle_kind,
            passed=True,
            profile=profile_name,
            test_manifest_digest=self._test_manifest_digest,
            run_id=run_id,
            _authority_token=_AUTHORITY_CAP,
        )
        return []

    def _verify_two_domain_cases(
        self,
        *,
        spec: ArtifactUnitSpec,
        content: str,
        content_hash: str,
        spec_dig: str,
        run_id: str,
        receipt_prefix: str,
        profile_name: str,
        eff_strict: bool,
        run_sandboxed_python: Any,
    ) -> list[ContractViolation]:
        """Two-domain oracle: subprocess observes outputs only; host asserts expectations (CU-R12)."""
        case_inputs = [
            {
                "case_id": c.case_id,
                "entrypoint": c.entrypoint,
                "args": list(c.args),
                "kwargs": c.kwargs,
            }
            for c in self._cases
        ]
        # Candidate subprocess NEVER receives expected values, assertions, or pass counts.
        driver = (
            "import io as _drv_io, json as _drv_json, sys as _drv_sys\n"
            f"_drv_max_out = {int(self._max_output_bytes)}\n"
            "class _DrvBoundedOut(_drv_io.StringIO):\n"
            "    def __init__(self, cap):\n"
            "        super().__init__()\n"
            "        self._cap = cap\n"
            "        self._used = 0\n"
            "    def write(self, s):\n"
            "        n = len(str(s).encode('utf-8', errors='replace'))\n"
            "        self._used += n\n"
            "        if self._used > self._cap:\n"
            "            raise BufferError(f'Sandbox output limit exceeded ({self._cap} bytes)')\n"
            "        return super().write(s)\n"
            "_drv_real_out = _drv_sys.stdout\n"
            "_drv_real_sys_out = _drv_sys.__stdout__\n"
            "_drv_cand_out = _DrvBoundedOut(_drv_max_out)\n"
            "_drv_sys.stdout = _drv_cand_out\n"
            "_drv_sys.__stdout__ = _drv_cand_out\n"
            f"_drv_cand_src = {content!r}\n"
            f"_drv_inputs = {case_inputs!r}\n"
            f"_drv_receipt_prefix = {receipt_prefix!r}\n"
            "_drv_cand_ns = {'__name__': '__hbllm_candidate__'}\n"
            "try:\n"
            "    exec(compile(_drv_cand_src, '<candidate>', 'exec'), _drv_cand_ns)\n"
            "except BaseException as _drv_cex:\n"
            "    _drv_sys.stdout = _drv_real_out\n"
            "    _drv_sys.__stdout__ = _drv_real_sys_out\n"
            "    _drv_sys.stderr.write(f'Candidate failed or exited early: {type(_drv_cex).__name__}: {_drv_cex}\\n')\n"
            "    _drv_sys.exit(2)\n"
            "_drv_obs = []\n"
            "for _drv_c in _drv_inputs:\n"
            "    _drv_fn = _drv_cand_ns.get(_drv_c['entrypoint'])\n"
            "    if not callable(_drv_fn):\n"
            "        _drv_obs.append({'case_id': _drv_c['case_id'], 'ok': False, 'error': 'missing_entrypoint'})\n"
            "        continue\n"
            "    try:\n"
            "        _drv_val = _drv_fn(*_drv_c['args'], **_drv_c['kwargs'])\n"
            "        _drv_obs.append({'case_id': _drv_c['case_id'], 'ok': True, 'value': _drv_val})\n"
            "    except BaseException as _drv_exc:\n"
            "        _drv_obs.append({'case_id': _drv_c['case_id'], 'ok': False, 'error': type(_drv_exc).__name__})\n"
            "_drv_sys.stdout = _drv_real_out\n"
            "_drv_sys.__stdout__ = _drv_real_sys_out\n"
            "_drv_real_out.write(_drv_receipt_prefix + _drv_json.dumps(_drv_obs) + '\\n')\n"
            "_drv_real_out.flush()\n"
        )
        res = _run_coro_sync(
            run_sandboxed_python(
                driver,
                timeout=self._timeout_s,
                max_memory_mb=self._max_memory_mb,
                max_cpu_seconds=self._max_cpu_seconds,
                max_output_bytes=self._max_output_bytes,
                allow_network=False,
                allow_filesystem=False,
                allow_subprocess=False,
                strict_isolation=eff_strict,
                strict_rlimits=False if sys.platform == "darwin" else None,
            )
        )
        observed_by_id: dict[str, dict[str, Any]] = {}
        expected_ids = {c.case_id for c in self._cases}
        protocol_error = ""
        if res.success:
            for line in reversed((res.stdout or "").splitlines()):
                if line.startswith(receipt_prefix):
                    try:
                        parsed = json.loads(line[len(receipt_prefix) :])
                        if isinstance(parsed, list):
                            if len(parsed) != len(self._cases):
                                protocol_error = (
                                    f"expected {len(self._cases)} observations, got {len(parsed)}"
                                )
                                break
                            for item in parsed:
                                if not isinstance(item, dict) or not isinstance(
                                    item.get("case_id"), str
                                ):
                                    protocol_error = "malformed observation item"
                                    observed_by_id.clear()
                                    break
                                cid = item["case_id"]
                                if cid not in expected_ids or cid in observed_by_id:
                                    protocol_error = f"unexpected or duplicate case_id={cid!r}"
                                    observed_by_id.clear()
                                    break
                                observed_by_id[cid] = item
                            break
                    except json.JSONDecodeError:
                        protocol_error = "invalid observation JSON"
                        break

        tests_exec = len(self._cases)
        assertions_ok = 0
        failures: list[str] = []
        if not res.success:
            failures.append(res.stderr.strip() or f"sandbox_status={res.status}")
        elif protocol_error:
            failures.append(protocol_error)
        else:
            for c in self._cases:
                obs = observed_by_id.get(c.case_id)
                if obs is None:
                    failures.append(f"case {c.case_id}: missing observation")
                elif obs.get("ok") is not True:
                    failures.append(f"case {c.case_id}: error={obs.get('error')}")
                elif obs.get("value") != c.expected or type(obs.get("value")) is not type(
                    c.expected
                ):
                    failures.append(
                        f"case {c.case_id}: expected {c.expected!r}, got {obs.get('value')!r}"
                    )
                else:
                    assertions_ok += 1

        authorized_ok = _ATTESTATION_AUTHORITY.consume_run(
            run_id=run_id,
            verifier_id=self._verifier_id,
            artifact_digest=content_hash,
            spec_digest=spec_dig,
            test_manifest_digest=self._test_manifest_digest,
        )
        all_passed = res.success and authorized_ok and assertions_ok == tests_exec
        self.last_evidence = SemanticVerificationEvidence.issue_attested(
            verifier_id=self._verifier_id,
            artifact_digest=content_hash,
            spec_digest=spec_dig,
            tests_executed=tests_exec,
            assertions_passed=assertions_ok,
            oracle_kind=self._oracle_kind,
            passed=all_passed,
            profile=profile_name,
            test_manifest_digest=self._test_manifest_digest,
            run_id=run_id,
            _authority_token=_AUTHORITY_CAP,
        )
        if not all_passed:
            return [
                ContractViolation(
                    contract_id=self._verifier_id,
                    kind=ContractKind.INVARIANT,
                    unit_id=spec.unit_id,
                    severity="HARD",
                    reason="Host-evaluated independent oracle failed: " + "; ".join(failures[:5]),
                    repair_hint="Ensure candidate entrypoints return exact expected values.",
                )
            ]
        return []


@dataclass(frozen=True)
class CompiledArtifactUnit:
    """Verified or failed compiled output unit stored transactionally in HCIR + SpanStore."""

    unit_id: str
    ordinal: int
    status: UnitStatus
    artifact_format: ArtifactFormat
    spec_digest: str
    content_hash: str
    token_estimate: int
    byte_len: int
    attempt_count: int
    repair_count: int
    exported_symbols: tuple[str, ...]
    exported_types: tuple[str, ...]
    violations: tuple[ContractViolation, ...] = ()
    seam_tail: str = ""
    span_doc_id: str = ""
    in_memory_content: str | None = None
    file_path: str = ""
    repair_traces: tuple[RepairAttemptRecord, ...] = ()
    synthesis_prompt_context: str = ""
    is_scaffold: bool = True
    substantive_verified: bool = False
    semantic_evidence: tuple[SemanticVerificationEvidence, ...] = ()

    def to_concept_node(self, *, tenant_id: str, blueprint_id: str) -> ConceptNode:
        return ConceptNode(
            id=f"art::{blueprint_id}::{self.unit_id}",
            label=f"ArtifactUnit:{self.unit_id} [{self.status.value}]",
            definition=(
                f"Compiled artifact unit {self.unit_id} ({self.artifact_format.value}, "
                f"status={self.status.value}, ~{self.token_estimate} tokens)"
            ),
            domain="large_io_artifact_unit",
            scope=Scope(tenant_id=tenant_id),
            provenance=Provenance(
                created_by="output_compiler",
                source_type="inferred",
                reason=f"DAG compilation attempt={self.attempt_count}",
            ),
            properties={
                "blueprint_id": blueprint_id,
                "unit_id": self.unit_id,
                "ordinal": self.ordinal,
                "status": self.status.value,
                "artifact_format": self.artifact_format.value,
                "spec_digest": self.spec_digest,
                "content_hash": self.content_hash,
                "token_estimate": self.token_estimate,
                "byte_len": self.byte_len,
                "attempt_count": self.attempt_count,
                "repair_count": self.repair_count,
                "exported_symbols": list(self.exported_symbols[:32]),
                "span_doc_id": self.span_doc_id,
                "file_path": self.file_path,
                "is_scaffold": self.is_scaffold,
                "substantive_verified": self.substantive_verified,
            },
        )


@dataclass
class CompiledArtifactResult:
    """Complete result of compiling an ``ArtifactBlueprint`` DAG."""

    blueprint_id: str
    tenant_id: str
    doc_id: str
    target_format: ArtifactFormat
    units: dict[str, CompiledArtifactUnit]
    ordered_unit_ids: tuple[str, ...]
    waves: tuple[tuple[str, ...], ...]
    total_tokens_est: int
    total_bytes: int
    verified_count: int
    failed_count: int
    resumed_count: int
    total_repairs: int
    passed: bool
    substantive_verified_count: int = 0
    scaffold_count: int = 0

    def get_unit_content(self, unit_id: str, *, span_store: ISpanStore | None = None) -> str | None:
        unit = self.units.get(unit_id)
        if unit is None:
            return None
        if unit.in_memory_content is not None:
            return unit.in_memory_content
        if span_store is not None and unit.span_doc_id:
            return span_store.reconstruct_text(self.tenant_id, unit.span_doc_id)
        return None


@runtime_checkable
class UnitSynthesizer(Protocol):
    """Produces draft or repaired content for a single artifact unit from bounded context."""

    def synthesize(self, context: SynthesisContext) -> str: ...


@runtime_checkable
class UnitVerifier(Protocol):
    """Optional external verifier (e.g., compiler, test runner, math consistency checker)."""

    def verify(
        self,
        unit: ArtifactUnitSpec,
        content: str,
        context: SynthesisContext,
    ) -> Sequence[ContractViolation]: ...


class DeterministicArtifactSynthesizer:
    """Zero-LLM scaffold synthesizer & violation-guided repair engine.

    Produces explicitly labeled structural scaffolds without repetitive padding by default
    (``enable_token_padding=False``). Padding for synthetic scale benchmarks must be opted
    into explicitly and is bounded by ``max_target_chars``.
    """

    def __init__(
        self,
        *,
        enable_token_padding: bool = False,
        max_target_chars: int = 131_072,
    ) -> None:
        self._enable_token_padding = bool(enable_token_padding)
        self._max_target_chars = max(0, int(max_target_chars))

    def synthesize(self, context: SynthesisContext) -> str:
        unit = context.unit
        fmt = unit.artifact_format
        if fmt == ArtifactFormat.PYTHON:
            content = self._synth_python(context)
        elif fmt == ArtifactFormat.JSON:
            content = self._synth_json(context)
        elif fmt == ArtifactFormat.HTML:
            content = self._synth_html(context)
        elif fmt == ArtifactFormat.TEXT:
            content = self._synth_text(context)
        else:
            content = self._synth_markdown(context)

        if context.prior_violations:
            content = self._apply_targeted_repairs(content, context)
        return content

    def _pad_to_target(
        self,
        lines: list[str],
        unit: ArtifactUnitSpec,
        comment_prefix: str = "",
        comment_suffix: str = "",
    ) -> str:
        text = "\n".join(lines).rstrip() + "\n"
        if not self._enable_token_padding:
            return text
        target_chars = min(max(0, int(unit.target_tokens_est) * 4), self._max_target_chars)
        if len(text) < target_chars and target_chars > 256:
            # Pad deterministically using grounded spec notes without invalidating syntax
            safe_uid = str(unit.unit_id)
            safe_title = str(unit.title)
            if comment_prefix.startswith("<!--"):
                import html as _html

                safe_uid = _html.escape(safe_uid, quote=True).replace("--", "- -")
                safe_title = _html.escape(safe_title, quote=True).replace("--", "- -")
            pad_lines: list[str] = []
            idx = 0
            cur_len = len(text)
            while cur_len < target_chars:
                msg = (
                    f"{comment_prefix}Specification trace [{safe_uid}] block {idx:04d}: "
                    f"{safe_title} maintains deterministic provenance & contract compliance.{comment_suffix}"
                )
                pad_lines.append(msg)
                cur_len += len(msg) + 1
                idx += 1
            if pad_lines:
                text = text + "\n" + "\n".join(pad_lines) + "\n"
        return text

    def _synth_markdown(self, context: SynthesisContext) -> str:
        unit = context.unit
        lines = [f"# {unit.title}", ""]
        if unit.spec_text:
            lines.append(unit.spec_text.strip())
            lines.append("")
        if context.upstream_exports:
            for dep, syms in context.upstream_exports.items():
                if syms:
                    lines.append(f"Upstream dependency `{dep}` symbols: {', '.join(syms)}.")
        for sym in unit.exported_symbols:
            lines.append(f"- Symbol `{sym}` defined in `{unit.unit_id}`.")
        for tname in unit.exported_types:
            lines.append(f"- Type `{tname}` defined in `{unit.unit_id}`.")
        for ep in unit.api_endpoints:
            lines.append(f"- API Endpoint: `{ep}`")
        for clm in unit.required_claims:
            lines.append(clm.strip())
        if context.evidence_brief:
            lines.extend(["", "## Grounded Evidence", context.evidence_brief.strip()])
        return self._pad_to_target(lines, unit, comment_prefix="")

    def _synth_python(self, context: SynthesisContext) -> str:
        unit = context.unit
        lines: list[str] = [
            f'"""Auto-compiled module {unit.unit_id}: {unit.title}."""',
            "",
            "from __future__ import annotations",
            "",
            "# ARTIFACT_STATUS: SCAFFOLD (not substantively verified executable)",
            "",
        ]
        # Reference upstream exports safely via documented symbol tuple + optional import comment
        all_upstream: list[str] = []
        for dep, syms in context.upstream_exports.items():
            if syms:
                lines.append(f"# Upstream [{dep}] exports: {', '.join(syms)}")
                all_upstream.extend(syms)
        if all_upstream:
            lines.append(f"UPSTREAM_REFERENCES = {tuple(all_upstream)!r}")
            lines.append("")

        for tname in unit.exported_types:
            lines.extend(
                [
                    f"class {tname}:",
                    f'    """Type contract {tname} compiled for {unit.unit_id}."""',
                    "",
                    "    def describe(self) -> str:",
                    f"        return {tname!r}",
                    "",
                ]
            )
        for sym in unit.exported_symbols:
            if sym in unit.exported_types:
                continue
            lines.extend(
                [
                    f"def {sym}() -> str:",
                    f'    """Compiled symbol {sym} for {unit.unit_id}."""',
                    f"    return {sym!r}",
                    "",
                ]
            )
        if unit.api_endpoints:
            lines.append(f"API_ENDPOINTS = {tuple(unit.api_endpoints)!r}")
        if unit.spec_text:
            safe_doc = unit.spec_text.replace("\n", " ").strip()
            lines.append(f"SPEC_SUMMARY = {safe_doc!r}")
        return self._pad_to_target(lines, unit, comment_prefix="# ")

    def _synth_json(self, context: SynthesisContext) -> str:
        unit = context.unit
        payload: dict[str, Any] = {
            "unit_id": unit.unit_id,
            "title": unit.title,
            "ordinal": unit.ordinal,
            "spec": unit.spec_text,
            "exported_symbols": list(unit.exported_symbols),
            "exported_types": list(unit.exported_types),
            "api_endpoints": list(unit.api_endpoints),
            "upstream_exports": {k: list(v) for k, v in context.upstream_exports.items()},
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def _synth_html(self, context: SynthesisContext) -> str:
        import html as _html

        unit = context.unit
        safe_id = _html.escape(str(unit.unit_id), quote=True)
        safe_title = _html.escape(str(unit.title), quote=True)
        body = [
            f'<section id="{safe_id}" data-artifact-status="scaffold">',
            f"  <h2>{safe_title}</h2>",
        ]
        if unit.spec_text:
            body.append(f"  <p>{_html.escape(str(unit.spec_text), quote=True)}</p>")
        for clm in unit.required_claims:
            body.append(f"  <p>{_html.escape(str(clm), quote=True)}</p>")
        body.append("</section>")
        return self._pad_to_target(body, unit, comment_prefix="<!-- ", comment_suffix=" -->")

    def _synth_text(self, context: SynthesisContext) -> str:
        unit = context.unit
        lines = [f"[{unit.title}]"]
        if unit.spec_text:
            lines.append(unit.spec_text)
        for clm in unit.required_claims:
            lines.append(clm)
        return self._pad_to_target(lines, unit, comment_prefix="")

    def _apply_targeted_repairs(self, content: str, context: SynthesisContext) -> str:
        """Deterministically patch localized violations flagged on previous attempt."""
        unit = context.unit
        repaired = content
        fmt = unit.artifact_format

        for v in context.prior_violations:
            if v.kind == ContractKind.TERMINOLOGY:
                # Hint format: "Replace ['old1', 'old2'] with canonical term 'canon'"
                m_canon = re.search(r"with canonical term '([^']+)'", v.repair_hint)
                m_forb = re.search(r"aliases used:\s*(\[[^\]]+\])", v.reason)
                if m_canon and m_forb:
                    canon = m_canon.group(1)
                    raw_list = m_forb.group(1).replace("'", '"')
                    try:
                        aliases = json.loads(raw_list)
                        for alias in aliases:
                            repaired = re.sub(
                                rf"\b{re.escape(str(alias))}\b",
                                canon,
                                repaired,
                                flags=re.IGNORECASE,
                            )
                    except json.JSONDecodeError:
                        pass
            elif v.kind == ContractKind.SYMBOL and fmt == ArtifactFormat.PYTHON:
                m_syms = re.search(r"Define or export symbols:\s*(.+)$", v.repair_hint)
                if m_syms:
                    for raw_s in m_syms.group(1).split(","):
                        sym = raw_s.strip()
                        if sym and sym.isidentifier() and f"def {sym}(" not in repaired:
                            repaired += f"\ndef {sym}() -> str:\n    return {sym!r}\n"
            elif v.kind == ContractKind.TYPE and fmt == ArtifactFormat.PYTHON:
                m_types = re.search(r"Define class/type\(s\):\s*(.+)$", v.repair_hint)
                if m_types:
                    for raw_t in m_types.group(1).split(","):
                        tn = raw_t.strip()
                        if tn and tn.isidentifier() and f"class {tn}:" not in repaired:
                            repaired += f"\nclass {tn}:\n    pass\n"
            elif v.kind == ContractKind.API:
                m_ep = re.search(r"Include API endpoint paths:\s*(.+)$", v.repair_hint)
                if m_ep:
                    for raw_ep in m_ep.group(1).split(","):
                        ep = raw_ep.strip()
                        if ep and ep not in repaired:
                            if fmt == ArtifactFormat.PYTHON:
                                repaired += f"\n# API Endpoint: {ep}\n"
                            else:
                                repaired += f"\n- Endpoint: `{ep}`\n"
            elif v.kind == ContractKind.DEPENDENCY:
                m_dep = re.search(r"upstream symbols:\s*(.+)$", v.repair_hint)
                if m_dep:
                    refs = [s.strip() for s in m_dep.group(1).split(",") if s.strip()]
                    if fmt == ArtifactFormat.PYTHON:
                        repaired += f"\n_REPAIRED_DEPS = {tuple(refs)!r}\n"
                    else:
                        repaired += f"\nUpstream references: {', '.join(refs)}.\n"
            elif v.kind == ContractKind.FORMAT and fmt == ArtifactFormat.JSON:
                m_keys = re.search(r"Include JSON keys:\s*(\[[^\]]+\])", v.repair_hint)
                if m_keys:
                    try:
                        obj = json.loads(repaired)
                        if isinstance(obj, dict):
                            keys = json.loads(m_keys.group(1).replace("'", '"'))
                            for k in keys:
                                obj.setdefault(str(k), "")
                            repaired = json.dumps(obj, indent=2, sort_keys=True) + "\n"
                    except json.JSONDecodeError:
                        pass
            elif v.kind == ContractKind.INVARIANT:
                m_len = re.search(r"at least (\d+) characters", v.repair_hint)
                if m_len:
                    req_chars = int(m_len.group(1))
                    prefix = "# " if fmt == ArtifactFormat.PYTHON else ""
                    while len(repaired) < req_chars:
                        repaired += f"{prefix}Invariant padding satisfied for {unit.unit_id}.\n"
            elif v.kind == ContractKind.CLAIM:
                m_c = re.search(
                    r"conflicting assertion '([^']+)' with verified unit '([^']+)' claim '([^']+)'",
                    v.repair_hint,
                )
                if m_c:
                    bad_claim, other_uid, canon_claim = m_c.group(1), m_c.group(2), m_c.group(3)
                    # Do not silently overwrite an explicit required_claims spec conflict
                    if any(bad_claim.lower() in rc.lower() for rc in unit.required_claims):
                        continue
                    lines_rep: list[str] = []
                    replaced = False
                    for line in repaired.splitlines():
                        cleaned_l = line.strip().lstrip("#-*> ").strip()
                        if bad_claim.lower() in cleaned_l.lower() and not replaced:
                            if fmt == ArtifactFormat.PYTHON:
                                lines_rep.append(f"# Reconciled with [{other_uid}]: {canon_claim}")
                            else:
                                lines_rep.append(f"- Reconciled with [{other_uid}]: {canon_claim}")
                            replaced = True
                        else:
                            lines_rep.append(line)
                    repaired = "\n".join(lines_rep) + ("\n" if repaired.endswith("\n") else "")
        return repaired


def _extract_assertion_lines(content: str, *, max_claims: int = 24) -> tuple[str, ...]:
    """Extract concise non-boilerplate propositional assertion lines from generated content."""
    claims: list[str] = []
    seen: set[str] = set()
    for raw_line in content.splitlines():
        s = raw_line.strip().lstrip("-*># ").strip()
        if len(s) < 8 or len(s) > 220:
            continue
        lower = s.lower()
        if (
            lower.startswith("specification trace [")
            or lower.startswith("invariant padding satisfied")
            or lower.startswith("upstream dependency `")
            or lower.startswith("upstream [")
            or lower.startswith("reconciled with [")
            or lower.startswith("from __future__")
            or lower.startswith("def ")
            or lower.startswith("class ")
        ):
            continue
        if not any(
            kw in f" {lower} "
            for kw in (
                " is ",
                " are ",
                " must ",
                " shall ",
                " should ",
                " can ",
                " cannot ",
                " enabled",
                " disabled",
                " allowed",
                " forbidden",
                " required",
                " optional",
                " true",
                " false",
                " valid",
                " invalid",
            )
        ):
            continue
        if lower not in seen:
            seen.add(lower)
            claims.append(s)
            if len(claims) >= max_claims:
                break
    return tuple(claims)


def _check_contradiction_operator(
    *,
    unit_id: str,
    candidate_claims: Sequence[str],
    verified_claims_by_unit: Mapping[str, Sequence[str]],
    tenant_id: str,
    operator: ContradictionOperator,
) -> tuple[list[ContractViolation], list[TransactionOperation]]:
    """Run ``ContradictionOperator`` over an immutable view of prior verified + candidate beliefs."""
    if not candidate_claims or not verified_claims_by_unit:
        return [], []

    nodes_map: dict[str, HCIRNode] = {}
    node_meta: dict[str, tuple[str, str]] = {}
    cand_ids: set[str] = set()

    for idx, clm in enumerate(candidate_claims):
        nid = f"cand::{unit_id}::{idx}"
        cand_ids.add(nid)
        node_meta[nid] = (unit_id, clm)
        nodes_map[nid] = BeliefNode(
            id=nid,
            claim=clm,
            epistemic_confidence=0.85,
            belief_type="assertion",
            scope=Scope(tenant_id=tenant_id),
        )

    for prior_uid, claims in verified_claims_by_unit.items():
        if prior_uid == unit_id:
            continue
        for idx, clm in enumerate(claims):
            nid = f"prior::{prior_uid}::{idx}"
            node_meta[nid] = (prior_uid, clm)
            nodes_map[nid] = BeliefNode(
                id=nid,
                claim=clm,
                epistemic_confidence=0.95,
                belief_type="assertion",
                scope=Scope(tenant_id=tenant_id),
            )

    view = FrozenGraphView(nodes=nodes_map, edges={})
    problem = ReasoningProblem(
        problem_type=ProblemType.CONTRADICTION,
        description=f"Cross-unit contradiction audit for {unit_id}",
    )
    res = operator.execute(
        problem,
        CognitiveContext(
            graph_view=view,
            problem=problem,
            scope=Scope(tenant_id=tenant_id),
        ),
    )
    violations: list[ContractViolation] = []
    seen_pairs: set[tuple[str, str]] = set()
    for chain in res.provenance_chains:
        if len(chain.evidence_node_ids) < 2:
            continue
        na = str(chain.evidence_node_ids[0])
        nb = str(chain.evidence_node_ids[1])
        if (na in cand_ids) == (nb in cand_ids):
            continue
        cand_nid = na if na in cand_ids else nb
        prior_nid = nb if cand_nid == na else na
        prior_uid, prior_clm = node_meta.get(prior_nid, ("prior", prior_nid))
        _, cand_clm = node_meta.get(cand_nid, (unit_id, cand_nid))
        key = (cand_clm.lower(), prior_clm.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        violations.append(
            ContractViolation(
                contract_id=f"contradiction_op::{unit_id}::{prior_uid}",
                kind=ContractKind.CLAIM,
                unit_id=unit_id,
                severity="HARD",
                reason=(
                    f"ContradictionOperator flagged conflict with verified unit {prior_uid!r}: "
                    f"{chain.conclusion}"
                ),
                repair_hint=(
                    f"Remove or reconcile conflicting assertion '{cand_clm}' "
                    f"with verified unit '{prior_uid}' claim '{prior_clm}'."
                ),
            )
        )
    return violations, list(res.proposed_transitions)


def compute_waves(blueprint: ArtifactBlueprint) -> tuple[tuple[ArtifactUnitSpec, ...], ...]:
    """Validate acyclicity and group blueprint units into concurrent topological waves."""
    by_id: dict[str, ArtifactUnitSpec] = {}
    for u in blueprint.units:
        if u.unit_id in by_id:
            raise ValueError(
                f"Duplicate unit_id {u.unit_id!r} in blueprint {blueprint.blueprint_id!r}"
            )
        by_id[u.unit_id] = u

    in_deg: dict[str, int] = {u.unit_id: 0 for u in blueprint.units}
    dependents: dict[str, list[str]] = {u.unit_id: [] for u in blueprint.units}
    for u in blueprint.units:
        for dep in u.dependencies:
            if dep not in by_id:
                raise ValueError(
                    f"Unit {u.unit_id!r} depends on unknown unit {dep!r} in blueprint {blueprint.blueprint_id!r}"
                )
            in_deg[u.unit_id] += 1
            dependents[dep].append(u.unit_id)

    ready: list[ArtifactUnitSpec] = sorted(
        (by_id[uid] for uid, deg in in_deg.items() if deg == 0),
        key=lambda u: (u.ordinal, u.unit_id),
    )
    waves: list[tuple[ArtifactUnitSpec, ...]] = []
    processed = 0
    frontier = deque(ready)

    while frontier:
        wave_specs = sorted(list(frontier), key=lambda u: (u.ordinal, u.unit_id))
        frontier.clear()
        waves.append(tuple(wave_specs))
        next_batch: list[ArtifactUnitSpec] = []
        for u in wave_specs:
            processed += 1
            for child_id in dependents[u.unit_id]:
                in_deg[child_id] -= 1
                if in_deg[child_id] == 0:
                    next_batch.append(by_id[child_id])
        frontier.extend(sorted(next_batch, key=lambda u: (u.ordinal, u.unit_id)))

    if processed != len(blueprint.units):
        raise ValueError(f"Cycle detected in ArtifactBlueprint {blueprint.blueprint_id!r}")
    return tuple(waves)


class OutputCompiler:
    """Compiles large dependency-ordered HCIR artifact DAGs with verification & local repair."""

    def __init__(
        self,
        *,
        contract_registry: ContractRegistry | None = None,
        synthesizer: UnitSynthesizer | None = None,
        verifiers: Sequence[UnitVerifier] = (),
        max_workers: int = 4,
        max_repairs_per_unit: int = 2,
        enable_contradiction_check: bool = True,
        record_training_traces: bool = False,
    ) -> None:
        self._contracts = contract_registry or ContractRegistry()
        self._synthesizer: UnitSynthesizer = synthesizer or DeterministicArtifactSynthesizer()
        self._verifiers = tuple(verifiers)
        self._max_workers = max(1, int(max_workers))
        self._max_repairs = max(0, int(max_repairs_per_unit))
        self._enable_contradiction_check = bool(enable_contradiction_check)
        self._contradiction_op = ContradictionOperator() if enable_contradiction_check else None
        self._record_training_traces = bool(record_training_traces)

    @property
    def contract_registry(self) -> ContractRegistry:
        return self._contracts

    def compile_blueprint(
        self,
        blueprint: ArtifactBlueprint,
        *,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        target_tier: WorkspaceTier = WorkspaceTier.PERSISTENT,
        span_store: ISpanStore | None = None,
        evidence_bundles: Mapping[str, EvidenceBundle] | None = None,
        resume_from: CompiledArtifactResult | None = None,
        stop_after_wave: int | None = None,
        keep_in_memory: bool = True,
        record_training_traces: bool | None = None,
    ) -> CompiledArtifactResult:
        """Execute topological waves concurrently, verify contracts, repair locally, and commit."""
        capture_traces = (
            self._record_training_traces
            if record_training_traces is None
            else bool(record_training_traces)
        )
        waves = compute_waves(blueprint)
        ordered_specs = sorted(blueprint.units, key=lambda u: (u.ordinal, u.unit_id))
        target_ws = workspace
        if target_ws is None and tiered_workspace is not None:
            target_ws = tiered_workspace.get_tier(target_tier)

        goal_id = f"goal_blueprint::{blueprint.blueprint_id}"
        tx_lock = threading.RLock()

        # Commit blueprint GoalNode + ConstraintNodes up front
        if target_ws is not None:
            init_ops: list[TransactionOperation] = [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=goal_id,
                    node_data=GoalNode(
                        id=goal_id,
                        description=f"Compile artifact blueprint {blueprint.blueprint_id}: {blueprint.title}",
                        goal_lifecycle=GoalLifecycle.EXECUTING,
                        scope=Scope(tenant_id=blueprint.tenant_id),
                        provenance=Provenance(
                            created_by="output_compiler",
                            source_type="observed",
                            reason="Large-scale artifact compilation blueprint",
                        ),
                        properties={
                            "blueprint_id": blueprint.blueprint_id,
                            "doc_id": blueprint.doc_id,
                            "unit_count": len(blueprint.units),
                        },
                    ).model_dump(),
                )
            ]
            init_ops.extend(self._contracts.to_transaction_operations(blueprint.tenant_id))
            target_ws.commit_operations(
                init_ops,
                author="output_compiler",
                tenant_id=blueprint.tenant_id,
            )

        compiled_units: dict[str, CompiledArtifactUnit] = {}
        verified_unit_claims: dict[str, tuple[str, ...]] = {}
        resumed_count = 0
        total_repairs = 0

        # Pre-seed already-VERIFIED matching units from resume checkpoint
        if resume_from is not None and resume_from.blueprint_id == blueprint.blueprint_id:
            for spec in ordered_specs:
                prev = resume_from.units.get(spec.unit_id)
                if (
                    prev is not None
                    and prev.status == UnitStatus.VERIFIED
                    and prev.spec_digest == spec.spec_digest()
                ):
                    resumed_txt = (
                        prev.in_memory_content
                        if prev.in_memory_content is not None
                        else resume_from.get_unit_content(spec.unit_id, span_store=span_store)
                    )
                    if resumed_txt is not None:
                        ver_resumed = self._contracts.validate_unit(
                            tenant_id=blueprint.tenant_id,
                            unit_id=spec.unit_id,
                            content=resumed_txt,
                            artifact_format=spec.artifact_format.value,
                            dependency_unit_ids=spec.dependencies,
                        )
                        if any(v.severity == "HARD" for v in ver_resumed.violations):
                            continue
                        r_asserts: tuple[str, ...] = ()
                        if self._enable_contradiction_check and self._contradiction_op is not None:
                            r_asserts = _extract_assertion_lines(resumed_txt)
                            if r_asserts and verified_unit_claims:
                                contra_resumed, _ = _check_contradiction_operator(
                                    unit_id=spec.unit_id,
                                    candidate_claims=r_asserts,
                                    verified_claims_by_unit=verified_unit_claims,
                                    tenant_id=blueprint.tenant_id,
                                    operator=self._contradiction_op,
                                )
                                if contra_resumed:
                                    continue
                        self._contracts.record_verified_unit(
                            blueprint.tenant_id, spec.unit_id, ver_resumed
                        )
                        if r_asserts:
                            verified_unit_claims[spec.unit_id] = r_asserts
                    compiled_units[spec.unit_id] = prev
                    resumed_count += 1

        def _build_bounded_context(
            spec: ArtifactUnitSpec,
            *,
            prior_violations: tuple[ContractViolation, ...] = (),
            prior_content: str = "",
            attempt_number: int = 1,
        ) -> SynthesisContext:
            with tx_lock:
                contract_slice = self._contracts.render_contract_slice(
                    blueprint.tenant_id,
                    spec.unit_id,
                    dependency_unit_ids=spec.dependencies,
                    max_chars=4096,
                )
                upstream_exports = {
                    dep: (
                        compiled_units[dep].exported_symbols
                        if dep in compiled_units
                        else self._contracts.get_unit_exports(blueprint.tenant_id, dep)
                    )
                    for dep in spec.dependencies
                }
                seam_parts = [
                    f"[{dep}] {compiled_units[dep].seam_tail}"
                    for dep in spec.dependencies
                    if dep in compiled_units and compiled_units[dep].seam_tail
                ]
            seam_tail = "\n".join(seam_parts)[-1024:]

            ev_parts: list[str] = []
            if evidence_bundles:
                for ref in spec.evidence_refs:
                    bnd = evidence_bundles.get(ref)
                    if bnd is not None and bnd.tenant_id == blueprint.tenant_id:
                        ev_parts.append(bnd.render_compact_brief(max_chars=1200))
            ev_brief = "\n".join(ev_parts)[:3000]

            return SynthesisContext(
                blueprint_id=blueprint.blueprint_id,
                tenant_id=blueprint.tenant_id,
                unit=spec,
                contract_slice=contract_slice,
                upstream_exports=upstream_exports,
                seam_tail=seam_tail,
                evidence_brief=ev_brief,
                prior_violations=prior_violations,
                prior_attempt_content=prior_content[:2048],
                attempt_number=attempt_number,
                max_context_tokens=8192,
            )

        def _compile_single_unit(
            spec: ArtifactUnitSpec,
            *,
            initial_violations: tuple[ContractViolation, ...] = (),
        ) -> tuple[CompiledArtifactUnit, int, tuple[str, ...]]:
            repairs_used = 0
            prior_v: tuple[ContractViolation, ...] = initial_violations
            content = ""
            attempts = 0
            max_attempts = 1 + self._max_repairs
            final_ver = None
            unit_passed = False
            last_contradiction_v: list[ContractViolation] = []
            repair_records: list[RepairAttemptRecord] = []
            prompt_ctx_snapshot = ""
            cand_assertions: tuple[str, ...] = ()

            while attempts < max_attempts:
                attempts += 1
                ctx = _build_bounded_context(
                    spec,
                    prior_violations=prior_v,
                    prior_content=content,
                    attempt_number=attempts,
                )
                if capture_traces and attempts == 1:
                    prompt_ctx_snapshot = _format_bounded_prompt_context(ctx)
                content = self._synthesizer.synthesize(ctx)

                cand_assertions = (
                    _extract_assertion_lines(content)
                    if self._enable_contradiction_check and self._contradiction_op is not None
                    else ()
                )

                with tx_lock:
                    ver = self._contracts.validate_unit(
                        tenant_id=blueprint.tenant_id,
                        unit_id=spec.unit_id,
                        content=content,
                        artifact_format=spec.artifact_format.value,
                        dependency_unit_ids=spec.dependencies,
                    )
                    prior_claims_snapshot = dict(verified_unit_claims)

                extra_v: list[ContractViolation] = list(ver.violations)
                contradiction_v: list[ContractViolation] = []
                if (
                    self._enable_contradiction_check
                    and self._contradiction_op is not None
                    and cand_assertions
                    and prior_claims_snapshot
                ):
                    contradiction_v, _ = _check_contradiction_operator(
                        unit_id=spec.unit_id,
                        candidate_claims=cand_assertions,
                        verified_claims_by_unit=prior_claims_snapshot,
                        tenant_id=blueprint.tenant_id,
                        operator=self._contradiction_op,
                    )
                    extra_v.extend(contradiction_v)
                last_contradiction_v = contradiction_v

                for hook in self._verifiers:
                    if hasattr(hook, "last_evidence"):
                        hook.last_evidence = None
                    extra_v.extend(hook.verify(spec, content, ctx))
                hard_extra = [v for v in extra_v if v.severity == "HARD"]
                passed = len(hard_extra) == 0
                final_ver = ver

                if passed:
                    prior_v = ()
                    unit_passed = True
                    with tx_lock:
                        self._contracts.record_verified_unit(blueprint.tenant_id, spec.unit_id, ver)
                        if cand_assertions:
                            verified_unit_claims[spec.unit_id] = cand_assertions
                    break

                prior_v = tuple(extra_v)
                if capture_traces:
                    repair_records.append(
                        RepairAttemptRecord(
                            attempt_number=attempts,
                            rejected_content=content[:_MAX_DPO_PAIR_CHARS],
                            violation_reasons=tuple(v.reason for v in extra_v),
                        )
                    )
                if attempts < max_attempts:
                    repairs_used += 1

            status = UnitStatus.VERIFIED if unit_passed else UnitStatus.FAILED
            raw_b = content.encode("utf-8")
            content_hash = hashlib.sha256(raw_b).hexdigest()
            tok_est = max(1, (len(content) + 3) // 4) if content else 0

            span_doc_id = ""
            if span_store is not None:
                span_doc_id = f"{blueprint.doc_id}::art::{spec.unit_id}"
                with tx_lock:
                    ingest_text(
                        span_store,
                        raw_b,
                        tenant_id=blueprint.tenant_id,
                        doc_id=span_doc_id,
                        target_span_bytes=6144,
                        min_span_bytes=2048,
                        overlap_bytes=0,
                        commit_batch_size=32,
                    )

            is_scaffold = isinstance(self._synthesizer, DeterministicArtifactSynthesizer)
            # CU-R12: A self-declared verifies_semantics=True hook returning no valid
            # SemanticVerificationEvidence MUST NOT stamp substantive_verified=True.
            collected_evidence: list[SemanticVerificationEvidence] = []
            spec_dig = spec.spec_digest()
            for hook in self._verifiers:
                ev = getattr(hook, "last_evidence", None)
                if isinstance(ev, SemanticVerificationEvidence) and ev.is_valid_for(
                    content_hash=content_hash, spec_digest=spec_dig
                ):
                    collected_evidence.append(ev)
            substantive_verified = unit_passed and not is_scaffold and len(collected_evidence) > 0

            cunit = CompiledArtifactUnit(
                unit_id=spec.unit_id,
                ordinal=spec.ordinal,
                status=status,
                artifact_format=spec.artifact_format,
                spec_digest=spec_dig,
                content_hash=content_hash,
                token_estimate=tok_est,
                byte_len=len(raw_b),
                attempt_count=attempts,
                repair_count=repairs_used,
                exported_symbols=final_ver.extracted_symbols if final_ver else (),
                exported_types=final_ver.extracted_types if final_ver else (),
                violations=() if status == UnitStatus.VERIFIED else prior_v,
                seam_tail=content[-512:] if content else "",
                span_doc_id=span_doc_id,
                in_memory_content=content if keep_in_memory else None,
                file_path=spec.file_path,
                repair_traces=tuple(repair_records),
                synthesis_prompt_context=prompt_ctx_snapshot,
                is_scaffold=is_scaffold,
                substantive_verified=substantive_verified,
                semantic_evidence=tuple(collected_evidence),
            )

            # Commit unit ConceptNode + PART_OF / DEPENDS_ON edges transactionally
            if target_ws is not None:
                with tx_lock:
                    art_node = cunit.to_concept_node(
                        tenant_id=blueprint.tenant_id,
                        blueprint_id=blueprint.blueprint_id,
                    )
                    ops: list[TransactionOperation] = [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=art_node.id,
                            node_data=art_node.model_dump(),
                        ),
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_data=HCIREdge(
                                id=f"e::partof::{art_node.id}::{goal_id}",
                                edge_type=HCIREdgeType.PART_OF,
                                sources=[art_node.id],
                                targets=[goal_id],
                                provenance=Provenance(
                                    created_by="output_compiler",
                                    source_type="inferred",
                                    reason="Compiled artifact unit satisfies blueprint goal",
                                ),
                            ).model_dump(),
                        ),
                    ]
                    for dep in spec.dependencies:
                        dep_node_id = f"art::{blueprint.blueprint_id}::{dep}"
                        if target_ws.get_node(dep_node_id) is not None:
                            ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_EDGE,
                                    edge_data=HCIREdge(
                                        id=f"e::dep::{art_node.id}::{dep_node_id}",
                                        edge_type=HCIREdgeType.DEPENDS_ON,
                                        sources=[art_node.id],
                                        targets=[dep_node_id],
                                        provenance=Provenance(
                                            created_by="output_compiler",
                                            source_type="observed",
                                            reason="Blueprint dependency order",
                                        ),
                                    ).model_dump(),
                                )
                            )
                    if not unit_passed and last_contradiction_v:
                        for cv in last_contradiction_v:
                            other_uid = cv.contract_id.rsplit("::", 1)[-1]
                            other_nid = f"art::{blueprint.blueprint_id}::{other_uid}"
                            if target_ws.get_node(other_nid) is not None:
                                ops.append(
                                    TransactionOperation(
                                        op=TransactionOp.UPSERT_EDGE,
                                        edge_data=HCIREdge(
                                            id=f"e::contra::{art_node.id}::{other_nid}",
                                            edge_type=HCIREdgeType.CONTRADICTS,
                                            sources=[art_node.id],
                                            targets=[other_nid],
                                            weight=1.0,
                                            provenance=Provenance(
                                                created_by="contradiction_operator",
                                                source_type="inferred",
                                                reason=cv.reason[:300],
                                            ),
                                        ).model_dump(),
                                    )
                                )
                    target_ws.commit_operations(
                        ops,
                        author="output_compiler",
                        tenant_id=blueprint.tenant_id,
                    )

            return cunit, repairs_used, cand_assertions

        spec_by_id = {u.unit_id: u for u in ordered_specs}
        for wave_idx, wave in enumerate(waves):
            if stop_after_wave is not None and wave_idx >= stop_after_wave:
                break
            pending_specs = [u for u in wave if u.unit_id not in compiled_units]
            if not pending_specs:
                continue
            if self._max_workers <= 1 or len(pending_specs) == 1:
                results_wave = [_compile_single_unit(u) for u in pending_specs]
            else:
                with ThreadPoolExecutor(
                    max_workers=min(self._max_workers, len(pending_specs))
                ) as pool:
                    results_wave = list(pool.map(_compile_single_unit, pending_specs))

            wave_ok_claims: dict[str, tuple[str, ...]] = {}
            for cunit, rep_cnt, cand_asserts in sorted(
                results_wave, key=lambda pair: (pair[0].ordinal, pair[0].unit_id)
            ):
                if (
                    self._enable_contradiction_check
                    and self._contradiction_op is not None
                    and cunit.status == UnitStatus.VERIFIED
                    and cand_asserts
                    and wave_ok_claims
                ):
                    sib_v, _ = _check_contradiction_operator(
                        unit_id=cunit.unit_id,
                        candidate_claims=cand_asserts,
                        verified_claims_by_unit=wave_ok_claims,
                        tenant_id=blueprint.tenant_id,
                        operator=self._contradiction_op,
                    )
                    if sib_v:
                        if self._max_repairs > 0:
                            cunit_rep, rep_extra, rep_asserts = _compile_single_unit(
                                spec_by_id[cunit.unit_id],
                                initial_violations=tuple(sib_v),
                            )
                            rep_cnt += 1 + rep_extra
                            still_v, _ = (
                                _check_contradiction_operator(
                                    unit_id=cunit_rep.unit_id,
                                    candidate_claims=rep_asserts,
                                    verified_claims_by_unit=wave_ok_claims,
                                    tenant_id=blueprint.tenant_id,
                                    operator=self._contradiction_op,
                                )
                                if (cunit_rep.status == UnitStatus.VERIFIED and rep_asserts)
                                else ([], [])
                            )
                            cunit = cunit_rep
                            cand_asserts = rep_asserts
                            sib_v = still_v
                        if sib_v:
                            cunit = replace(
                                cunit,
                                status=UnitStatus.FAILED,
                                violations=tuple(list(cunit.violations) + sib_v),
                            )
                            verified_unit_claims.pop(cunit.unit_id, None)
                            if target_ws is not None:
                                art_upd = cunit.to_concept_node(
                                    tenant_id=blueprint.tenant_id,
                                    blueprint_id=blueprint.blueprint_id,
                                )
                                contra_ops: list[TransactionOperation] = [
                                    TransactionOperation(
                                        op=TransactionOp.UPSERT_NODE,
                                        node_id=art_upd.id,
                                        node_data=art_upd.model_dump(),
                                    )
                                ]
                                for cv in sib_v:
                                    other_uid = cv.contract_id.rsplit("::", 1)[-1]
                                    other_nid = f"art::{blueprint.blueprint_id}::{other_uid}"
                                    art_nid = f"art::{blueprint.blueprint_id}::{cunit.unit_id}"
                                    if target_ws.get_node(other_nid) is not None:
                                        contra_ops.append(
                                            TransactionOperation(
                                                op=TransactionOp.UPSERT_EDGE,
                                                edge_data=HCIREdge(
                                                    id=f"e::contra::{art_nid}::{other_nid}",
                                                    edge_type=HCIREdgeType.CONTRADICTS,
                                                    sources=[art_nid],
                                                    targets=[other_nid],
                                                    weight=1.0,
                                                    provenance=Provenance(
                                                        created_by="contradiction_operator",
                                                        source_type="inferred",
                                                        reason=cv.reason[:300],
                                                    ),
                                                ).model_dump(),
                                            )
                                        )
                                target_ws.commit_operations(
                                    contra_ops,
                                    author="output_compiler",
                                    tenant_id=blueprint.tenant_id,
                                )
                if cunit.status == UnitStatus.VERIFIED and cand_asserts:
                    wave_ok_claims[cunit.unit_id] = cand_asserts
                compiled_units[cunit.unit_id] = cunit
                total_repairs += rep_cnt

        # Mark blueprint GoalNode resolved if every unit compiled and verified
        verified_cnt = sum(1 for u in compiled_units.values() if u.status == UnitStatus.VERIFIED)
        failed_cnt = sum(1 for u in compiled_units.values() if u.status == UnitStatus.FAILED)
        substantive_cnt = sum(
            1
            for u in compiled_units.values()
            if u.status == UnitStatus.VERIFIED and u.substantive_verified
        )
        scaffold_cnt = sum(1 for u in compiled_units.values() if u.is_scaffold)
        all_complete = len(compiled_units) == len(blueprint.units) and failed_cnt == 0

        if target_ws is not None and all_complete:
            target_ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.MODIFY_NODE,
                        node_id=goal_id,
                        changes={"resolved": True, "goal_lifecycle": GoalLifecycle.COMPLETED.value},
                    )
                ],
                author="output_compiler",
                tenant_id=blueprint.tenant_id,
            )

        return CompiledArtifactResult(
            blueprint_id=blueprint.blueprint_id,
            tenant_id=blueprint.tenant_id,
            doc_id=blueprint.doc_id,
            target_format=blueprint.target_format,
            units=compiled_units,
            ordered_unit_ids=tuple(u.unit_id for u in ordered_specs if u.unit_id in compiled_units),
            waves=tuple(tuple(u.unit_id for u in w) for w in waves),
            total_tokens_est=sum(u.token_estimate for u in compiled_units.values()),
            total_bytes=sum(u.byte_len for u in compiled_units.values()),
            verified_count=verified_cnt,
            failed_count=failed_cnt,
            resumed_count=resumed_count,
            total_repairs=total_repairs,
            passed=all_complete,
            substantive_verified_count=substantive_cnt,
            scaffold_count=scaffold_cnt,
        )


def stream_serialize(
    result: CompiledArtifactResult,
    *,
    span_store: ISpanStore | None = None,
    serializer_format: ArtifactFormat | None = None,
    separator: str = "\n",
) -> Iterator[str]:
    """Stream verified artifact units incrementally into Markdown/JSON/HTML/Python/Text."""
    fmt = serializer_format or result.target_format
    if fmt == ArtifactFormat.JSON:
        yield '{\n  "blueprint_id": ' + json.dumps(result.blueprint_id) + ',\n  "units": [\n'
        emitted = 0
        for uid in result.ordered_unit_ids:
            u = result.units[uid]
            if u.status != UnitStatus.VERIFIED:
                continue
            body = result.get_unit_content(uid, span_store=span_store) or ""
            entry = json.dumps(
                {
                    "unit_id": uid,
                    "ordinal": u.ordinal,
                    "format": u.artifact_format.value,
                    "content": body,
                },
                sort_keys=True,
            )
            prefix = ",\n    " if emitted > 0 else "    "
            yield prefix + entry
            emitted += 1
        yield "\n  ]\n}\n"
        return

    for idx, uid in enumerate(result.ordered_unit_ids):
        u = result.units[uid]
        if u.status != UnitStatus.VERIFIED:
            continue
        body_txt = result.get_unit_content(uid, span_store=span_store)
        if body_txt is None:
            continue
        if idx > 0 and separator:
            yield separator
        yield body_txt


def serialize_files(
    result: CompiledArtifactResult,
    *,
    span_store: ISpanStore | None = None,
) -> dict[str, str]:
    """Assemble multi-file output mapping ``file_path -> verified content`` cleanly."""
    files: dict[str, str] = {}
    for uid in result.ordered_unit_ids:
        u = result.units[uid]
        if u.status != UnitStatus.VERIFIED:
            continue
        body = result.get_unit_content(uid, span_store=span_store)
        if body is None:
            continue
        key = u.file_path or f"{uid}.{u.artifact_format.value}"
        files[key] = body
    return files


def export_sft_examples(
    result: CompiledArtifactResult,
    *,
    span_store: ISpanStore | None = None,
) -> list[dict[str, Any]]:
    """Export verified artifact units into Alpaca-compatible SFT training dictionaries."""
    examples: list[dict[str, Any]] = []
    for uid in result.ordered_unit_ids:
        u = result.units[uid]
        if u.status != UnitStatus.VERIFIED:
            continue
        body = result.get_unit_content(uid, span_store=span_store)
        if not body:
            continue
        examples.append(
            {
                "instruction": (
                    f"Synthesize verified {u.artifact_format.value} artifact unit `{uid}` "
                    f"satisfying all attached HCIR contracts."
                ),
                "input": u.synthesis_prompt_context or f"Blueprint: {result.blueprint_id} / {uid}",
                "output": body,
                "metadata": {
                    "blueprint_id": result.blueprint_id,
                    "unit_id": uid,
                    "format": u.artifact_format.value,
                    "attempt_count": u.attempt_count,
                    "repair_count": u.repair_count,
                    "content_hash": u.content_hash,
                },
            }
        )
    return examples


def export_dpo_preference_pairs(
    result: CompiledArtifactResult,
    *,
    span_store: ISpanStore | None = None,
) -> list[dict[str, Any]]:
    """Export ``(prompt, chosen_verified, rejected_attempt)`` DPO pairs from repaired units."""
    pairs: list[dict[str, Any]] = []
    for uid in result.ordered_unit_ids:
        u = result.units[uid]
        if u.status != UnitStatus.VERIFIED or not u.repair_traces:
            continue
        chosen_raw = result.get_unit_content(uid, span_store=span_store)
        if not chosen_raw:
            continue
        chosen = chosen_raw[:_MAX_DPO_PAIR_CHARS]
        prompt = u.synthesis_prompt_context or (
            f"Synthesize verified {u.artifact_format.value} artifact unit `{uid}` "
            f"for blueprint {result.blueprint_id}."
        )
        for rec in u.repair_traces:
            rejected = rec.rejected_content[:_MAX_DPO_PAIR_CHARS]
            if not rejected or rejected == chosen:
                continue
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "metadata": {
                        "blueprint_id": result.blueprint_id,
                        "unit_id": uid,
                        "rejected_attempt": rec.attempt_number,
                        "violation_reasons": list(rec.violation_reasons),
                    },
                }
            )
    return pairs
