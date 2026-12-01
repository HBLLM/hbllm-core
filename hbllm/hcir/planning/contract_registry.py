"""Typed Cross-Artifact Contract Registry for Large-Scale Output Compilation (Phase P3-B).

Manages persistent, tenant-scoped structural contracts extracted from specifications
and upstream verified artifact units:
- SymbolContract, TypeContract, APIContract, TerminologyContract
- InvariantContract, DependencyContract, ClaimContract, FormatContract

Zero LLM dependencies; commits contracts transactionally as HCIR ``ConstraintNode``s
and validates candidate artifact slices deterministically with targeted repair hints.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hbllm.hcir.nodes import ConstraintNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


class ContractKind(StrEnum):
    """Supported first-class contract schemas for multi-unit artifact compilation."""

    SYMBOL = "symbol"
    TYPE = "type"
    API = "api"
    TERMINOLOGY = "terminology"
    INVARIANT = "invariant"
    DEPENDENCY = "dependency"
    CLAIM = "claim"
    FORMAT = "format"


@dataclass(frozen=True)
class OutputContract:
    """Typed contract governing one or more artifact units within a tenant blueprint."""

    contract_id: str
    tenant_id: str
    kind: ContractKind
    target_unit_ids: tuple[str, ...]  # empty tuple applies globally across blueprint
    spec: dict[str, Any]
    source_unit_id: str = ""
    enforcement: str = "HARD"  # "HARD" | "SOFT"

    def applies_to(self, unit_id: str) -> bool:
        return not self.target_unit_ids or unit_id in self.target_unit_ids

    def to_constraint_node(self) -> ConstraintNode:
        return ConstraintNode(
            id=f"con_{self.contract_id}",
            name=f"{self.kind.value}:{self.contract_id}",
            description=f"{self.kind.value} contract for {self.target_unit_ids or ('global',)}",
            expression=json.dumps(self.spec, sort_keys=True),
            constraint_type=self.kind.value,
            target=",".join(self.target_unit_ids) or "*",
            enforcement=self.enforcement,
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by="contract_registry",
                source_type="observed",
                reason=f"Registered {self.kind.value} contract",
            ),
        )


@dataclass(frozen=True)
class ContractViolation:
    """Actionable deterministic diagnostic for targeted local unit repair."""

    contract_id: str
    kind: ContractKind
    unit_id: str
    severity: str
    reason: str
    repair_hint: str


@dataclass(frozen=True)
class ContractVerificationResult:
    """Outcome of validating a single unit's output against applicable contracts."""

    unit_id: str
    passed: bool
    violations: tuple[ContractViolation, ...]
    extracted_symbols: tuple[str, ...]
    extracted_types: tuple[str, ...]
    extracted_claims: tuple[tuple[str, str, int], ...]


_PY_DEF_OR_CLASS_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE
)
_PY_CLASS_RE = re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_CLAIM_LINE_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([A-Za-z_][A-Za-z0-9_\-]{2,63})\s+"
    r"(is|are|must|shall|should)\s+(not\s+)?(enabled|disabled|true|false|allowed|forbidden|active|inactive|required|optional|valid|invalid)\b",
    re.IGNORECASE | re.MULTILINE,
)

_ANTONYM_FLIP = frozenset({"disabled", "false", "forbidden", "inactive", "optional", "invalid"})


def _extract_claims_from_text(content: str) -> tuple[tuple[str, str, int], ...]:
    out: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str, int]] = set()
    for m in _CLAIM_LINE_RE.finditer(content):
        subj = m.group(1).strip().lower()
        neg = bool(m.group(3))
        state = m.group(4).strip().lower()
        canon_group = {
            "enabled": "enabled",
            "disabled": "enabled",
            "true": "true",
            "false": "true",
            "allowed": "allowed",
            "forbidden": "allowed",
            "active": "active",
            "inactive": "active",
            "required": "required",
            "optional": "required",
            "valid": "valid",
            "invalid": "valid",
        }.get(state, state)
        pol = -1 if neg else 1
        if state in _ANTONYM_FLIP:
            pol *= -1
        item = (subj, canon_group, pol)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


class ContractRegistry:
    """Tenant-scoped store and verifier for all 8 typed artifact contracts."""

    def __init__(self) -> None:
        self._contracts: dict[tuple[str, str], OutputContract] = {}
        self._tenant_order: dict[str, list[str]] = {}
        self._verified_claims: dict[str, dict[tuple[str, str], tuple[int, str]]] = {}
        self._unit_exports: dict[tuple[str, str], tuple[str, ...]] = {}

    def register(self, contract: OutputContract) -> None:
        key = (contract.tenant_id, contract.contract_id)
        if key not in self._contracts:
            self._tenant_order.setdefault(contract.tenant_id, []).append(contract.contract_id)
        self._contracts[key] = contract

    def register_many(self, contracts: Sequence[OutputContract]) -> None:
        for c in contracts:
            self.register(c)

    def list_contracts(self, tenant_id: str, *, unit_id: str | None = None) -> list[OutputContract]:
        ids = self._tenant_order.get(tenant_id, ())
        out: list[OutputContract] = []
        for cid in ids:
            c = self._contracts.get((tenant_id, cid))
            if c is not None and (unit_id is None or c.applies_to(unit_id)):
                out.append(c)
        return out

    def get_unit_exports(self, tenant_id: str, unit_id: str) -> tuple[str, ...]:
        return self._unit_exports.get((tenant_id, unit_id), ())

    def record_verified_unit(
        self,
        tenant_id: str,
        unit_id: str,
        result: ContractVerificationResult,
    ) -> None:
        """Promote verified unit symbols and claims into upstream registry state."""
        self._unit_exports[(tenant_id, unit_id)] = result.extracted_symbols
        claims_map = self._verified_claims.setdefault(tenant_id, {})
        for subj, canon_group, pol in result.extracted_claims:
            claims_map.setdefault((subj, canon_group), (pol, unit_id))

    def to_transaction_operations(self, tenant_id: str) -> list[TransactionOperation]:
        ops: list[TransactionOperation] = []
        for c in self.list_contracts(tenant_id):
            cnode = c.to_constraint_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cnode.id,
                    node_data=cnode.model_dump(),
                )
            )
        return ops

    def render_contract_slice(
        self,
        tenant_id: str,
        unit_id: str,
        *,
        dependency_unit_ids: Sequence[str] = (),
        max_chars: int = 6000,
    ) -> str:
        """Build a bounded prompt/synthesis specification containing ONLY applicable contracts."""
        lines: list[str] = [f"UNIT_CONTRACTS target={unit_id}"]
        for dep_id in dependency_unit_ids:
            exports = self.get_unit_exports(tenant_id, dep_id)
            if exports:
                lines.append(f"UPSTREAM_EXPORTS[{dep_id}]: {', '.join(exports)}")
        for c in self.list_contracts(tenant_id, unit_id=unit_id):
            lines.append(f"- [{c.kind.value}:{c.contract_id}] {json.dumps(c.spec, sort_keys=True)}")
            if sum(len(ln) + 1 for ln in lines) >= max_chars:
                break
        return "\n".join(lines)[:max_chars]

    def validate_unit(
        self,
        *,
        tenant_id: str,
        unit_id: str,
        content: str,
        artifact_format: str = "markdown",
        dependency_unit_ids: Sequence[str] = (),
    ) -> ContractVerificationResult:
        """Verify candidate unit output deterministically against all applicable contracts."""
        applicable = self.list_contracts(tenant_id, unit_id=unit_id)
        violations: list[ContractViolation] = []

        # Extract structural signatures from candidate content
        extracted_symbols: list[str] = list(dict.fromkeys(_PY_DEF_OR_CLASS_RE.findall(content)))
        extracted_types: list[str] = list(dict.fromkeys(_PY_CLASS_RE.findall(content)))
        extracted_claims = _extract_claims_from_text(content)

        # Auto-check cross-unit claim consistency if ClaimContract applies or verified claims exist
        prior_claims = self._verified_claims.get(tenant_id, {})

        # Pre-parse Python AST once when Python content is validated
        py_ast_error: str | None = None
        if artifact_format == "python":
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if node.name not in extracted_symbols:
                            extracted_symbols.append(node.name)
                    elif isinstance(node, ast.ClassDef):
                        if node.name not in extracted_symbols:
                            extracted_symbols.append(node.name)
                        if node.name not in extracted_types:
                            extracted_types.append(node.name)
            except SyntaxError as exc:
                py_ast_error = f"SyntaxError at line {exc.lineno}: {exc.msg}"

        for c in applicable:
            spec = c.spec
            if c.kind == ContractKind.FORMAT:
                fmt = str(spec.get("format", artifact_format)).lower()
                if fmt == "python" and py_ast_error is not None:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=py_ast_error,
                            repair_hint="Fix Python syntax so ast.parse succeeds.",
                        )
                    )
                elif fmt == "json":
                    try:
                        parsed = json.loads(content)
                        req_keys = spec.get("required_keys") or ()
                        if isinstance(parsed, dict):
                            missing_k = [k for k in req_keys if k not in parsed]
                            if missing_k:
                                violations.append(
                                    ContractViolation(
                                        contract_id=c.contract_id,
                                        kind=c.kind,
                                        unit_id=unit_id,
                                        severity=c.enforcement,
                                        reason=f"Missing JSON keys: {missing_k}",
                                        repair_hint=f"Include JSON keys: {missing_k}",
                                    )
                                )
                    except json.JSONDecodeError as exc:
                        violations.append(
                            ContractViolation(
                                contract_id=c.contract_id,
                                kind=c.kind,
                                unit_id=unit_id,
                                severity=c.enforcement,
                                reason=f"Invalid JSON: {exc.msg}",
                                repair_hint="Emit syntactically valid JSON.",
                            )
                        )
                elif fmt == "markdown":
                    req_heading = spec.get("require_heading")
                    if req_heading and not re.search(r"^\s*#{1,6}\s+\S+", content, re.MULTILINE):
                        violations.append(
                            ContractViolation(
                                contract_id=c.contract_id,
                                kind=c.kind,
                                unit_id=unit_id,
                                severity=c.enforcement,
                                reason="Markdown unit lacks section heading.",
                                repair_hint="Add a Markdown heading (`# ...`).",
                            )
                        )
                elif fmt == "html":
                    if "<" not in content or ">" not in content:
                        violations.append(
                            ContractViolation(
                                contract_id=c.contract_id,
                                kind=c.kind,
                                unit_id=unit_id,
                                severity=c.enforcement,
                                reason="HTML unit lacks markup tags.",
                                repair_hint="Wrap HTML unit in valid tags (e.g. <section>...</section>).",
                            )
                        )

            elif c.kind == ContractKind.SYMBOL:
                required_syms = [str(s) for s in (spec.get("required_symbols") or ())]
                missing = [
                    s
                    for s in required_syms
                    if s not in extracted_symbols and not re.search(rf"\b{re.escape(s)}\b", content)
                ]
                if missing:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Missing required symbols: {missing}",
                            repair_hint=f"Define or export symbols: {', '.join(missing)}",
                        )
                    )

            elif c.kind == ContractKind.TYPE:
                required_types = [str(t) for t in (spec.get("required_types") or ())]
                missing_t = [
                    t
                    for t in required_types
                    if t not in extracted_types
                    and not re.search(rf"\bclass\s+{re.escape(t)}\b", content)
                ]
                if missing_t:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Missing required type definitions: {missing_t}",
                            repair_hint=f"Define class/type(s): {', '.join(missing_t)}",
                        )
                    )

            elif c.kind == ContractKind.API:
                endpoints = [str(e) for e in (spec.get("endpoints") or ())]
                missing_ep = [ep for ep in endpoints if ep not in content]
                if missing_ep:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Missing documented/implemented API endpoints: {missing_ep}",
                            repair_hint=f"Include API endpoint paths: {', '.join(missing_ep)}",
                        )
                    )

            elif c.kind == ContractKind.TERMINOLOGY:
                canonical = str(spec.get("canonical", ""))
                forbidden = [str(f) for f in (spec.get("forbidden_aliases") or ())]
                used_forbidden = [
                    f
                    for f in forbidden
                    if re.search(rf"\b{re.escape(f)}\b", content, flags=re.IGNORECASE)
                ]
                if used_forbidden:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Forbidden terminology aliases used: {used_forbidden} (prefer {canonical!r})",
                            repair_hint=f"Replace {used_forbidden} with canonical term {canonical!r}",
                        )
                    )

            elif c.kind == ContractKind.DEPENDENCY:
                req_upstream = [
                    str(u)
                    for u in (
                        spec.get("require_symbols_from_unit", {}).get("symbols")
                        or spec.get("required_references")
                        or ()
                    )
                ]
                missing_refs = [
                    s for s in req_upstream if not re.search(rf"\b{re.escape(s)}\b", content)
                ]
                if missing_refs:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Missing required upstream dependency references: {missing_refs}",
                            repair_hint=f"Reference/import upstream symbols: {', '.join(missing_refs)}",
                        )
                    )

            elif c.kind == ContractKind.INVARIANT:
                must_match = [str(p) for p in (spec.get("must_match") or ())]
                must_not_match = [str(p) for p in (spec.get("must_not_match") or ())]
                for pat in must_match:
                    if not re.search(pat, content):
                        violations.append(
                            ContractViolation(
                                contract_id=c.contract_id,
                                kind=c.kind,
                                unit_id=unit_id,
                                severity=c.enforcement,
                                reason=f"Required invariant pattern missing: {pat}",
                                repair_hint=f"Satisfy required invariant matching /{pat}/",
                            )
                        )
                for pat in must_not_match:
                    if re.search(pat, content):
                        violations.append(
                            ContractViolation(
                                contract_id=c.contract_id,
                                kind=c.kind,
                                unit_id=unit_id,
                                severity=c.enforcement,
                                reason=f"Forbidden invariant pattern matched: {pat}",
                                repair_hint=f"Remove content matching forbidden pattern /{pat}/",
                            )
                        )
                min_chars = int(spec.get("min_chars", 0))
                if min_chars > 0 and len(content) < min_chars:
                    violations.append(
                        ContractViolation(
                            contract_id=c.contract_id,
                            kind=c.kind,
                            unit_id=unit_id,
                            severity=c.enforcement,
                            reason=f"Unit length {len(content)} < minimum {min_chars} chars.",
                            repair_hint=f"Expand unit content to at least {min_chars} characters.",
                        )
                    )

            elif c.kind == ContractKind.CLAIM:
                expected_subj = str(spec.get("subject", "")).strip().lower()
                expected_group = str(spec.get("predicate_group", "")).strip().lower()
                expected_pol = int(spec.get("polarity", 0))
                for subj, grp, pol in extracted_claims:
                    if (
                        expected_subj
                        and subj == expected_subj
                        and (not expected_group or grp == expected_group)
                    ):
                        if expected_pol in (-1, 1) and pol != expected_pol:
                            violations.append(
                                ContractViolation(
                                    contract_id=c.contract_id,
                                    kind=c.kind,
                                    unit_id=unit_id,
                                    severity=c.enforcement,
                                    reason=(
                                        f"Claim contradiction against contract: {subj}/{grp} "
                                        f"polarity={pol} != expected {expected_pol}"
                                    ),
                                    repair_hint=f"Align claim for {subj}/{grp} with upstream specification.",
                                )
                            )

        # Global consistency guard against already-verified claims in the same blueprint
        for subj, grp, pol in extracted_claims:
            prior = prior_claims.get((subj, grp))
            if prior is not None and prior[0] != pol:
                violations.append(
                    ContractViolation(
                        contract_id=f"global_claim::{subj}::{grp}",
                        kind=ContractKind.CLAIM,
                        unit_id=unit_id,
                        severity="HARD",
                        reason=(
                            f"Cross-unit claim contradiction on {subj}/{grp}: conflicts with "
                            f"verified unit {prior[1]!r}"
                        ),
                        repair_hint=f"Align assertion about {subj!r} with verified unit {prior[1]!r}.",
                    )
                )

        # Also validate Format syntax even if no explicit FORMAT contract was added
        if py_ast_error is not None and not any(v.kind == ContractKind.FORMAT for v in violations):
            violations.append(
                ContractViolation(
                    contract_id="builtin_python_ast",
                    kind=ContractKind.FORMAT,
                    unit_id=unit_id,
                    severity="HARD",
                    reason=py_ast_error,
                    repair_hint="Ensure valid Python syntax.",
                )
            )

        hard_failures = [v for v in violations if v.severity == "HARD"]
        return ContractVerificationResult(
            unit_id=unit_id,
            passed=len(hard_failures) == 0,
            violations=tuple(violations),
            extracted_symbols=tuple(extracted_symbols),
            extracted_types=tuple(extracted_types),
            extracted_claims=extracted_claims,
        )
