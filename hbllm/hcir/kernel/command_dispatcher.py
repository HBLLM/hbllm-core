"""Command Dispatcher — routes COMMAND SemanticFrames to governed kernel capabilities.

Bridges the A16 Language Pipeline to the Kernel's CapabilityResolver:
  COMMAND SemanticFrame → verb mapping → CapabilityResolver.resolve_and_execute() → execution receipt

Invariants:
  1. All execution goes through CapabilityResolver (sandbox/policy enforcement).
  2. Execution receipts are committed as EvidenceNodes via TransactionManager.
  3. Multi-clause discourse (from parse_discourse()) is executed sequentially.
  4. No LLM dependency — pure rule-based verb→capability mapping.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import EvidenceNode
from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.language.core.semantic_frame import (
    FrameType,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Verb → Capability Mapping (extensible, domain-agnostic)
# ═══════════════════════════════════════════════════════════════════════════


# Maps imperative verbs (lemmas) to governed kernel capabilities.
# Each verb can map to a primary capability + optional parameter extraction.
def _load_en_verb_map() -> dict[str, str]:
    """Load the English verb→capability map from per-language seed data."""
    from hbllm.hcir.seed.loader import load_constructions_spec

    rules = load_constructions_spec("en").get("lexical_rules", {})
    return {str(k): str(v) for k, v in (rules.get("verb_capability_map") or {}).items()}


VERB_CAPABILITY_MAP: dict[str, str] = _load_en_verb_map()


@dataclass
class CommandExecutionReceipt:
    """Result of dispatching a COMMAND SemanticFrame through the kernel."""

    command_id: str
    verb: str
    capability: str
    target: str
    success: bool
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    latency_ms: float = 0.0
    evidence_node_id: str | None = None
    intervention_id: str | None = None
    pending_intervention: bool = False


@dataclass(frozen=True)
class CommandPreflightDecision:
    """Pure preflight authorization decision matching dispatcher governance checks."""

    allowed: bool
    capability: str = ""
    target: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    revision: tuple[int, int] = (0, 0)
    requires_confirmation: bool = False


@dataclass
class DiscourseExecutionResult:
    """Result of dispatching a multi-clause discourse (sequential execution)."""

    receipts: list[CommandExecutionReceipt] = field(default_factory=list)
    total_commands: int = 0
    successful: int = 0
    failed: int = 0
    total_latency_ms: float = 0.0

    @property
    def all_succeeded(self) -> bool:
        return self.failed == 0 and self.successful > 0

    @property
    def summary(self) -> str:
        return (
            f"{self.successful}/{self.total_commands} commands executed successfully "
            f"({self.total_latency_ms:.1f}ms total)"
        )


class CommandDispatcher:
    """Dispatches COMMAND SemanticFrames to governed kernel capabilities.

    Usage::

        dispatcher = CommandDispatcher(capability_resolver, workspace)

        # Single command
        receipt = await dispatcher.dispatch(command_frame)

        # Multi-clause discourse (from parse_discourse)
        result = await dispatcher.dispatch_discourse([frame1, frame2, frame3])
    """

    def __init__(
        self,
        capability_resolver: CapabilityResolver,
        workspace: Any | None = None,
        verb_map: dict[str, str] | None = None,
        language: str = "en",
        intervention_service: Any | None = None,
    ) -> None:
        self._resolver = capability_resolver
        self._workspace = workspace
        self._intervention_service = intervention_service
        from hbllm.hcir.seed.loader import load_constructions_spec

        self._language = language
        rules = load_constructions_spec(language).get("lexical_rules", {})
        self._verb_map = dict(VERB_CAPABILITY_MAP)
        if language != "en":
            self._verb_map = {
                str(k): str(v) for k, v in (rules.get("verb_capability_map") or {}).items()
            }
        if verb_map:
            self._verb_map.update(verb_map)
        self._explain_verbs = frozenset(rules.get("explain_verbs") or ())
        self._explain_why_prefix = str(rules.get("explain_why_prefix") or "")
        self._explain_why_marker = str(rules.get("explain_why_marker") or "")
        self._explain_how_prefix = str(rules.get("explain_how_prefix") or "")
        self._explain_how_marker = str(rules.get("explain_how_marker") or "")
        self._why_strip_re = re.compile(rules.get("explain_why_strip_regex") or r"$^", flags=re.I)
        self._how_strip_re = re.compile(rules.get("explain_how_strip_regex") or r"$^", flags=re.I)
        self._article_re = re.compile(rules.get("article_strip_regex") or r"$^", flags=re.I)
        self._trailing_action_re = re.compile(
            rules.get("trailing_action_strip_regex") or r"$^", flags=re.I
        )
        self._aux_verb_re = re.compile(rules.get("aux_verb_strip_regex") or r"$^", flags=re.I)
        self._disambiguation_rules: list[
            tuple[frozenset[str], re.Pattern[str] | None, tuple[str, ...], bool, str]
        ] = []
        for entry in rules.get("context_disambiguation_rules") or ():
            if not isinstance(entry, dict):
                continue
            verbs = frozenset(str(v).lower() for v in (entry.get("verbs") or ()) if v)
            cap_name = str(entry.get("capability") or "").strip()
            if not verbs or not cap_name:
                continue
            raw_pat = entry.get("regex")
            pat = re.compile(str(raw_pat)) if raw_pat else None
            subs = tuple(str(s).lower() for s in (entry.get("substrings") or ()) if s)
            strip_prefix = bool(entry.get("strip_verb_prefix", False))
            self._disambiguation_rules.append((verbs, pat, subs, strip_prefix, cap_name))

    # ── Core Dispatch ─────────────────────────────────────────────────

    async def dispatch(
        self,
        frame: SemanticFrame,
        *,
        principal: Any | None = None,
        jurisdiction: str = "",
        runtime_context: dict[str, Any] | None = None,
        delegations: Any = (),
        source_provenance: Any | None = None,
        turn_context: Any | None = None,
        expected_revision: tuple[int, int] | None = None,
        frozen_capability: str | None = None,
        expected_meaning_digest: str | None = None,
    ) -> CommandExecutionReceipt:
        """Dispatch a single COMMAND SemanticFrame to the appropriate capability.

        1. Extract verb (predicate) and target (PATIENT/THEME concept_name).
        2. Resolve verb → capability via VERB_CAPABILITY_MAP.
        3. Evaluate ADR 009 epistemic taint, normative laws, and principal authority.
        4. Build capability params and execute via CapabilityResolver.resolve_and_execute().
        5. Commit execution receipt as EvidenceNode.
        """
        command_id = f"cmd_{uuid.uuid4().hex[:8]}"
        verb = frame.predicate or "act"
        t0 = time.monotonic()

        if expected_meaning_digest is not None:
            mir = getattr(frame, "meaning_ir", None)
            actual_digest = (
                mir.canonical_digest()
                if mir is not None and hasattr(mir, "canonical_digest")
                else None
            )
            if actual_digest != expected_meaning_digest:
                return CommandExecutionReceipt(
                    command_id=command_id,
                    verb=verb,
                    capability=frozen_capability or "",
                    target=self._extract_target(frame),
                    success=False,
                    error="Frozen MeaningIR digest drifted before dispatch; refusing execution.",
                    latency_ms=(time.monotonic() - t0) * 1000,
                )

        if expected_revision is not None:
            current_rev = self._policy_revision()
            if current_rev != expected_revision:
                return CommandExecutionReceipt(
                    command_id=command_id,
                    verb=verb,
                    capability=frozen_capability or "",
                    target=self._extract_target(frame),
                    success=False,
                    error=(
                        f"Frozen command plan stale (expected rev={expected_revision}, "
                        f"current={current_rev}); refusing reparse."
                    ),
                    latency_ms=(time.monotonic() - t0) * 1000,
                )

        # 1. Resolve capability
        capability = self._resolve_capability(verb, frame=frame)
        if frozen_capability is not None and capability != frozen_capability:
            return CommandExecutionReceipt(
                command_id=command_id,
                verb=verb,
                capability=frozen_capability,
                target=self._extract_target(frame),
                success=False,
                error=(
                    f"Command capability drifted from frozen plan "
                    f"('{frozen_capability}' -> '{capability}'); refusing dispatch."
                ),
                latency_ms=(time.monotonic() - t0) * 1000,
            )
        if capability is None:
            latency = (time.monotonic() - t0) * 1000
            return CommandExecutionReceipt(
                command_id=command_id,
                verb=verb,
                capability="",
                target=self._extract_target(frame),
                success=False,
                error=f"No capability mapping for verb '{verb}'. "
                f"Known verbs: {sorted(self._verb_map.keys())}",
                latency_ms=latency,
            )

        # 2. Build execution params from frame arguments
        target = self._extract_target(frame)
        params = self._build_params(frame, capability, target)
        if principal is not None and capability.startswith("memory."):
            _pid = str(getattr(principal, "principal_id", "") or "").strip()
            if _pid and _pid.lower() != "anonymous":
                params["principal_id"] = _pid

        # 2b. Enforce ADR 009 epistemic taint, normative laws & principal authority gate
        if (
            principal is not None
            or source_provenance is not None
            or jurisdiction
            or runtime_context is not None
        ):
            from hbllm.hcir.kernel.interventions import (
                InterventionKind,
                parse_required_trust_tier,
            )
            from hbllm.hcir.kernel.normative import AuthorityDecision, NormativeEvaluator
            from hbllm.hcir.types import AuthorityDecision

            eff_delegations = list(delegations or ())
            if self._intervention_service is not None and principal is not None:
                raw_t = getattr(self._workspace, "tenant_id", None)
                eff_tenant = (
                    raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else "default"
                )
                active_grants = self._intervention_service.list_active_delegations(
                    tenant_id=eff_tenant,
                    principal_id=getattr(principal, "principal_id", None),
                )
                eff_delegations.extend(active_grants)

            evaluator = NormativeEvaluator()
            eval_workspace = (
                getattr(self._intervention_service, "_tiered_workspace", None) or self._workspace
            )
            verdict = evaluator.evaluate_action(
                eval_workspace,
                capability=capability,
                target=target,
                params=params,
                principal=principal,
                jurisdiction=jurisdiction,
                runtime_context=runtime_context,
                delegations=tuple(eff_delegations),
                source_provenance=source_provenance,
            )
            if not verdict.allowed:
                ev_id = evaluator.commit_audit_evidence(
                    eval_workspace,
                    verdict,
                    capability=capability,
                    target=target,
                    principal=principal,
                )
                if (
                    verdict.decision == AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE
                    and self._intervention_service is not None
                ):
                    raw_t = getattr(self._workspace, "tenant_id", None)
                    eff_tenant = (
                        raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else "default"
                    )
                    req_tier = parse_required_trust_tier(verdict.requires_confirmation_from)
                    intv_record = self._intervention_service.request_intervention(
                        kind=InterventionKind.AUTHORITY_ESCALATION,
                        tenant_id=eff_tenant,
                        capability=capability,
                        target=target,
                        params=params,
                        reason=verdict.reason,
                        required_trust_tier=req_tier,
                        principal=principal,
                        violated_constraints=verdict.violated_constraint_ids,
                        execution_id=command_id,
                        checkpoint_payload={
                            "verb": verb,
                            "capability": capability,
                            "target": target,
                            "params": dict(params),
                            "command_id": command_id,
                            "jurisdiction": jurisdiction,
                            "runtime_context": dict(runtime_context or {}),
                        },
                    )
                    latency = (time.monotonic() - t0) * 1000
                    return CommandExecutionReceipt(
                        command_id=command_id,
                        verb=verb,
                        capability=capability,
                        target=target,
                        success=False,
                        result={
                            "ok": False,
                            "status": "pending_intervention",
                            "intervention_id": intv_record.intervention_id,
                            "authority_decision": verdict.decision.value,
                            "requires_alert": verdict.requires_alert,
                            "requires_confirmation_from": verdict.requires_confirmation_from,
                            "violated_constraints": list(verdict.violated_constraint_ids),
                        },
                        error=verdict.reason,
                        latency_ms=latency,
                        evidence_node_id=ev_id,
                        intervention_id=intv_record.intervention_id,
                        pending_intervention=True,
                    )

                latency = (time.monotonic() - t0) * 1000
                return CommandExecutionReceipt(
                    command_id=command_id,
                    verb=verb,
                    capability=capability,
                    target=target,
                    success=False,
                    result={
                        "ok": False,
                        "authority_decision": verdict.decision.value,
                        "requires_alert": verdict.requires_alert,
                        "requires_confirmation_from": verdict.requires_confirmation_from,
                        "violated_constraints": list(verdict.violated_constraint_ids),
                    },
                    error=verdict.reason,
                    latency_ms=latency,
                    evidence_node_id=ev_id,
                )
            if verdict.decision == AuthorityDecision.EMERGENCY_OVERRIDE:
                evaluator.commit_audit_evidence(
                    self._workspace,
                    verdict,
                    capability=capability,
                    target=target,
                    principal=principal,
                )

        return await self._dispatch_after_gate(
            command_id=command_id,
            verb=verb,
            capability=capability,
            target=target,
            params=params,
            frame=frame,
            principal=principal,
            turn_context=turn_context,
            t0=t0,
        )

    def _policy_revision(self) -> tuple[int, int]:
        """Return a deterministic constraint/version tuple for stale-plan detection."""
        eval_ws = getattr(self._intervention_service, "_tiered_workspace", None) or self._workspace
        graphs = []
        if eval_ws is not None:
            for tier_name in ("working_state", "persistent", "brain"):
                t_ws = getattr(eval_ws, tier_name, None)
                if getattr(t_ws, "graph", None) is not None:
                    graphs.append(t_ws.graph)
            if getattr(eval_ws, "graph", None) is not None:
                graphs.append(eval_ws.graph)
        c_count = 0
        ver = 0
        for g in graphs:
            if hasattr(g, "nodes_by_type"):
                from hbllm.hcir.nodes import HCIRNodeType

                c_count += len(list(g.nodes_by_type(HCIRNodeType.CONSTRAINT)))
            ver += int(getattr(g, "version", 0) or 0)
        return c_count, ver

    def preflight_check(
        self,
        frame: SemanticFrame,
        *,
        principal: Any | None = None,
        jurisdiction: str = "",
        runtime_context: dict[str, Any] | None = None,
        delegations: Any = (),
        source_provenance: Any | None = None,
    ) -> CommandPreflightDecision:
        """Pure side-effect-free command resolution & governance preflight check."""
        rev = self._policy_revision()
        verb = frame.predicate or "act"
        capability = self._resolve_capability(verb, frame=frame)
        if capability is None:
            return CommandPreflightDecision(
                allowed=False,
                target=self._extract_target(frame),
                reason=f"No capability mapping for verb '{verb}'.",
                revision=rev,
            )
        if self._resolver is not None and not self._resolver.has_capability(capability):
            return CommandPreflightDecision(
                allowed=False,
                capability=capability,
                target=self._extract_target(frame),
                reason=f"Capability '{capability}' is not registered.",
                revision=rev,
            )
        target = self._extract_target(frame)
        params = self._build_params(frame, capability, target)
        if principal is not None and capability.startswith("memory."):
            _pid = str(getattr(principal, "principal_id", "") or "").strip()
            if _pid and _pid.lower() != "anonymous":
                params["principal_id"] = _pid

        if (
            principal is not None
            or source_provenance is not None
            or jurisdiction
            or runtime_context is not None
        ):
            from hbllm.hcir.kernel.normative import AuthorityDecision, NormativeEvaluator

            eff_delegations = list(delegations or ())
            if self._intervention_service is not None and principal is not None:
                raw_t = getattr(self._workspace, "tenant_id", None)
                eff_tenant = (
                    raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else "default"
                )
                eff_delegations.extend(
                    self._intervention_service.list_active_delegations(
                        tenant_id=eff_tenant,
                        principal_id=getattr(principal, "principal_id", None),
                    )
                )
            eval_workspace = (
                getattr(self._intervention_service, "_tiered_workspace", None) or self._workspace
            )
            verdict = NormativeEvaluator().evaluate_action(
                eval_workspace,
                capability=capability,
                target=target,
                params=params,
                principal=principal,
                jurisdiction=jurisdiction,
                runtime_context=runtime_context,
                delegations=tuple(eff_delegations),
                source_provenance=source_provenance,
            )
            if not verdict.allowed:
                return CommandPreflightDecision(
                    allowed=False,
                    capability=capability,
                    target=target,
                    params=params,
                    reason=verdict.reason,
                    revision=rev,
                    requires_confirmation=(
                        verdict.decision == AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE
                    ),
                )
        return CommandPreflightDecision(
            allowed=True,
            capability=capability,
            target=target,
            params=params,
            revision=rev,
        )

    async def _dispatch_after_gate(
        self,
        *,
        command_id: str,
        verb: str,
        capability: str,
        target: str,
        params: dict[str, Any],
        frame: SemanticFrame,
        principal: Any | None,
        turn_context: Any | None,
        t0: float,
    ) -> CommandExecutionReceipt:
        try:
            result = await self._resolver.resolve_and_execute(capability, params)
        except Exception as exc:
            latency = (time.monotonic() - t0) * 1000
            logger.warning(
                "CommandDispatcher: execution error for verb=%s cap=%s: %s",
                verb,
                capability,
                exc,
            )
            return CommandExecutionReceipt(
                command_id=command_id,
                verb=verb,
                capability=capability,
                target=target,
                success=False,
                error=str(exc),
                latency_ms=latency,
            )

        latency = (time.monotonic() - t0) * 1000
        success = result.get("ok", False) if "ok" in result else "error" not in result

        receipt = CommandExecutionReceipt(
            command_id=command_id,
            verb=verb,
            capability=capability,
            target=target,
            success=bool(success),
            result=result,
            error=str(result.get("error", "")),
            latency_ms=latency,
        )

        # 4. Commit execution receipt as EvidenceNode
        evidence_id = self._commit_receipt(
            receipt, frame, principal=principal, turn_context=turn_context
        )
        receipt.evidence_node_id = evidence_id

        logger.info(
            "CommandDispatcher: dispatched verb=%s → cap=%s target=%s success=%s (%.1fms)",
            verb,
            capability,
            target,
            success,
            latency,
        )
        return receipt

    async def dispatch_discourse(
        self,
        frames: list[SemanticFrame],
        *,
        principal: Any | None = None,
        jurisdiction: str = "",
        runtime_context: dict[str, Any] | None = None,
        delegations: Any = (),
        source_provenance: Any | None = None,
    ) -> DiscourseExecutionResult:
        """Dispatch a multi-clause discourse sequentially.

        Only COMMAND frames are dispatched; ASSERTION/QUERY/ERROR frames are skipped.
        Execution is sequential to preserve command ordering semantics.
        """
        result = DiscourseExecutionResult()
        command_frames = [f for f in frames if f.frame_type == FrameType.COMMAND]
        result.total_commands = len(command_frames)

        t0 = time.monotonic()
        for frame in command_frames:
            receipt = await self.dispatch(
                frame,
                principal=principal,
                jurisdiction=jurisdiction,
                runtime_context=runtime_context,
                delegations=delegations,
                source_provenance=source_provenance,
            )
            result.receipts.append(receipt)
            if receipt.success:
                result.successful += 1
            else:
                result.failed += 1

        result.total_latency_ms = (time.monotonic() - t0) * 1000
        return result

    # ── Verb → Capability Resolution ──────────────────────────────────

    def _resolve_capability(self, verb: str, frame: SemanticFrame | None = None) -> str | None:
        """Resolve a verb lemma to a registered capability name."""
        verb_lower = verb.lower()

        # Context-aware disambiguation driven declaratively by seed lexical rules
        if frame is not None:
            raw = getattr(frame.metadata, "raw_text", "").lower()
            target = self._extract_target(frame).lower()
            for verbs_set, pat, subs, strip_prefix, cap_name in self._disambiguation_rules:
                if verb_lower not in verbs_set:
                    continue
                probe = (
                    re.sub(rf"^\s*{re.escape(verb_lower)}\s+", "", raw).strip()
                    if strip_prefix
                    else raw
                )
                matched_re = pat is not None and bool(
                    pat.search(probe) or (not strip_prefix and pat.search(target))
                )
                matched_sub = bool(subs) and any(s in probe or s in target for s in subs)
                if matched_re or matched_sub:
                    if self._resolver is None or self._resolver.has_capability(cap_name):
                        return cap_name
            if verb_lower in self._explain_verbs:
                why_hit = (
                    self._explain_why_prefix and raw.startswith(self._explain_why_prefix)
                ) or (self._explain_why_marker and self._explain_why_marker in raw)
                how_hit = (
                    self._explain_how_prefix and raw.startswith(self._explain_how_prefix)
                ) or (self._explain_how_marker and self._explain_how_marker in raw)
                if why_hit:
                    if self._resolver is None or self._resolver.has_capability(
                        "knowledge.explain_why"
                    ):
                        return "knowledge.explain_why"
                elif how_hit:
                    if self._resolver is None or self._resolver.has_capability(
                        "knowledge.explain_how"
                    ):
                        return "knowledge.explain_how"

        # Direct lookup
        cap = self._verb_map.get(verb_lower)
        if cap is not None:
            # Verify capability actually exists in the resolver
            if self._resolver is None or self._resolver.has_capability(cap):
                return cap
            logger.debug(
                "CommandDispatcher: verb '%s' maps to '%s' but capability not registered",
                verb,
                cap,
            )
            return cap  # Still return it; resolve_and_execute will give clear error

        # Fallback: check if verb itself matches a capability name pattern
        for pattern in [verb, f"fs.{verb}", f"code.{verb}", f"world.{verb}", f"web.{verb}"]:
            if self._resolver is not None and self._resolver.has_capability(pattern):
                return pattern

        # Bounded fuzzy typo recovery on known capability verbs (only if len >= 4)
        if len(verb_lower) >= 4 and verb_lower.isalpha():
            from hbllm.hcir.language.core.normalizer import damerau_levenshtein

            max_dist = 2 if len(verb_lower) >= 6 else 1
            best_verb: str | None = None
            best_dist = max_dist + 1
            for cand_verb in sorted(self._verb_map.keys()):
                if abs(len(cand_verb) - len(verb_lower)) > max_dist:
                    continue
                d = damerau_levenshtein(verb_lower, cand_verb, max_dist)
                if d <= max_dist and (d < 2 or cand_verb[0] == verb_lower[0]):
                    if d < best_dist:
                        best_dist = d
                        best_verb = cand_verb
            if best_verb is not None:
                return self._verb_map[best_verb]

        return None

    def register_verb(self, verb: str, capability: str) -> None:
        """Register a custom verb → capability mapping at runtime."""
        self._verb_map[verb.lower()] = capability

    def known_verbs(self) -> list[str]:
        """Return all known verb lemmas."""
        return sorted(self._verb_map.keys())

    # ── Parameter Building ────────────────────────────────────────────

    def _extract_target(self, frame: SemanticFrame) -> str:
        """Extract the primary target string from a command frame."""
        patient = frame.get_role(ThematicRole.PATIENT)
        if patient and patient.concept_name:
            return patient.concept_name

        theme = frame.get_role(ThematicRole.THEME)
        if theme and theme.concept_name:
            return theme.concept_name

        return ""

    def _build_params(
        self,
        frame: SemanticFrame,
        capability: str,
        target: str,
    ) -> dict[str, Any]:
        """Build capability execution params from frame arguments."""
        params: dict[str, Any] = {
            "capability": capability,
            "source_command": frame.predicate,
        }

        # Map target to the right parameter based on capability
        if capability in ("fs.read", "code.python_ast"):
            path_val = target
            raw = getattr(frame.metadata, "raw_text", "").strip()
            for tok in re.findall(
                r"[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+", raw
            ):
                if tok.lower() == target.lower() or not path_val:
                    path_val = tok
                    break
            params["path"] = path_val
        elif capability == "fs.list":
            # Map generic words like "directory", "folder", "files", "file" to current directory "."
            if target.lower() in ("directory", "dir", "folder", "files", "file", ""):
                params["path"] = "."
            else:
                params["path"] = target
        elif capability == "fs.search":
            params["pattern"] = target or "*"
        elif capability == "git.status":
            pass  # No specific target needed
        elif capability in ("memory.store", "memory.recall", "memory.forget"):
            # Extract the content after the imperative verb for memory operations
            raw = getattr(frame.metadata, "raw_text", "").strip()
            words = raw.split(maxsplit=1)
            if len(words) > 1 and words[0].lower() == (frame.predicate or "").lower():
                params["content"] = words[1]
            else:
                params["content"] = target or raw
        elif capability == "knowledge.explain_why":
            from hbllm.hcir.language.core.reference import is_anaphoric_term

            raw = getattr(frame.metadata, "raw_text", "").strip().rstrip("?.!")
            text = self._why_strip_re.sub("", raw)
            text = self._article_re.sub("", text)
            text = self._trailing_action_re.sub("", text)
            text = self._aux_verb_re.sub(" ", text)
            text = " ".join(text.split()).strip()
            if (is_anaphoric_term(text) or not text) and target and not is_anaphoric_term(target):
                text = target
            elif target and not is_anaphoric_term(target) and text.lower() != target.lower():
                text = target
            params["content"] = text or target or raw
        elif capability == "knowledge.explain_how":
            from hbllm.hcir.language.core.reference import is_anaphoric_term

            raw = getattr(frame.metadata, "raw_text", "").strip().rstrip("?.!")
            text = self._how_strip_re.sub("", raw)
            text = self._article_re.sub("", text)
            text = self._trailing_action_re.sub("", text)
            text = self._aux_verb_re.sub(" ", text)
            text = " ".join(text.split()).strip()
            if (is_anaphoric_term(text) or not text) and target and not is_anaphoric_term(target):
                text = target
            elif target and not is_anaphoric_term(target) and text.lower() != target.lower():
                text = target
            params["content"] = text or target or raw
        elif capability == "knowledge.explain":
            # For explanation commands (explain X, describe X, tell me about X)
            params["content"] = target or ""
            if not params["content"]:
                raw = getattr(frame.metadata, "raw_text", "").strip()
                words = raw.split(maxsplit=1)
                if len(words) > 1:
                    params["content"] = words[1]
        elif capability == "discourse.compose":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            patient_ref = frame.get_role(ThematicRole.PATIENT)
            dest_ref = frame.get_role(ThematicRole.DESTINATION)
            theme_ref = frame.get_role(ThematicRole.THEME)
            params["raw_text"] = raw
            params["patient"] = (
                (patient_ref.raw_text or patient_ref.concept_name) if patient_ref else ""
            )
            params["destination"] = (dest_ref.raw_text or dest_ref.concept_name) if dest_ref else ""
            params["theme"] = (theme_ref.raw_text or theme_ref.concept_name) if theme_ref else ""
            params["content"] = params["destination"] or target or raw
        elif capability == "knowledge.ingest":
            params["path"] = target or "."
        elif capability == "web.search":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            text = raw
            patterns = [
                r"^(?:websearch|google|search)\s+(?:the\s+web\s+for|web\s+for|the\s+internet\s+for|online\s+for|for)\s+",
                r"^(?:websearch|google|search)\s+",
            ]
            for p in patterns:
                m = re.match(p, text, flags=re.IGNORECASE)
                if m:
                    text = text[m.end() :].strip()
                    break
            if not text or text.lower() in ("web", "internet", "online"):
                text = target
            params["query"] = text
            params["content"] = text
        elif capability == "web.fetch":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            m = re.search(r"https?://[^\s\"'<>]+", raw)
            if m:
                url = m.group(0).rstrip(".,;:)[]")
            else:
                m_target = re.search(r"https?://[^\s\"'<>]+", target)
                url = m_target.group(0).rstrip(".,;:)[]") if m_target else target
            params["url"] = url
            params["content"] = url
        elif capability == "math.eval":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            expr = re.sub(
                r"^\s*(?:calculate|compute|evaluate|solve|simplify|math)\b\s*(?:the\s+)?",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            expr = expr.rstrip("?!.").strip() or target or raw
            params["expression"] = expr
            params["content"] = expr
        elif capability == "math.discover":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            body = re.sub(
                r"^\s*(?:discover|prove|derive)\b\s*(?:mathematical\s+|math\s+)?(?:laws?|theorems?)?\s*(?:in|from|for|about)?\s*",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            doc_match = re.search(
                r"\b(?:doc(?:ument)?|corpus)\s*[:=]?\s*([A-Za-z0-9_.-]+)", raw, flags=re.I
            )
            if doc_match:
                params["doc_id"] = doc_match.group(1)
            params["content"] = body or target or raw
        elif capability == "agents.register":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            body = re.sub(
                r"^\s*register\s+(?:an?\s+)?(?:agent|peer|worker)?\s*",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            caps: list[str] | None = None
            cap_m = re.search(
                r"\s+(?:with\s+capabilit(?:y|ies)|capabilit(?:y|ies)|for)\s*[:=]?\s*(.+?)\s*$",
                body,
                flags=re.IGNORECASE,
            )
            if cap_m:
                body = body[: cap_m.start()].strip()
                caps = [c.strip().lower() for c in re.split(r"[,\s]+", cap_m.group(1)) if c.strip()]
            params["name"] = body or target
            if caps:
                params["capabilities"] = caps
        elif capability == "agents.delegate":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            body = re.sub(
                r"^\s*(?:delegate|dispatch|assign)\s+(?:task\s+)?",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            dest_match = re.match(
                r"^(.*?)\s+\bto\s+(?:the\s+|agent\s+|peer\s+)?([A-Za-z0-9_.-]+)\s*$",
                body,
                flags=re.IGNORECASE,
            )
            if dest_match:
                params["description"] = dest_match.group(1).strip()
                params["destination"] = dest_match.group(2).strip()
            else:
                params["description"] = body or target or raw
            params["content"] = params["description"]
        elif capability == "agents.remove":
            raw = getattr(frame.metadata, "raw_text", "").strip()
            agent_ref = re.sub(
                r"^\s*(?:unregister|deregister|remove|drop|delete)\s+(?:the\s+)?(?:agent|peer|worker)?\s*",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            params["name"] = agent_ref or target
            params["target"] = params["name"]
        elif capability in ("agents.list", "agents.status"):
            if target:
                params["target"] = target
        elif capability.startswith("planning."):
            raw = getattr(frame.metadata, "raw_text", "").strip()
            if target:
                params["target"] = target
            if raw or target:
                params.setdefault("goal", {"description": target or raw})
        else:
            # Generic: pass target as-is
            if target:
                params["target"] = target

        # Add destination if present (e.g., "move X to Y")
        dest = frame.get_role(ThematicRole.DESTINATION)
        if dest and dest.concept_name:
            params.setdefault("destination", dest.concept_name)

        # Add instrument if present (e.g., "open X with Y")
        instrument = frame.get_role(ThematicRole.INSTRUMENT)
        if instrument and instrument.concept_name:
            params["instrument"] = instrument.concept_name

        return params

    async def resume_intervention(
        self,
        intervention_id: str,
        *,
        tenant_id: str,
        resolver: Any,
        decision: Any,
        modified_params: dict[str, Any] | None = None,
        clarification: dict[str, Any] | None = None,
        comment: str = "",
        grant_ttl_seconds: float | None = None,
    ) -> Any:
        """Resolve a pending intervention and execute its checkpointed command if approved."""
        from hbllm.hcir.kernel.interventions import (
            InterventionResolutionResult,
            ResolutionDecision,
        )

        if self._intervention_service is None:
            return InterventionResolutionResult(
                record=None,
                accepted=False,
                reason="InterventionService is not configured on CommandDispatcher.",
                status_code=503,
            )

        dec = (
            decision
            if isinstance(decision, ResolutionDecision)
            else ResolutionDecision(str(decision))
        )
        res = self._intervention_service.resolve_intervention(
            intervention_id,
            decision=dec,
            resolver=resolver,
            tenant_id=tenant_id,
            modified_params=modified_params,
            clarification=clarification,
            comment=comment,
            grant_ttl_seconds=grant_ttl_seconds,
        )
        if not res.accepted or res.record is None:
            return res
        if dec not in (ResolutionDecision.APPROVE, ResolutionDecision.MODIFY):
            return res
        if not res.record.capability:
            return res

        exec_params = dict(res.record.params)
        if dec == ResolutionDecision.MODIFY and modified_params:
            exec_params.update(dict(modified_params))
        verb = str(res.record.checkpoint_payload.get("verb") or res.record.capability)
        cmd_id = str(res.record.execution_id or f"cmd_{uuid.uuid4().hex[:8]}")
        t0 = time.monotonic()
        try:
            exec_out = await self._resolver.resolve_and_execute(res.record.capability, exec_params)
            latency = (time.monotonic() - t0) * 1000
            success = exec_out.get("ok", False) if "ok" in exec_out else "error" not in exec_out
            receipt = CommandExecutionReceipt(
                command_id=cmd_id,
                verb=verb,
                capability=res.record.capability,
                target=res.record.target,
                success=bool(success),
                result=exec_out,
                error=str(exec_out.get("error", "")),
                latency_ms=latency,
                intervention_id=intervention_id,
            )
        except Exception as exc:
            latency = (time.monotonic() - t0) * 1000
            receipt = CommandExecutionReceipt(
                command_id=cmd_id,
                verb=verb,
                capability=res.record.capability,
                target=res.record.target,
                success=False,
                error=str(exc),
                latency_ms=latency,
                intervention_id=intervention_id,
            )

        placeholder_frame = SemanticFrame(frame_type=FrameType.COMMAND, predicate=verb)
        receipt.evidence_node_id = self._commit_receipt(receipt, placeholder_frame)
        res.execution_receipt = receipt
        return res

    # ── Receipt Commit ────────────────────────────────────────────────

    def _commit_receipt(
        self,
        receipt: CommandExecutionReceipt,
        frame: SemanticFrame,
        *,
        principal: Any | None = None,
        turn_context: Any | None = None,
    ) -> str | None:
        """Commit an execution receipt as an EvidenceNode to the workspace."""
        if self._workspace is None:
            return None

        claim = (
            f"command_executed:{receipt.verb}:{receipt.capability}:"
            f"{'success' if receipt.success else 'failure'}"
        )

        evidence = EvidenceNode(
            claim_id=claim,
            methodology=f"command_dispatch:{receipt.capability}",
            confidence=0.99 if receipt.success else 0.3,
            source_uri=f"command://{receipt.command_id}",
            tags=[
                "command_receipt",
                receipt.verb,
                receipt.capability,
                "success" if receipt.success else "failure",
            ],
            properties={
                "command_id": receipt.command_id,
                "verb": receipt.verb,
                "capability": receipt.capability,
                "target": receipt.target,
                "latency_ms": receipt.latency_ms,
                "success": receipt.success,
                "error": receipt.error,
            },
        )

        try:
            if hasattr(self._workspace, "commit_operations"):
                from hbllm.hcir.language.core.turn_context import (
                    TurnContext,
                    commit_language_operations,
                )

                raw_t = getattr(self._workspace, "tenant_id", None)
                eff_tenant = (
                    raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else "default"
                )
                eff_ctx = turn_context
                if eff_ctx is None and principal is not None:
                    eff_ctx = TurnContext(tenant_id=eff_tenant, principal=principal)
                commit_language_operations(
                    self._workspace,
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=evidence.id,
                            node_data=evidence.model_dump(),
                        )
                    ],
                    turn_context=eff_ctx,
                    author="command_dispatcher",
                    capability_name=f"command.receipt.{receipt.capability or 'dispatch'}",
                    tenant_id=eff_tenant,
                )
                return evidence.id
            logger.warning("CommandDispatcher: workspace lacks commit_operations; receipt skipped")
            return None
        except Exception as exc:
            logger.warning("CommandDispatcher: failed to commit receipt: %s", exc)
            return None


def dispatch_command_sync(
    frame: SemanticFrame,
    capability_resolver: CapabilityResolver,
    workspace: Any | None = None,
) -> CommandExecutionReceipt:
    """Synchronous convenience wrapper for single command dispatch."""
    dispatcher = CommandDispatcher(capability_resolver, workspace)
    loop = asyncio.get_event_loop()
    if loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, dispatcher.dispatch(frame))
            return future.result(timeout=30.0)
    return asyncio.run(dispatcher.dispatch(frame))
