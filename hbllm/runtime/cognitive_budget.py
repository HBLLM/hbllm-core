"""Cognitive Budget Engine — epistemic-driven provider selection.

The budget engine is a **cognitive resource allocation engine**, not
merely an LLM escalation engine.  It asks:

    1. What evidence is required for this task?
    2. Does HCIR already contain sufficient evidence?
       → Yes: reason locally
       → No: Can perception obtain it cheaply?
          → Yes: invoke perception provider
          → No: VLM / external cognition

And produces a ``CognitiveDispatchPlan`` — a multi-step sequence
with fallbacks and stopping conditions, not just a provider target.

Core principles:
    - Don't spend cognition to solve a perception problem.
    - Don't spend perception to solve a cognition problem.
    - The cloud LLM is one possible cognitive provider, not the "backup brain."
    - The cheapest cognition that produces a sufficiently reliable answer
      within the available time, energy, hardware, and epistemic risk budget.

Architecture::

    Task Intent → CognitiveBudgetEngine → CognitiveDispatchPlan
                        │
                        ├── queries HCIR epistemic state
                        ├── queries ProviderRegistry capabilities
                        └── evaluates cost/quality/latency tradeoffs
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from hbllm.hcir.graph import CognitiveGraph
    from hbllm.runtime.providers.registry import ProviderRegistry

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Dispatch Plan Types
# ═══════════════════════════════════════════════════════════════════════════


class DispatchStep(BaseModel):
    """One step in a cognitive dispatch plan.

    Attributes:
        provider_id: Which provider to invoke.
        operation: What operation to perform
            (``"query_visual_state"``, ``"reason"``, ``"speak"``).
        input_evidence_refs: Evidence node IDs to pass as input.
        expected_output: What kind of output to expect.
        timeout_ms: Maximum time for this step.
    """

    provider_id: str
    operation: str
    input_evidence_refs: list[str] = Field(default_factory=list)
    expected_output: str = ""
    timeout_ms: int = 3000


class CognitiveDispatchPlan(BaseModel):
    """Multi-step dispatch plan with fallbacks and stopping conditions.

    Not just "call this provider" — it's a full execution plan::

        Plan:
            1. query visual state
            2. correlate temporal observations
            3. evaluate belief
            4. if insufficient → VLM
            5. if still uncertain → external cognition

    Attributes:
        steps: Ordered list of dispatch steps.
        evidence_requirements: What evidence is needed.
        fallback_sequence: Provider IDs to try on failure.
        budget_tokens: Total token budget across all steps.
        budget_latency_ms: Total latency budget.
        stopping_condition: When to stop executing steps
            (``"sufficient_confidence"``, ``"timeout"``,
            ``"evidence_gathered"``).
        rationale: Human-readable explanation of why this plan
            was chosen.
    """

    steps: list[DispatchStep] = Field(default_factory=list)
    evidence_requirements: list[str] = Field(default_factory=list)
    fallback_sequence: list[str] = Field(default_factory=list)
    budget_tokens: int = 0
    budget_latency_ms: int = 0
    stopping_condition: str = "sufficient_confidence"
    rationale: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# Budget Engine
# ═══════════════════════════════════════════════════════════════════════════


class CognitiveBudgetEngine:
    """Epistemic-driven provider selection and dispatch planning.

    Reads HCIR epistemic state but controls runtime dispatch.
    Lives in ``hbllm/runtime/`` because it's a runtime concern,
    even though it deeply depends on epistemic state.

    Decision flow::

        Task: "Is the person entering the room?"

        1. What evidence is required?
           → person_detection, door_state, temporal_motion

        2. Does HCIR already have recent visual evidence?
           → Check PerceptualEvidenceNode nodes by modality/recency

        3. Is existing evidence sufficient?
           → YES: plan local reasoning step only
           → NO: plan perception step + reasoning step

        4. Can perception obtain it cheaply?
           → YES: use local YOLO/Whisper
           → NO: use VLM or external cognition

        5. Build fallback chain:
           → If local reasoning insufficient → VLM
           → If VLM insufficient → cloud LLM

    Usage::

        engine = CognitiveBudgetEngine()
        plan = engine.plan(
            task_intent="evaluate whether person is entering room",
            hcir_state=cognitive_graph,
            registry=provider_registry,
            latency_budget_ms=2000,
        )

        for step in plan.steps:
            provider = registry.get_provider(step.provider_id)
            result = await provider.observe(...)  # or .reason(...)
    """

    def __init__(
        self,
        *,
        default_latency_budget_ms: int = 3000,
        default_token_budget: int = 4096,
        confidence_threshold: float = 0.7,
        evidence_recency_s: float = 30.0,
    ) -> None:
        self._default_latency_budget_ms = default_latency_budget_ms
        self._default_token_budget = default_token_budget
        self._confidence_threshold = confidence_threshold
        self._evidence_recency_s = evidence_recency_s

    def plan(
        self,
        task_intent: str,
        hcir_state: CognitiveGraph,
        registry: ProviderRegistry,
        latency_budget_ms: int | None = None,
        *,
        local_only: bool = False,
    ) -> CognitiveDispatchPlan:
        """Create a locality-aware, aggregate-budget-bounded cognitive dispatch plan."""
        raw_budget = (
            self._default_latency_budget_ms if latency_budget_ms is None else latency_budget_ms
        )
        if (
            isinstance(raw_budget, bool)
            or not isinstance(raw_budget, (int, float))
            or not math.isfinite(float(raw_budget))
            or int(raw_budget) <= 0
        ):
            return CognitiveDispatchPlan(
                steps=[],
                evidence_requirements=[],
                fallback_sequence=[],
                budget_tokens=0,
                budget_latency_ms=0,
                stopping_condition="timeout",
                rationale="Abstained: zero, negative, or non-finite latency budget",
            )

        total_budget_ms = int(raw_budget)
        remaining_budget_ms = total_budget_ms
        now = time.time()

        # Inspect HCIR state for fresh observations/evidence within recency window
        fresh_refs: list[str] = []
        for node in hcir_state.all_nodes():
            nt = str(getattr(node, "node_type", ""))
            if "observation" in nt or nt == "evidence":
                created_at = getattr(getattr(node, "provenance", None), "created_at", None)
                ts_val = (
                    float(created_at)
                    if isinstance(created_at, (int, float)) and not isinstance(created_at, bool)
                    else now
                )
                if (now - ts_val) <= self._evidence_recency_s:
                    fresh_refs.append(str(node.id))

        steps: list[DispatchStep] = []
        evidence_requirements: list[str] = []
        fallbacks: list[str] = []
        rationale_parts: list[str] = []

        # Decide whether fresh evidence already covers perceptual context for task_intent
        if not fresh_refs:
            evidence_requirements.append(f"fresh_perceptual_evidence:{task_intent[:64]}")
            perception_entries = registry.find_entries_by_type("perception")
            if local_only:
                perception_entries = [e for e in perception_entries if not e[2].requires_network]
            for pid, _pprov, pcap in perception_entries[:2]:
                if remaining_budget_ms <= 0:
                    break
                alloc = min(remaining_budget_ms, max(1, total_budget_ms // 4), 1000)
                if alloc <= 0:
                    break
                remaining_budget_ms -= alloc
                steps.append(
                    DispatchStep(
                        provider_id=pid,
                        operation=pcap.capabilities[0] if pcap.capabilities else "observe",
                        input_evidence_refs=[],
                        expected_output="perceptual_evidence",
                        timeout_ms=alloc,
                    )
                )
                rationale_parts.append(
                    f"{'Local' if not pcap.requires_network else 'Remote'} perception via {pid}"
                )

        # Select primary cognition step honoring local_only & shared remaining budget
        cognition_entries = registry.find_entries_by_capability("text_reasoning")
        if not cognition_entries:
            cognition_entries = registry.find_entries_by_capability("symbolic_reasoning")
        if local_only:
            cognition_entries = [e for e in cognition_entries if not e[2].requires_network]

        # Prefer local providers first whenever available, only classifying network providers as Remote/Cloud
        cognition_entries.sort(key=lambda e: (1 if e[2].requires_network else 0, e[0]))

        primary_pid: str | None = None
        if cognition_entries and remaining_budget_ms > 0:
            pid, _prov, primary_cap = cognition_entries[0]
            primary_pid = pid
            op_name = (
                "text_reasoning"
                if "text_reasoning" in primary_cap.capabilities
                else (primary_cap.capabilities[0] if primary_cap.capabilities else "reason")
            )
            alloc = min(remaining_budget_ms, 2000)
            remaining_budget_ms -= alloc
            steps.append(
                DispatchStep(
                    provider_id=pid,
                    operation=op_name,
                    input_evidence_refs=list(fresh_refs),
                    expected_output="conclusion",
                    timeout_ms=alloc,
                )
            )
            locality_label = "Remote/network" if primary_cap.requires_network else "Local"
            rationale_parts.append(f"{locality_label} reasoning via {pid}")

        # Build fallback sequence (never duplicate primary; exclude network providers under local_only)
        vlm_entries = registry.find_entries_by_capability("visual_question_answering")
        for pid, _prov, vcap in vlm_entries:
            if local_only and vcap.requires_network:
                continue
            if pid != primary_pid and pid not in fallbacks:
                fallbacks.append(pid)

        for pid, _prov, ccap in cognition_entries[1:]:
            if local_only and ccap.requires_network:
                continue
            if pid != primary_pid and pid not in fallbacks:
                fallbacks.append(pid)

        return CognitiveDispatchPlan(
            steps=steps,
            evidence_requirements=evidence_requirements,
            fallback_sequence=fallbacks,
            budget_tokens=self._default_token_budget,
            budget_latency_ms=total_budget_ms,
            stopping_condition="sufficient_confidence",
            rationale=" → ".join(rationale_parts)
            if rationale_parts
            else "No eligible providers available within locality/latency policy",
        )
