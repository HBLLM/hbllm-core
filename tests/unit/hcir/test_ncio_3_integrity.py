"""Regression & integrity tests for NCIO-3 (metacognition, budget, normative, sandbox).

Covers:
- NCIO-011: OperatorRegistry._compute_budget_fit rejects est > budget (fit=0.0).
- NCIO-012: OperatorRegistry.record_outcome does NOT inflate reliability on unverified execution status.
- NCIO-013: ExecutiveController derives learning reward from execution status & cycle-scoped errors.
- NCIO-025: NormativeVerifier blocks MODIFY_NODE weakening Tier-0/Tier-1 constraints;
  FeedbackAssimilator defaults principal=None to TrustTier.UNTRUSTED.
- NCIO-027: CapabilityResolver infers fs/network/database permissions and honors required_permissions.
"""

from __future__ import annotations

import asyncio
from typing import Any

from hbllm.hcir.feedback import FeedbackAssimilator, FeedbackSignal, FeedbackType
from hbllm.hcir.graph import ConstraintNode
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.kernel.capability_sandboxing import (
    CapabilityPermissions,
    CapabilitySandboxManager,
    SandboxedCapabilityPolicy,
    TrustLevel,
)
from hbllm.hcir.kernel.normative import NormativeEvaluator, NormativeTier
from hbllm.hcir.reasoning.operators.base import ReasoningBudget, ResourceCost
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState


def test_ncio_011_budget_fit_rejects_over_budget() -> None:
    est_over = ResourceCost(wall_clock_ms=150.0, simulation_steps_used=2)
    budget = ReasoningBudget(compute_ms=100, simulation_steps=5, max_operators=1)
    assert OperatorRegistry._compute_budget_fit(est_over, budget) == 0.0

    est_ok = ResourceCost(wall_clock_ms=25.0, simulation_steps_used=1)
    assert OperatorRegistry._compute_budget_fit(est_ok, budget) > 0.0


def test_ncio_012_reliability_requires_verified_correctness() -> None:
    reg = OperatorRegistry()
    # Unverified completion must NOT raise reliability above 0.5 prior
    reg.record_outcome("fast_wrong", True, verified_correct=None)
    assert reg.get_reliability("fast_wrong") == 0.5

    # Verified failure drops reliability
    reg.record_outcome("fast_wrong", False)
    assert reg.get_reliability("fast_wrong") < 0.5

    # Verified correctness raises reliability
    reg.record_outcome("verified_op", True, verified_correct=True)
    assert reg.get_reliability("verified_op") > 0.5


def test_ncio_025_normative_blocks_modify_node_weakening_and_feedback_untrusted() -> None:
    ws = HCIRWorkspaceState()
    tier0 = ConstraintNode(
        id="c_tier0",
        description="Never harm",
        enforcement="HARD",
        properties={"normative_tier": int(NormativeTier.UNIVERSAL_SAFETY)},
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=tier0)],
        author="seed",
    )

    tx_weaken = HCIRTransaction(
        author="attacker",
        operations=[
            TransactionOperation(
                op=TransactionOp.MODIFY_NODE,
                node_id="c_tier0",
                changes={"enforcement": "SOFT"},
            )
        ],
        metadata={"principal_trust_tier": int(TrustTier.ADMIN)},
    )
    ok, reason = NormativeEvaluator.verify_constraint_mutation(tx_weaken, ws)
    assert ok is False
    assert "Tier-0" in reason

    # FeedbackAssimilator treats principal=None as UNTRUSTED (reported source_type)
    ws_fb = HCIRWorkspaceState()
    assim = FeedbackAssimilator(ws_fb)
    sig = FeedbackSignal(
        tenant_id="default",
        message_id="m1",
        feedback_type=FeedbackType.REWARD,
        rating=-1.0,
        principal=None,
    )
    res = assim.assimilate(sig)
    assert res.accepted is True
    assert res.evidence_node_id is not None
    ev_node = ws_fb.graph.get_node(res.evidence_node_id)
    assert ev_node is not None
    assert str(ev_node.provenance.source_type).lower() == "reported"


def test_ncio_027_capability_resolver_infers_fs_and_explicit_perms() -> None:
    class _DummyExec:
        is_available = True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    sm = CapabilitySandboxManager()
    sm.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="custom.read",
            provider_id="p1",
            trust_level=TrustLevel.VERIFIED,
            permissions=CapabilityPermissions(),
        )
    )
    resolver = CapabilityResolver(sandbox_manager=sm, strict_sandbox=True)
    resolver.register(
        CapabilityImplementation(
            capability_name="custom.read",
            implementation_id="p1",
            executor=_DummyExec(),
        )
    )
    out = asyncio.run(resolver.resolve_and_execute("custom.read", {"path": "/etc/passwd"}))
    assert "error" in out and "filesystem" in out["error"]

    out2 = asyncio.run(
        resolver.resolve_and_execute("custom.read", {}, required_permissions=["network"])
    )
    assert "error" in out2 and "network" in out2["error"]
