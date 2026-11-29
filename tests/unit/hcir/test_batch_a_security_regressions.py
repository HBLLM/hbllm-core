"""Regression tests for the 2026-11-29 audit Batch-A security/kernel fixes."""

from __future__ import annotations

import pytest

from hbllm.hcir.graph import GoalNode, HCIREdge, HCIREdgeType
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import ScopeVerifier, create_default_pipeline
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOp,
    TransactionOperation,
)
from hbllm.hcir.types import SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState


def _system(registry: CommitAuthorityRegistry | None = None, tenant: str | None = None):
    """Untenanted (or tenant-bound) workspace with a fully verified pipeline."""
    ws = HCIRWorkspaceState(tenant_id=tenant)
    stages = create_default_pipeline(
        constitutional_verifier=ConstitutionalVerifier(authority_registry=registry)
    )
    if registry is not None:
        for stage in stages:
            if isinstance(stage, ScopeVerifier):
                stage.authority_registry = registry
    tm = TransactionManager(ws, verification_stages=stages)
    return ws, tm


def _node_op(node_id: str, *, tenant: str, security: SecurityLevel | None = None):
    data = GoalNode(id=node_id, description=f"goal {node_id}").model_dump()
    data["scope"] = {"tenant_id": tenant}
    if security is not None:
        data["scope"]["security_level"] = security.value
    return TransactionOperation(op=TransactionOp.ADD_NODE, node_id=node_id, node_data=data)


def _add_node(ws, tm, node_id: str, *, tenant: str, security=None, grant=None, tx_tenant=None):
    meta = {"commit_grant": grant.grant_id} if grant is not None else {}
    tx = HCIRTransaction(
        author="probe",
        tenant_id=tx_tenant,
        metadata=meta,
        operations=[_node_op(node_id, tenant=tenant, security=security)],
    )
    return tm.commit(tx)


# ── HC-2 probes: scope isolation ──────────────────────────────────────────────


class TestScopeIsolationProbes:
    def test_upsert_edge_cross_tenant_rejected(self) -> None:
        reg = CommitAuthorityRegistry()
        ws, tm = _system(registry=reg)
        assert _add_node(ws, tm, "n_a", tenant="tenant_a", tx_tenant="tenant_a").is_committed
        assert _add_node(ws, tm, "n_b", tenant="tenant_b", tx_tenant="tenant_b").is_committed
        edge = HCIREdge(id="e1", edge_type=HCIREdgeType.SUPPORTS, sources=["n_a"], targets=["n_b"])
        tx = HCIRTransaction(
            author="probe",
            tenant_id="tenant_a",
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_EDGE, edge_id="e1", edge_data=edge.model_dump()
                )
            ],
        )
        assert tm.commit(tx).is_rejected
        assert ws.get_edge("e1") is None

    def test_modify_rescope_rejected_without_grant(self) -> None:
        reg = CommitAuthorityRegistry()
        ws, tm = _system(registry=reg)
        assert _add_node(ws, tm, "n1", tenant="tenant_a", tx_tenant="tenant_a").is_committed
        tx = HCIRTransaction(
            author="probe",
            tenant_id="tenant_a",
            operations=[
                TransactionOperation(
                    op=TransactionOp.MODIFY_NODE,
                    node_id="n1",
                    changes={"scope": {"tenant_id": "tenant_b"}},
                )
            ],
        )
        assert tm.commit(tx).is_rejected
        assert ws.get_node("n1").scope.tenant_id == "tenant_a"

    def test_tenant_cannot_create_system_node(self) -> None:
        reg = CommitAuthorityRegistry()
        ws, tm = _system(registry=reg)
        res = _add_node(
            ws, tm, "sys1", tenant="tenant_a", security=SecurityLevel.SYSTEM, tx_tenant="tenant_a"
        )
        assert res.is_rejected
        assert ws.get_node("sys1") is None

    def test_tenant_cannot_modify_system_node(self) -> None:
        reg = CommitAuthorityRegistry()
        ws, tm = _system(registry=reg)
        grant = reg.issue("kernel", tiers=[], system_scope=True)
        res = _add_node(
            ws, tm, "sys1", tenant="default", security=SecurityLevel.SYSTEM, grant=grant
        )
        assert res.is_committed
        tx = HCIRTransaction(
            author="probe",
            tenant_id="tenant_a",
            operations=[
                TransactionOperation(
                    op=TransactionOp.MODIFY_NODE, node_id="sys1", changes={"description": "hijack"}
                )
            ],
        )
        assert tm.commit(tx).is_rejected
        assert ws.get_node("sys1").description != "hijack"

    def test_snapshot_failure_leaves_state_unchanged(self, monkeypatch) -> None:
        ws, tm = _system()
        assert _add_node(ws, tm, "ok1", tenant="default").is_committed

        def _boom(*args, **kwargs):
            raise RuntimeError("snapshot disk full")

        monkeypatch.setattr(ws, "create_snapshot", _boom)
        res = _add_node(ws, tm, "boom1", tenant="default")
        assert res.is_rejected
        assert ws.get_node("boom1") is None
        assert ws.get_node("ok1") is not None


# ── A1/A3: bytecode EXECUTE cannot reach fs./web./shell ───────────────────────


class TestBytecodeSyscallBoundary:
    @pytest.mark.parametrize(
        "cap",
        [
            "fs.read",
            "fs.write",
            "web.fetch",
            "web.search",
            "shell.exec",
            "code.python_ast",
            "git.status",
        ],
    )
    def test_high_level_capabilities_rejected(self, cap: str) -> None:
        assert SyscallAllowlist().classify(cap) == "rejected"

    @pytest.mark.parametrize(
        "cap", ["motor.interact", "math.fuzzy.and", "memory.store", "tool.sandboxed.x"]
    )
    def test_layer0_capabilities_allowed(self, cap: str) -> None:
        assert SyscallAllowlist().classify(cap) == "allowed"


# ── A2: tool sandbox root is server-configured only ───────────────────────────


class TestToolSandboxRoot:
    def test_root_dir_param_ignored(self, tmp_path) -> None:
        from hbllm.hcir.capabilities.tool_capabilities import ToolCapabilityExecutor

        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        (sandbox / "ok.txt").write_text("safe")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("top secret")

        import asyncio

        ex = ToolCapabilityExecutor(default_capability="fs.read", root_dir=str(sandbox))
        run = asyncio.run
        res = run(ex.execute({"capability": "fs.read", "path": "ok.txt", "root_dir": str(outside)}))
        assert res.get("ok") is True

        res = run(
            ex.execute({"capability": "fs.read", "path": "secret.txt", "root_dir": str(outside)})
        )
        assert res.get("ok") is not True

        res = run(ex.execute({"capability": "fs.read", "path": "../outside/secret.txt"}))
        assert res.get("ok") is not True


# ── A12: fail-closed rollback ─────────────────────────────────────────────────


class TestFailClosedRollback:
    def test_rollback_with_irreversible_op_leaves_state(self) -> None:
        ws, tm = _system()
        assert _add_node(ws, tm, "r1", tenant="default").is_committed
        version = ws.current_version
        assert _add_node(ws, tm, "r2", tenant="default").is_committed
        # Corrupt the undo log so exact before-images are unavailable.
        for tx in reversed(tm.committed_log):
            if tx.id in getattr(tm, "_undo_logs", {}):
                tm._undo_logs[tx.id] = []
                break
        ok = tm.rollback_to_version(version)
        assert not ok
        assert ws.get_node("r2") is not None


# ── A13: federation HMAC / replay / tamper ────────────────────────────────────


class TestFederationIntegrity:
    SECRET = "x" * 40

    def _export(self, ws_src):
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        ws, tm = _system()
        assert _add_node(ws, tm, "f1", tenant="default").is_committed
        tx = tm.committed_log[-1]
        proto = TransactionSyncProtocol(device_id="dev_src", secret_key=self.SECRET)
        return proto, proto.export_transaction(tx)

    def test_tampered_operation_payload_rejected(self) -> None:
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        proto, envelope = self._export(None)
        envelope.operations[0]["node_data"]["description"] = "tampered"
        ws_t, tm_t = _system()
        recv = TransactionSyncProtocol(device_id="dev_dst", secret_key=self.SECRET)
        assert recv.import_transaction(envelope, ws_t) is False
        assert ws_t.get_node("f1") is None

    def test_replayed_envelope_rejected(self) -> None:
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        proto, envelope = self._export(None)
        ws_t, tm_t = _system()
        recv = TransactionSyncProtocol(device_id="dev_dst", secret_key=self.SECRET)
        assert recv.import_transaction(envelope, ws_t) is True
        assert recv.import_transaction(envelope, ws_t) is False

    def test_missing_or_short_secret_rejected(self) -> None:
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        with pytest.raises(ValueError):
            TransactionSyncProtocol(secret_key=None)
        with pytest.raises(ValueError):
            TransactionSyncProtocol(secret_key="short")

    def test_stale_timestamp_rejected(self) -> None:
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        proto, envelope = self._export(None)
        envelope.timestamp -= 3600
        envelope.signature = envelope.compute_signature(self.SECRET)
        ws_t, _ = _system()
        recv = TransactionSyncProtocol(device_id="dev_dst", secret_key=self.SECRET)
        assert recv.import_transaction(envelope, ws_t) is False

    def test_tenant_bound_workspace_rejects_other_tenant(self) -> None:
        from hbllm.hcir.transaction_sync import TransactionSyncProtocol

        proto, envelope = self._export(None)
        envelope.tenant_id = "tenant_b"
        envelope.signature = envelope.compute_signature(self.SECRET)
        ws_t, _ = _system(tenant="tenant_a")
        recv = TransactionSyncProtocol(device_id="dev_dst", secret_key=self.SECRET)
        assert recv.import_transaction(envelope, ws_t) is False
