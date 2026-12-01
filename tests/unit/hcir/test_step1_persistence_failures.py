"""Step-1 durable-commit fixes: regression tests for the silent-write bug.

Before the fix, a persistent-tier commit failure (e.g. cross-thread SQLite
use) was swallowed at debug level — the turn returned ``"Understood."`` with
``is_success=True`` while the belief was never durably stored.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from hbllm.hcir.kernel.contracts import HCIRPersistenceError
from hbllm.hcir.language.core.semantic_frame import LanguageErrorType


def _persist_turn_mock() -> Any:
    """A minimal process_dialogue stand-in returning a persistence-failed turn."""
    from hbllm.hcir.language.core.semantic_frame import FrameType, SemanticFrame
    from hbllm.hcir.language.runtime import LanguageTurnResult

    return LanguageTurnResult(
        raw_input="A robin is not a mammal.",
        language="en",
        semantic_frame=SemanticFrame(frame_type=FrameType.ASSERTION),
        is_success=False,
        error_type=LanguageErrorType.PERSISTENCE_FAILED,
        error_detail="simulated durable-commit failure",
        response_text="I could not store that in memory right now.",
    )


class TestPersistenceErrorType:
    def test_language_error_type_exists(self) -> None:
        assert LanguageErrorType.PERSISTENCE_FAILED == "persistence_failed"

    def test_hcir_persistence_error_fields(self) -> None:
        err = HCIRPersistenceError("tx_1", "sqlite thread violation")
        assert err.tx_id == "tx_1"
        assert "sqlite thread violation" in str(err)


class TestTryPureHcirChatPersistence503:
    @pytest.mark.asyncio
    async def test_persistence_failed_gives_503_not_fallback(self) -> None:
        from fastapi import HTTPException

        from hbllm.serving import api

        class _Reg:
            hcir_fallback_count = 0

            async def process_dialogue(self, *a: Any, **k: Any) -> Any:
                return _persist_turn_mock()

            def record_fallback(self) -> int:
                return 1

        prev = api._state.get("cognitive_registry")
        api._state["cognitive_registry"] = _Reg()
        api._state.pop("cognitive_system", None)
        try:
            with pytest.raises(HTTPException) as ei:
                await api._try_pure_hcir_chat("acme", "A robin is not a mammal.")
            assert ei.value.status_code == 503
            assert ei.value.detail == "persistence_unavailable"
        finally:
            if prev is not None:
                api._state["cognitive_registry"] = prev
            else:
                api._state.pop("cognitive_registry", None)


class TestGatewayCommitChecks:
    def _mk_gateway(self) -> Any:
        from hbllm.hcir.graph import CognitiveGraph
        from hbllm.hcir.language.core.gateway import HCIRGateway
        from hbllm.hcir.workspace import HCIRWorkspaceState

        ws = HCIRWorkspaceState(graph=CognitiveGraph())
        return HCIRGateway(ws.graph, workspace=ws)

    def test_check_commit_persistent_rejection_raises(self) -> None:
        gw = self._mk_gateway()
        tx = MagicMock()
        tx.is_committed = False
        tx.rejection_reason = "simulated rejection"
        tx.id = "tx_x"
        with pytest.raises(HCIRPersistenceError):
            gw._check_commit(tx, persistent=True)

    def test_check_commit_working_rejection_logs_not_raises(self) -> None:
        gw = self._mk_gateway()
        tx = MagicMock()
        tx.is_committed = False
        tx.rejection_reason = "verification only"
        tx.id = "tx_y"
        # must not raise — just log
        gw._check_commit(tx, persistent=False)

    def test_check_commit_committed_ok(self) -> None:
        gw = self._mk_gateway()
        tx = MagicMock()
        tx.is_committed = True
        gw._check_commit(tx, persistent=True)
        gw._check_commit(tx, persistent=False)

    def test_persistent_commit_wraps_exception(self) -> None:
        gw = self._mk_gateway()
        p_ws = MagicMock()
        p_ws.commit_operations.side_effect = RuntimeError("boom")
        with pytest.raises(HCIRPersistenceError):
            gw._persistent_commit(p_ws, [MagicMock()], grant=None)

    def test_persistent_commit_rejected_raises(self) -> None:
        gw = self._mk_gateway()
        p_ws = MagicMock()
        tx = MagicMock()
        tx.is_committed = False
        tx.rejection_reason = "rejected by verifier"
        tx.id = "tx_z"
        p_ws.commit_operations.return_value = tx
        with pytest.raises(HCIRPersistenceError):
            gw._persistent_commit(p_ws, [MagicMock()], grant=None)


class TestDialoguePersistencePropagation:
    def test_process_assertion_raises_hcir_persistence_error(self) -> None:
        """When the persistent-tier proposition commit fails, process_assertion
        must raise HCIRPersistenceError — the runtime maps it to
        PERSISTENCE_FAILED instead of replying 'Understood.'."""
        from hbllm.hcir.graph import CognitiveGraph
        from hbllm.hcir.language.core.gateway import HCIRGateway
        from hbllm.hcir.language.core.semantic_frame import (
            EntityReference,
            FrameType,
            GroundedSemanticFrame,
            LanguageMetadata,
            SemanticFrame,
            ThematicRole,
        )
        from hbllm.hcir.workspace import HCIRWorkspaceState

        ws = HCIRWorkspaceState(graph=CognitiveGraph())
        gw = HCIRGateway(ws.graph, workspace=ws)

        # Force the persistent-tier commit to fail.
        failing_p_ws = MagicMock()
        failing_p_ws.commit_operations.side_effect = RuntimeError("simulated durable-store failure")
        tiered = MagicMock()
        tiered.persistent = failing_p_ws
        tiered.system_grant = None
        gw._tiered_workspace = tiered

        frame = SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate="is_a",
            metadata=LanguageMetadata(language="en", raw_text="A robin is a bird."),
        )
        frame.arguments[ThematicRole.THEME] = EntityReference(concept_name="robin")
        frame.arguments[ThematicRole.PATIENT] = EntityReference(concept_name="bird")
        grounded = GroundedSemanticFrame(frame=frame, grounding_success=True)

        with pytest.raises(HCIRPersistenceError):
            gw.process_assertion(grounded)

    def test_runtime_turn_maps_to_persistence_failed(self) -> None:
        """Full runtime path: HCIRPersistenceError → PERSISTENCE_FAILED turn,
        never 'Understood.'."""
        from hbllm.hcir.graph import CognitiveGraph
        from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
        from hbllm.hcir.workspace import HCIRWorkspaceState

        ws = HCIRWorkspaceState(graph=CognitiveGraph())
        rt = MultilingualLanguageRuntime(ws.graph, workspace=ws, ontology_store=None)

        # Force gateway persistent commit to fail.
        gw = rt._gateway
        failing_p_ws = MagicMock()
        failing_p_ws.commit_operations.side_effect = RuntimeError("disk gone")
        tiered = MagicMock()
        tiered.persistent = failing_p_ws
        tiered.system_grant = None
        gw._tiered_workspace = tiered

        res = rt.process_utterance("A robin is a bird.", language="en")
        assert res.is_success is False
        assert res.error_type == LanguageErrorType.PERSISTENCE_FAILED
        assert res.response_text != "Understood."
