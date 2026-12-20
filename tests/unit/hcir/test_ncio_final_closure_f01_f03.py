"""Regression, atomicity, concurrency, isolation, and recovery tests for NCIO-F01..F03."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hbllm.hcir.stores.json_graph_store import JsonFileGraphStore
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.discovery import BaseCausalDiscoveryEngine
from hbllm.hcir.world.causal.predicates import (
    CausalEvidenceRecord,
    CausalHypothesis,
    CausalOutcomeType,
)


def _make_hyp(hyp_id: str = "h_f") -> CausalHypothesis:
    return CausalHypothesis(
        hypothesis_id=hyp_id,
        action="PUSH",
        variable="material",
        operator="==",
        value="steel",
        consequence="MOVES",
        confidence=0.5,
    )


def test_f01_rejected_commit_and_storage_exception_leave_state_unchanged() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_f01")
    eng = BaseCausalDiscoveryEngine(tenant_id="t_f01", world_id="w_f01")
    hyp = _make_hyp("h_reject")
    before = hyp.snapshot_state()
    probe = {
        "material": "steel",
        "did_move": True,
        "target_id": "obj_1",
        "intervention_id": "exp_1",
        "outcome_confidence": 0.9,
    }

    # 1. Rejected transaction commit must raise and mutate zero fields.
    with patch.object(
        ws,
        "commit_operations",
        return_value=SimpleNamespace(is_committed=False, status="denied"),
    ):
        with pytest.raises(RuntimeError, match="rejected"):
            eng.update_hypotheses_from_evidence([hyp], probe, workspace=ws)

    assert hyp.snapshot_state() == before
    assert eng._evidence_ledger == {}

    # 2. Storage exception during commit must propagate and mutate zero fields.
    with patch.object(ws, "commit_operations", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            eng.update_hypotheses_from_evidence([hyp], probe, workspace=ws)

    assert hyp.snapshot_state() == before
    assert eng._evidence_ledger == {}


def test_f01_and_f03_crash_restart_recovery_restores_replay_protection(tmp_path: Path) -> None:
    ws_a = HCIRWorkspaceState(tenant_id="t_rec")
    eng_a = BaseCausalDiscoveryEngine(tenant_id="t_rec", world_id="w_rec")
    hyp_a = _make_hyp("h_rec")
    probe = {
        "material": "steel",
        "did_move": True,
        "target_id": "obj_1",
        "intervention_id": "exp_rec_1",
        "outcome_confidence": 0.9,
    }
    events_a = eng_a.update_hypotheses_from_evidence(
        [hyp_a], probe, session_id="s1", workspace=ws_a
    )
    assert len(events_a) == 1
    assert hyp_a.interventions_tested == 1
    conf_after_commit = hyp_a.confidence

    # Persist graph state across simulated process restart.
    snap_path = tmp_path / "causal_recovery.json"
    store = JsonFileGraphStore(snap_path)
    store.save_graph(ws_a.graph)
    reloaded_graph = store.load_graph()

    ws_b = HCIRWorkspaceState(graph=reloaded_graph, tenant_id="t_rec")
    eng_b = BaseCausalDiscoveryEngine(tenant_id="t_rec", world_id="w_rec")
    hyp_b = _make_hyp("h_rec")
    restored = eng_b.restore_from_workspace(ws_b, hypotheses=[hyp_b])
    assert restored == 1
    assert hyp_b.interventions_tested == 1
    assert hyp_b.confidence == pytest.approx(conf_after_commit)

    # Replaying exact experiment after restart is strictly idempotent.
    replay_events = eng_b.update_hypotheses_from_evidence(
        [hyp_b], probe, session_id="s2", workspace=ws_b
    )
    assert replay_events == []
    assert hyp_b.interventions_tested == 1
    assert hyp_b.confidence == pytest.approx(conf_after_commit)


def test_f02_authoritative_scope_namespacing_and_conflict_rejection() -> None:
    ws_a = HCIRWorkspaceState(tenant_id="tenant_a")
    ws_b = HCIRWorkspaceState(tenant_id="tenant_b")
    eng_a = BaseCausalDiscoveryEngine(tenant_id="tenant_a", world_id="world_1", principal_id="p_a")
    eng_b = BaseCausalDiscoveryEngine(tenant_id="tenant_b", world_id="world_1", principal_id="p_b")
    hyp_a = _make_hyp("h_iso")
    hyp_b = _make_hyp("h_iso")

    # Spoofed tenant_id inside probe_result must raise.
    with pytest.raises(ValueError, match="scope mismatch"):
        eng_a.update_hypotheses_from_evidence(
            [hyp_a],
            {"material": "steel", "did_move": True, "tenant_id": "tenant_b"},
            workspace=ws_a,
        )

    # Spoofed world_id and principal_id must raise.
    with pytest.raises(ValueError, match="scope mismatch"):
        eng_a.update_hypotheses_from_evidence(
            [hyp_a],
            {"material": "steel", "did_move": True, "world_id": "world_2"},
            workspace=ws_a,
        )
    with pytest.raises(ValueError, match="scope mismatch"):
        eng_a.update_hypotheses_from_evidence(
            [hyp_a],
            {"material": "steel", "did_move": True, "principal_id": "attacker"},
            workspace=ws_a,
        )

    # Caller tenant_id disagreeing with authoritative workspace.tenant_id must raise.
    with pytest.raises(ValueError, match="scope mismatch"):
        eng_a.update_hypotheses_from_evidence(
            [hyp_a],
            {"material": "steel", "did_move": True},
            tenant_id="tenant_b",
            workspace=ws_a,
        )

    # Identical evidence_id across tenants produces distinct namespaced storage node IDs.
    shared_probe = {
        "material": "steel",
        "did_move": True,
        "evidence_id": "ev_shared_99",
        "target_id": "t1",
        "intervention_id": "int_1",
    }
    eng_a.update_hypotheses_from_evidence([hyp_a], shared_probe, workspace=ws_a)
    eng_b.update_hypotheses_from_evidence([hyp_b], shared_probe, workspace=ws_b)
    rec_a = CausalEvidenceRecord.from_probe(
        shared_probe,
        outcome_type=CausalOutcomeType.OBSERVED_EFFECT,
        tenant_id="tenant_a",
        world_id="world_1",
        principal_id="p_a",
    )
    rec_b = CausalEvidenceRecord.from_probe(
        shared_probe,
        outcome_type=CausalOutcomeType.OBSERVED_EFFECT,
        tenant_id="tenant_b",
        world_id="world_1",
        principal_id="p_b",
    )
    assert rec_a.storage_node_id() != rec_b.storage_node_id()

    # Conflicting payload reusing same evidence_id under same authoritative scope must raise.
    conflicting = dict(shared_probe, did_move=False)
    with pytest.raises(ValueError, match="Conflicting causal evidence"):
        eng_a.update_hypotheses_from_evidence([hyp_a], conflicting, workspace=ws_a)

    # Even a fresh engine pointing at ws_a must detect the persisted payload conflict.
    fresh_eng = BaseCausalDiscoveryEngine(
        tenant_id="tenant_a", world_id="world_1", principal_id="p_a"
    )
    with pytest.raises(ValueError, match="Conflicting persisted causal evidence"):
        fresh_eng.update_hypotheses_from_evidence([_make_hyp("h_iso")], conflicting, workspace=ws_a)


def test_f03_strict_typed_outcomes_reject_coercion_and_contradictions() -> None:
    eng = BaseCausalDiscoveryEngine(tenant_id="t_f03", world_id="w_f03")
    hyp = _make_hyp("h_types")

    for bad_did_move in ("true", "false", 1, 0, [], {}):
        with pytest.raises(ValueError, match="strictly bool"):
            eng.update_hypotheses_from_evidence(
                [hyp], {"material": "steel", "did_move": bad_did_move}
            )

    with pytest.raises(ValueError, match="Invalid CausalOutcomeType"):
        eng.update_hypotheses_from_evidence([hyp], {"material": "steel", "outcome_type": "maybe"})

    for contradictory in (
        {"material": "steel", "outcome_type": "observed_effect", "did_move": False},
        {"material": "steel", "outcome_type": "no_effect", "did_move": True},
        {"material": "steel", "outcome_type": "ambiguous", "did_move": True},
        {"material": "steel", "outcome_type": "unobserved", "did_move": False},
        {"material": "steel", "outcome_type": "counterexample"},
    ):
        with pytest.raises(ValueError, match="Contradictory|requires explicit"):
            eng.update_hypotheses_from_evidence([hyp], contradictory)

    # Missing/ambiguous/unobserved outcomes never count as negative evidence.
    assert eng.update_hypotheses_from_evidence([hyp], {"material": "steel"}) == []
    assert (
        eng.update_hypotheses_from_evidence(
            [hyp], {"material": "steel", "outcome_type": CausalOutcomeType.AMBIGUOUS}
        )
        == []
    )
    assert hyp.interventions_tested == 0
    assert hyp.confidence == 0.5
    assert hyp.falsified is False


def test_f03_independent_experiments_same_target_and_concurrent_idempotency() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_conc")
    eng = BaseCausalDiscoveryEngine(tenant_id="t_conc", world_id="w_conc")
    hyp = _make_hyp("h_exp")

    # Two independent experiments on the exact same target_id MUST both apply.
    e1 = eng.update_hypotheses_from_evidence(
        [hyp],
        {
            "material": "steel",
            "did_move": True,
            "target_id": "same_rod",
            "intervention_id": "exp_alpha",
            "outcome_confidence": 0.8,
        },
        workspace=ws,
    )
    e2 = eng.update_hypotheses_from_evidence(
        [hyp],
        {
            "material": "steel",
            "did_move": True,
            "target_id": "same_rod",
            "intervention_id": "exp_beta",
            "outcome_confidence": 0.8,
        },
        workspace=ws,
    )
    assert len(e1) == 1 and len(e2) == 1
    assert hyp.interventions_tested == 2

    # Concurrent identical submissions apply strictly ONCE.
    dup_probe = {
        "material": "steel",
        "did_move": True,
        "target_id": "same_rod",
        "intervention_id": "exp_concurrent",
        "outcome_confidence": 0.9,
    }
    errors: list[Exception] = []
    barrier = threading.Barrier(6)

    def _submit(idx: int) -> None:
        try:
            barrier.wait()
            eng.update_hypotheses_from_evidence(
                [hyp], dup_probe, session_id=f"thr_{idx}", workspace=ws
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_submit, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert hyp.interventions_tested == 3
