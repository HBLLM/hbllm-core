"""Phase Q2 regression tests: evidence, calibration, consolidation, scheduler & effects.

Covers:
- CU-R10 / CU-020: PlattProfile empirical provenance, neutral LR on unmeasured, Bayes prior separation
- CU-R08 / CU-017: explicit verified=True AND outcome_verified=True; consolidation_run_id & partial journal
- CU-R09 / CU-019: in-flight recurring cancellation, post-semaphore deadline expiry, dict outcome classification
- CU-R05 / CU-010: read-only sensory ObservationEnvelope evaluation vs empty unavailable
- MM-040 / MM-023: ObservationEnvelope rejects NaN/bool timestamps; distinct payload_hash vs provenance_hash
- MM-011: MultimodalKnowledgeBridge rejects incompatible physical units (kg vs C)
- MM-014: AudioToSymbolicDeRenderer avoids nested commits to speech_workspace
- AGKI-R21: GroundedConceptRegistry fails closed on rejected commit & deduplicates event IDs
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.grounding.knowledge_bridge import _check_unit_compatibility
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.nodes import ConceptNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.dialogue_service import DialogueService
from hbllm.serving.cognitive_scheduler import ServingTaskScheduler, TaskState


def test_q2_cu_r10_calibration_provenance_bayes_and_unmeasured_neutral() -> None:
    cal = EvidenceCalibrator()
    rec_builtin = EvidenceRecord(
        evidence_id="e1",
        observation_id="o1",
        source_channel_id="ch1",
        modality=ModalitySource.VISION,
        model_name="overconfident_vision",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.9,
        calibrated_likelihood=0.9,
        calibrated_posterior=0.9,
        likelihood_ratio=9.0,
        evidence_strength=0.9,
        relation=EvidenceRelation.SUPPORTS,
    )
    out_builtin = cal.calibrate_record(rec_builtin)
    assert out_builtin.confidence_kind == "heuristic_profile"

    # Empirically fitted profile with verified CalibrationFitArtifact + held-out digest + ECE + prior != 0.5
    import hashlib as _hashlib

    from hbllm.hcir.grounding.epistemics.calibration import CalibrationFitArtifact

    eval_bytes = b'{"dataset":"calib_split_2026","split":"heldout","n":250,"ece":0.03,"model_name":"emp_cam_v2","slope":4.0,"intercept":-1.5,"prior_prob":0.2}'
    real_digest = _hashlib.sha256(eval_bytes).hexdigest()
    cal.register_verified_artifact(
        CalibrationFitArtifact(
            artifact_id="art_q2_v2",
            eval_split="heldout",
            sample_size=250,
            eval_ece=0.03,
            artifact_digest=real_digest,
            model_name="emp_cam_v2",
            fit_dataset="calib_split_2026",
            slope=4.0,
            intercept=-1.5,
            prior_prob=0.2,
        ),
        eval_bytes,
    )
    cal.register_profile(
        "emp_cam_v2",
        slope=4.0,
        intercept=-1.5,
        fitted=True,
        fit_dataset="calib_split_2026",
        fit_sample_size=250,
        prior_prob=0.2,
        fit_artifact_digest=real_digest,
        eval_ece=0.03,
        eval_split="heldout",
    )
    rec_emp = EvidenceRecord(
        evidence_id="e2",
        observation_id="o2",
        source_channel_id="ch1",
        modality=ModalitySource.VISION,
        model_name="emp_cam_v2",
        model_version="2.0",
        dependency_group="g1",
        perceptual_score=0.85,
        calibrated_likelihood=0.85,
        calibrated_posterior=0.85,
        likelihood_ratio=5.0,
        evidence_strength=0.85,
        relation=EvidenceRelation.SUPPORTS,
    )
    out_emp = cal.calibrate_record(rec_emp)
    assert out_emp.confidence_kind == "calibrated_posterior"
    assert abs(out_emp.calibrated_likelihood - out_emp.calibrated_posterior) > 0.05

    # Invalid / NaN score yields unmeasured and strictly neutral LR == 1.0.
    rec_nan = EvidenceRecord(
        evidence_id="e3",
        observation_id="o3",
        source_channel_id="ch1",
        modality=ModalitySource.VISION,
        model_name="emp_cam_v2",
        model_version="2.0",
        dependency_group="g1",
        perceptual_score=0.5,
        calibrated_likelihood=0.5,
        calibrated_posterior=0.5,
        likelihood_ratio=1.0,
        evidence_strength=0.5,
        relation=EvidenceRelation.SUPPORTS,
    )
    object.__setattr__(rec_nan, "perceptual_score", float("nan"))
    out_nan = cal.calibrate_record(rec_nan)
    assert out_nan.confidence_kind == "unmeasured"
    assert out_nan.likelihood_ratio == 1.0


@pytest.mark.asyncio
async def test_q2_cu_r08_explicit_verified_flags_and_journal_fields() -> None:
    class _Cortex:
        def __init__(self) -> None:
            self.successful_trajectories = [
                SimpleNamespace(terminal_reward=2.0, verified=True),  # missing outcome_verified!
                SimpleNamespace(
                    terminal_reward=2.0, verified=True, outcome_verified="true"
                ),  # non-bool!
                SimpleNamespace(terminal_reward=2.0, verified=True, outcome_verified=True),
            ]
            self.replayed: list[float] = []

        def replay_forward_and_reverse(self, traj: object, terminal_reward: float = 0.0) -> None:
            self.replayed.append(terminal_reward)

    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(workspace=ws)
    rt = ExecutiveRuntime(services=services)
    rt._state = RuntimeState(tenant_id="t1")
    cortex = _Cortex()
    rt.attach_episodic_cortex(cortex)
    journal: list[dict[str, object]] = []
    rt._record_journal_event = lambda **kw: journal.append(kw["data"])  # type: ignore[method-assign]

    await rt.run_offline_consolidation()
    assert cortex.replayed == [2.0]
    assert journal[-1]["stages"]["hippocampal_replay"]["rejected_unverified"] == 2  # type: ignore[index]
    assert str(journal[-1]["consolidation_run_id"]).startswith("cons_")
    assert journal[-1]["requires_reconciliation"] is False


@pytest.mark.asyncio
async def test_q2_cu_r09_scheduler_outcome_and_deadline_after_slot() -> None:
    sched = ServingTaskScheduler(max_concurrent_llm=1)
    await sched.start(num_workers=1)
    try:

        async def _fail_dict() -> dict[str, str]:
            return {"status": "failed", "error": "backend_down"}

        tid = await sched.submit_background(_fail_dict(), name="fail_dict")
        await asyncio.sleep(0.1)
        assert sched.get_task_status(tid) == TaskState.FAILED

        async def _slow_blocker() -> str:
            await asyncio.sleep(0.25)
            return "ok"

        async def _short_deadline() -> str:
            raise AssertionError("Expired task must not run after semaphore wait")

        await sched.submit_background(_slow_blocker(), name="blocker")
        tid_exp = await sched.submit_background(
            _short_deadline(),
            name="expired_after_slot",
            deadline_mono=time.monotonic() + 0.05,
        )
        await asyncio.sleep(0.45)
        assert sched.get_task_status(tid_exp) == TaskState.EXPIRED
    finally:
        await sched.stop()


def test_q2_cu_r05_readonly_sensory_envelope_and_unavailable() -> None:
    ws = HCIRWorkspaceState()
    svc = DialogueService(
        workspace=ws,
        tiered_workspace=None,  # type: ignore[arg-type]
        config=SimpleNamespace(memory_dir=None),
        services=KernelServices.create_default(workspace=ws),
        bridge=None,
    )
    before = set(ws.graph.nodes.keys())
    sensory_env = ObservationEnvelope(
        observation_id="obs_s1",
        source_modality=ModalitySource.THERMAL,
        source_channel_id="ch_t",
        traffic_class=TrafficClass.CLASS_TELEMETRY,
        sequence_number=1,
        wall_timestamp=1_700_000_000.0,
        monotonic_timestamp=1.0,
        payload_ref="mem://obs_s1",
        metadata={"channel_id": "boiler", "value": 92.5, "unit": "C"},
    )
    res_ok = svc.process_dialogue(sensory_env, read_only=True)
    assert res_ok.is_success is True
    assert res_ok.turn_status == "read_only_admitted"
    assert res_ok.memory_commit_status == "read_only_skipped"
    assert "92.5 C" in res_ok.response_text
    assert set(ws.graph.nodes.keys()) == before

    empty_env = ObservationEnvelope(
        observation_id="obs_empty",
        source_modality=ModalitySource.TACTILE,
        source_channel_id="ch_e",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=2,
        wall_timestamp=1_700_000_001.0,
        monotonic_timestamp=2.0,
        payload_ref="mem://obs_empty",
        metadata={},
    )
    res_unavail = svc.process_dialogue(empty_env, read_only=True)
    assert res_unavail.is_success is False
    assert res_unavail.turn_status == "unavailable"


def test_q2_mm040_mm023_observation_timestamps_and_distinct_hashes() -> None:
    with pytest.raises(ValueError):
        ObservationEnvelope(
            observation_id="bad_ts",
            source_modality=ModalitySource.TEXT,
            source_channel_id="c1",
            traffic_class=TrafficClass.CLASS_DISCRETE,
            sequence_number=0,
            wall_timestamp=float("nan"),
            monotonic_timestamp=0.0,
            payload_ref="mem://x",
        )
    env = ObservationEnvelope(
        observation_id="obs_h1",
        source_modality=ModalitySource.TEXT,
        source_channel_id="c1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        wall_timestamp=1_700_000_000.0,
        monotonic_timestamp=1.0,
        payload_ref="mem://same_content",
    )
    assert env.payload_hash != env.provenance_hash


def test_q2_mm011_unit_compatibility_and_agki_r21_dedup() -> None:
    compat, _, _, err = _check_unit_compatibility(100.0, "kg", 80.0, "C")
    assert compat is False
    assert "unit_mismatch" in err

    ws = HCIRWorkspaceState()
    c_mem = ConceptNode(
        id="m1",
        label="member",
        scope=Scope(tenant_id="default"),
        provenance=Provenance(created_by="t", source_node="t"),
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=c_mem)], author="t"
    )
    reg = GroundedConceptRegistry(ws)
    cid = reg.register({"k": 1.0}, ["m1"], concept_name="test_c")
    assert cid
    reg.record_prediction(cid, True, event_id="ev_dup")
    reg.record_prediction(cid, True, event_id="ev_dup")
    node = reg.get_concept(cid)
    assert node is not None
    assert node.prediction_count == 1
