"""Experiment A: Unseen Compositional Sound Reconstruction & Closed-Loop Refinement Benchmark.

Tests whether HBLLM's Bidirectional Symbolic Acoustic Perception + Bounded Transactional
Refinement can reconstruct previously unseen combinations of known acoustic primitives
(SEQUENCE, REPEAT, overlapping MIX, and nested composites) while strictly separating:
  - acoustic_reconstruction_error
  - temporal_reconstruction_error
  - primitive_classification_error (from independent AST ground truth)
  - semantic_grounding_error (strictly None when no independent semantic labels exist)
and preserving full HCIR observation & hypothesis provenance.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.grounding.audio import (
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    SymbolicAudioProjector,
    SymbolicAudioRefiner,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    EnvelopeADSR,
    GroundTruthAudioEvent,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import AudioObservationNode, EventNode, HypothesisNode, NodeLifecycle
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class ExperimentACase:
    """Deterministic compositional audio reconstruction benchmark case."""

    case_id: str
    category: str
    sound_ast: SoundNode
    duration_s: float
    sample_rate: int = 16000
    ground_truth_events: tuple[GroundTruthAudioEvent, ...] = ()

    def synthesize_wav(self, *, use_native: bool = True) -> bytes:
        projector = SymbolicAudioProjector()
        patch = AudioPatch(
            tenant_id="bench_acoustic",
            scene_id=self.case_id,
            seq=1,
            ops=(
                AudioPatchOp(
                    op=AudioPatchOpType.UPSERT,
                    id=f"gt_{self.case_id}",
                    track=0,
                    placement=(0.0, self.duration_s, 1.0, 0.0, 0.0),
                    node=self.sound_ast.to_dict(),
                ),
            ),
            sample_rate=self.sample_rate,
            duration_s=self.duration_s,
        )
        return projector.synthesize_patch(patch, use_native=use_native)


@dataclass(frozen=True)
class ExperimentACaseResult:
    """Measured 4-axis verification & provenance outcome for one Experiment A case."""

    case_id: str
    category: str
    gt_count: int
    initial_acoustic_error: float
    refined_acoustic_error: float
    acoustic_gain: float
    initial_temporal_error: float
    refined_temporal_error: float
    refined_temporal_iou: float
    refined_onset_error_s: float
    initial_primitive_error: float
    refined_primitive_error: float
    semantic_grounding_error: float | None
    selected_strategy: str
    improved: bool
    hypotheses_preserved: int
    rejected_hypotheses_preserved: int
    provenance_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "gt_count": self.gt_count,
            "initial_acoustic_error": self.initial_acoustic_error,
            "refined_acoustic_error": self.refined_acoustic_error,
            "acoustic_gain": self.acoustic_gain,
            "initial_temporal_error": self.initial_temporal_error,
            "refined_temporal_error": self.refined_temporal_error,
            "refined_temporal_iou": self.refined_temporal_iou,
            "refined_onset_error_s": self.refined_onset_error_s,
            "initial_primitive_error": self.initial_primitive_error,
            "refined_primitive_error": self.refined_primitive_error,
            "semantic_grounding_error": self.semantic_grounding_error,
            "selected_strategy": self.selected_strategy,
            "improved": self.improved,
            "hypotheses_preserved": self.hypotheses_preserved,
            "rejected_hypotheses_preserved": self.rejected_hypotheses_preserved,
            "provenance_preserved": self.provenance_preserved,
        }


@dataclass(frozen=True)
class ExperimentAReport:
    """Aggregated Experiment A scientific report across categories and overall."""

    seed: int
    total_cases: int
    mean_initial_acoustic_error: float
    mean_refined_acoustic_error: float
    mean_acoustic_gain: float
    mean_initial_temporal_error: float
    mean_refined_temporal_error: float
    mean_temporal_iou: float
    mean_onset_error_s: float
    mean_initial_primitive_error: float
    mean_refined_primitive_error: float
    provenance_preservation_rate: float
    unlabeled_semantic_none_rate: float
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)
    cases: tuple[ExperimentACaseResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_cases": self.total_cases,
            "mean_initial_acoustic_error": self.mean_initial_acoustic_error,
            "mean_refined_acoustic_error": self.mean_refined_acoustic_error,
            "mean_acoustic_gain": self.mean_acoustic_gain,
            "mean_initial_temporal_error": self.mean_initial_temporal_error,
            "mean_refined_temporal_error": self.mean_refined_temporal_error,
            "mean_temporal_iou": self.mean_temporal_iou,
            "mean_onset_error_s": self.mean_onset_error_s,
            "mean_initial_primitive_error": self.mean_initial_primitive_error,
            "mean_refined_primitive_error": self.mean_refined_primitive_error,
            "provenance_preservation_rate": self.provenance_preservation_rate,
            "unlabeled_semantic_none_rate": self.unlabeled_semantic_none_rate,
            "by_category": dict(self.by_category),
            "cases": [c.to_dict() for c in self.cases],
        }


def _flatten_ast_to_gt(
    node: SoundNode,
    *,
    base_start_s: float = 0.0,
    base_dur_s: float = 0.25,
    counter: list[int] | None = None,
) -> list[GroundTruthAudioEvent]:
    if counter is None:
        counter = [0]
    pl = node.placement
    start_s = base_start_s + (pl.start_s if pl is not None else 0.0)
    dur_s = pl.duration_s if pl is not None else base_dur_s

    if node.op == SoundOp.MIX:
        out: list[GroundTruthAudioEvent] = []
        for ch in node.children:
            out.extend(
                _flatten_ast_to_gt(ch, base_start_s=start_s, base_dur_s=dur_s, counter=counter)
            )
        return out

    if node.op == SoundOp.SEQUENCE:
        out = []
        cursor = start_s
        for ch in node.children:
            cdur = (
                ch.placement.duration_s
                if ch.placement is not None
                else max(0.05, dur_s / max(1, len(node.children)))
            )
            out.extend(
                _flatten_ast_to_gt(ch, base_start_s=cursor, base_dur_s=cdur, counter=counter)
            )
            cursor += cdur + float(node.step_s or 0.0)
        return out

    if node.op == SoundOp.REPEAT and node.children:
        out = []
        count = max(0, int(node.count or 0))
        step = float(node.step_s or dur_s)
        for i in range(count):
            for ch in node.children:
                out.extend(
                    _flatten_ast_to_gt(
                        ch,
                        base_start_s=start_s + float(i) * step,
                        base_dur_s=dur_s,
                        counter=counter,
                    )
                )
        return out

    if node.op == SoundOp.SPEECH:
        return []

    idx = counter[0]
    counter[0] += 1
    return [
        GroundTruthAudioEvent(
            event_id=f"gt_ev_{idx}",
            kind=node.op.value,
            start_s=max(0.0, start_s),
            duration_s=max(0.01, dur_s),
            semantic_label=None,  # Strictly unlabeled for Experiment A
            f0_hz=node.f0_hz,
            f1_hz=node.f1_hz,
        )
    ]


def build_experiment_a_cases(seed: int = 42) -> list[ExperimentACase]:
    """Generate 12 deterministic compositional cases across 4 categories."""
    rng = random.Random(seed)
    env_smooth = EnvelopeADSR(attack_s=0.012, decay_s=0.025, sustain=0.88, release_s=0.025)
    env_perc = EnvelopeADSR(attack_s=0.002, decay_s=0.02, sustain=0.25, release_s=0.02)

    def _tone(f0: float, dur: float, start: float = 0.0, gain: float = 0.72) -> SoundNode:
        return SoundNode(
            op=SoundOp.TONE,
            f0_hz=f0,
            envelope=env_smooth,
            placement=AudioPlacement(start_s=start, duration_s=dur, gain=gain),
        )

    def _harm(f0: float, dur: float, start: float = 0.0, gain: float = 0.70) -> SoundNode:
        return SoundNode(
            op=SoundOp.HARMONIC,
            f0_hz=f0,
            harmonics=(1.0, 0.55, 0.35),
            envelope=env_smooth,
            placement=AudioPlacement(start_s=start, duration_s=dur, gain=gain),
        )

    def _chirp(
        f0: float, f1: float, dur: float, start: float = 0.0, gain: float = 0.70
    ) -> SoundNode:
        return SoundNode(
            op=SoundOp.CHIRP,
            f0_hz=f0,
            f1_hz=f1,
            envelope=env_smooth,
            placement=AudioPlacement(start_s=start, duration_s=dur, gain=gain),
        )

    def _pulse(f0: float, dur: float = 0.06, start: float = 0.0, gain: float = 0.85) -> SoundNode:
        return SoundNode(
            op=SoundOp.PULSE,
            f0_hz=f0,
            envelope=env_perc,
            placement=AudioPlacement(start_s=start, duration_s=dur, gain=gain),
        )

    def _noise(
        fc: float, bw: float, dur: float, start: float = 0.0, gain: float = 0.65
    ) -> SoundNode:
        return SoundNode(
            op=SoundOp.NOISE,
            spectral_centroid_hz=fc,
            bandwidth_hz=bw,
            envelope=env_smooth,
            placement=AudioPlacement(start_s=start, duration_s=dur, gain=gain),
        )

    specs: list[tuple[str, str, SoundNode]] = [
        # 1. SEQUENCE cases
        (
            "seq_chirp_harm_pulse",
            "sequence",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.10,
                placement=AudioPlacement(start_s=0.06, duration_s=0.90, gain=1.0),
                children=(
                    _chirp(320.0 + rng.uniform(-15, 15), 880.0, 0.26),
                    _harm(240.0 + rng.uniform(-10, 10), 0.25),
                    _pulse(200.0, 0.06),
                ),
            ),
        ),
        (
            "seq_tone_noise_tone",
            "sequence",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.11,
                placement=AudioPlacement(start_s=0.05, duration_s=0.95, gain=1.0),
                children=(
                    _tone(520.0, 0.24),
                    _noise(2200.0, 900.0, 0.22),
                    _tone(780.0, 0.24),
                ),
            ),
        ),
        (
            "seq_pulse_chirp_harm",
            "sequence",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.10,
                placement=AudioPlacement(start_s=0.06, duration_s=0.95, gain=1.0),
                children=(
                    _pulse(220.0, 0.06),
                    _chirp(900.0, 350.0, 0.28),
                    _harm(300.0, 0.25),
                ),
            ),
        ),
        # 2. REPEAT cases
        (
            "rep_pulse_cadence",
            "repeat",
            SoundNode(
                op=SoundOp.REPEAT,
                count=4,
                step_s=0.18,
                placement=AudioPlacement(start_s=0.06, duration_s=0.06, gain=1.0),
                children=(_pulse(210.0, 0.06, gain=0.85),),
            ),
        ),
        (
            "rep_tone_chimes",
            "repeat",
            SoundNode(
                op=SoundOp.REPEAT,
                count=3,
                step_s=0.30,
                placement=AudioPlacement(start_s=0.05, duration_s=0.18, gain=1.0),
                children=(_tone(660.0, 0.18, gain=0.75),),
            ),
        ),
        (
            "rep_harmonic_beacon",
            "repeat",
            SoundNode(
                op=SoundOp.REPEAT,
                count=3,
                step_s=0.32,
                placement=AudioPlacement(start_s=0.06, duration_s=0.19, gain=1.0),
                children=(_harm(260.0, 0.19, gain=0.72),),
            ),
        ),
        # 3. Overlapping MIX cases
        (
            "mix_dyad_440_1100",
            "mix_overlap",
            SoundNode(
                op=SoundOp.MIX,
                placement=AudioPlacement(start_s=0.06, duration_s=0.36, gain=1.0),
                children=(
                    _tone(440.0, 0.36, start=0.0, gain=0.58),
                    _tone(1100.0, 0.36, start=0.0, gain=0.52),
                ),
            ),
        ),
        (
            "mix_harm_plus_high_tone",
            "mix_overlap",
            SoundNode(
                op=SoundOp.MIX,
                placement=AudioPlacement(start_s=0.06, duration_s=0.38, gain=1.0),
                children=(
                    _harm(220.0, 0.38, start=0.0, gain=0.55),
                    _tone(1380.0, 0.32, start=0.03, gain=0.48),
                ),
            ),
        ),
        (
            "mix_chirp_and_drone",
            "mix_overlap",
            SoundNode(
                op=SoundOp.MIX,
                placement=AudioPlacement(start_s=0.06, duration_s=0.40, gain=1.0),
                children=(
                    _tone(330.0, 0.40, start=0.0, gain=0.56),
                    _chirp(700.0, 1450.0, 0.34, start=0.04, gain=0.46),
                ),
            ),
        ),
        # 4. Nested composite SEQUENCE(REPEAT + MIX + leaf)
        (
            "nested_beacon_then_dyad",
            "nested_composite",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.11,
                placement=AudioPlacement(start_s=0.06, duration_s=1.05, gain=1.0),
                children=(
                    SoundNode(
                        op=SoundOp.REPEAT,
                        count=2,
                        step_s=0.18,
                        placement=AudioPlacement(start_s=0.0, duration_s=0.06, gain=1.0),
                        children=(_pulse(190.0, 0.06, gain=0.84),),
                    ),
                    SoundNode(
                        op=SoundOp.MIX,
                        placement=AudioPlacement(start_s=0.0, duration_s=0.32, gain=1.0),
                        children=(
                            _tone(420.0, 0.32, start=0.0, gain=0.55),
                            _tone(1050.0, 0.32, start=0.0, gain=0.48),
                        ),
                    ),
                ),
            ),
        ),
        (
            "nested_chirp_then_repeat_harm",
            "nested_composite",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.12,
                placement=AudioPlacement(start_s=0.05, duration_s=0.95, gain=1.0),
                children=(
                    _chirp(360.0, 820.0, 0.25),
                    SoundNode(
                        op=SoundOp.REPEAT,
                        count=2,
                        step_s=0.28,
                        placement=AudioPlacement(start_s=0.0, duration_s=0.17, gain=1.0),
                        children=(_harm(250.0, 0.17, gain=0.72),),
                    ),
                ),
            ),
        ),
        (
            "nested_noise_pulse_mix",
            "nested_composite",
            SoundNode(
                op=SoundOp.SEQUENCE,
                step_s=0.12,
                placement=AudioPlacement(start_s=0.06, duration_s=0.95, gain=1.0),
                children=(
                    SoundNode(
                        op=SoundOp.MIX,
                        placement=AudioPlacement(start_s=0.0, duration_s=0.30, gain=1.0),
                        children=(
                            _tone(480.0, 0.30, start=0.0, gain=0.56),
                            _tone(1240.0, 0.30, start=0.0, gain=0.48),
                        ),
                    ),
                    _noise(2600.0, 1000.0, 0.24),
                ),
            ),
        ),
    ]

    cases: list[ExperimentACase] = []
    for case_id, category, ast in specs:
        gt = tuple(_flatten_ast_to_gt(ast))
        max_end = max((g.end_s for g in gt), default=0.5)
        cases.append(
            ExperimentACase(
                case_id=case_id,
                category=category,
                sound_ast=ast,
                duration_s=max(0.50, max_end + 0.08),
                ground_truth_events=gt,
            )
        )
    return cases


def _mean(vals: list[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def run_experiment_a(*, seed: int = 42, use_native: bool = True) -> ExperimentAReport:
    """Execute Experiment A across all unseen compositional acoustic structures."""
    cases = build_experiment_a_cases(seed=seed)
    blob_store = AudioEvidenceBlobStore()
    de_renderer = AudioToSymbolicDeRenderer()
    refiner = SymbolicAudioRefiner()
    projector = SymbolicAudioProjector()

    results: list[ExperimentACaseResult] = []
    for case in cases:
        tenant_id = f"exp_a_{case.case_id}"
        wav_bytes = case.synthesize_wav(use_native=use_native)

        ws = HCIRWorkspaceState()
        TransactionManager(ws, verification_stages=create_default_pipeline())

        de_res = de_renderer.commit_to_workspace(
            ws,
            wav_bytes,
            tenant_id=tenant_id,
            scene_id=case.case_id,
            evidence_store=blob_store,
            use_native=use_native,
        )
        obs_before = ws.graph.get_node(de_res.observation_node_id)
        assert isinstance(obs_before, AudioObservationNode)
        orig_hash_before = obs_before.audio_hash
        init_events_snapshot = {eid: ws.graph.get_node(eid) for eid in de_res.event_ids}

        baseline_ver = projector.verify_analysis_by_synthesis(
            wav_bytes,
            ws.graph,
            tenant_id=tenant_id,
            scene_id=case.case_id,
            ground_truth_events=case.ground_truth_events,
            use_native=use_native,
        )
        assert baseline_ver.metrics is not None
        init_m = baseline_ver.metrics

        ref_res = refiner.refine_workspace(
            wav_bytes,
            ws,
            tenant_id=tenant_id,
            scene_id=case.case_id,
            ground_truth_events=case.ground_truth_events,
            evidence_store=blob_store,
            use_native=use_native,
        )
        sel_m = ref_res.selected_metrics

        # Verify provenance preservation invariants strictly in-graph.
        obs_after = ws.graph.get_node(de_res.observation_node_id)
        obs_intact = (
            isinstance(obs_after, AudioObservationNode) and obs_after.audio_hash == orig_hash_before
        )
        initial_events_intact = all(
            isinstance(ws.graph.get_node(eid), EventNode)
            and ws.graph.get_node(eid).event_data == snap.event_data  # type: ignore[union-attr]
            and ws.graph.get_node(eid).lifecycle == NodeLifecycle.OBSERVED  # type: ignore[union-attr]
            for eid, snap in init_events_snapshot.items()
            if snap is not None
        )
        hyps = [ws.graph.get_node(c.hypothesis_node_id) for c in ref_res.candidates]
        hyps_ok = all(isinstance(h, HypothesisNode) and "metrics" in h.properties for h in hyps)
        rejected_count = sum(
            1
            for h in hyps
            if isinstance(h, HypothesisNode) and h.lifecycle == NodeLifecycle.ARCHIVED
        )
        branches_clean = len(ws.branch_names) == 0
        provenance_ok = obs_intact and initial_events_intact and hyps_ok and branches_clean

        init_prim_err = (
            float(init_m.primitive_classification_error)
            if init_m.primitive_classification_error is not None
            else 0.0
        )
        sel_prim_err = (
            float(sel_m.primitive_classification_error)
            if sel_m.primitive_classification_error is not None
            else 0.0
        )
        results.append(
            ExperimentACaseResult(
                case_id=case.case_id,
                category=case.category,
                gt_count=len(case.ground_truth_events),
                initial_acoustic_error=float(init_m.acoustic_reconstruction_error),
                refined_acoustic_error=float(sel_m.acoustic_reconstruction_error),
                acoustic_gain=float(init_m.acoustic_reconstruction_error)
                - float(sel_m.acoustic_reconstruction_error),
                initial_temporal_error=float(init_m.temporal_reconstruction_error),
                refined_temporal_error=float(sel_m.temporal_reconstruction_error),
                refined_temporal_iou=float(sel_m.mean_temporal_iou),
                refined_onset_error_s=float(sel_m.mean_onset_error_s),
                initial_primitive_error=init_prim_err,
                refined_primitive_error=sel_prim_err,
                semantic_grounding_error=sel_m.semantic_grounding_error,
                selected_strategy=ref_res.selected_strategy,
                improved=ref_res.improved,
                hypotheses_preserved=len(hyps),
                rejected_hypotheses_preserved=rejected_count,
                provenance_preserved=provenance_ok,
            )
        )

    by_category: dict[str, dict[str, float]] = {}
    for cat in sorted({r.category for r in results}):
        sub = [r for r in results if r.category == cat]
        by_category[cat] = {
            "count": float(len(sub)),
            "mean_initial_acoustic_error": _mean([r.initial_acoustic_error for r in sub]),
            "mean_refined_acoustic_error": _mean([r.refined_acoustic_error for r in sub]),
            "mean_acoustic_gain": _mean([r.acoustic_gain for r in sub]),
            "mean_refined_temporal_error": _mean([r.refined_temporal_error for r in sub]),
            "mean_temporal_iou": _mean([r.refined_temporal_iou for r in sub]),
            "mean_refined_primitive_error": _mean([r.refined_primitive_error for r in sub]),
        }

    return ExperimentAReport(
        seed=seed,
        total_cases=len(results),
        mean_initial_acoustic_error=_mean([r.initial_acoustic_error for r in results]),
        mean_refined_acoustic_error=_mean([r.refined_acoustic_error for r in results]),
        mean_acoustic_gain=_mean([r.acoustic_gain for r in results]),
        mean_initial_temporal_error=_mean([r.initial_temporal_error for r in results]),
        mean_refined_temporal_error=_mean([r.refined_temporal_error for r in results]),
        mean_temporal_iou=_mean([r.refined_temporal_iou for r in results]),
        mean_onset_error_s=_mean([r.refined_onset_error_s for r in results]),
        mean_initial_primitive_error=_mean([r.initial_primitive_error for r in results]),
        mean_refined_primitive_error=_mean([r.refined_primitive_error for r in results]),
        provenance_preservation_rate=_mean(
            [1.0 if r.provenance_preserved else 0.0 for r in results]
        ),
        unlabeled_semantic_none_rate=_mean(
            [1.0 if r.semantic_grounding_error is None else 0.0 for r in results]
        ),
        by_category=by_category,
        cases=tuple(results),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Acoustic Experiment A Reconstruction Suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_experiment_a(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(
        f"Experiment A (seed={report.seed}, cases={report.total_cases}): "
        f"acoustic {report.mean_initial_acoustic_error:.4f} -> {report.mean_refined_acoustic_error:.4f} "
        f"(gain={report.mean_acoustic_gain:+.4f}), "
        f"temporal_err={report.mean_refined_temporal_error:.4f} (IoU={report.mean_temporal_iou:.4f}), "
        f"prim_err={report.mean_refined_primitive_error:.4f}, "
        f"provenance={report.provenance_preservation_rate:.2%}, "
        f"semantic_none={report.unlabeled_semantic_none_rate:.2%}"
    )
    for cat, stats in report.by_category.items():
        print(
            f"  [{cat}] n={int(stats['count'])} "
            f"acoustic={stats['mean_initial_acoustic_error']:.4f}->{stats['mean_refined_acoustic_error']:.4f} "
            f"(gain={stats['mean_acoustic_gain']:+.4f}), "
            f"IoU={stats['mean_temporal_iou']:.4f}, prim_err={stats['mean_refined_primitive_error']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
