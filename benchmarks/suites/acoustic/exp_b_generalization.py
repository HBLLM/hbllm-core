"""Experiment B: Acoustic Generalization, Invariance vs. Discriminability, and OOD Rejection.

Evaluates whether EmergentAcousticSymbolLearner generalizes across held-out perturbations
(gain scaling, additive noise SNR, tempo stretch, and pitch/formant-like frequency shifts)
on recordings strictly excluded from prototype formation, while testing Invariance separately
from Discriminability across ``raw_absolute``, ``over_normalized``, and ``balanced_emergent`` modes.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import wave
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.grounding.audio import (
    AcousticMotifDescriptor,
    AcousticStructureAssessor,
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    EmergentAcousticSymbolLearner,
    MotifRepresentationMode,
    SymbolicAudioProjector,
    SymbolicAudioRefiner,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    EnvelopeADSR,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import AcousticConceptNode
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class RepresentationAblationResult:
    """Invariance vs. discriminability scores for one normalization mode."""

    mode: str
    discovered_concepts: int
    invariance_accuracy: float
    discriminability_accuracy: float
    false_merge_rate: float
    harmonic_mean_score: float
    invariance_by_perturbation: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "discovered_concepts": self.discovered_concepts,
            "invariance_accuracy": self.invariance_accuracy,
            "discriminability_accuracy": self.discriminability_accuracy,
            "false_merge_rate": self.false_merge_rate,
            "harmonic_mean_score": self.harmonic_mean_score,
            "invariance_by_perturbation": dict(self.invariance_by_perturbation),
        }


@dataclass(frozen=True)
class ExperimentBReport:
    """Scientific report comparing invariance, discriminability, and OOD rejection."""

    seed: int
    base_classes: int
    held_out_eval_clips: int
    ood_clips: int
    all_discovered_concepts_unlabeled: bool
    ood_rejection_rate: float
    unknown_structure_trigger_rate: float
    ablation_by_mode: dict[str, RepresentationAblationResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "base_classes": self.base_classes,
            "held_out_eval_clips": self.held_out_eval_clips,
            "ood_clips": self.ood_clips,
            "all_discovered_concepts_unlabeled": self.all_discovered_concepts_unlabeled,
            "ood_rejection_rate": self.ood_rejection_rate,
            "unknown_structure_trigger_rate": self.unknown_structure_trigger_rate,
            "ablation_by_mode": {k: v.to_dict() for k, v in self.ablation_by_mode.items()},
        }


def _synth_ast_wav(
    ast: SoundNode,
    duration_s: float,
    *,
    gain_scale: float = 1.0,
    noise_sigma: float = 0.0,
    seed: int = 0,
    sample_rate: int = 16000,
    use_native: bool = True,
) -> bytes:
    projector = SymbolicAudioProjector()
    patch = AudioPatch(
        tenant_id="exp_b_synth",
        scene_id="synth",
        seq=1,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.UPSERT,
                id="root",
                track=0,
                placement=(0.0, duration_s, gain_scale, 0.0, 0.0),
                node=ast.to_dict(),
            ),
        ),
        sample_rate=sample_rate,
        duration_s=duration_s,
    )
    wav = projector.synthesize_patch(patch, use_native=use_native)
    if noise_sigma <= 0.0 and abs(gain_scale - 1.0) < 1e-6:
        return wav

    with wave.open(io.BytesIO(wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if abs(gain_scale - 1.0) >= 1e-6:
        arr = arr * float(gain_scale)
    if noise_sigma > 0.0:
        gen = np.random.default_rng(seed)
        arr = arr + gen.normal(0.0, float(noise_sigma), size=arr.shape).astype(np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _make_base_ast(
    class_name: str,
    *,
    pitch_scale: float = 1.0,
    dur_scale: float = 1.0,
    gain_scale: float = 1.0,
) -> tuple[SoundNode, float]:
    env_s = EnvelopeADSR(
        attack_s=0.015 * dur_scale,
        decay_s=0.03 * dur_scale,
        sustain=0.86,
        release_s=0.03 * dur_scale,
    )
    env_p = EnvelopeADSR(attack_s=0.002, decay_s=0.02, sustain=0.25, release_s=0.015)
    g = max(0.15, min(0.95, 0.72 * gain_scale))

    if class_name == "rising_chirp":
        dur = 0.28 * dur_scale
        node = SoundNode(
            op=SoundOp.CHIRP,
            f0_hz=320.0 * pitch_scale,
            f1_hz=1120.0 * pitch_scale,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=g),
        )
        return node, dur + 0.14
    if class_name == "falling_chirp":
        dur = 0.28 * dur_scale
        node = SoundNode(
            op=SoundOp.CHIRP,
            f0_hz=1200.0 * pitch_scale,
            f1_hz=300.0 * pitch_scale,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=g),
        )
        return node, dur + 0.14
    if class_name == "bright_harmonic_chime":
        dur = 0.28 * dur_scale
        node = SoundNode(
            op=SoundOp.HARMONIC,
            f0_hz=480.0 * pitch_scale,
            harmonics=(1.0, 0.85, 0.7, 0.55, 0.4),
            envelope=env_s,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=g),
        )
        return node, dur + 0.14
    if class_name == "warm_low_tone":
        dur = 0.28 * dur_scale
        node = SoundNode(
            op=SoundOp.TONE,
            f0_hz=225.0 * pitch_scale,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=g),
        )
        return node, dur + 0.14
    if class_name == "rapid_pulse_triplet":
        step = 0.16 * dur_scale
        node = SoundNode(
            op=SoundOp.REPEAT,
            count=3,
            step_s=step,
            placement=AudioPlacement(start_s=0.06, duration_s=0.055 * dur_scale, gain=g),
            children=(
                SoundNode(
                    op=SoundOp.PULSE,
                    f0_hz=220.0 * pitch_scale,
                    envelope=env_p,
                    placement=AudioPlacement(start_s=0.0, duration_s=0.055 * dur_scale, gain=0.85),
                ),
            ),
        )
        return node, 0.06 + 3 * step + 0.08
    if class_name == "high_band_noise_burst":
        dur = 0.26 * dur_scale
        node = SoundNode(
            op=SoundOp.NOISE,
            spectral_centroid_hz=2800.0 * pitch_scale,
            bandwidth_hz=950.0 * pitch_scale,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=g),
        )
        return node, dur + 0.14
    if class_name == "ood_dual_tone_chord":
        dur = 0.34 * dur_scale
        node = SoundNode(
            op=SoundOp.MIX,
            placement=AudioPlacement(start_s=0.06, duration_s=dur, gain=1.0),
            children=(
                SoundNode(
                    op=SoundOp.TONE,
                    f0_hz=440.0 * pitch_scale,
                    envelope=env_s,
                    placement=AudioPlacement(start_s=0.0, duration_s=dur, gain=0.58),
                ),
                SoundNode(
                    op=SoundOp.TONE,
                    f0_hz=1380.0 * pitch_scale,
                    envelope=env_s,
                    placement=AudioPlacement(start_s=0.0, duration_s=dur, gain=0.52),
                ),
            ),
        )
        return node, dur + 0.14
    # ood_mid_down_up_sequence: 3-primitive heterogeneous composite (tone -> noise -> chirp)
    dur_each = 0.18 * dur_scale
    step_s = 0.08 * dur_scale
    node = SoundNode(
        op=SoundOp.SEQUENCE,
        step_s=step_s,
        placement=AudioPlacement(start_s=0.06, duration_s=3 * dur_each + 2 * step_s, gain=1.0),
        children=(
            SoundNode(
                op=SoundOp.TONE,
                f0_hz=520.0 * pitch_scale,
                envelope=env_s,
                placement=AudioPlacement(start_s=0.0, duration_s=dur_each, gain=0.70),
            ),
            SoundNode(
                op=SoundOp.NOISE,
                spectral_centroid_hz=2400.0 * pitch_scale,
                bandwidth_hz=900.0 * pitch_scale,
                envelope=env_s,
                placement=AudioPlacement(start_s=0.0, duration_s=dur_each, gain=0.65),
            ),
            SoundNode(
                op=SoundOp.CHIRP,
                f0_hz=380.0 * pitch_scale,
                f1_hz=1250.0 * pitch_scale,
                envelope=env_s,
                placement=AudioPlacement(start_s=0.0, duration_s=dur_each, gain=0.70),
            ),
        ),
    )
    return node, 0.06 + 3 * dur_each + 2 * step_s + 0.10


def _ingest_to_descriptor(
    wav_bytes: bytes,
    *,
    tenant_id: str,
    scene_id: str,
    blob_store: AudioEvidenceBlobStore,
    use_native: bool,
    refine: bool = False,
) -> tuple[HCIRWorkspaceState, AcousticMotifDescriptor]:
    ws = HCIRWorkspaceState()
    TransactionManager(ws, verification_stages=create_default_pipeline())
    AudioToSymbolicDeRenderer().commit_to_workspace(
        ws,
        wav_bytes,
        tenant_id=tenant_id,
        scene_id=scene_id,
        evidence_store=blob_store,
        use_native=use_native,
    )
    if refine:
        SymbolicAudioRefiner().refine_workspace(
            wav_bytes,
            ws,
            tenant_id=tenant_id,
            scene_id=scene_id,
            evidence_store=blob_store,
            run_discovery=False,
            use_native=use_native,
        )
    desc = EmergentAcousticSymbolLearner().extract_scene_motif(
        wav_bytes,
        ws.graph,
        tenant_id=tenant_id,
        scene_id=scene_id,
        evidence_store=blob_store,
        use_native=use_native,
    )
    return ws, desc


def run_experiment_b(*, seed: int = 42, use_native: bool = True) -> ExperimentBReport:
    """Execute Experiment B: prototype discovery + held-out invariance/discriminability + OOD."""
    rng = random.Random(seed)
    blob_store = AudioEvidenceBlobStore()
    de_renderer = AudioToSymbolicDeRenderer()
    learner = EmergentAcousticSymbolLearner()
    assessor = AcousticStructureAssessor()

    base_classes = (
        "rising_chirp",
        "falling_chirp",
        "bright_harmonic_chime",
        "warm_low_tone",
        "rapid_pulse_triplet",
        "high_band_noise_burst",
    )
    ood_classes = ("ood_dual_tone_chord", "ood_mid_down_up_sequence")

    # 1. Prototype formation recordings (excluded from held-out evaluation!).
    proto_clips: list[tuple[str, str, bytes]] = []
    proto_descriptors: list[tuple[str, AcousticMotifDescriptor]] = []
    for cls_name in base_classes:
        for rep in range(2):
            p_jit = 1.0 + rng.uniform(-0.015, 0.015)
            d_jit = 1.0 + rng.uniform(-0.02, 0.02)
            ast, dur = _make_base_ast(cls_name, pitch_scale=p_jit, dur_scale=d_jit)
            wav = _synth_ast_wav(ast, dur, seed=seed + rep, use_native=use_native)
            sc_id = f"proto_{cls_name}_{rep}"
            _, desc = _ingest_to_descriptor(
                wav,
                tenant_id="exp_b_proto",
                scene_id=sc_id,
                blob_store=blob_store,
                use_native=use_native,
            )
            proto_clips.append((cls_name, sc_id, wav))
            proto_descriptors.append((cls_name, desc))

    # 2. Held-out perturbed recordings (NEVER seen during prototype construction).
    perturbation_specs: list[tuple[str, dict[str, Any]]] = [
        ("gain_low", {"gain_scale": 0.35}),
        ("gain_high", {"gain_scale": 1.38}),
        ("snr_noisy", {"noise_sigma": 0.025}),
        ("tempo_fast", {"dur_scale": 0.72}),
        ("tempo_slow", {"dur_scale": 1.40}),
        ("pitch_up", {"pitch_scale": 1.20}),
        ("pitch_down", {"pitch_scale": 0.82}),
    ]
    eval_clips: list[tuple[str, str, bytes, AcousticMotifDescriptor]] = []
    for cls_name in base_classes:
        for p_idx, (p_name, kwargs) in enumerate(perturbation_specs):
            ast, dur = _make_base_ast(
                cls_name,
                pitch_scale=float(kwargs.get("pitch_scale", 1.0)),
                dur_scale=float(kwargs.get("dur_scale", 1.0)),
                gain_scale=float(kwargs.get("gain_scale", 1.0)),
            )
            wav = _synth_ast_wav(
                ast,
                dur,
                noise_sigma=float(kwargs.get("noise_sigma", 0.0)),
                seed=seed + 100 + p_idx,
                use_native=use_native,
            )
            _, desc = _ingest_to_descriptor(
                wav,
                tenant_id="exp_b_eval",
                scene_id=f"eval_{cls_name}_{p_name}",
                blob_store=blob_store,
                use_native=use_native,
            )
            eval_clips.append((cls_name, p_name, wav, desc))

    # 3. Held-out OOD structures (novel compositional/polyphonic classes).
    ood_clips: list[tuple[str, bytes, AcousticMotifDescriptor]] = []
    for o_idx, o_name in enumerate(ood_classes):
        for v_idx, p_scale in enumerate((1.0, 1.12)):
            ast, dur = _make_base_ast(o_name, pitch_scale=p_scale)
            wav = _synth_ast_wav(
                ast, dur, seed=seed + 500 + o_idx * 10 + v_idx, use_native=use_native
            )
            _, desc = _ingest_to_descriptor(
                wav,
                tenant_id="exp_b_ood",
                scene_id=f"ood_{o_name}_{v_idx}",
                blob_store=blob_store,
                use_native=use_native,
                refine=True,
            )
            ood_clips.append((f"{o_name}_{v_idx}", wav, desc))

    ablation_by_mode: dict[str, RepresentationAblationResult] = {}
    all_unlabeled = True
    ood_rejection_rate = 0.0
    unknown_trigger_rate = 0.0

    for mode in (
        MotifRepresentationMode.RAW_ABSOLUTE,
        MotifRepresentationMode.OVER_NORMALIZED,
        MotifRepresentationMode.BALANCED_EMERGENT,
    ):
        tenant = f"exp_b_{mode.value}"
        ws = HCIRWorkspaceState()
        TransactionManager(ws, verification_stages=create_default_pipeline())
        mode_proto_descs: list[AcousticMotifDescriptor] = []
        for _, sc_id, wav in proto_clips:
            de_renderer.commit_to_workspace(
                ws,
                wav,
                tenant_id=tenant,
                scene_id=sc_id,
                evidence_store=blob_store,
                use_native=use_native,
            )
            mode_proto_descs.append(
                learner.extract_scene_motif(
                    wav,
                    ws.graph,
                    tenant_id=tenant,
                    scene_id=sc_id,
                    evidence_store=blob_store,
                    use_native=use_native,
                )
            )

        thresh_by_mode = {
            MotifRepresentationMode.RAW_ABSOLUTE: 0.14,
            MotifRepresentationMode.OVER_NORMALIZED: 0.10,
            MotifRepresentationMode.BALANCED_EMERGENT: 0.15,
        }
        learner.commit_consolidation(
            ws,
            mode_proto_descs,
            tenant_id=tenant,
            mode=mode,
            cluster_distance_threshold=thresh_by_mode[mode],
            min_exemplars=2,
        )

        # Map each discovered concept ID back to true base class strictly for measurement
        # (concepts themselves carry semantic_label=None).
        concepts = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, AcousticConceptNode) and n.scope.tenant_id == tenant
        ]
        for c in concepts:
            if c.semantic_label is not None:
                all_unlabeled = False

        # Assign prototype class -> nearest discovered concept for evaluation bookkeeping.
        class_to_concept: dict[str, str | None] = {}
        for cls_name in base_classes:
            clean_desc = next(d for c_n, d in proto_descriptors if c_n == cls_name)
            m = learner.match_motif(
                clean_desc,
                ws.graph,
                tenant_id=tenant,
                mode=mode,
                match_distance_threshold=0.45,
                ood_novelty_threshold=0.80,
            )
            class_to_concept[cls_name] = m.matched_concept_id

        # Invariance + Discriminability measurement across held-out eval clips.
        inv_hits = 0
        disc_hits = 0
        disc_total = 0
        pert_hits: dict[str, list[int]] = {}
        match_thresh = (
            0.24
            if mode == MotifRepresentationMode.RAW_ABSOLUTE
            else (0.16 if mode == MotifRepresentationMode.OVER_NORMALIZED else 0.27)
        )
        for cls_name, p_name, _, desc in eval_clips:
            expected_cid = class_to_concept.get(cls_name)
            m = learner.match_motif(
                desc,
                ws.graph,
                tenant_id=tenant,
                mode=mode,
                match_distance_threshold=match_thresh,
                ood_novelty_threshold=0.62,
            )
            hit = 1 if (expected_cid is not None and m.matched_concept_id == expected_cid) else 0
            inv_hits += hit
            pert_hits.setdefault(p_name, []).append(hit)

            # Check distinctness against all OTHER base classes' prototypes.
            for other_cls in base_classes:
                if other_cls == cls_name:
                    continue
                other_cid = class_to_concept.get(other_cls)
                disc_total += 1
                if expected_cid != other_cid and m.matched_concept_id != other_cid:
                    disc_hits += 1

        inv_acc = float(inv_hits) / float(max(1, len(eval_clips)))
        disc_acc = float(disc_hits) / float(max(1, disc_total))
        harm = (
            (2.0 * inv_acc * disc_acc / (inv_acc + disc_acc)) if (inv_acc + disc_acc) > 0 else 0.0
        )
        ablation_by_mode[mode.value] = RepresentationAblationResult(
            mode=mode.value,
            discovered_concepts=len(concepts),
            invariance_accuracy=inv_acc,
            discriminability_accuracy=disc_acc,
            false_merge_rate=1.0 - disc_acc,
            harmonic_mean_score=harm,
            invariance_by_perturbation={
                k: sum(v) / float(len(v)) for k, v in sorted(pert_hits.items())
            },
        )

        # Evaluate OOD rejection & UnknownAcousticStructure emission under balanced_emergent.
        if mode == MotifRepresentationMode.BALANCED_EMERGENT:
            ood_rejected = 0
            unk_triggered = 0
            for o_idx, (o_id, wav, desc) in enumerate(ood_clips):
                m_ood = learner.match_motif(
                    desc,
                    ws.graph,
                    tenant_id=tenant,
                    mode=mode,
                    match_distance_threshold=match_thresh,
                    ood_novelty_threshold=0.52,
                )
                if m_ood.is_ood:
                    ood_rejected += 1
                sc = f"ood_check_{o_idx}_{o_id}"
                de_renderer.commit_to_workspace(
                    ws,
                    wav,
                    tenant_id=tenant,
                    scene_id=sc,
                    evidence_store=blob_store,
                    use_native=use_native,
                )
                disc = assessor.commit_discoveries(
                    ws,
                    wav,
                    tenant_id=tenant,
                    scene_id=sc,
                    evidence_store=blob_store,
                    use_native=use_native,
                )
                if disc.unknown_structures:
                    unk_triggered += 1
            ood_rejection_rate = float(ood_rejected) / float(max(1, len(ood_clips)))
            unknown_trigger_rate = float(unk_triggered) / float(max(1, len(ood_clips)))

    return ExperimentBReport(
        seed=seed,
        base_classes=len(base_classes),
        held_out_eval_clips=len(eval_clips),
        ood_clips=len(ood_clips),
        all_discovered_concepts_unlabeled=all_unlabeled,
        ood_rejection_rate=ood_rejection_rate,
        unknown_structure_trigger_rate=unknown_trigger_rate,
        ablation_by_mode=ablation_by_mode,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Acoustic Experiment B Generalization Suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_experiment_b(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(
        f"Experiment B (seed={report.seed}, classes={report.base_classes}, "
        f"held_out={report.held_out_eval_clips}, ood={report.ood_clips}): "
        f"unlabeled={report.all_discovered_concepts_unlabeled}, "
        f"ood_reject={report.ood_rejection_rate:.2%}, "
        f"unknown_trigger={report.unknown_structure_trigger_rate:.2%}"
    )
    for mode_name, res in report.ablation_by_mode.items():
        print(
            f"  [{mode_name}] concepts={res.discovered_concepts} "
            f"invariance={res.invariance_accuracy:.2%} "
            f"discriminability={res.discriminability_accuracy:.2%} "
            f"harmonic={res.harmonic_mean_score:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
