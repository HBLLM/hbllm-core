"""Bounded transactional refinement loop over copy-on-write ``workspace.fork()`` branches.

Evaluates candidate decompositions in isolated simulation forks without ever mutating
the original ``AudioObservationNode`` or initial ``EventNode``s, selects the best
candidate by 4-axis verification objective, and preserves every evaluated and rejected
``HypothesisNode`` with full measurement provenance.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.audio.de_renderer import (
    RawAudioPrimitive,
    _decode_wav_python,
    _extract_audio_primitives,
    _primitive_to_sound_node,
)
from hbllm.hcir.grounding.audio.discovery import AcousticStructureAssessor
from hbllm.hcir.grounding.audio.evidence_store import AudioEvidenceBlobStore
from hbllm.hcir.grounding.audio.metrics import (
    _analyze_frames_py,
    extract_audio_window_signature,
    extract_residual_audio_primitives,
)
from hbllm.hcir.grounding.audio.projector import (
    SymbolicAudioProjector,
    _extract_placement,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPlacement,
    AudioVerificationMetrics,
    GroundTruthAudioEvent,
    SoundNode,
    UnknownAcousticStructure,
)
from hbllm.hcir.nodes import (
    AudioObservationNode,
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import BranchMode


@dataclass(frozen=True)
class RefinementCandidateOutcome:
    """Measured outcome of one refinement hypothesis evaluated in an isolated branch."""

    candidate_id: str
    strategy: str
    hypothesis_node_id: str
    primitives_count: int
    metrics: AudioVerificationMetrics
    objective_score: float
    selected: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class AudioRefinementResult:
    """Full provenance result returned by ``SymbolicAudioRefiner.refine_workspace``."""

    run_id: str
    observation_id: str
    baseline_metrics: AudioVerificationMetrics
    selected_metrics: AudioVerificationMetrics
    selected_strategy: str
    improved: bool
    candidates: list[RefinementCandidateOutcome]
    refined_event_ids: list[str]
    unknown_structures: list[UnknownAcousticStructure]
    operations: list[TransactionOperation]


def _objective_score(metrics: AudioVerificationMetrics) -> float:
    return 0.65 * float(metrics.acoustic_reconstruction_error) + 0.35 * float(
        metrics.temporal_reconstruction_error
    )


def _event_to_raw_primitive(ev: EventNode) -> RawAudioPrimitive:
    pl = _extract_placement(ev)
    sf_dict = ev.event_data.get("sound_form")
    sf = SoundNode.from_dict(sf_dict) if isinstance(sf_dict, Mapping) and "op" in sf_dict else None
    feats = ev.event_data.get("features") or {}
    kind = str(feats.get("kind") or (sf.op.value if sf is not None else "tone"))
    env = sf.envelope if sf is not None else None
    f0 = float(sf.f0_hz if sf is not None and sf.f0_hz is not None else feats.get("f0_hz", 440.0))
    f1 = float(sf.f1_hz if sf is not None and sf.f1_hz is not None else feats.get("f1_hz", f0))
    harmonics = tuple(float(h) for h in sf.harmonics) if sf is not None and sf.harmonics else (1.0,)
    centroid = float(
        sf.spectral_centroid_hz
        if sf is not None and sf.spectral_centroid_hz is not None
        else feats.get("spectral_centroid_hz", f0 or 440.0)
    )
    bw = float(
        sf.bandwidth_hz
        if sf is not None and sf.bandwidth_hz is not None
        else feats.get("bandwidth_hz", 100.0)
    )
    return RawAudioPrimitive(
        kind=kind,
        start_s=float(pl[0]),
        duration_s=max(0.01, float(pl[1])),
        f0_hz=f0,
        f1_hz=f1,
        harmonics=harmonics,
        spectral_centroid_hz=centroid,
        bandwidth_hz=bw,
        spectral_flatness=float(feats.get("spectral_flatness", 0.08)),
        zcr=float(feats.get("zcr", 0.05)),
        gain=max(0.02, min(1.0, float(pl[2]))),
        attack_s=float(env.attack_s if env else 0.01),
        decay_s=float(env.decay_s if env else 0.05),
        sustain=float(env.sustain if env else 0.7),
        release_s=float(env.release_s if env else 0.05),
        confidence=float(ev.confidence if ev.confidence is not None else 0.9),
    )


def _spectral_param_refine(
    prims: Sequence[RawAudioPrimitive],
    orig_wav_bytes: bytes,
    synth_wav_bytes: bytes,
    *,
    use_native: bool,
) -> list[RawAudioPrimitive]:
    sr_o, orig = _decode_wav_python(orig_wav_bytes)
    sr_s, synth = _decode_wav_python(synth_wav_bytes)
    refined: list[RawAudioPrimitive] = []
    for p in prims:
        s_idx = max(0, int(math.floor(p.start_s * float(sr_o))))
        e_idx = min(
            orig.size, max(s_idx + 1, int(math.ceil((p.start_s + p.duration_s) * float(sr_o))))
        )
        s_idx_s = min(synth.size - 1, max(0, int(math.floor(p.start_s * float(sr_s)))))
        e_idx_s = min(
            synth.size, max(s_idx_s + 1, int(math.ceil((p.start_s + p.duration_s) * float(sr_s))))
        )
        orig_seg = orig[s_idx:e_idx]
        synth_seg = synth[s_idx_s:e_idx_s]
        orig_rms = float(np.sqrt(np.mean(orig_seg * orig_seg))) if orig_seg.size else 0.0
        synth_rms = float(np.sqrt(np.mean(synth_seg * synth_seg))) if synth_seg.size else 0.0
        new_gain = p.gain
        if orig_rms > 1e-4 and synth_rms > 1e-4:
            ratio = orig_rms / synth_rms
            new_gain = max(0.03, min(1.0, p.gain * ratio))

        sig = extract_audio_window_signature(
            orig_wav_bytes,
            p.start_s,
            p.start_s + max(0.02, p.duration_s),
            use_native=use_native,
        )
        new_f0 = p.f0_hz
        new_f1 = p.f1_hz
        sig_f0 = float(sig.get("f0_hz", 0.0))
        sig_f1 = float(sig.get("f1_hz", 0.0))
        if p.kind in ("tone", "harmonic") and sig_f0 >= 40.0 and p.f0_hz <= 0.0:
            new_f0 = sig_f0
            new_f1 = sig_f0
        elif p.kind == "chirp" and sig_f0 >= 40.0 and sig_f1 >= 40.0:
            new_f0 = 0.5 * (p.f0_hz + sig_f0) if p.f0_hz >= 40.0 else sig_f0
            new_f1 = 0.5 * (p.f1_hz + sig_f1) if p.f1_hz >= 40.0 else sig_f1

        refined.append(
            RawAudioPrimitive(
                kind=p.kind,
                start_s=p.start_s,
                duration_s=p.duration_s,
                f0_hz=new_f0,
                f1_hz=new_f1,
                harmonics=p.harmonics,
                spectral_centroid_hz=float(sig.get("spectral_centroid_hz", p.spectral_centroid_hz)),
                bandwidth_hz=float(sig.get("bandwidth_hz", p.bandwidth_hz)),
                spectral_flatness=float(sig.get("spectral_flatness", p.spectral_flatness)),
                zcr=float(sig.get("zcr", p.zcr)),
                gain=new_gain,
                attack_s=p.attack_s,
                decay_s=p.decay_s,
                sustain=p.sustain,
                release_s=p.release_s,
                confidence=p.confidence,
            )
        )
    return refined


def _temporal_boundary_refine(
    prims: Sequence[RawAudioPrimitive],
    orig_wav_bytes: bytes,
) -> list[RawAudioPrimitive]:
    sr, samples = _decode_wav_python(orig_wav_bytes)
    frame_len = 128
    hop = 32
    refined: list[RawAudioPrimitive] = []
    for p in prims:
        pad_s = 0.03
        win_start_s = max(0.0, p.start_s - pad_s)
        win_end_s = min(float(samples.size) / float(sr), p.start_s + p.duration_s + pad_s)
        ws_idx = int(math.floor(win_start_s * float(sr)))
        we_idx = int(math.ceil(win_end_s * float(sr)))
        if we_idx - ws_idx < frame_len:
            refined.append(p)
            continue

        rms_vals: list[tuple[int, int, float]] = []
        pos = ws_idx
        while pos + frame_len <= we_idx:
            seg = samples[pos : pos + frame_len]
            rms_vals.append((pos, pos + frame_len, float(np.sqrt(np.mean(seg * seg)))))
            pos += hop
        if not rms_vals:
            refined.append(p)
            continue

        peak_rms = max(r[2] for r in rms_vals)
        thresh = max(0.012, peak_rms * 0.12)
        active = [r for r in rms_vals if r[2] >= thresh]
        if not active:
            refined.append(p)
            continue

        new_start_s = float(active[0][0]) / float(sr)
        new_end_s = float(active[-1][1]) / float(sr)
        new_dur_s = max(0.015, new_end_s - new_start_s)
        refined.append(
            RawAudioPrimitive(
                kind=p.kind,
                start_s=new_start_s,
                duration_s=new_dur_s,
                f0_hz=p.f0_hz,
                f1_hz=p.f1_hz,
                harmonics=p.harmonics,
                spectral_centroid_hz=p.spectral_centroid_hz,
                bandwidth_hz=p.bandwidth_hz,
                spectral_flatness=p.spectral_flatness,
                zcr=p.zcr,
                gain=p.gain,
                attack_s=min(p.attack_s, new_dur_s * 0.45),
                decay_s=p.decay_s,
                sustain=p.sustain,
                release_s=min(p.release_s, new_dur_s * 0.45),
                confidence=p.confidence,
            )
        )
    return refined


def _multi_peak_spectral_decompose(
    prims: Sequence[RawAudioPrimitive],
    orig_wav_bytes: bytes,
) -> list[RawAudioPrimitive]:
    """Iteratively peel up to 3 isolated spectral peaks from steady/harmonic segments."""
    sr, samples = _decode_wav_python(orig_wav_bytes)
    out: list[RawAudioPrimitive] = []
    for p in prims:
        if p.kind not in ("tone", "harmonic") or p.duration_s < 0.06:
            out.append(p)
            continue

        s_idx = min(samples.size - 1, max(0, int(math.floor(p.start_s * float(sr)))))
        e_idx = max(
            s_idx + 1, min(samples.size, int(math.ceil((p.start_s + p.duration_s) * float(sr))))
        )
        seg = samples[s_idx:e_idx]
        if seg.size < 128:
            out.append(p)
            continue

        flen, _, frames = _analyze_frames_py(seg, sr)
        if not frames:
            out.append(p)
            continue
        avg_mag = np.mean([fm["mag"] for fm in frames], axis=0).astype(np.float32)
        bin_hz = float(sr) / float(flen)
        min_bin = max(2, int(math.ceil(40.0 / bin_hz)))
        if min_bin >= avg_mag.size - 1:
            out.append(p)
            continue

        work = avg_mag.copy()
        work[:min_bin] = 0.0
        peaks: list[tuple[float, float]] = []
        first_peak = 0.0
        for _ in range(3):
            pk_bin = int(min_bin + int(np.argmax(work[min_bin:])))
            pk_val = float(work[pk_bin])
            if pk_val < 1e-4:
                break
            if not peaks:
                first_peak = pk_val
            elif pk_val < 0.25 * first_peak:
                break

            refined = float(pk_bin)
            if pk_bin > min_bin and pk_bin + 1 < avg_mag.size:
                y0, y1, y2 = (
                    float(avg_mag[pk_bin - 1]),
                    float(avg_mag[pk_bin]),
                    float(avg_mag[pk_bin + 1]),
                )
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-7:
                    refined = float(pk_bin) + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))

            f_hz = max(40.0, refined * bin_hz)
            peaks.append((f_hz, pk_val))
            lo = max(0, pk_bin - 2)
            hi = min(int(work.size), pk_bin + 3)
            work[lo:hi] = 0.0

        if len(peaks) < 2:
            out.append(p)
            continue

        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        sq_peak_sum = math.sqrt(sum(v * v for _, v in peaks))
        scale = (seg_rms * math.sqrt(2.0)) / max(1e-6, sq_peak_sum)
        for f_hz, pk_val in peaks:
            g = max(0.05, min(0.95, pk_val * scale))
            out.append(
                RawAudioPrimitive(
                    kind="tone",
                    start_s=p.start_s,
                    duration_s=p.duration_s,
                    f0_hz=f_hz,
                    f1_hz=f_hz,
                    harmonics=(1.0,),
                    spectral_centroid_hz=f_hz,
                    bandwidth_hz=60.0,
                    spectral_flatness=0.05,
                    zcr=min(1.0, 2.0 * f_hz / float(sr)),
                    gain=g,
                    attack_s=p.attack_s,
                    decay_s=p.decay_s,
                    sustain=p.sustain,
                    release_s=p.release_s,
                    confidence=p.confidence,
                )
            )
    return out


def _build_refined_event_ops(
    prims: Sequence[RawAudioPrimitive],
    *,
    tenant_id: str,
    scene_id: str,
    sample_rate: int,
    total_duration_s: float,
    id_prefix: str,
    obs_id: str,
    supersedes_ids: Sequence[str],
    lifecycle: NodeLifecycle = NodeLifecycle.VALIDATED,
    source_hypothesis_id: str | None = None,
) -> tuple[list[str], list[TransactionOperation]]:
    scope = Scope(tenant_id=tenant_id)
    prov = Provenance(created_by="audio_refiner", source_node="audio_refiner")
    ops: list[TransactionOperation] = []
    event_ids: list[str] = []
    entries: list[dict[str, Any]] = []

    for idx, prim in enumerate(prims):
        ev_id = f"{id_prefix}_{idx}"
        sound_form = _primitive_to_sound_node(prim, sound_id=f"{id_prefix}_snd_{idx}")
        placement = AudioPlacement(start_s=prim.start_s, duration_s=prim.duration_s, gain=prim.gain)
        ev_data: dict[str, Any] = {
            "scene_id": scene_id,
            "sound_form": sound_form.to_dict(),
            "placement": list(placement.as_tuple()),
            "track": 0,
            "sample_rate": sample_rate,
            "total_duration_s": total_duration_s,
            "features": {
                "kind": prim.kind,
                "f0_hz": prim.f0_hz,
                "f1_hz": prim.f1_hz,
                "spectral_centroid_hz": prim.spectral_centroid_hz,
                "bandwidth_hz": prim.bandwidth_hz,
                "spectral_flatness": prim.spectral_flatness,
                "zcr": prim.zcr,
            },
        }
        ev_node = EventNode(
            id=ev_id,
            scope=scope,
            provenance=prov,
            lifecycle=lifecycle,
            event_kind=f"acoustic_{prim.kind}",
            event_data=ev_data,
            event_timestamp=prim.start_s,
            confidence=prim.confidence,
            properties={"scene_id": scene_id, "refined": True},
        )
        ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
        ops.append(
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge=HCIREdge(
                    id=f"e_rid_{uuid.uuid4().hex[:10]}",
                    edge_type=HCIREdgeType.IDENTIFIES,
                    sources=[obs_id],
                    targets=[ev_id],
                    provenance=prov,
                ),
            )
        )
        if source_hypothesis_id is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_rhyp_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[ev_id],
                        targets=[source_hypothesis_id],
                        provenance=prov,
                    ),
                )
            )
        event_ids.append(ev_id)
        entries.append(
            {"id": ev_id, "start_s": prim.start_s, "end_s": prim.start_s + prim.duration_s}
        )

    if event_ids and supersedes_ids:
        # Link primary refined events -> all superseded initial events so originals remain intact.
        for tgt_id in supersedes_ids:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_rref_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.REFINES,
                        sources=[event_ids[0]],
                        targets=[tgt_id],
                        provenance=prov,
                    ),
                )
            )

    for i in range(len(entries)):
        a = entries[i]
        for j in range(i + 1, len(entries)):
            b = entries[j]
            overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
            if overlap > 0.01:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_rov_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.OVERLAPPING,
                            sources=[a["id"]],
                            targets=[b["id"]],
                            properties={"overlap_s": overlap},
                            provenance=prov,
                        ),
                    )
                )
            elif a["end_s"] <= b["start_s"] + 0.025 and j == i + 1:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_rbef_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.BEFORE,
                            sources=[a["id"]],
                            targets=[b["id"]],
                            properties={"gap_s": max(0.0, b["start_s"] - a["end_s"])},
                            provenance=prov,
                        ),
                    )
                )

    return event_ids, ops


class SymbolicAudioRefiner:
    """Bounded counterfactual refinement of symbolic acoustic decompositions."""

    def __init__(
        self,
        *,
        max_candidates: int = 7,
        residual_threshold: float = 0.030,
        assessor: AcousticStructureAssessor | None = None,
    ) -> None:
        self._max_candidates = max(1, min(8, int(max_candidates)))
        self._residual_threshold = float(residual_threshold)
        self._assessor = assessor or AcousticStructureAssessor()

    def _find_scene_anchors(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str,
    ) -> tuple[AudioObservationNode, list[EventNode]]:
        obs_node: AudioObservationNode | None = None
        for node in graph.all_nodes():
            if not isinstance(node, AudioObservationNode):
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            n_scene = node.raw_payload.get("scene_id") or node.properties.get("scene_id")
            if n_scene is not None and str(n_scene) != scene_id:
                continue
            if n_scene is None and scene_id != "default":
                continue
            obs_node = node
            break
        if obs_node is None:
            raise ValueError(
                f"No AudioObservationNode found for tenant_id={tenant_id!r}, scene_id={scene_id!r}"
            )

        projector = SymbolicAudioProjector()
        active = projector._collect_active_scene_events(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )
        events = [
            ev
            for ev in sorted(active.values(), key=lambda n: (_extract_placement(n)[0], n.id))
            if ev.event_kind != "acoustic_speech"
        ]
        return obs_node, events

    def refine_workspace(
        self,
        original_wav_bytes: bytes,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
        ground_truth_events: Sequence[GroundTruthAudioEvent | Mapping[str, Any]] | None = None,
        evidence_store: AudioEvidenceBlobStore | None = None,
        min_improvement: float = 0.01,
        run_discovery: bool = True,
        use_native: bool = True,
    ) -> AudioRefinementResult:
        """Evaluate bounded candidate decompositions in forks and commit winning refinement."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        run_id = uuid.uuid4().hex[:8]
        obs_node, initial_events = self._find_scene_anchors(
            workspace.graph, tenant_id=tenant_id, scene_id=scene_id
        )
        initial_ids = [ev.id for ev in initial_events]
        sr, samples = _decode_wav_python(original_wav_bytes)
        total_dur = float(samples.size) / float(sr)

        projector = SymbolicAudioProjector()
        baseline_ver = projector.verify_analysis_by_synthesis(
            original_wav_bytes,
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            ground_truth_events=ground_truth_events,
            use_native=use_native,
        )
        assert baseline_ver.metrics is not None
        baseline_metrics = baseline_ver.metrics
        baseline_score = _objective_score(baseline_metrics)
        baseline_prims = [_event_to_raw_primitive(ev) for ev in initial_events]

        # Build bounded candidate decomposition strategies (never mutating parent graph).
        candidate_specs: list[tuple[str, list[RawAudioPrimitive]]] = [("baseline", baseline_prims)]

        residual_prims = extract_residual_audio_primitives(
            original_wav_bytes,
            baseline_ver.synthesized_wav,
            residual_threshold=self._residual_threshold,
            min_duration_s=0.025,
            max_events=16,
            use_native=use_native,
        )
        if residual_prims:
            candidate_specs.append(
                ("residual_pursuit", list(baseline_prims) + list(residual_prims))
            )

        param_prims = _spectral_param_refine(
            baseline_prims, original_wav_bytes, baseline_ver.synthesized_wav, use_native=use_native
        )
        if param_prims:
            candidate_specs.append(("spectral_param_refine", param_prims))

        boundary_prims = _temporal_boundary_refine(baseline_prims, original_wav_bytes)
        if boundary_prims:
            candidate_specs.append(("temporal_boundary_refine", boundary_prims))

        multi_peak_prims = _multi_peak_spectral_decompose(boundary_prims, original_wav_bytes)
        if len(multi_peak_prims) != len(boundary_prims) or any(
            a.kind != b.kind for a, b in zip(multi_peak_prims, boundary_prims, strict=False)
        ):
            candidate_specs.append(("multi_peak_spectral_decompose", multi_peak_prims))

        _, _, sensitive_prims = _extract_audio_primitives(
            original_wav_bytes,
            energy_threshold=0.015,
            min_duration_s=0.015,
            max_events=64,
            use_native=use_native,
        )
        if sensitive_prims:
            candidate_specs.append(("sensitive_reextract", sensitive_prims))

        # Combined pass: tighten boundaries + refine parameters, then capture remaining spectral residual.
        combo_base = _spectral_param_refine(
            boundary_prims, original_wav_bytes, baseline_ver.synthesized_wav, use_native=use_native
        )
        if combo_base:
            tmp_branch_name = f"audio_combo_probe_{scene_id}_{run_id}"
            tmp_branch = workspace.fork(tmp_branch_name, mode=BranchMode.SIMULATION)
            try:
                _, probe_ops = _build_refined_event_ops(
                    combo_base,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    sample_rate=sr,
                    total_duration_s=total_dur,
                    id_prefix=f"snd_{scene_id}_probe_{run_id}",
                    obs_id=obs_node.id,
                    supersedes_ids=initial_ids,
                )
                tmp_branch.commit_operations(probe_ops, author="audio_refiner", tenant_id=tenant_id)
                probe_patch = SymbolicAudioProjector().project_diff(
                    tmp_branch.graph,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    sample_rate=sr,
                    full=True,
                )
                probe_wav = SymbolicAudioProjector().synthesize_patch(
                    probe_patch, use_native=use_native
                )
            finally:
                workspace.drop_branch(tmp_branch_name)

            combo_res = extract_residual_audio_primitives(
                original_wav_bytes,
                probe_wav,
                residual_threshold=self._residual_threshold,
                min_duration_s=0.025,
                max_events=16,
                use_native=use_native,
            )
            candidate_specs.append(
                ("combined_residual_and_param", list(combo_base) + list(combo_res))
            )

        candidate_specs = candidate_specs[: self._max_candidates]

        evaluated: list[
            tuple[str, str, list[RawAudioPrimitive], AudioVerificationMetrics, float]
        ] = [("cand_0", "baseline", baseline_prims, baseline_metrics, baseline_score)]

        for idx, (strategy, prims) in enumerate(candidate_specs[1:], start=1):
            cand_id = f"cand_{idx}"
            branch_name = f"audio_refine_{scene_id}_{run_id}_{idx}"
            branch = workspace.fork(branch_name, mode=BranchMode.SIMULATION)
            try:
                _, cand_ops = _build_refined_event_ops(
                    prims,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    sample_rate=sr,
                    total_duration_s=total_dur,
                    id_prefix=f"snd_{scene_id}_tmp_{run_id}_{idx}",
                    obs_id=obs_node.id,
                    supersedes_ids=initial_ids,
                )
                if cand_ops:
                    branch.commit_operations(cand_ops, author="audio_refiner", tenant_id=tenant_id)
                ver = SymbolicAudioProjector().verify_analysis_by_synthesis(
                    original_wav_bytes,
                    branch.graph,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    ground_truth_events=ground_truth_events,
                    use_native=use_native,
                )
                assert ver.metrics is not None
                score = _objective_score(ver.metrics)
                evaluated.append((cand_id, strategy, prims, ver.metrics, score))
            finally:
                workspace.drop_branch(branch_name)

        eligible = [
            cand
            for cand in evaluated[1:]
            if cand[3].acoustic_reconstruction_error
            <= baseline_metrics.acoustic_reconstruction_error + 0.01
        ]
        best_cand = min(eligible, key=lambda x: (x[4], len(x[2]))) if eligible else evaluated[0]
        improved = (
            best_cand[1] != "baseline" and (best_cand[4] + float(min_improvement)) < baseline_score
        )
        winner_cid = best_cand[0] if improved else "cand_0"
        winner_tuple = best_cand if improved else evaluated[0]

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(created_by="audio_refiner", source_node="audio_refiner")
        commit_ops: list[TransactionOperation] = []
        outcomes: list[RefinementCandidateOutcome] = []
        winner_hyp_id = ""

        for cand_id, strategy, prims, cand_metrics, score in evaluated:
            hyp_id = f"hyp_aud_{scene_id}_{run_id}_{cand_id}"
            selected = cand_id == winner_cid
            if selected:
                winner_hyp_id = hyp_id
                rej_reason: str | None = None
            elif strategy == "baseline" and improved:
                rej_reason = "superseded_by_lower_error_candidate"
            elif score + float(min_improvement) >= baseline_score and score < baseline_score:
                rej_reason = "below_min_improvement"
            else:
                rej_reason = "higher_objective_error"

            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED if selected else NodeLifecycle.ARCHIVED,
                claim=f"Audio decomposition strategy '{strategy}' achieves objective={score:.4f}",
                confidence=max(0.05, min(0.99, 1.0 - score)),
                properties={
                    "scene_id": scene_id,
                    "run_id": run_id,
                    "candidate_id": cand_id,
                    "strategy": strategy,
                    "primitives_count": len(prims),
                    "objective_score": float(score),
                    "selected": selected,
                    "rejection_reason": rej_reason,
                    "metrics": cand_metrics.to_dict(),
                },
            )
            commit_ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))
            commit_ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_htest_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.TESTS,
                        sources=[hyp_id],
                        targets=[obs_node.id],
                        provenance=prov,
                    ),
                )
            )
            commit_ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_heval_{uuid.uuid4().hex[:10]}",
                        edge_type=(HCIREdgeType.SUPPORTS if selected else HCIREdgeType.FALSIFIES),
                        sources=[obs_node.id],
                        targets=[hyp_id],
                        provenance=prov,
                    ),
                )
            )
            outcomes.append(
                RefinementCandidateOutcome(
                    candidate_id=cand_id,
                    strategy=strategy,
                    hypothesis_node_id=hyp_id,
                    primitives_count=len(prims),
                    metrics=cand_metrics,
                    objective_score=float(score),
                    selected=selected,
                    rejection_reason=rej_reason,
                )
            )

        refined_event_ids: list[str] = []
        if improved:
            refined_event_ids, ref_ops = _build_refined_event_ops(
                winner_tuple[2],
                tenant_id=tenant_id,
                scene_id=scene_id,
                sample_rate=sr,
                total_duration_s=total_dur,
                id_prefix=f"snd_{scene_id}_ref_{run_id}",
                obs_id=obs_node.id,
                supersedes_ids=initial_ids,
                lifecycle=NodeLifecycle.VALIDATED,
                source_hypothesis_id=winner_hyp_id,
            )
            commit_ops.extend(ref_ops)

        if commit_ops:
            workspace.commit_operations(commit_ops, author="audio_refiner", tenant_id=tenant_id)

        unknowns: list[UnknownAcousticStructure] = []
        if run_discovery:
            disc = self._assessor.commit_discoveries(
                workspace,
                original_wav_bytes,
                tenant_id=tenant_id,
                scene_id=scene_id,
                observation_id=obs_node.id,
                metrics=winner_tuple[3],
                evidence_store=evidence_store,
                use_native=use_native,
            )
            unknowns = disc.unknown_structures

        return AudioRefinementResult(
            run_id=run_id,
            observation_id=obs_node.id,
            baseline_metrics=baseline_metrics,
            selected_metrics=winner_tuple[3],
            selected_strategy=winner_tuple[1],
            improved=improved,
            candidates=outcomes,
            refined_event_ids=refined_event_ids,
            unknown_structures=unknowns,
            operations=commit_ops,
        )


__all__ = [
    "AudioRefinementResult",
    "RefinementCandidateOutcome",
    "SymbolicAudioRefiner",
]
