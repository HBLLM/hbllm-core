"""Symbolic Sound Graph -> Real-Time Soundscape Projector & Spectral Verification.

Projects HCIR acoustic ``EventNode`` subgraphs (and ``AcousticConceptNode`` /
``GroundedConceptNode`` prototype ``sound_ast`` forms) into ``AudioPatch`` delta
frames, synthesizes PCM16 WAV buffers via Rust DSP ALUs, and computes
analysis-by-synthesis spectral residuals.
"""

from __future__ import annotations

import io
import math
import uuid
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.audio.de_renderer import _decode_wav_python, _encode_wav_python
from hbllm.hcir.grounding.audio.metrics import evaluate_audio_verification
from hbllm.hcir.grounding.audio.native_speech import synthesize_text_speech
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioEventOrigin,
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    AudioVerificationMetrics,
    GroundTruthAudioEvent,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    GroundedConceptNode,
    HCIREdgeType,
    NodeLifecycle,
    PredictionErrorNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class AudioSynthesisVerificationResult:
    """Result of comparing synthesized symbolic audio against an original WAV clip."""

    residual: float
    passed: bool
    threshold: float
    synthesized_wav: bytes
    prediction_error_op: TransactionOperation | None = None
    metrics: AudioVerificationMetrics | None = None


def _extract_placement(node: EventNode) -> tuple[float, float, float, float, float]:
    raw = node.event_data.get("placement")
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        vals = list(raw) + [0.0, 0.25, 0.6, 0.0, 0.0]
        return (
            float(vals[0]),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
            float(vals[4]),
        )
    return (float(node.event_timestamp), 0.25, 0.6, 0.0, 0.0)


def _resolve_base_sound(
    graph: CognitiveGraph,
    node: EventNode,
    *,
    allow_default_tone_fallback: bool = False,
) -> SoundNode | None:
    sound_form = node.event_data.get("sound_form")
    if isinstance(sound_form, dict) and "op" in sound_form:
        base = SoundNode.from_dict(sound_form)
        slots = node.event_data.get("slots")
        return base.substitute_slots(slots) if isinstance(slots, dict) else base

    for edge in graph.edges_from(node.id):
        if edge.edge_type != HCIREdgeType.INSTANCE_OF:
            continue
        for tgt_id in edge.targets:
            concept = graph.get_node(tgt_id)
            if concept is None:
                continue
            # MM-042: Honor owner_principal_id ACL on prototypes before resolving sound_ast.
            n_owner = str(
                getattr(node.scope, "owner_principal_id", None)
                or node.properties.get("owner_principal_id")
                or ""
            ).strip()
            c_owner = str(
                getattr(concept.scope, "owner_principal_id", None)
                or concept.properties.get("owner_principal_id")
                or ""
            ).strip()
            if c_owner and c_owner != n_owner:
                continue
            if isinstance(concept, AcousticConceptNode):
                sound_ast = concept.properties.get("sound_ast")
                if isinstance(sound_ast, dict) and "op" in sound_ast:
                    base = SoundNode.from_dict(sound_ast)
                    slots = node.event_data.get("slots")
                    return base.substitute_slots(slots) if isinstance(slots, dict) else base
            elif isinstance(concept, GroundedConceptNode):
                sound_ast = concept.feature_prototype.get("sound_ast")
                if isinstance(sound_ast, dict) and "op" in sound_ast:
                    base = SoundNode.from_dict(sound_ast)
                    slots = node.event_data.get("slots")
                    return base.substitute_slots(slots) if isinstance(slots, dict) else base

    if allow_default_tone_fallback:
        return SoundNode(op=SoundOp.TONE, id=node.id, f0_hz=440.0)
    return None


def _flatten_sound_node(
    node: SoundNode,
    base_start_s: float,
    base_dur_s: float,
    base_gain: float,
    pitch_shift_st: float,
    out: list[dict[str, Any]],
) -> None:
    pl = node.placement
    start_s = base_start_s + (pl.start_s if pl is not None else 0.0)
    dur_s = pl.duration_s if pl is not None else base_dur_s
    gain = base_gain * (pl.gain if pl is not None else 1.0)
    shift_st = pitch_shift_st + (pl.pitch_shift_semitones if pl is not None else 0.0)
    pitch_mult = 2.0 ** (shift_st / 12.0) if abs(shift_st) > 1e-6 else 1.0

    if node.op == SoundOp.MIX:
        for child in node.children:
            _flatten_sound_node(child, start_s, dur_s, gain, shift_st, out)
        return

    if node.op == SoundOp.SEQUENCE:
        cursor = start_s
        for child in node.children:
            cdur = (
                child.placement.duration_s
                if child.placement is not None
                else max(0.05, dur_s / max(1, len(node.children)))
            )
            _flatten_sound_node(child, cursor, cdur, gain, shift_st, out)
            cursor += cdur + float(node.step_s or 0.0)
        return

    if node.op == SoundOp.REPEAT and node.children:
        count = max(0, int(node.count or 0))
        step = float(node.step_s or dur_s)
        for i in range(count):
            for child in node.children:
                _flatten_sound_node(child, start_s + i * step, dur_s, gain, shift_st, out)
        return

    if node.op == SoundOp.SPEECH:
        return

    env = node.envelope
    f0 = float(node.f0_hz or 440.0) * pitch_mult
    f1 = float(node.f1_hz or f0) * pitch_mult
    out.append(
        {
            "kind": node.op.value,
            "start_s": max(0.0, start_s),
            "duration_s": max(0.01, dur_s),
            "f0_hz": f0,
            "f1_hz": f1,
            "harmonics": [float(h) for h in (node.harmonics or (1.0,))],
            "spectral_centroid_hz": float(node.spectral_centroid_hz or f0),
            "bandwidth_hz": float(node.bandwidth_hz or 200.0),
            "gain": max(0.0, min(1.0, gain)),
            "attack_s": float(env.attack_s if env else 0.01),
            "decay_s": float(env.decay_s if env else 0.05),
            "sustain": float(env.sustain if env else 0.7),
            "release_s": float(env.release_s if env else 0.05),
        }
    )


def _adsr_curve(
    n_samples: int, sr: int, attack_s: float, decay_s: float, sustain: float, release_s: float
) -> np.ndarray:
    dur = float(n_samples) / float(sr)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    a = max(0.001, min(dur * 0.5, attack_s))
    r = max(0.001, min(dur * 0.5, release_s))
    d = max(0.0, min(max(0.0, dur - a - r), decay_s))
    s = max(0.05, min(1.0, sustain))

    env = np.full(n_samples, s, dtype=np.float32)
    mask_a = t < a
    env[mask_a] = t[mask_a] / a
    if d > 1e-5:
        mask_d = (t >= a) & (t < a + d)
        env[mask_d] = 1.0 - ((t[mask_d] - a) / d) * (1.0 - s)
    mask_r = t > (dur - r)
    env[mask_r] = s * np.clip((dur - t[mask_r]) / r, 0.0, 1.0)
    return env


def _synthesize_python(
    flat_prims: list[dict[str, Any]], sample_rate: int, total_duration_s: float
) -> bytes:
    max_end = max(
        (float(p["start_s"]) + float(p["duration_s"]) for p in flat_prims),
        default=0.0,
    )
    dur = max(0.05, total_duration_s, max_end)
    total_samples = max(1, int(math.ceil(dur * sample_rate)))
    out = np.zeros(total_samples, dtype=np.float32)

    for idx, p in enumerate(flat_prims):
        s_idx = min(total_samples, max(0, int(round(p["start_s"] * sample_rate))))
        n_samp = max(1, int(round(p["duration_s"] * sample_rate)))
        e_idx = min(total_samples, s_idx + n_samp)
        length = e_idx - s_idx
        if length <= 0:
            continue
        gain = float(p["gain"])
        kind = p["kind"]
        if kind == "noise":
            rng = np.random.default_rng(1009 + idx)
            white = rng.uniform(-1.0, 1.0, size=length).astype(np.float32)
            # Simple FFT bandpass
            fc = max(80.0, min(sample_rate * 0.45, float(p["spectral_centroid_hz"])))
            bw = max(60.0, float(p["bandwidth_hz"]))
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(length, d=1.0 / sample_rate)
            filt = np.exp(-0.5 * ((freqs - fc) / max(30.0, bw * 0.5)) ** 2)
            filtered = np.fft.irfft(spec * filt, n=length).astype(np.float32)
            rms = float(np.sqrt(np.mean(filtered * filtered))) or 1e-5
            env = _adsr_curve(
                length, sample_rate, p["attack_s"], p["decay_s"], p["sustain"], p["release_s"]
            )
            out[s_idx:e_idx] += filtered * ((gain * 0.707) / rms) * env
            continue

        t = np.arange(length, dtype=np.float32) / float(sample_rate)
        dur_p = float(length) / float(sample_rate)
        f0 = max(40.0, float(p["f0_hz"]))
        f1 = max(40.0, float(p["f1_hz"])) if kind == "chirp" else f0
        if kind == "chirp":
            phase = 2.0 * math.pi * (f0 * t + 0.5 * ((f1 - f0) / max(1e-5, dur_p)) * (t**2))
            sig = np.sin(phase)
        elif kind == "pulse":
            sig = np.sin(2.0 * math.pi * f0 * t) * np.exp(-t * 32.0)
        elif kind == "harmonic":
            harms = p.get("harmonics") or [1.0]
            norm = max(1.0, math.sqrt(sum(float(w) * float(w) for w in harms)))
            sig = np.zeros(length, dtype=np.float32)
            for h_idx, w in enumerate(harms):
                mult = h_idx + 1
                if f0 * mult < sample_rate * 0.48:
                    sig += float(w) * np.sin(2.0 * math.pi * f0 * mult * t)
            sig /= norm
        else:
            sig = np.sin(2.0 * math.pi * f0 * t)

        if kind != "pulse":
            sig *= _adsr_curve(
                length, sample_rate, p["attack_s"], p["decay_s"], p["sustain"], p["release_s"]
            )
        out[s_idx:e_idx] += sig * gain

    out = np.clip(out, -1.0, 1.0)
    pcm16 = np.round(out * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _compute_audio_residual_python(wav_a_bytes: bytes, wav_b_bytes: bytes) -> float:
    sr_a, a = _decode_wav_python(wav_a_bytes)
    sr_b, b = _decode_wav_python(wav_b_bytes)
    # MM-045: Resample wav_b to sr_a before spectral residual comparison when rates differ.
    if sr_b != sr_a and b.size > 0 and sr_b > 0:
        new_len = max(1, int(round(b.size * (float(sr_a) / float(sr_b)))))
        x_old = np.linspace(0.0, 1.0, num=b.size, endpoint=True)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=True)
        b = np.interp(x_new, x_old, b.astype(np.float32)).astype(np.float32)
    max_len = max(a.size, b.size)
    pa = np.zeros(max_len, dtype=np.float32)
    pb = np.zeros(max_len, dtype=np.float32)
    pa[: a.size] = a
    pb[: b.size] = b

    frame_len = 512 if max_len >= 512 else 64
    hop = max(16, frame_len // 2)
    hann = np.hanning(frame_len).astype(np.float32)
    diff_sum = 0.0
    total_sum = 0.0
    pos = 0
    while pos < max_len:
        fa = np.zeros(frame_len, dtype=np.float32)
        fb = np.zeros(frame_len, dtype=np.float32)
        end = min(max_len, pos + frame_len)
        fa[: end - pos] = pa[pos:end]
        fb[: end - pos] = pb[pos:end]
        ma = np.abs(np.fft.rfft(fa * hann))[1:] * (2.0 / float(frame_len))
        mb = np.abs(np.fft.rfft(fb * hann))[1:] * (2.0 / float(frame_len))
        la = np.log1p(12.0 * ma)
        lb = np.log1p(12.0 * mb)
        diff_sum += float(np.sum(np.abs(la - lb)))
        total_sum += float(np.sum(la + lb))
        if end == max_len:
            break
        pos += hop
    if total_sum < 1e-6:
        return 0.0
    return float(max(0.0, min(1.0, diff_sum / total_sum)))


def _compute_audio_residual(wav_a_bytes: bytes, wav_b_bytes: bytes, *, use_native: bool) -> float:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            return float(hbllm_perception_rs.compute_audio_residual(wav_a_bytes, wav_b_bytes))
        except ImportError:
            pass
    return _compute_audio_residual_python(wav_a_bytes, wav_b_bytes)


class SymbolicAudioProjector:
    """Projects HCIR acoustic events into ``AudioPatch`` diffs and synthesized WAVs."""

    def __init__(self) -> None:
        self._seq_by_scene: dict[tuple[str, str], int] = {}
        self._rev_by_scene: dict[tuple[str, str], int] = {}
        self._state_by_scene: dict[
            tuple[str, str], dict[str, tuple[str, tuple[float, float, float, float, float]]]
        ] = {}

    def reset_scene(self, tenant_id: str, scene_id: str = "default") -> None:
        self._state_by_scene.pop((tenant_id, scene_id), None)
        self._rev_by_scene.pop((tenant_id, scene_id), None)

    def _assemble_composite_sound(
        self,
        graph: CognitiveGraph,
        ev: EventNode,
        children_by_parent: dict[str, list[EventNode]],
        visited: set[str],
    ) -> SoundNode | None:
        visited.add(ev.id)
        base = _resolve_base_sound(graph, ev)
        kids = children_by_parent.get(ev.id, [])
        if not kids:
            return base

        parent_pl = _extract_placement(ev)
        children: list[SoundNode] = [base] if base is not None else []
        for child in sorted(kids, key=lambda n: (float(n.event_timestamp), n.id)):
            if child.id in visited:
                continue
            child_sound = self._assemble_composite_sound(graph, child, children_by_parent, visited)
            if child_sound is None:
                continue
            cpl = _extract_placement(child)
            offset_s = float(child.event_data.get("local_offset_s", cpl[0] - parent_pl[0]))
            children.append(
                SoundNode(
                    op=child_sound.op,
                    id=child.id,
                    f0_hz=child_sound.f0_hz,
                    f1_hz=child_sound.f1_hz,
                    harmonics=child_sound.harmonics,
                    spectral_centroid_hz=child_sound.spectral_centroid_hz,
                    bandwidth_hz=child_sound.bandwidth_hz,
                    text=child_sound.text,
                    lang=child_sound.lang,
                    speaker_id=child_sound.speaker_id,
                    count=child_sound.count,
                    step_s=child_sound.step_s,
                    envelope=child_sound.envelope,
                    placement=AudioPlacement(start_s=offset_s, duration_s=cpl[1], gain=cpl[2]),
                    children=child_sound.children,
                    metadata=child_sound.metadata,
                )
            )
        return SoundNode(op=SoundOp.MIX, id=ev.id, children=tuple(children))

    def _collect_active_scene_events(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str,
        include_unknown: bool = False,
    ) -> dict[str, EventNode]:
        active_events: dict[str, EventNode] = {}
        for node in graph.all_nodes():
            if not isinstance(node, EventNode):
                continue
            if node.lifecycle in (NodeLifecycle.FORGOTTEN, NodeLifecycle.ARCHIVED):
                continue
            if not node.event_kind.startswith("acoustic_"):
                continue
            if node.event_kind == "acoustic_unknown" and not (
                include_unknown and isinstance(node.event_data.get("sound_form"), Mapping)
            ):
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            node_scene = node.event_data.get("scene_id") or node.properties.get("scene_id")
            if node_scene is not None and str(node_scene) != scene_id:
                continue
            if node_scene is None and scene_id != "default":
                continue
            active_events[node.id] = node

        # Exclude events superseded by an active REFINES successor while keeping originals in HCIR.
        superseded: set[str] = set()
        for eid in active_events:
            for edge in graph.edges_from(eid):
                if edge.edge_type != HCIREdgeType.REFINES:
                    continue
                for tgt_id in edge.targets:
                    if tgt_id in active_events and tgt_id != eid:
                        superseded.add(tgt_id)
        for sup_id in superseded:
            active_events.pop(sup_id, None)
        return active_events

    def project_diff(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        sample_rate: int = 16000,
        sim_branch: str = "main",
        full: bool = False,
        include_unknown: bool = False,
    ) -> AudioPatch:
        """Compute an incremental (or full) ``AudioPatch`` from ``graph`` for ``tenant_id``."""
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        prev_state = {} if full else dict(self._state_by_scene.get(key, {}))

        active_events = self._collect_active_scene_events(
            graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            include_unknown=include_unknown,
        )

        parent_of: dict[str, str] = {}
        children_by_parent: dict[str, list[EventNode]] = {}
        for eid, ev in active_events.items():
            for edge in graph.edges_from(eid):
                if edge.edge_type != HCIREdgeType.PART_OF:
                    continue
                for tgt_id in edge.targets:
                    if tgt_id in active_events and tgt_id != eid:
                        parent_of[eid] = tgt_id
                        children_by_parent.setdefault(tgt_id, []).append(ev)
                        break
                if eid in parent_of:
                    break

        root_events = [ev for eid, ev in active_events.items() if eid not in parent_of]
        root_events.sort(key=lambda n: (_extract_placement(n)[0], n.id))

        inferred_sr = sample_rate
        inferred_dur = 0.0
        for ev in root_events:
            if ev.event_data.get("sample_rate"):
                inferred_sr = int(ev.event_data["sample_rate"])
            if ev.event_data.get("total_duration_s"):
                inferred_dur = max(inferred_dur, float(ev.event_data["total_duration_s"]))
            pl = _extract_placement(ev)
            inferred_dur = max(inferred_dur, pl[0] + pl[1])

        ops: list[AudioPatchOp] = []
        if full:
            ops.append(AudioPatchOp(op=AudioPatchOpType.CLEAR))

        new_state: dict[str, tuple[str, tuple[float, float, float, float, float]]] = {}
        for ev in root_events:
            composite = self._assemble_composite_sound(graph, ev, children_by_parent, set())
            if composite is None:
                continue
            chash = composite.content_hash()
            placement = _extract_placement(ev)
            track = int(ev.event_data.get("track", 0))
            new_state[ev.id] = (chash, placement)

            prev = prev_state.get(ev.id)
            if full or prev is None or prev[0] != chash:
                ops.append(
                    AudioPatchOp(
                        op=AudioPatchOpType.UPSERT,
                        id=ev.id,
                        track=track,
                        placement=placement,
                        node=composite.to_dict(),
                    )
                )
            elif prev[1] != placement:
                ops.append(
                    AudioPatchOp(
                        op=AudioPatchOpType.MODULATE,
                        id=ev.id,
                        placement=placement,
                    )
                )

        if not full:
            for old_id in sorted(prev_state):
                if old_id not in new_state:
                    ops.append(AudioPatchOp(op=AudioPatchOpType.REMOVE, id=old_id))

        self._state_by_scene[key] = new_state
        base_rev = 0 if full else self._rev_by_scene.get(key, 0)
        target_rev = (base_rev + 1) if ops else base_rev
        self._rev_by_scene[key] = target_rev

        return AudioPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=seq,
            ops=tuple(ops),
            sample_rate=inferred_sr,
            duration_s=inferred_dur,
            sim_branch=sim_branch,
            base_revision=base_rev,
            target_revision=target_rev,
            event_origin=AudioEventOrigin.HCIR_PROJECTION,
        )

    def synthesize_patch(
        self, patch: AudioPatch, *, use_native: bool = True, synthesize_speech: bool = False
    ) -> bytes:
        """Synthesize an ``AudioPatch`` into 16-bit PCM WAV bytes."""
        # MM-043: Reject incremental patches targeting base_revision > 0 without CLEAR/base state.
        if patch.base_revision > 0 and not any(op.op == AudioPatchOpType.CLEAR for op in patch.ops):
            has_incremental = any(
                op.op in (AudioPatchOpType.MODULATE, AudioPatchOpType.REMOVE) for op in patch.ops
            )
            if has_incremental and not any(op.op == AudioPatchOpType.UPSERT for op in patch.ops):
                raise ValueError(
                    f"Cannot apply incremental AudioPatch (base_revision={patch.base_revision}) without base state"
                )
        materialized: dict[
            str, tuple[int, tuple[float, float, float, float, float], SoundNode]
        ] = {}
        for op in patch.ops:
            if op.op == AudioPatchOpType.CLEAR:
                materialized.clear()
            elif op.op == AudioPatchOpType.REMOVE and op.id:
                materialized.pop(op.id, None)
            elif op.op == AudioPatchOpType.UPSERT and op.id and op.node is not None:
                pl = op.placement or (0.0, 0.25, 0.6, 0.0, 0.0)
                materialized[op.id] = (op.track, pl, SoundNode.from_dict(op.node))
            elif op.op == AudioPatchOpType.MODULATE and op.id and op.id in materialized:
                track, _, snode = materialized[op.id]
                pl = op.placement or (0.0, 0.25, 0.6, 0.0, 0.0)
                materialized[op.id] = (track, pl, snode)

        flat_prims: list[dict[str, Any]] = []
        speech_items: list[tuple[float, float, str]] = []

        def _collect_speech(snode: SoundNode, start_s: float, dur_s: float, gain: float) -> None:
            if snode.op == SoundOp.SPEECH and snode.text and snode.text.strip():
                speech_items.append((max(0.0, start_s), gain, snode.text.strip()))
                return
            if snode.op == SoundOp.MIX and snode.children:
                for ch in snode.children:
                    _collect_speech(ch, start_s, dur_s, gain)
            elif snode.op == SoundOp.SEQUENCE and snode.children:
                cursor = start_s
                for ch in snode.children:
                    cdur = float(
                        ch.placement.duration_s
                        if ch.placement
                        else max(0.05, dur_s / len(snode.children))
                    )
                    _collect_speech(ch, cursor, cdur, gain)
                    cursor += cdur + float(snode.step_s or 0.0)
            elif snode.op == SoundOp.REPEAT and snode.children:
                step = float(snode.step_s or dur_s)
                for idx_r in range(max(0, int(snode.count or 0))):
                    for ch in snode.children:
                        _collect_speech(ch, start_s + idx_r * step, dur_s, gain)

        for _, (_, pl, snode) in sorted(materialized.items(), key=lambda kv: (kv[1][1][0], kv[0])):
            _flatten_sound_node(snode, pl[0], pl[1], pl[2], pl[4], flat_prims)
            if synthesize_speech:
                _collect_speech(snode, pl[0], pl[1], pl[2])

        sr = max(1000, int(patch.sample_rate))
        total_dur = max(0.05, float(patch.duration_s))
        if use_native:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                base_wav = bytes(
                    hbllm_perception_rs.synthesize_audio_primitives(
                        flat_prims, sample_rate=sr, total_duration_s=total_dur
                    )
                )
            except ImportError:
                base_wav = _synthesize_python(flat_prims, sr, total_dur)
        else:
            base_wav = _synthesize_python(flat_prims, sr, total_dur)

        if not synthesize_speech or not speech_items:
            return base_wav

        _, base_samples = _decode_wav_python(base_wav)
        buf = base_samples.astype(np.float32).copy()
        for sp_start, sp_gain, sp_text in speech_items:
            sp_sr_req = max(8000, sr)
            sp_wav = synthesize_text_speech(sp_text, sample_rate=sp_sr_req, use_native=use_native)
            sp_sr, sp_pcm = _decode_wav_python(sp_wav)
            # MM-045: Resample mismatched speech sample rate explicitly before mixing.
            if sp_sr != sr and sp_pcm.size > 0:
                new_len = max(1, int(round(sp_pcm.size * (float(sr) / float(sp_sr)))))
                x_old = np.linspace(0.0, 1.0, num=sp_pcm.size, endpoint=True)
                x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=True)
                sp_pcm = np.interp(x_new, x_old, sp_pcm.astype(np.float32)).astype(np.float32)
            st_idx = max(0, int(round(sp_start * sr)))
            needed = st_idx + int(sp_pcm.size)
            if needed > buf.size:
                buf = np.pad(buf, (0, needed - buf.size))
            buf[st_idx:needed] += sp_pcm * float(sp_gain)
        peak = float(np.max(np.abs(buf))) if buf.size else 0.0
        if peak > 1.0:
            buf = buf / peak
        return _encode_wav_python(buf, sr)

    def verify_analysis_by_synthesis(
        self,
        original_wav_bytes: bytes,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        threshold: float = 0.35,
        ground_truth_events: Sequence[GroundTruthAudioEvent | Mapping[str, Any]] | None = None,
        predicted_semantic_labels: Mapping[str, str] | None = None,
        energy_threshold: float = 0.03,
        use_native: bool = True,
    ) -> AudioSynthesisVerificationResult:
        """Re-synthesize the symbolic sound graph and emit ``PredictionErrorNode`` if residual > threshold."""
        sr, samples = _decode_wav_python(original_wav_bytes)
        orig_dur = float(samples.size) / float(sr)

        helper = SymbolicAudioProjector()
        active_events = helper._collect_active_scene_events(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )
        predicted_list = [
            ev
            for ev in sorted(active_events.values(), key=lambda n: (_extract_placement(n)[0], n.id))
            if ev.event_kind != "acoustic_speech"
        ]
        patch = helper.project_diff(
            graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            sample_rate=sr,
            full=True,
        )
        if patch.duration_s < orig_dur:
            patch = AudioPatch(
                tenant_id=patch.tenant_id,
                scene_id=patch.scene_id,
                seq=patch.seq,
                ops=patch.ops,
                sample_rate=sr,
                duration_s=orig_dur,
                sim_branch=patch.sim_branch,
            )

        synthesized_wav = helper.synthesize_patch(patch, use_native=use_native)
        metrics = evaluate_audio_verification(
            original_wav_bytes,
            synthesized_wav,
            predicted_events=predicted_list,
            ground_truth_events=ground_truth_events,
            predicted_semantic_labels=predicted_semantic_labels,
            energy_threshold=energy_threshold,
            use_native=use_native,
        )
        residual = metrics.acoustic_reconstruction_error
        passed = residual <= float(threshold)

        pred_op: TransactionOperation | None = None
        if not passed:
            err_node = PredictionErrorNode(
                id=f"pe_aud_{scene_id}_{uuid.uuid4().hex[:8]}",
                scope=Scope(tenant_id=tenant_id),
                provenance=Provenance(
                    created_by="audio_analysis_by_synthesis",
                    source_node="audio_analysis_by_synthesis",
                ),
                prediction_id=f"soundscape:{scene_id}",
                predicted_value={"scene_id": scene_id, "ops_count": len(patch.ops)},
                observed_value={"sample_rate": sr, "duration_s": orig_dur},
                delta=residual,
                error_magnitude=min(1.0, residual),
                suspected_cause="symbolic_audio_reconstruction_residual_exceeded",
                properties={
                    "scene_id": scene_id,
                    "threshold": float(threshold),
                    "temporal_reconstruction_error": metrics.temporal_reconstruction_error,
                },
            )
            pred_op = TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err_node)

        return AudioSynthesisVerificationResult(
            residual=residual,
            passed=passed,
            threshold=float(threshold),
            synthesized_wav=synthesized_wav,
            prediction_error_op=pred_op,
            metrics=metrics,
        )
