"""Emergent, label-independent acoustic symbol discovery and representation invariance/discriminability.

Implements bottom-up clustering and matching of observed acoustic structures into
``AcousticConceptNode``s without predefined phoneme inventories, neural networks, or
assumed semantic labels (``semantic_label=None`` at discovery time).
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.audio.de_renderer import _decode_wav_python
from hbllm.hcir.grounding.audio.evidence_store import AudioEvidenceBlobStore
from hbllm.hcir.grounding.audio.metrics import extract_audio_window_signature
from hbllm.hcir.grounding.audio.projector import (
    SymbolicAudioProjector,
    _extract_placement,
    _resolve_base_sound,
)
from hbllm.hcir.grounding.contracts.audio_scene import AudioPlacement, SoundNode, SoundOp
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    AudioObservationNode,
    HCIREdgeType,
    NodeLifecycle,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


class MotifRepresentationMode(StrEnum):
    """Feature normalization regimes for testing invariance vs. discriminability separately."""

    RAW_ABSOLUTE = "raw_absolute"
    OVER_NORMALIZED = "over_normalized"
    BALANCED_EMERGENT = "balanced_emergent"


_MODE_WEIGHTS: dict[MotifRepresentationMode, dict[str, float]] = {
    MotifRepresentationMode.RAW_ABSOLUTE: {
        "abs_log_f0": 2.4,
        "abs_log_centroid": 2.2,
        "abs_log_bandwidth": 1.2,
        "abs_log_dur": 2.4,
        "abs_rms_mean_norm": 3.2,
        "band_0": 1.0,
        "band_1": 1.0,
        "band_2": 1.0,
        "band_3": 1.0,
        "delta_log_f0": 1.0,
        "spectral_flatness": 1.0,
        "event_count_norm": 0.8,
    },
    MotifRepresentationMode.OVER_NORMALIZED: {
        # Deliberately strips absolute pitch, bands, timbre width, flatness, and duration.
        "delta_log_f0": 1.0,
        "attack_ratio": 0.9,
        "release_ratio": 0.9,
        "crest_norm": 0.8,
        "spectral_flux": 0.8,
    },
    MotifRepresentationMode.BALANCED_EMERGENT: {
        # Gain-invariant, softly shift/tempo-tolerant relative spectral & temporal topology.
        "delta_log_f0": 1.85,
        "spectral_flatness": 1.85,
        "spectral_flux": 1.10,
        "bw_to_centroid": 1.25,
        "soft_log_centroid": 1.25,
        "band_0": 1.25,
        "band_1": 1.25,
        "band_2": 1.25,
        "band_3": 1.25,
        "attack_ratio": 0.95,
        "release_ratio": 0.95,
        "crest_norm": 1.20,
        "event_count_norm": 2.20,
        "overlap_ratio": 2.40,
        "spectral_heterogeneity": 2.50,
        "soft_log_dur": 0.45,
        "step_ratio": 1.50,
    },
}


@dataclass(frozen=True)
class AcousticMotifDescriptor:
    """Extracted multi-view descriptor of an acoustic observation before concept assignment."""

    source_scene_id: str
    observation_id: str
    event_ids: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    relative_spectral_pattern: dict[str, float]
    absolute_spectral_pattern: dict[str, float]
    temporal_pattern: dict[str, float]
    relative_energy_pattern: dict[str, float]
    sound_ast: dict[str, Any] = field(default_factory=dict)

    def to_feature_map(self) -> dict[str, float]:
        merged: dict[str, float] = {}
        merged.update(self.relative_spectral_pattern)
        merged.update(self.absolute_spectral_pattern)
        merged.update(self.temporal_pattern)
        merged.update(self.relative_energy_pattern)
        return merged

    def to_structure_dict(self) -> dict[str, Any]:
        return {
            "relative_spectral_pattern": dict(self.relative_spectral_pattern),
            "absolute_spectral_pattern": dict(self.absolute_spectral_pattern),
            "temporal_pattern": dict(self.temporal_pattern),
            "relative_energy_pattern": dict(self.relative_energy_pattern),
        }


@dataclass(frozen=True)
class MotifMatchResult:
    """Nearest-prototype matching result with explicit OOD and uncertainty reporting."""

    matched_concept_id: str | None
    distance: float
    affinity: float
    novelty_score: float
    membership_uncertainty: float
    candidate_matches: tuple[str, ...]
    is_ood: bool


@dataclass(frozen=True)
class MotifConsolidationResult:
    """Pure transactional output of bottom-up acoustic symbol consolidation."""

    discovered_concept_ids: list[str]
    updated_concept_ids: list[str]
    assigned_event_links: list[tuple[str, str]]
    operations: list[TransactionOperation]


def _structure_to_feature_map(struct: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for section in (
        "relative_spectral_pattern",
        "absolute_spectral_pattern",
        "temporal_pattern",
        "relative_energy_pattern",
    ):
        part = struct.get(section)
        if isinstance(part, Mapping):
            for k, v in part.items():
                if isinstance(v, (int, float)):
                    out[str(k)] = float(v)
    if not out:
        for k, v in struct.items():
            if isinstance(v, (int, float)):
                out[str(k)] = float(v)
    return out


def motif_distance(
    struct_a: Mapping[str, Any] | AcousticMotifDescriptor,
    struct_b: Mapping[str, Any] | AcousticMotifDescriptor,
    *,
    mode: MotifRepresentationMode = MotifRepresentationMode.BALANCED_EMERGENT,
) -> float:
    """Compute weighted normalized Euclidean distance under the selected representation mode."""
    map_a = (
        struct_a.to_feature_map()
        if isinstance(struct_a, AcousticMotifDescriptor)
        else _structure_to_feature_map(struct_a)
    )
    map_b = (
        struct_b.to_feature_map()
        if isinstance(struct_b, AcousticMotifDescriptor)
        else _structure_to_feature_map(struct_b)
    )
    weights = _MODE_WEIGHTS[mode]
    sq_sum = 0.0
    w_sum = 0.0
    for key, w in weights.items():
        if key in map_a and key in map_b:
            diff = float(map_a[key]) - float(map_b[key])
            sq_sum += w * diff * diff
            w_sum += w
    if w_sum <= 1e-9:
        return 1.0
    return math.sqrt(sq_sum / w_sum)


def _mean_feature_dict(dicts: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not dicts:
        return {}
    keys = sorted({k for d in dicts for k in d})
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if k in d]
        if vals:
            out[k] = sum(vals) / float(len(vals))
    return out


class EmergentAcousticSymbolLearner:
    """Discovers reusable, unlabeled ``AcousticConceptNode``s bottom-up from observations."""

    def extract_scene_motif(
        self,
        wav_bytes: bytes,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        evidence_store: AudioEvidenceBlobStore | None = None,
        use_native: bool = True,
    ) -> AcousticMotifDescriptor:
        """Extract a multi-view structural motif descriptor for a scene's active audio events."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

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

        obs_id = obs_node.id if obs_node is not None else f"aud_obs_{scene_id}"
        audio_hash = (
            obs_node.audio_hash
            if obs_node is not None and obs_node.audio_hash
            else hashlib.sha256(wav_bytes).hexdigest()
        )
        base_ref = (
            evidence_store.put_wav(tenant_id, wav_bytes)
            if evidence_store is not None
            else (
                str(obs_node.properties.get("evidence_ref") or f"audio_hash://{audio_hash[:24]}")
                if obs_node is not None
                else f"audio_hash://{audio_hash[:24]}"
            )
        )

        sr, samples = _decode_wav_python(wav_bytes)
        clip_dur = max(0.05, float(samples.size) / float(sr))

        projector = SymbolicAudioProjector()
        active_map = projector._collect_active_scene_events(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )
        events = [
            ev
            for ev in sorted(active_map.values(), key=lambda n: (_extract_placement(n)[0], n.id))
            if ev.event_kind != "acoustic_speech"
        ]

        if not events:
            win_sigs = [
                extract_audio_window_signature(wav_bytes, 0.0, clip_dur, use_native=use_native)
            ]
            spans = [(0.0, clip_dur)]
            ev_ids: tuple[str, ...] = ()
            sound_ast = SoundNode(op=SoundOp.TONE, f0_hz=440.0).to_dict()
        else:
            win_sigs = []
            spans = []
            child_sounds: list[SoundNode] = []
            for ev in events:
                pl = _extract_placement(ev)
                s = max(0.0, float(pl[0]))
                d = max(0.02, float(pl[1]))
                e = min(clip_dur, s + d)
                if e <= s:
                    e = min(clip_dur, s + 0.02)
                win_sigs.append(
                    extract_audio_window_signature(wav_bytes, s, e, use_native=use_native)
                )
                spans.append((s, e))
                base_sn = _resolve_base_sound(graph, ev)
                child_sounds.append(
                    SoundNode(
                        op=base_sn.op,
                        id=base_sn.id or ev.id,
                        f0_hz=base_sn.f0_hz,
                        f1_hz=base_sn.f1_hz,
                        harmonics=base_sn.harmonics,
                        spectral_centroid_hz=base_sn.spectral_centroid_hz,
                        bandwidth_hz=base_sn.bandwidth_hz,
                        envelope=base_sn.envelope,
                        placement=AudioPlacement(start_s=s - spans[0][0], duration_s=d, gain=pl[2]),
                    )
                )
            ev_ids = tuple(ev.id for ev in events)
            if len(child_sounds) == 1:
                sound_ast = child_sounds[0].to_dict()
            else:
                sound_ast = SoundNode(op=SoundOp.MIX, children=tuple(child_sounds)).to_dict()

        # Aggregate per-event signatures weighted by event RMS energy.
        weights = [max(1e-4, float(ws.get("rms_peak", 0.1))) for ws in win_sigs]
        w_tot = sum(weights)
        norm_w = [w / w_tot for w in weights]

        def _wmean(key: str, default: float = 0.0) -> float:
            return sum(
                nw * float(ws.get(key, default)) for nw, ws in zip(norm_w, win_sigs, strict=True)
            )

        mean_bands = [0.0, 0.0, 0.0, 0.0]
        for nw, ws in zip(norm_w, win_sigs, strict=True):
            b = list(ws.get("band_ratios") or [0.25, 0.25, 0.25, 0.25])
            for bi in range(4):
                mean_bands[bi] += nw * float(b[bi] if bi < len(b) else 0.0)
        b_sum = max(1e-6, sum(mean_bands))
        mean_bands = [v / b_sum for v in mean_bands]

        f0_active = [
            float(ws.get("f0_hz", 0.0)) for ws in win_sigs if float(ws.get("f0_hz", 0.0)) >= 40.0
        ]
        mean_f0 = (
            sum(f0_active) / float(len(f0_active))
            if f0_active
            else _wmean("spectral_centroid_hz", 200.0)
        )
        mean_centroid = max(40.0, _wmean("spectral_centroid_hz", 440.0))
        mean_bw = max(20.0, _wmean("bandwidth_hz", 100.0))
        d_log_f0 = max(-1.2, min(1.2, _wmean("delta_log_f0", 0.0) * 0.75))
        flatness = max(0.0, min(1.0, _wmean("spectral_flatness", 0.1)))
        flux = max(0.0, min(1.0, _wmean("spectral_flux", 0.1)))
        attack_ratio = max(0.0, min(1.0, _wmean("attack_ratio", 0.1)))
        release_ratio = max(0.0, min(1.0, _wmean("release_ratio", 0.1)))
        crest_norm = max(0.0, min(1.0, (_wmean("crest_factor", 1.4) - 1.0) / 8.0))
        rms_mean = _wmean("rms_mean", 0.2)

        active_span_total = sum(max(0.01, e - s) for s, e in spans)
        overall_start = spans[0][0]
        overall_end = max(e for _, e in spans)
        total_span = max(0.02, overall_end - overall_start)

        overlap_pairs = 0
        total_pairs = max(1, (len(spans) * (len(spans) - 1)) // 2)
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                if min(spans[i][1], spans[j][1]) - max(spans[i][0], spans[j][0]) > 0.02:
                    overlap_pairs += 1
        overlap_ratio = float(overlap_pairs) / float(total_pairs) if len(spans) >= 2 else 0.0

        steps = [
            max(0.0, spans[i + 1][0] - spans[i][0]) / total_span for i in range(len(spans) - 1)
        ]
        step_ratio = sum(steps) / float(len(steps)) if steps else 0.0

        if len(win_sigs) >= 2:
            ev_flats = [float(ws.get("spectral_flatness", 0.1)) for ws in win_sigs]
            ev_lcents = [
                (math.log10(max(40.0, float(ws.get("spectral_centroid_hz", 440.0)))) - 1.6) / 2.2
                for ws in win_sigs
            ]
            ev_dlog = [float(ws.get("delta_log_f0", 0.0)) for ws in win_sigs]
            mf = sum(ev_flats) / float(len(ev_flats))
            mlc = sum(ev_lcents) / float(len(ev_lcents))
            mdl = sum(ev_dlog) / float(len(ev_dlog))
            std_f = math.sqrt(sum((v - mf) ** 2 for v in ev_flats) / float(len(ev_flats)))
            std_lc = math.sqrt(sum((v - mlc) ** 2 for v in ev_lcents) / float(len(ev_lcents)))
            std_dl = math.sqrt(sum((v - mdl) ** 2 for v in ev_dlog) / float(len(ev_dlog)))
            spectral_heterogeneity = min(1.5, 2.0 * std_f + 1.5 * std_lc + 0.8 * std_dl)
        else:
            spectral_heterogeneity = 0.0

        log_centroid_scaled = max(0.0, min(1.5, (math.log10(mean_centroid) - 1.6) / 2.2))
        log_dur_scaled = max(0.0, min(1.2, (math.log10(max(0.02, active_span_total)) + 2.0) / 3.0))

        rel_spec = {
            "delta_log_f0": d_log_f0,
            "spectral_flatness": flatness,
            "spectral_flux": flux,
            "bw_to_centroid": max(0.0, min(1.5, mean_bw / mean_centroid)),
            "soft_log_centroid": log_centroid_scaled,
            "spectral_heterogeneity": spectral_heterogeneity,
            "band_0": mean_bands[0],
            "band_1": mean_bands[1],
            "band_2": mean_bands[2],
            "band_3": mean_bands[3],
        }
        abs_spec = {
            "abs_log_f0": max(0.0, min(1.5, (math.log10(max(40.0, mean_f0)) - 1.6) / 2.2)),
            "abs_log_centroid": log_centroid_scaled,
            "abs_log_bandwidth": max(0.0, min(1.5, (math.log10(mean_bw) - 1.3) / 2.2)),
            "abs_log_dur": log_dur_scaled,
            "abs_rms_mean_norm": max(0.0, min(1.5, rms_mean * 3.0)),
        }
        temp_pat = {
            "attack_ratio": attack_ratio,
            "release_ratio": release_ratio,
            "event_count_norm": min(1.0, float(len(spans)) / 5.0),
            "overlap_ratio": overlap_ratio,
            "soft_log_dur": log_dur_scaled,
            "step_ratio": step_ratio,
        }
        energy_pat = {
            "crest_norm": crest_norm,
        }
        refs = (
            base_ref,
            AudioEvidenceBlobStore.make_segment_ref(base_ref, overall_start, overall_end),
        )
        return AcousticMotifDescriptor(
            source_scene_id=scene_id,
            observation_id=obs_id,
            event_ids=ev_ids,
            evidence_refs=refs,
            relative_spectral_pattern=rel_spec,
            absolute_spectral_pattern=abs_spec,
            temporal_pattern=temp_pat,
            relative_energy_pattern=energy_pat,
            sound_ast=sound_ast,
        )

    def match_motif(
        self,
        descriptor: AcousticMotifDescriptor,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        mode: MotifRepresentationMode = MotifRepresentationMode.BALANCED_EMERGENT,
        match_distance_threshold: float = 0.28,
        ood_novelty_threshold: float = 0.56,
    ) -> MotifMatchResult:
        """Match an extracted motif descriptor against existing ``AcousticConceptNode``s."""
        concepts = [
            node
            for node in graph.all_nodes()
            if isinstance(node, AcousticConceptNode)
            and node.scope.tenant_id == tenant_id
            and node.lifecycle != NodeLifecycle.FORGOTTEN
            and bool(node.structure)
        ]
        if not concepts:
            return MotifMatchResult(
                matched_concept_id=None,
                distance=1.0,
                affinity=0.0,
                novelty_score=1.0,
                membership_uncertainty=1.0,
                candidate_matches=(),
                is_ood=True,
            )

        scored: list[tuple[str, float, float, float]] = []
        for c in concepts:
            dist = motif_distance(descriptor, c.structure, mode=mode)
            sharpness = float((c.membership_model or {}).get("sharpness", 4.5))
            aff = math.exp(-sharpness * dist)
            nov = 1.0 - math.exp(-3.0 * dist)
            scored.append((c.id, dist, aff, nov))

        scored.sort(key=lambda t: t[1])
        best_id, best_dist, best_aff, best_nov = scored[0]

        active_affs = [t[2] for t in scored[:5] if t[2] >= 0.05]
        if len(active_affs) >= 2:
            s_aff = sum(active_affs)
            probs = [a / s_aff for a in active_affs]
            ent = -sum(p * math.log(max(1e-12, p)) for p in probs)
            norm_ent = ent / math.log(float(len(probs)))
        else:
            norm_ent = 0.0
        membership_unc = max(0.0, min(1.0, 0.70 * (1.0 - best_aff) + 0.30 * norm_ent))
        candidates = tuple(t[0] for t in scored[:4] if t[2] >= 0.20)
        is_ood = (best_dist > float(match_distance_threshold)) or (
            best_nov > float(ood_novelty_threshold)
        )
        return MotifMatchResult(
            matched_concept_id=None if is_ood else best_id,
            distance=best_dist,
            affinity=best_aff,
            novelty_score=best_nov,
            membership_uncertainty=membership_unc,
            candidate_matches=candidates,
            is_ood=is_ood,
        )

    def consolidate_descriptors(
        self,
        descriptors: Sequence[AcousticMotifDescriptor],
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        mode: MotifRepresentationMode = MotifRepresentationMode.BALANCED_EMERGENT,
        cluster_distance_threshold: float = 0.24,
        min_exemplars: int = 2,
    ) -> MotifConsolidationResult:
        """Cluster recurring descriptors into unlabeled ``AcousticConceptNode`` proposals."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        existing = [
            node
            for node in graph.all_nodes()
            if isinstance(node, AcousticConceptNode)
            and node.scope.tenant_id == tenant_id
            and node.lifecycle != NodeLifecycle.FORGOTTEN
            and bool(node.structure)
        ]

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="emergent_acoustic_symbol_learner",
            source_node="emergent_acoustic_symbol_learner",
        )
        ops: list[TransactionOperation] = []
        discovered_ids: list[str] = []
        updated_ids: list[str] = []
        assigned_links: list[tuple[str, str]] = []

        unmatched: list[AcousticMotifDescriptor] = []
        updated_map: dict[str, list[AcousticMotifDescriptor]] = {}

        for desc in descriptors:
            best_c: AcousticConceptNode | None = None
            best_d = float("inf")
            for c in existing:
                d = motif_distance(desc, c.structure, mode=mode)
                if d < best_d:
                    best_d = d
                    best_c = c
            if best_c is not None and best_d <= float(cluster_distance_threshold):
                updated_map.setdefault(best_c.id, []).append(desc)
                for ev_id in desc.event_ids:
                    if graph.get_node(ev_id) is None:
                        continue
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_ainst_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.INSTANCE_OF,
                                sources=[ev_id],
                                targets=[best_c.id],
                                weight=max(0.1, 1.0 - best_d),
                                provenance=prov,
                            ),
                        )
                    )
                    assigned_links.append((ev_id, best_c.id))
            else:
                unmatched.append(desc)

        # Update matched existing AcousticConceptNodes with new exemplars (never touching observations).
        existing_by_id = {c.id: c for c in existing}
        for cid, group in updated_map.items():
            old = existing_by_id[cid]
            new_refs = list(old.exemplar_refs)
            for desc in group:
                for ref in desc.evidence_refs:
                    if ref not in new_refs:
                        new_refs.append(ref)
            old_struct = _structure_to_feature_map(old.structure)
            old_n = max(1, int(old.observation_count))
            all_n = old_n + len(group)
            merged_rel = dict(old.structure.get("relative_spectral_pattern") or {})
            for k in group[0].relative_spectral_pattern:
                mean_new = sum(d.relative_spectral_pattern.get(k, 0.0) for d in group)
                merged_rel[k] = (
                    float(merged_rel.get(k, old_struct.get(k, 0.0))) * float(old_n) + mean_new
                ) / float(all_n)
            new_struct = dict(old.structure)
            new_struct["relative_spectral_pattern"] = merged_rel
            updated_node = old.model_copy(
                update={
                    "structure": new_struct,
                    "exemplar_refs": new_refs,
                    "observation_count": all_n,
                }
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=updated_node))
            updated_ids.append(cid)

        # Greedy prototype clustering over remaining unmatched descriptors.
        clusters: list[tuple[dict[str, Any], list[AcousticMotifDescriptor]]] = []
        for desc in unmatched:
            best_idx: int | None = None
            best_dist = float("inf")
            for idx, (centroid, _) in enumerate(clusters):
                d = motif_distance(desc, centroid, mode=mode)
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx is not None and best_dist <= float(cluster_distance_threshold):
                _, members = clusters[best_idx]
                members.append(desc)
                centroid_struct = {
                    "relative_spectral_pattern": _mean_feature_dict(
                        [m.relative_spectral_pattern for m in members]
                    ),
                    "absolute_spectral_pattern": _mean_feature_dict(
                        [m.absolute_spectral_pattern for m in members]
                    ),
                    "temporal_pattern": _mean_feature_dict([m.temporal_pattern for m in members]),
                    "relative_energy_pattern": _mean_feature_dict(
                        [m.relative_energy_pattern for m in members]
                    ),
                }
                clusters[best_idx] = (centroid_struct, members)
            else:
                clusters.append((desc.to_structure_dict(), [desc]))

        for centroid_struct, members in clusters:
            if len(members) < max(1, int(min_exemplars)):
                continue
            dists = [motif_distance(m, centroid_struct, mode=mode) for m in members]
            mean_d = sum(dists) / float(len(dists))
            std_d = math.sqrt(sum((d - mean_d) ** 2 for d in dists) / float(len(dists)))
            radius = max(0.18, min(0.60, mean_d + 2.0 * std_d + 0.08))

            sig_digest = hashlib.sha256(
                f"{tenant_id}:{mode.value}:{sorted(centroid_struct['relative_spectral_pattern'].items())}:{members[0].observation_id}".encode()
            ).hexdigest()[:10]
            concept_id = f"acoustic:sym_{sig_digest}"

            ex_refs: list[str] = []
            for m in members:
                for ref in m.evidence_refs:
                    if ref not in ex_refs:
                        ex_refs.append(ref)

            # Label-independent discovered concept (semantic_label=None).
            concept = AcousticConceptNode(
                id=concept_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                label="",
                definition="",
                domain="acoustic",
                sound_type="emergent_motif",
                observation_count=len(members),
                exemplar_refs=ex_refs,
                structure=centroid_struct,
                membership_model={
                    "mode": mode.value,
                    "radius": float(radius),
                    "sharpness": 4.5,
                    "exemplar_count": len(members),
                },
                grounding_evidence=[],
                semantic_label=None,
                properties={
                    "sound_ast": dict(members[0].sound_ast),
                    "discovered_emergent": True,
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=concept))
            discovered_ids.append(concept_id)

            for m in members:
                anchors = list(m.event_ids) if m.event_ids else [m.observation_id]
                for aid in anchors:
                    if graph.get_node(aid) is None:
                        continue
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_aex_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.EXEMPLAR_OF,
                                sources=[aid],
                                targets=[concept_id],
                                provenance=prov,
                            ),
                        )
                    )
                    assigned_links.append((aid, concept_id))

        return MotifConsolidationResult(
            discovered_concept_ids=discovered_ids,
            updated_concept_ids=updated_ids,
            assigned_event_links=assigned_links,
            operations=ops,
        )

    def commit_consolidation(
        self,
        workspace: Any,
        descriptors: Sequence[AcousticMotifDescriptor],
        *,
        tenant_id: str,
        mode: MotifRepresentationMode = MotifRepresentationMode.BALANCED_EMERGENT,
        cluster_distance_threshold: float = 0.24,
        min_exemplars: int = 2,
    ) -> MotifConsolidationResult:
        """Cluster descriptors and commit discovered ``AcousticConceptNode``s transactionally."""
        result = self.consolidate_descriptors(
            descriptors,
            workspace.graph,
            tenant_id=tenant_id,
            mode=mode,
            cluster_distance_threshold=cluster_distance_threshold,
            min_exemplars=min_exemplars,
        )
        if result.operations:
            workspace.commit_operations(
                result.operations,
                author="emergent_acoustic_symbol_learner",
                tenant_id=tenant_id,
            )
        return result


__all__ = [
    "AcousticMotifDescriptor",
    "EmergentAcousticSymbolLearner",
    "MotifConsolidationResult",
    "MotifMatchResult",
    "MotifRepresentationMode",
    "motif_distance",
]
