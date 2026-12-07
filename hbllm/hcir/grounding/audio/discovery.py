"""Decoupled novelty, membership uncertainty, grounding uncertainty, and UnknownAcousticStructure discovery.

Separates reconstruction error from structural novelty, concept membership uncertainty,
and independent grounding uncertainty so novel yet well-reconstructed sounds are still
explicitly surfaced as ``UnknownAcousticStructure`` rather than mislabeled.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.audio.evidence_store import AudioEvidenceBlobStore
from hbllm.hcir.grounding.audio.metrics import extract_audio_window_signature
from hbllm.hcir.grounding.audio.projector import (
    SymbolicAudioProjector,
    _extract_placement,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioVerificationMetrics,
    SoundNode,
    SoundOp,
    UnknownAcousticStructure,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    AudioObservationNode,
    EventNode,
    HCIREdgeType,
    HCIRNode,
    NodeLifecycle,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_STRUCTURAL_KEYS: tuple[str, ...] = (
    "log_centroid",
    "log_bandwidth",
    "spectral_flatness",
    "delta_log_f0",
    "spectral_flux",
    "attack_ratio",
    "release_ratio",
    "crest_norm",
    "log_dur",
    "band_0",
    "band_1",
    "band_2",
    "band_3",
)


@dataclass(frozen=True)
class AcousticDiscoveryResult:
    """Pure output of ``AcousticStructureAssessor.assess_scene``."""

    observation_id: str
    unknown_structures: list[UnknownAcousticStructure]
    operations: list[TransactionOperation]
    event_assessments: list[dict[str, Any]]
    evidence_blob_ref: str | None = None


def build_structural_vector(
    acoustic_sig: Mapping[str, Any],
    temporal_sig: Mapping[str, Any],
) -> dict[str, float]:
    """Normalize acoustic + temporal window descriptors into bounded domain-blind coordinates."""
    centroid = float(acoustic_sig.get("spectral_centroid_hz", 440.0))
    bw = float(acoustic_sig.get("bandwidth_hz", 100.0))
    flatness = float(acoustic_sig.get("spectral_flatness", 0.1))
    d_log_f0 = float(acoustic_sig.get("delta_log_f0", 0.0))
    flux = float(acoustic_sig.get("spectral_flux", 0.0))
    crest = float(acoustic_sig.get("crest_factor", 1.4))
    bands = list(acoustic_sig.get("band_ratios") or [0.25, 0.25, 0.25, 0.25])
    while len(bands) < 4:
        bands.append(0.0)

    attack_ratio = float(temporal_sig.get("attack_ratio", 0.1))
    release_ratio = float(temporal_sig.get("release_ratio", 0.1))
    dur_s = max(0.01, float(temporal_sig.get("duration_s", 0.25)))

    return {
        "log_centroid": max(0.0, min(1.5, (math.log10(max(40.0, centroid)) - 1.6) / 2.2)),
        "log_bandwidth": max(0.0, min(1.5, (math.log10(max(20.0, bw)) - 1.3) / 2.2)),
        "spectral_flatness": max(0.0, min(1.0, flatness)),
        "delta_log_f0": max(-1.0, min(1.0, 0.5 * d_log_f0)),
        "spectral_flux": max(0.0, min(1.0, flux)),
        "attack_ratio": max(0.0, min(1.0, attack_ratio)),
        "release_ratio": max(0.0, min(1.0, release_ratio)),
        "crest_norm": max(0.0, min(1.0, (crest - 1.0) / 8.0)),
        "log_dur": max(0.0, min(1.2, (math.log10(dur_s) + 2.0) / 3.0)),
        "band_0": float(bands[0]),
        "band_1": float(bands[1]),
        "band_2": float(bands[2]),
        "band_3": float(bands[3]),
    }


def _sound_node_structural_vector(snode: SoundNode, default_dur: float = 0.25) -> dict[str, float]:
    """Derive structural coordinates from a prototype ``SoundNode`` when explicit structure is absent."""
    pl = snode.placement
    dur = pl.duration_s if pl is not None else default_dur
    env = snode.envelope
    att_r = min(0.5, (env.attack_s if env else 0.01) / max(0.01, dur))
    rel_r = min(0.5, (env.release_s if env else 0.05) / max(0.01, dur))
    f0 = float(snode.f0_hz or snode.spectral_centroid_hz or 440.0)
    f1 = float(snode.f1_hz or f0)
    centroid = float(snode.spectral_centroid_hz or (0.5 * (f0 + f1)))
    if snode.op == SoundOp.HARMONIC and len(snode.harmonics) > 1:
        num = sum((idx + 1) * f0 * w for idx, w in enumerate(snode.harmonics))
        den = max(1e-6, sum(snode.harmonics))
        centroid = num / den
        flux = 0.08
    elif snode.op == SoundOp.CHIRP:
        flux = 0.35
    elif snode.op == SoundOp.NOISE:
        flux = 0.45
    else:
        flux = 0.05
    bw = float(snode.bandwidth_hz or (1200.0 if snode.op == SoundOp.NOISE else 80.0))
    flatness = 0.7 if snode.op == SoundOp.NOISE else 0.06
    d_log = math.log(f1 / f0) if f0 >= 40.0 and f1 >= 40.0 else 0.0

    bands = [0.0, 0.0, 0.0, 0.0]
    if snode.op == SoundOp.HARMONIC and len(snode.harmonics) > 1:
        weights = [max(0.0, float(w)) for w in snode.harmonics]
        wsum = max(1e-6, sum(weights))
        for idx, w in enumerate(weights):
            freq = f0 * (idx + 1)
            b_idx = 0 if freq < 300.0 else (1 if freq < 1000.0 else (2 if freq < 3000.0 else 3))
            bands[b_idx] += w / wsum
    else:
        b_idx = (
            0 if centroid < 300.0 else (1 if centroid < 1000.0 else (2 if centroid < 3000.0 else 3))
        )
        bands[b_idx] = 1.0

    return build_structural_vector(
        {
            "spectral_centroid_hz": centroid,
            "bandwidth_hz": bw,
            "spectral_flatness": flatness,
            "delta_log_f0": d_log,
            "spectral_flux": flux,
            "crest_factor": 3.5 if snode.op == SoundOp.PULSE else 1.45,
            "band_ratios": bands,
        },
        {"attack_ratio": att_r, "release_ratio": rel_r, "duration_s": dur},
    )


def _concept_structural_vector(concept: AcousticConceptNode) -> dict[str, float] | None:
    struct = concept.structure or {}
    if struct:
        spec = struct.get("relative_spectral_pattern")
        temp = struct.get("temporal_pattern")
        if isinstance(spec, Mapping) or isinstance(temp, Mapping):
            merged_spec = dict(spec) if isinstance(spec, Mapping) else {}
            merged_temp = dict(temp) if isinstance(temp, Mapping) else {}
            if isinstance(struct.get("relative_energy_pattern"), Mapping):
                merged_spec.setdefault(
                    "crest_factor",
                    float(struct["relative_energy_pattern"].get("crest_factor", 1.4)),
                )
            return build_structural_vector(merged_spec, merged_temp)
        if any(k in struct for k in _STRUCTURAL_KEYS):
            return {k: float(struct[k]) for k in _STRUCTURAL_KEYS if k in struct}

    sound_ast = concept.properties.get("sound_ast")
    if isinstance(sound_ast, Mapping) and "op" in sound_ast:
        return _sound_node_structural_vector(SoundNode.from_dict(sound_ast))
    return None


def _structural_distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    keys = [k for k in _STRUCTURAL_KEYS if k in a and k in b]
    if not keys:
        return 1.0
    sq_sum = sum((float(a[k]) - float(b[k])) ** 2 for k in keys)
    return math.sqrt(sq_sum / float(len(keys)))


def _count_independent_grounding_evidence(
    graph: CognitiveGraph,
    node_ids: Sequence[str],
) -> int:
    """Count non-acoustic independent evidence nodes linked via cross-modal or causal edges."""
    target_edges = {
        HCIREdgeType.CORRELATES_WITH,
        HCIREdgeType.CAUSES,
        HCIREdgeType.SUPPORTS,
        HCIREdgeType.TESTS,
        HCIREdgeType.REPLICATES,
    }
    evidence_neighbors: set[str] = set()
    node_set = set(node_ids)
    for nid in node_ids:
        for edge in list(graph.edges_from(nid)) + list(graph.edges_to(nid)):
            if edge.edge_type not in target_edges:
                continue
            for cand_id in list(edge.sources) + list(edge.targets):
                if cand_id in node_set:
                    continue
                node: HCIRNode | None = graph.get_node(cand_id)
                if node is None:
                    continue
                if isinstance(node, AudioObservationNode):
                    continue
                if isinstance(node, EventNode) and node.event_kind.startswith("acoustic_"):
                    continue
                evidence_neighbors.add(cand_id)
    return len(evidence_neighbors)


class AcousticStructureAssessor:
    """Assesses acoustic events for novelty, membership/grounding uncertainty, and unknown structures."""

    def __init__(
        self,
        *,
        reconstruction_error_threshold: float = 0.35,
        novelty_threshold: float = 0.45,
        membership_uncertainty_threshold: float = 0.55,
        min_primitive_confidence: float = 0.60,
        match_affinity_floor: float = 0.25,
    ) -> None:
        self._recon_thresh = float(reconstruction_error_threshold)
        self._novelty_thresh = float(novelty_threshold)
        self._membership_thresh = float(membership_uncertainty_threshold)
        self._min_conf = float(min_primitive_confidence)
        self._match_floor = float(match_affinity_floor)

    def assess_scene(
        self,
        wav_bytes: bytes,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        observation_id: str | None = None,
        metrics: AudioVerificationMetrics | None = None,
        evidence_store: AudioEvidenceBlobStore | None = None,
        use_native: bool = True,
    ) -> AcousticDiscoveryResult:
        """Assess active acoustic events cleanly without mutating ``graph``."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        obs_node: AudioObservationNode | None = None
        if observation_id is not None:
            cand = graph.get_node(observation_id)
            if isinstance(cand, AudioObservationNode):
                obs_node = cand
        if obs_node is None:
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

        projector = SymbolicAudioProjector()
        active_events = projector._collect_active_scene_events(
            graph, tenant_id=tenant_id, scene_id=scene_id, include_unknown=False
        )
        acoustic_events = [
            ev
            for ev in sorted(active_events.values(), key=lambda n: (_extract_placement(n)[0], n.id))
            if ev.event_kind != "acoustic_speech"
        ]

        if metrics is None:
            ver = projector.verify_analysis_by_synthesis(
                wav_bytes,
                graph,
                tenant_id=tenant_id,
                scene_id=scene_id,
                threshold=self._recon_thresh,
                use_native=use_native,
            )
            metrics = ver.metrics

        seg_err_map = (
            {m.segment_id: float(m.acoustic_error) for m in metrics.segment_measurements}
            if metrics is not None
            else {}
        )
        global_recon_err = (
            float(metrics.acoustic_reconstruction_error) if metrics is not None else 0.0
        )

        known_concepts: list[tuple[AcousticConceptNode, dict[str, float]]] = []
        for node in graph.all_nodes():
            if not isinstance(node, AcousticConceptNode):
                continue
            if node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            vec = _concept_structural_vector(node)
            if vec is not None:
                known_concepts.append((node, vec))

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="acoustic_structure_assessor",
            source_node="acoustic_structure_assessor",
        )

        unknowns: list[UnknownAcousticStructure] = []
        ops: list[TransactionOperation] = []
        assessments: list[dict[str, Any]] = []

        for ev in acoustic_events:
            pl = _extract_placement(ev)
            start_s = float(pl[0])
            dur_s = max(0.01, float(pl[1]))
            end_s = start_s + dur_s

            raw_sig = extract_audio_window_signature(
                wav_bytes, start_s, end_s, use_native=use_native
            )
            bands = raw_sig.get("band_ratios") or [0.25, 0.25, 0.25, 0.25]
            acoustic_signature: dict[str, float] = {
                "rms_mean": float(raw_sig.get("rms_mean", 0.0)),
                "rms_peak": float(raw_sig.get("rms_peak", 0.0)),
                "crest_factor": float(raw_sig.get("crest_factor", 1.0)),
                "f0_hz": float(raw_sig.get("f0_hz", 0.0)),
                "f1_hz": float(raw_sig.get("f1_hz", 0.0)),
                "delta_log_f0": float(raw_sig.get("delta_log_f0", 0.0)),
                "spectral_centroid_hz": float(raw_sig.get("spectral_centroid_hz", 0.0)),
                "bandwidth_hz": float(raw_sig.get("bandwidth_hz", 40.0)),
                "spectral_flatness": float(raw_sig.get("spectral_flatness", 0.0)),
                "zcr": float(raw_sig.get("zcr", 0.0)),
                "peak_to_mean_ratio": float(raw_sig.get("peak_to_mean_ratio", 0.0)),
                "spectral_flux": float(raw_sig.get("spectral_flux", 0.0)),
                "band_0": float(bands[0]) if len(bands) > 0 else 0.0,
                "band_1": float(bands[1]) if len(bands) > 1 else 0.0,
                "band_2": float(bands[2]) if len(bands) > 2 else 0.0,
                "band_3": float(bands[3]) if len(bands) > 3 else 0.0,
            }
            temporal_signature: dict[str, float] = {
                "start_s": start_s,
                "duration_s": dur_s,
                "attack_ratio": float(raw_sig.get("attack_ratio", 0.1)),
                "release_ratio": float(raw_sig.get("release_ratio", 0.1)),
            }

            obs_vec = build_structural_vector(
                {**acoustic_signature, "band_ratios": bands}, temporal_signature
            )
            recon_error = seg_err_map.get(ev.id, global_recon_err)

            if not known_concepts:
                novelty_score = 1.0
                membership_uncertainty = 1.0
                candidate_matches: tuple[str, ...] = ()
                top_concept: AcousticConceptNode | None = None
                max_affinity = 0.0
            else:
                scored: list[tuple[str, float, float, AcousticConceptNode]] = []
                for concept, c_vec in known_concepts:
                    dist = _structural_distance(obs_vec, c_vec)
                    nov_k = 1.0 - math.exp(-3.2 * dist)
                    sharpness = float((concept.membership_model or {}).get("sharpness", 4.0))
                    aff_k = math.exp(-sharpness * dist)
                    scored.append((concept.id, nov_k, aff_k, concept))
                scored.sort(key=lambda item: item[2], reverse=True)
                novelty_score = min(item[1] for item in scored)
                max_affinity = scored[0][2]
                top_concept = scored[0][3]

                active_affs = [item[2] for item in scored[:5] if item[2] >= 0.05]
                if len(active_affs) >= 2:
                    s_aff = sum(active_affs)
                    probs = [a / s_aff for a in active_affs]
                    ent = -sum(p * math.log(max(1e-12, p)) for p in probs)
                    norm_ent = ent / math.log(float(len(probs)))
                else:
                    norm_ent = 0.0

                if max_affinity < 1e-6:
                    membership_uncertainty = 1.0
                else:
                    membership_uncertainty = max(
                        0.0, min(1.0, 0.70 * (1.0 - max_affinity) + 0.30 * norm_ent)
                    )
                candidate_matches = tuple(
                    item[0] for item in scored[:5] if item[2] >= self._match_floor
                )

            cross_modal_count = _count_independent_grounding_evidence(graph, (ev.id, obs_id))
            concept_ev_count = (
                len(top_concept.grounding_evidence)
                if (top_concept is not None and max_affinity >= self._match_floor)
                else 0
            )
            total_grounding = cross_modal_count + concept_ev_count
            grounding_uncertainty = 1.0 / (1.0 + 0.75 * float(total_grounding))

            reasons: list[str] = []
            if recon_error > self._recon_thresh:
                reasons.append("high_reconstruction_error")
            if novelty_score > self._novelty_thresh:
                reasons.append("novel_structural_pattern")
            if (
                membership_uncertainty > self._membership_thresh
                and "novel_structural_pattern" not in reasons
            ):
                reasons.append("ambiguous_concept_membership")
            if float(ev.confidence if ev.confidence is not None else 1.0) < self._min_conf:
                reasons.append("low_primitive_confidence")

            seg_ref = AudioEvidenceBlobStore.make_segment_ref(base_ref, start_s, end_s)
            assessments.append(
                {
                    "event_id": ev.id,
                    "reconstruction_error": recon_error,
                    "novelty_score": novelty_score,
                    "membership_uncertainty": membership_uncertainty,
                    "grounding_uncertainty": grounding_uncertainty,
                    "candidate_matches": list(candidate_matches),
                    "reasons": list(reasons),
                }
            )

            if not reasons:
                continue

            struct_digest = hashlib.sha256(
                f"{obs_id}:{ev.id}:{start_s:.4f}:{end_s:.4f}".encode()
            ).hexdigest()[:10]
            struct_id = f"unk_{scene_id}_{struct_digest}"
            unk = UnknownAcousticStructure(
                observation_id=obs_id,
                structure_id=struct_id,
                acoustic_signature=acoustic_signature,
                temporal_signature=temporal_signature,
                reconstruction_error=recon_error,
                membership_uncertainty=membership_uncertainty,
                novelty_score=novelty_score,
                grounding_uncertainty=grounding_uncertainty,
                candidate_matches=candidate_matches,
                evidence_refs=(base_ref, seg_ref),
                discovery_reason="+".join(reasons),
            )
            unknowns.append(unk)

            unk_node_id = f"snd_{scene_id}_{struct_id}"
            unk_node = EventNode(
                id=unk_node_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.OBSERVED,
                event_kind="acoustic_unknown",
                event_data={
                    "scene_id": scene_id,
                    "source_event_id": ev.id,
                    "placement": [start_s, dur_s, float(pl[2]), float(pl[3]), float(pl[4])],
                    "unknown_structure": unk.to_dict(),
                },
                event_timestamp=start_s,
                confidence=max(0.05, min(0.95, 1.0 - novelty_score * 0.5)),
                properties={
                    "scene_id": scene_id,
                    "evidence_refs": list(unk.evidence_refs),
                    "discovery_reason": unk.discovery_reason,
                    "novelty_score": unk.novelty_score,
                    "membership_uncertainty": unk.membership_uncertainty,
                    "grounding_uncertainty": unk.grounding_uncertainty,
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=unk_node))
            if graph.get_node(obs_id) is not None:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_uid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[unk_node_id],
                            provenance=prov,
                        ),
                    )
                )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_uder_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[unk_node_id],
                        targets=[ev.id],
                        provenance=prov,
                    ),
                )
            )

        return AcousticDiscoveryResult(
            observation_id=obs_id,
            unknown_structures=unknowns,
            operations=ops,
            event_assessments=assessments,
            evidence_blob_ref=base_ref,
        )

    def commit_discoveries(
        self,
        workspace: Any,
        wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        observation_id: str | None = None,
        metrics: AudioVerificationMetrics | None = None,
        evidence_store: AudioEvidenceBlobStore | None = None,
        use_native: bool = True,
    ) -> AcousticDiscoveryResult:
        """Assess active events and commit any ``UnknownAcousticStructure`` nodes transactionally."""
        result = self.assess_scene(
            wav_bytes,
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            observation_id=observation_id,
            metrics=metrics,
            evidence_store=evidence_store,
            use_native=use_native,
        )
        if result.operations:
            workspace.commit_operations(
                result.operations,
                author="acoustic_structure_assessor",
                tenant_id=tenant_id,
            )
        return result


__all__ = [
    "AcousticDiscoveryResult",
    "AcousticStructureAssessor",
    "build_structural_vector",
]
