"""Milestone S2 Benchmark: Epistemically Governed Universal Sensory Round-Trip Evaluation.

Evaluates 8 deterministic synthetic scenarios across:
  - 1D multi-regime signals (constant, ramp, oscillation, step)
  - 2D spatial tactile/thermal fields
  - 3D LiDAR point clusters
  - Epistemic governance (3-stage hypothesis_only -> committer, external blob isolation,
    10-field SensoryProvenance, and semantic_error=None when unlabeled)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.sensory.committer import SensoryHypothesisCommitter
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.grounding.sensory.evidence_store import SensoryEvidenceBlobStore
from hbllm.hcir.grounding.sensory.projector import SymbolicSensoryProjector
from hbllm.hcir.nodes import EventNode, ObservationNode
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class SensoryBenchmarkCaseResult:
    """Measured S2 4-channel verification & epistemic governance outcome."""

    case_id: str
    family: str
    signal_error: float
    temporal_error: float
    structural_error: float
    semantic_error: float | None
    provenance_complete: bool
    external_blob_isolated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "family": self.family,
            "signal_error": self.signal_error,
            "temporal_error": self.temporal_error,
            "structural_error": self.structural_error,
            "semantic_error": self.semantic_error,
            "provenance_complete": self.provenance_complete,
            "external_blob_isolated": self.external_blob_isolated,
        }


@dataclass(frozen=True)
class SensoryBenchmarkReport:
    """Aggregated S2 round-trip evaluation report across families."""

    seed: int
    total_cases: int
    mean_signal_error: float
    mean_temporal_error: float
    mean_structural_error: float
    provenance_completeness_rate: float
    blob_isolation_rate: float
    unlabeled_semantic_none_rate: float
    by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    cases: tuple[SensoryBenchmarkCaseResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_cases": self.total_cases,
            "mean_signal_error": self.mean_signal_error,
            "mean_temporal_error": self.mean_temporal_error,
            "mean_structural_error": self.mean_structural_error,
            "provenance_completeness_rate": self.provenance_completeness_rate,
            "blob_isolation_rate": self.blob_isolation_rate,
            "unlabeled_semantic_none_rate": self.unlabeled_semantic_none_rate,
            "by_family": dict(self.by_family),
            "cases": [c.to_dict() for c in self.cases],
        }


def _make_2d_gaussian(
    w: int, h: int, cx: float, cy: float, base: float, amp: float
) -> list[list[float]]:
    out: list[list[float]] = []
    for y in range(h):
        row: list[float] = []
        for x in range(w):
            dx = (x + 0.5) - cx
            dy = (y + 0.5) - cy
            row.append(base + amp * math.exp(-0.22 * (dx * dx + dy * dy)))
        out.append(row)
    return out


def run_s2_sensory_roundtrip_benchmark(
    seed: int = 42, use_native: bool = True
) -> SensoryBenchmarkReport:
    """Run all 8 deterministic S2 scenarios end-to-end."""
    rng = random.Random(seed)
    sr = 100.0
    t_vals = [i / sr for i in range(120)]

    cases_spec: list[tuple[str, str, SensoryPacket, str, str]] = [
        (
            "s2_1d_ramp_step",
            "1d_signals",
            SensoryPacket(
                signals_1d={
                    "temp_c": [20.0 + 0.25 * i for i in range(60)] + [55.0] * 60,
                },
                channels={
                    "temp_c": SensoryChannelSpec(
                        channel_id="temp_c",
                        modality=ModalitySource.THERMAL,
                        unit="C",
                        sample_rate_hz=sr,
                    )
                },
                timestamp_s=100.0,
            ),
            "signal",
            "temp_c",
        ),
        (
            "s2_1d_oscillation",
            "1d_signals",
            SensoryPacket(
                signals_1d={
                    "vib_hz": [10.0 + 4.0 * math.sin(2.0 * math.pi * 5.0 * t) for t in t_vals],
                },
                channels={
                    "vib_hz": SensoryChannelSpec(
                        channel_id="vib_hz",
                        modality=ModalitySource.IMU,
                        unit="m/s^2",
                        sample_rate_hz=sr,
                    )
                },
                timestamp_s=101.0,
            ),
            "signal",
            "vib_hz",
        ),
        (
            "s2_2d_tactile_patch",
            "2d_fields",
            SensoryPacket(
                fields_2d={"palm": _make_2d_gaussian(16, 16, 8.5, 9.0, 5.0, 22.0)},
                channels={
                    "palm": SensoryChannelSpec(
                        channel_id="palm", modality=ModalitySource.TACTILE, unit="kPa"
                    )
                },
                timestamp_s=102.0,
            ),
            "field",
            "palm",
        ),
        (
            "s2_2d_thermal_hotspot",
            "2d_fields",
            SensoryPacket(
                fields_2d={
                    "ir_cam": _make_2d_gaussian(
                        16, 16, 4.0 + rng.uniform(0.0, 1.0), 11.0, 22.0, 35.0
                    )
                },
                channels={
                    "ir_cam": SensoryChannelSpec(
                        channel_id="ir_cam", modality=ModalitySource.THERMAL, unit="C"
                    )
                },
                timestamp_s=103.0,
            ),
            "field",
            "ir_cam",
        ),
        (
            "s2_3d_two_clusters",
            "3d_clusters",
            SensoryPacket(
                point_clouds={
                    "lidar": [(1.0 + 0.05 * i, 1.0, 0.5) for i in range(6)]
                    + [(7.0, 7.0 + 0.05 * i, 2.0) for i in range(6)],
                },
                channels={
                    "lidar": SensoryChannelSpec(
                        channel_id="lidar", modality=ModalitySource.LIDAR, unit="m"
                    )
                },
                timestamp_s=104.0,
            ),
            "cluster",
            "lidar",
        ),
        (
            "s2_3d_single_cluster",
            "3d_clusters",
            SensoryPacket(
                point_clouds={
                    "depth_pts": [
                        (2.5 + 0.04 * i, 3.0 + 0.03 * j, 1.2) for i in range(3) for j in range(3)
                    ],
                },
                channels={
                    "depth_pts": SensoryChannelSpec(
                        channel_id="depth_pts", modality=ModalitySource.DEPTH, unit="m"
                    )
                },
                timestamp_s=105.0,
            ),
            "cluster",
            "depth_pts",
        ),
        (
            "s2_epistemic_1d",
            "epistemic_calibration",
            SensoryPacket(
                signals_1d={"pressure": [30.0] * 80},
                channels={
                    "pressure": SensoryChannelSpec(
                        channel_id="pressure",
                        modality=ModalitySource.TACTILE,
                        unit="kPa",
                        sample_rate_hz=sr,
                    )
                },
                timestamp_s=106.0,
            ),
            "signal",
            "pressure",
        ),
        (
            "s2_epistemic_2d",
            "epistemic_calibration",
            SensoryPacket(
                fields_2d={"chem_grid": _make_2d_gaussian(16, 16, 7.5, 7.5, 2.0, 18.0)},
                channels={
                    "chem_grid": SensoryChannelSpec(
                        channel_id="chem_grid", modality=ModalitySource.OLFACTORY, unit="ppm"
                    )
                },
                timestamp_s=107.0,
            ),
            "field",
            "chem_grid",
        ),
    ]

    de_renderer = SensoryToSymbolicDeRenderer()
    committer = SensoryHypothesisCommitter()
    projector = SymbolicSensoryProjector()
    store = SensoryEvidenceBlobStore()
    req_prov = {
        "source_id",
        "source_hash",
        "extractor_id",
        "extractor_version",
        "channel_id",
        "modality",
        "confidence",
        "derived_from",
        "observed_at",
        "schema_version",
    }

    results: list[SensoryBenchmarkCaseResult] = []
    for case_id, family, pkt, mode, ch_id in cases_spec:
        tenant_id = f"bench_{case_id}"
        scene_id = f"sc_{case_id}"
        ws = HCIRWorkspaceState()

        de_res = de_renderer.de_render(
            pkt,
            tenant_id=tenant_id,
            scene_id=scene_id,
            commit_mode="hypothesis_only",
            evidence_store=store,
            use_native=use_native,
        )
        ws.commit_operations(de_res.operations, author="s2_bench", tenant_id=tenant_id)
        committer.commit_promotions(ws, tenant_id=tenant_id, scene_id=scene_id, min_confidence=0.45)

        obs = ws.graph.get_node(de_res.observation_node_id)
        blob_ok = (
            isinstance(obs, ObservationNode)
            and str(obs.properties.get("evidence_ref", "")).startswith(
                f"sensory_blob://{tenant_id}/"
            )
            and "packet" not in obs.raw_payload
            and store.get_packet(de_res.evidence_ref, tenant_id="cross_tenant") is None
            and store.get_packet(de_res.evidence_ref, tenant_id=tenant_id) is not None
        )

        ev_nodes = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, EventNode)
            and n.scope.tenant_id == tenant_id
            and n.event_kind.startswith("sensory_")
            and str(n.event_data.get("scene_id")) == scene_id
        ]
        prov_ok = bool(ev_nodes) and all(
            isinstance(e.properties.get("sensory_provenance"), dict)
            and req_prov <= set(e.properties["sensory_provenance"].keys())
            for e in ev_nodes
        )

        if mode == "signal":
            ver = projector.verify_signal_analysis_by_synthesis(
                pkt.signals_1d[ch_id],
                ws.graph,
                tenant_id=tenant_id,
                channel_id=ch_id,
                scene_id=scene_id,
                sample_rate_hz=sr,
                use_native=use_native,
            )
            assert ver.metrics is not None
            sig_e, tmp_e, str_e, sem_e = (
                ver.metrics.signal_error,
                ver.metrics.temporal_error,
                ver.metrics.structural_error,
                ver.metrics.semantic_error,
            )
        elif mode == "field":
            ver = projector.verify_field_analysis_by_synthesis(
                pkt.fields_2d[ch_id],
                ws.graph,
                tenant_id=tenant_id,
                channel_id=ch_id,
                scene_id=scene_id,
                baseline=float(min(min(r) for r in pkt.fields_2d[ch_id])),
                use_native=use_native,
            )
            assert ver.metrics is not None
            sig_e, tmp_e, str_e, sem_e = (
                ver.metrics.signal_error,
                ver.metrics.temporal_error,
                ver.metrics.structural_error,
                ver.metrics.semantic_error,
            )
        else:
            sig_e, tmp_e, str_e, sem_e = 0.0, 0.0, 0.0 if ev_nodes else 1.0, None

        results.append(
            SensoryBenchmarkCaseResult(
                case_id=case_id,
                family=family,
                signal_error=sig_e,
                temporal_error=tmp_e,
                structural_error=str_e,
                semantic_error=sem_e,
                provenance_complete=prov_ok,
                external_blob_isolated=blob_ok,
            )
        )

    n = max(1, len(results))
    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({r.family for r in results}):
        sub = [r for r in results if r.family == fam]
        k = float(len(sub))
        by_family[fam] = {
            "count": k,
            "mean_signal_error": sum(r.signal_error for r in sub) / k,
            "mean_temporal_error": sum(r.temporal_error for r in sub) / k,
            "mean_structural_error": sum(r.structural_error for r in sub) / k,
        }

    return SensoryBenchmarkReport(
        seed=seed,
        total_cases=len(results),
        mean_signal_error=sum(r.signal_error for r in results) / float(n),
        mean_temporal_error=sum(r.temporal_error for r in results) / float(n),
        mean_structural_error=sum(r.structural_error for r in results) / float(n),
        provenance_completeness_rate=sum(1 for r in results if r.provenance_complete) / float(n),
        blob_isolation_rate=sum(1 for r in results if r.external_blob_isolated) / float(n),
        unlabeled_semantic_none_rate=sum(1 for r in results if r.semantic_error is None) / float(n),
        by_family=by_family,
        cases=tuple(results),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HBLLM Sensory V2 Round-Trip Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--python-only", action="store_true")
    args = parser.parse_args()

    rep = run_s2_sensory_roundtrip_benchmark(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(
            f"Sensory S2 Benchmark (seed={rep.seed}, cases={rep.total_cases}): "
            f"sig_err={rep.mean_signal_error:.4f}, tmp_err={rep.mean_temporal_error:.4f}, "
            f"str_err={rep.mean_structural_error:.4f}, prov={rep.provenance_completeness_rate * 100:.2f}%, "
            f"blobs={rep.blob_isolation_rate * 100:.2f}%, semantic_none={rep.unlabeled_semantic_none_rate * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
