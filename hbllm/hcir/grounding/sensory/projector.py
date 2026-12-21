"""Symbolic Sensory Graph -> Real-Time Telemetry Projector & Synthesis Verification.

Projects HCIR ``sensory_*`` ``EventNode``s (and ``GroundedConceptNode`` prototype
``sensory_ast`` forms) into ``SensoryPatch`` delta frames, reconstructs 1D signals
and 2D fields via Rust ALUs (with pure-Python parity fallbacks), and emits
``PredictionErrorNode`` operations on synthesis mismatch.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.sensory_scene import (
    GroundTruthSensoryEvent,
    SensoryEventOrigin,
    SensoryNode,
    SensoryOp,
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
    SensoryVerificationMetrics,
)
from hbllm.hcir.grounding.sensory.metrics import evaluate_sensory_verification
from hbllm.hcir.nodes import (
    EventNode,
    GroundedConceptNode,
    HCIREdgeType,
    NodeLifecycle,
    PredictionErrorNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class SensorySynthesisVerificationResult:
    """Result of comparing reconstructed 1D signal or 2D field against observed sensor data."""

    residual: float
    passed: bool
    threshold: float
    reconstructed: list[float]
    prediction_error_op: TransactionOperation | None = None
    metrics: SensoryVerificationMetrics | None = None


def _resolve_sensory_node(
    graph: CognitiveGraph,
    node: EventNode,
    *,
    tenant_id: str | None = None,
    principal_id: str | None = None,
) -> SensoryNode:
    form = node.event_data.get("sensory_form")
    if isinstance(form, dict) and "op" in form:
        base = SensoryNode.from_dict(form)
        slots = node.event_data.get("slots")
        return base.substitute_slots(slots) if isinstance(slots, dict) else base

    eff_tenant = tenant_id if tenant_id is not None else node.scope.tenant_id
    for edge in graph.edges_from(node.id):
        if edge.edge_type != HCIREdgeType.INSTANCE_OF:
            continue
        for tgt_id in edge.targets:
            concept = graph.get_node(tgt_id)
            if isinstance(concept, GroundedConceptNode):
                # Enforce prototype read grant before reading GroundedConceptNode AST (MM-044).
                c_tenant = concept.scope.tenant_id
                is_public = (
                    concept.properties.get("visibility") == "public"
                    or concept.properties.get("public_grant") is True
                )
                if c_tenant != eff_tenant and not is_public:
                    continue
                c_owner = getattr(concept.scope, "principal_id", None) or concept.properties.get(
                    "owner_principal_id"
                )
                if (
                    principal_id is not None
                    and c_owner is not None
                    and str(c_owner) != principal_id
                    and not is_public
                ):
                    continue
                ast_dict = concept.feature_prototype.get("sensory_ast")
                if isinstance(ast_dict, dict) and "op" in ast_dict:
                    base = SensoryNode.from_dict(ast_dict)
                    slots = node.event_data.get("slots")
                    return base.substitute_slots(slots) if isinstance(slots, dict) else base

    ch = str(node.event_data.get("channel_id", "default"))
    mod = str(node.event_data.get("modality", "environmental_sensor"))
    return SensoryNode(
        op=SensoryOp.CONSTANT,
        id=node.id,
        channel_id=ch,
        modality=mod,
        mean=float(node.event_data.get("value", 0.0)),
    )


def _flatten_signal_nodes(
    node: SensoryNode,
    channel_id: str,
    out: list[dict[str, Any]],
) -> None:
    if node.op == SensoryOp.COMPOSITE:
        for child in node.children:
            _flatten_signal_nodes(child, channel_id, out)
        return
    if node.op == SensoryOp.REPEAT and node.children:
        cnt = max(0, int(node.count or 0))
        step = float(node.step_s or node.duration_s or 1.0)
        for i in range(cnt):
            for child in node.children:
                shifted = SensoryNode(
                    **{
                        **child.to_dict(),
                        "start_s": float(child.start_s or 0.0) + i * step,
                    }
                )
                _flatten_signal_nodes(shifted, channel_id, out)
        return
    if node.channel_id and node.channel_id != channel_id:
        return
    if node.op not in (
        SensoryOp.CONSTANT,
        SensoryOp.RAMP,
        SensoryOp.STEP,
        SensoryOp.SPIKE,
        SensoryOp.OSCILLATION,
        SensoryOp.NOISY_BAND,
    ):
        return
    out.append(
        {
            "kind": node.op.value,
            "channel": node.channel_id or channel_id,
            "start_s": float(node.start_s or 0.0),
            "duration_s": float(node.duration_s or 1.0),
            "v0": float(node.v0 if node.v0 is not None else (node.mean or 0.0)),
            "v1": float(node.v1 if node.v1 is not None else (node.mean or 0.0)),
            "mean": float(node.mean or 0.0),
            "std_dev": float(node.std_dev or 0.0),
            "amplitude": float(node.amplitude or 0.0),
            "freq_hz": float(node.freq_hz or 0.0),
            "slope": float(node.slope or 0.0),
            "confidence": 0.9,
        }
    )


def _flatten_field_nodes(
    node: SensoryNode,
    channel_id: str,
    out: list[dict[str, Any]],
) -> None:
    if node.op == SensoryOp.COMPOSITE:
        for child in node.children:
            _flatten_field_nodes(child, channel_id, out)
        return
    if node.channel_id and node.channel_id != channel_id:
        return
    if node.op not in (SensoryOp.CONTACT_PATCH, SensoryOp.GRADIENT):
        return
    out.append(
        {
            "kind": node.op.value,
            "cx": float(node.cx or 0.0),
            "cy": float(node.cy or 0.0),
            "w": float(node.w or 2.0),
            "h": float(node.h or 2.0),
            "area": int(node.area or 4),
            "peak_value": float(node.peak_value or 0.0),
            "mean_value": float(node.mean or 0.0),
            "gx": float(node.gx or 0.0),
            "gy": float(node.gy or 0.0),
            "baseline": float(node.baseline or 0.0),
            "confidence": 0.9,
        }
    )


def _synthesize_signal_python(
    prims: list[dict[str, Any]], sample_rate_hz: float, total_duration_s: float
) -> list[float]:
    max_end = max((p["start_s"] + p["duration_s"] for p in prims), default=0.0)
    dur = max(1.0 / sample_rate_hz, total_duration_s, max_end)
    total_samples = max(1, int(round(dur * sample_rate_hz)))
    out = np.zeros(total_samples, dtype=np.float32)

    for idx, p in enumerate(prims):
        kind = p["kind"]
        if kind in ("spike", "step"):
            continue
        s_idx = min(total_samples, max(0, int(round(p["start_s"] * sample_rate_hz))))
        seg_len = max(1, int(round(p["duration_s"] * sample_rate_hz)))
        e_idx = min(total_samples, s_idx + seg_len)
        length = e_idx - s_idx
        if length <= 0:
            continue
        if kind == "constant":
            out[s_idx:e_idx] = float(p["mean"])
        elif kind == "ramp":
            out[s_idx:e_idx] = np.linspace(float(p["v0"]), float(p["v1"]), length, dtype=np.float32)
        elif kind == "oscillation":
            t = np.arange(length, dtype=np.float32) / float(sample_rate_hz)
            f = max(0.01, float(p["freq_hz"]))
            out[s_idx:e_idx] = float(p["mean"]) + float(p["amplitude"]) * np.sin(
                2.0 * math.pi * f * t
            )
        else:
            rng = np.random.default_rng(701 + idx)
            out[s_idx:e_idx] = float(p["mean"]) + rng.uniform(-1.0, 1.0, size=length).astype(
                np.float32
            ) * (float(p["std_dev"]) * 1.732)

    for p in prims:
        if p["kind"] != "spike":
            continue
        s_idx = min(total_samples, max(0, int(round(p["start_s"] * sample_rate_hz))))
        seg_len = max(1, int(round(p["duration_s"] * sample_rate_hz)))
        e_idx = min(total_samples, s_idx + seg_len)
        if e_idx <= s_idx:
            continue
        mid = 0.5 * float(s_idx + e_idx - 1)
        sigma = max(0.6, float(seg_len) * 0.35)
        ks = np.arange(s_idx, e_idx, dtype=np.float32)
        shape = np.exp(-0.5 * ((ks - mid) / sigma) ** 2)
        out[s_idx:e_idx] = float(p["v0"]) + (float(p["v1"]) - float(p["v0"])) * shape

    return [float(x) for x in out]


def _synthesize_field_python(
    prims: list[dict[str, Any]], width: int, height: int, baseline: float
) -> list[float]:
    grid = np.full((height, width), float(baseline), dtype=np.float32)
    grad = next((p for p in prims if p["kind"] == "gradient"), None)
    if grad is not None:
        xs, ys = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        grid = float(grad["baseline"]) + float(grad["gx"]) * xs + float(grad["gy"]) * ys
    else:
        first_patch = next((p for p in prims if p["kind"] == "contact_patch"), None)
        if first_patch is not None:
            grid.fill(float(first_patch["baseline"]))

    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    for p in prims:
        if p["kind"] != "contact_patch":
            continue
        rx = max(0.75, float(p["w"]) * 0.5)
        ry = max(0.75, float(p["h"]) * 0.5)
        amp = float(p["peak_value"]) - float(p["baseline"])
        r2 = ((xs + 0.5 - float(p["cx"])) / rx) ** 2 + ((ys + 0.5 - float(p["cy"])) / ry) ** 2
        mask = r2 <= 4.0
        grid[mask] += amp * np.exp(-0.75 * r2[mask])
    return [float(x) for x in grid.ravel()]


def _compute_vec_residual(a: list[float], b: list[float], *, use_native: bool) -> float:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            return float(hbllm_perception_rs.compute_signal_residual(a, b))
        except ImportError:
            pass
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    scale = max(
        1e-4,
        float(np.max(arr_a) - np.min(arr_a)),
        float(np.max(arr_b) - np.min(arr_b)),
        float(np.mean(np.abs(arr_a))),
    )
    mae = float(np.mean(np.abs(arr_a - arr_b)))
    return max(0.0, min(1.0, mae / scale))


class SymbolicSensoryProjector:
    """Projects HCIR ``sensory_*`` events into ``SensoryPatch`` diffs and reconstructions."""

    def __init__(self) -> None:
        self._seq_by_scene: dict[tuple[str, str], int] = {}
        self._rev_by_scene: dict[tuple[str, str], int] = {}
        self._state_by_scene: dict[tuple[str, str], dict[str, tuple[str, Any]]] = {}

    def reset_scene(self, tenant_id: str, scene_id: str = "default") -> None:
        key = (tenant_id, scene_id)
        self._state_by_scene.pop(key, None)
        self._rev_by_scene.pop(key, None)

    def project_diff(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        sim_branch: str = "main",
        full: bool = False,
        correlation_id: str = "",
    ) -> SensoryPatch:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        base_rev = 0 if full else self._rev_by_scene.get(key, 0)
        prev_state = {} if full else dict(self._state_by_scene.get(key, {}))

        active_events: list[EventNode] = []
        for node in graph.all_nodes():
            if not isinstance(node, EventNode):
                continue
            if node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            if not node.event_kind.startswith("sensory_"):
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            node_scene = node.event_data.get("scene_id") or node.properties.get("scene_id")
            if node_scene is not None and str(node_scene) != scene_id:
                continue
            if node_scene is None and scene_id != "default":
                continue
            active_events.append(node)

        active_events.sort(
            key=lambda n: (
                str(n.event_data.get("channel_id", "")),
                float(n.event_timestamp),
                n.id,
            )
        )

        ops: list[SensoryPatchOp] = []
        if full:
            ops.append(SensoryPatchOp(op=SensoryPatchOpType.CLEAR))

        new_state: dict[str, tuple[str, Any]] = {}
        for ev in active_events:
            snode = _resolve_sensory_node(graph, ev)
            chash = snode.content_hash()
            ch_id = str(ev.event_data.get("channel_id") or snode.channel_id or "default")
            mod = str(ev.event_data.get("modality") or snode.modality or "environmental_sensor")
            val = ev.event_data.get("value")
            new_state[ev.id] = (chash, val)

            prev = prev_state.get(ev.id)
            if full or prev is None or prev[0] != chash:
                ops.append(
                    SensoryPatchOp(
                        op=SensoryPatchOpType.UPSERT,
                        id=ev.id,
                        channel_id=ch_id,
                        modality=mod,
                        node=snode.to_dict(),
                        value=val,
                    )
                )
            elif prev[1] != val:
                ops.append(
                    SensoryPatchOp(
                        op=SensoryPatchOpType.UPDATE,
                        id=ev.id,
                        channel_id=ch_id,
                        modality=mod,
                        value=val,
                    )
                )

        if not full:
            for old_id in sorted(prev_state):
                if old_id not in new_state:
                    ops.append(SensoryPatchOp(op=SensoryPatchOpType.REMOVE, id=old_id))

        self._state_by_scene[key] = new_state
        if ops or full:
            target_rev = base_rev + 1
            self._rev_by_scene[key] = target_rev
        else:
            target_rev = base_rev

        corr_id = correlation_id or f"sen_proj_{scene_id}_{target_rev}"
        return SensoryPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=seq,
            ops=tuple(ops),
            sim_branch=sim_branch,
            base_revision=base_rev,
            target_revision=target_rev,
            patch_id=f"sp_sen_{scene_id}_{target_rev}_{seq}",
            schema_version=2,
            event_origin=SensoryEventOrigin.HCIR_PROJECTION,
            correlation_id=corr_id,
        )

    def _materialize_patch_nodes(self, patch: SensoryPatch) -> list[SensoryNode]:
        materialized: dict[str, SensoryNode] = {}
        for op in patch.ops:
            if op.op == SensoryPatchOpType.CLEAR:
                materialized.clear()
            elif op.op == SensoryPatchOpType.REMOVE and op.id:
                materialized.pop(op.id, None)
            elif op.op == SensoryPatchOpType.UPSERT and op.id and op.node is not None:
                materialized[op.id] = SensoryNode.from_dict(op.node)
            elif op.op == SensoryPatchOpType.UPDATE and op.id and op.id in materialized:
                prev = materialized[op.id]
                d = prev.to_dict()
                if op.value is not None:
                    d["mean"] = op.value if isinstance(op.value, (int, float)) else d.get("mean")
                    d["state_value"] = op.value
                materialized[op.id] = SensoryNode.from_dict(d)
        return list(materialized.values())

    def synthesize_signal_channel(
        self,
        patch: SensoryPatch,
        channel_id: str,
        *,
        sample_rate_hz: float = 100.0,
        total_duration_s: float = 0.0,
        use_native: bool = True,
    ) -> list[float]:
        """Reconstruct 1D time-series samples for ``channel_id`` from ``patch``."""
        nodes = self._materialize_patch_nodes(patch)
        flat: list[dict[str, Any]] = []
        for n in nodes:
            _flatten_signal_nodes(n, channel_id, flat)
        if use_native:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                return [
                    float(x)
                    for x in hbllm_perception_rs.synthesize_sensory_signals(
                        flat, sample_rate_hz=sample_rate_hz, total_duration_s=total_duration_s
                    )
                ]
            except ImportError:
                pass
        return _synthesize_signal_python(flat, sample_rate_hz, total_duration_s)

    def synthesize_field_channel(
        self,
        patch: SensoryPatch,
        channel_id: str,
        *,
        width: int,
        height: int,
        baseline: float = 0.0,
        use_native: bool = True,
    ) -> list[float]:
        """Reconstruct a flattened 2D spatial field for ``channel_id`` from ``patch``."""
        nodes = self._materialize_patch_nodes(patch)
        flat: list[dict[str, Any]] = []
        for n in nodes:
            _flatten_field_nodes(n, channel_id, flat)
        if use_native:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                return [
                    float(x)
                    for x in hbllm_perception_rs.synthesize_sensory_field(
                        flat, width, height, baseline=baseline
                    )
                ]
            except ImportError:
                pass
        return _synthesize_field_python(flat, width, height, baseline)

    def verify_signal_analysis_by_synthesis(
        self,
        original_samples: list[float],
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        channel_id: str,
        scene_id: str = "default",
        sample_rate_hz: float = 100.0,
        threshold: float = 0.25,
        ground_truth_events: Sequence[GroundTruthSensoryEvent | Mapping[str, Any]] | None = None,
        predicted_semantic_labels: Mapping[str, str] | None = None,
        use_native: bool = True,
    ) -> SensorySynthesisVerificationResult:
        """Re-synthesize 1D channel from graph and emit ``PredictionErrorNode`` on mismatch."""
        helper = SymbolicSensoryProjector()
        patch = helper.project_diff(graph, tenant_id=tenant_id, scene_id=scene_id, full=True)
        total_dur = float(len(original_samples)) / max(1.0, sample_rate_hz)
        reconstructed = helper.synthesize_signal_channel(
            patch,
            channel_id,
            sample_rate_hz=sample_rate_hz,
            total_duration_s=total_dur,
            use_native=use_native,
        )
        if len(reconstructed) != len(original_samples):
            reconstructed = (reconstructed + [0.0] * len(original_samples))[: len(original_samples)]
        metrics = evaluate_sensory_verification(
            original_samples,
            reconstructed,
            graph,
            tenant_id=tenant_id,
            channel_id=channel_id,
            scene_id=scene_id,
            sample_rate_hz=sample_rate_hz,
            ground_truth_events=ground_truth_events,
            predicted_semantic_labels=predicted_semantic_labels,
            use_native=use_native,
        )
        residual = metrics.signal_error
        passed = residual <= float(threshold)
        pred_op = self._build_pred_error(
            tenant_id=tenant_id,
            scene_id=scene_id,
            channel_id=channel_id,
            residual=residual,
            threshold=threshold,
            passed=passed,
            metrics=metrics,
        )
        return SensorySynthesisVerificationResult(
            residual=residual,
            passed=passed,
            threshold=float(threshold),
            reconstructed=reconstructed,
            prediction_error_op=pred_op,
            metrics=metrics,
        )

    def verify_field_analysis_by_synthesis(
        self,
        original_field: list[list[float]],
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        channel_id: str,
        scene_id: str = "default",
        baseline: float = 0.0,
        threshold: float = 0.25,
        ground_truth_events: Sequence[GroundTruthSensoryEvent | Mapping[str, Any]] | None = None,
        predicted_semantic_labels: Mapping[str, str] | None = None,
        use_native: bool = True,
    ) -> SensorySynthesisVerificationResult:
        """Re-synthesize 2D field from graph and emit ``PredictionErrorNode`` on mismatch."""
        height = len(original_field)
        width = len(original_field[0]) if height > 0 else 0
        flat_orig = [float(c) for row in original_field for c in row]

        helper = SymbolicSensoryProjector()
        patch = helper.project_diff(graph, tenant_id=tenant_id, scene_id=scene_id, full=True)
        reconstructed = helper.synthesize_field_channel(
            patch,
            channel_id,
            width=width,
            height=height,
            baseline=baseline,
            use_native=use_native,
        )
        metrics = evaluate_sensory_verification(
            flat_orig,
            reconstructed,
            graph,
            tenant_id=tenant_id,
            channel_id=channel_id,
            scene_id=scene_id,
            ground_truth_events=ground_truth_events,
            predicted_semantic_labels=predicted_semantic_labels,
            use_native=use_native,
        )
        residual = metrics.signal_error
        passed = residual <= float(threshold)
        pred_op = self._build_pred_error(
            tenant_id=tenant_id,
            scene_id=scene_id,
            channel_id=channel_id,
            residual=residual,
            threshold=threshold,
            passed=passed,
            metrics=metrics,
        )
        return SensorySynthesisVerificationResult(
            residual=residual,
            passed=passed,
            threshold=float(threshold),
            reconstructed=reconstructed,
            prediction_error_op=pred_op,
            metrics=metrics,
        )

    @staticmethod
    def _build_pred_error(
        *,
        tenant_id: str,
        scene_id: str,
        channel_id: str,
        residual: float,
        threshold: float,
        passed: bool,
        metrics: SensoryVerificationMetrics | None = None,
    ) -> TransactionOperation | None:
        if passed:
            return None
        err_node = PredictionErrorNode(
            id=f"pe_sen_{scene_id}_{channel_id}_{uuid.uuid4().hex[:8]}",
            scope=Scope(tenant_id=tenant_id),
            provenance=Provenance(
                created_by="sensory_analysis_by_synthesis",
                source_node="sensory_analysis_by_synthesis",
            ),
            prediction_id=f"sensory:{scene_id}:{channel_id}",
            predicted_value={"scene_id": scene_id, "channel_id": channel_id},
            observed_value={"residual": residual},
            delta=residual,
            error_magnitude=min(1.0, residual),
            suspected_cause="symbolic_sensory_reconstruction_residual_exceeded",
            properties={
                "scene_id": scene_id,
                "channel_id": channel_id,
                "threshold": threshold,
                "signal_error": metrics.signal_error if metrics else residual,
                "temporal_error": metrics.temporal_error if metrics else None,
                "structural_error": metrics.structural_error if metrics else None,
                "semantic_error": metrics.semantic_error if metrics else None,
            },
        )
        return TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err_node)
