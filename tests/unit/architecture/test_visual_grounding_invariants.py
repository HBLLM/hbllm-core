"""Architecture invariant tests for Milestone V2 Epistemically Governed Visual Grounding."""

from __future__ import annotations

import ast
import io
import math
from pathlib import Path

from PIL import Image, ImageDraw

from hbllm.hcir.grounding.contracts.scene import (
    CanvasEventOrigin,
    CanvasInputEvent,
    FrameTransform2D,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
    Transform2D,
    VisualProvenance,
)
from hbllm.hcir.grounding.scene import (
    ImageToSymbolicDeRenderer,
    SymbolicSceneProjector,
    VisualEvidenceBlobStore,
    VisualHypothesisCommitter,
    build_formal_topology_edges,
    build_transform_invariant_check,
    evaluate_visual_verification,
)
from hbllm.hcir.nodes import (
    HCIREdgeType,
    HypothesisNode,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.types import Provenance
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.studio.canvas import CanvasSessionHub

ROOT_DIR = Path(__file__).resolve().parents[3]
SCENE_DIR = ROOT_DIR / "hbllm" / "hcir" / "grounding" / "scene"
VISUAL_BENCH_DIR = ROOT_DIR / "benchmarks" / "suites" / "visual"

_RAW_MUTATION_METHODS = frozenset(
    {"add_node", "upsert_node", "add_edge", "remove_node", "remove_edge"}
)
_FORBIDDEN_LLM_IMPORTS = frozenset(
    {"openai", "anthropic", "litellm", "transformers", "plugins.llm_scaffold"}
)


def _render_test_png() -> bytes:
    img = Image.new("RGBA", (220, 160), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 120, 120], fill=(37, 99, 235, 255))
    draw.rectangle([45, 45, 95, 95], fill=(245, 158, 11, 255))
    draw.ellipse([145, 40, 200, 95], fill=(16, 185, 129, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_scene_modules_never_mutate_graph_directly_or_import_llms() -> None:
    """Invariant 1: HCIR owns state; scene modules never mutate graphs raw or import LLMs."""
    for folder in (SCENE_DIR, VISUAL_BENCH_DIR):
        for py_file in sorted(folder.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in _RAW_MUTATION_METHODS:
                        raise AssertionError(
                            f"Direct graph mutation '{node.func.attr}' forbidden in {py_file}"
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        assert top not in _FORBIDDEN_LLM_IMPORTS, py_file
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    assert top not in _FORBIDDEN_LLM_IMPORTS and not node.module.startswith(
                        "plugins.llm_scaffold"
                    ), py_file


def test_observation_not_knowledge_and_blob_isolation() -> None:
    """Invariant 2: De-render in hypothesis_only mode creates Obs+Hyp ONLY and externalizes blobs."""
    ws = HCIRWorkspaceState()
    store = VisualEvidenceBlobStore()
    img_bytes = _render_test_png()

    de_renderer = ImageToSymbolicDeRenderer()
    res = de_renderer.de_render(
        img_bytes,
        tenant_id="t_v2_arch",
        scene_id="arch_obs",
        commit_mode="hypothesis_only",
        evidence_store=store,
    )
    assert res.entity_ids == []
    assert len(res.hypothesis_ids) >= 2
    assert res.evidence_ref.startswith("visual_blob://t_v2_arch/")

    # Blob isolation: cross-tenant lookup must return None; owner lookup must match exact bytes.
    assert store.get_image(res.evidence_ref, tenant_id="other_tenant") is None
    assert store.get_image(res.evidence_ref, tenant_id="t_v2_arch") == img_bytes

    commit_res = ws.commit_operations(res.operations, author="test_v2_arch", tenant_id="t_v2_arch")
    assert commit_res.is_committed

    obs_before = ws.graph.get_node(res.observation_node_id)
    assert isinstance(obs_before, VisualObservationNode)
    assert obs_before.properties["evidence_ref"] == res.evidence_ref
    assert "image_bytes" not in obs_before.raw_payload

    # Zero PhysicalEntityNodes until explicit promotion!
    entities_before = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, PhysicalEntityNode) and n.scope.tenant_id == "t_v2_arch"
    ]
    assert entities_before == []

    hyps_before = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, HypothesisNode) and n.scope.tenant_id == "t_v2_arch"
    ]
    assert len(hyps_before) == len(res.hypothesis_ids)

    # Promote via VisualHypothesisCommitter -> PhysicalEntityNodes created; observation preserved.
    committer = VisualHypothesisCommitter()
    promo = committer.commit_promotions(ws, tenant_id="t_v2_arch", scene_id="arch_obs")
    assert len(promo.promoted_entity_ids) == len(res.hypothesis_ids)

    obs_after = ws.graph.get_node(res.observation_node_id)
    assert obs_after == obs_before


def test_coordinate_frame_transform_preserves_entity_identities() -> None:
    """Invariant 3: FrameTransform2D updates coordinates cleanly with zero entity ID churn."""
    ws = HCIRWorkspaceState()
    img_bytes = _render_test_png()
    de_res = ImageToSymbolicDeRenderer().de_render(
        img_bytes,
        tenant_id="t_v2_tf",
        scene_id="tf_scene",
        commit_mode="hypothesis_only",
    )
    ws.commit_operations(de_res.operations, author="test_tf", tenant_id="t_v2_tf")

    committer = VisualHypothesisCommitter()
    committer.commit_promotions(ws, tenant_id="t_v2_tf", scene_id="tf_scene")
    before_entities = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, PhysicalEntityNode) and n.scope.tenant_id == "t_v2_tf"
    ]
    ids_before = build_transform_invariant_check(before_entities)
    poses_before = {e.id: tuple(e.properties["world_pose"]) for e in before_entities}
    assert len(ids_before) >= 2

    tf = FrameTransform2D(
        from_frame_id="px_top_left",
        to_frame_id="world_rotated",
        transform=Transform2D(
            tx=40.0,
            ty=-15.0,
            rot=math.pi / 6.0,
            sx=1.5,
            sy=1.5,
        ),
    )
    committer.commit_frame_transform(
        ws, tenant_id="t_v2_tf", scene_id="tf_scene", frame_transform=tf
    )

    after_entities = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, PhysicalEntityNode) and n.scope.tenant_id == "t_v2_tf"
    ]
    ids_after = build_transform_invariant_check(after_entities)
    assert ids_after == ids_before
    for ent in after_entities:
        assert ent.properties["coordinate_frame_id"] == "world_rotated"
        assert tuple(ent.properties["world_pose"]) != poses_before[ent.id]

    # Without GT semantic labels, semantic_error must remain None (never fabricated).
    ver_metrics = evaluate_visual_verification(
        img_bytes,
        _render_test_png(),
        ws.graph,
        tenant_id="t_v2_tf",
        scene_id="tf_scene",
    )
    assert ver_metrics.semantic_error is None


def test_canonical_hash_idempotent_projection_and_formal_topology() -> None:
    """Invariant 4: Canonical ShapeNode hash, idempotent diff, and LOCATED_IN != PART_OF."""
    s_a = ShapeNode(
        op=ShapeOp.RECT,
        id="r1",
        x=-0.0,
        y=10.00001,
        w=50.0,
        h=30.0,
        style=ShapeStyle(fill="#2563eb"),
        metadata={"b": 2, "a": "caf\u00e9"},
    )
    s_b = ShapeNode(
        op=ShapeOp.RECT,
        id="r1",
        x=0.0,
        y=10.00004,
        w=50.0,
        h=30.0,
        style=ShapeStyle(fill="#2563eb"),
        metadata={"a": "cafe\u0301", "b": 2},
    )
    assert len(s_a.content_hash()) == 64
    assert s_a.content_hash() == s_b.content_hash()

    ws = HCIRWorkspaceState()
    de_res = ImageToSymbolicDeRenderer().de_render(
        _render_test_png(),
        tenant_id="t_v2_proj",
        scene_id="proj_s",
        commit_mode="governed",
    )
    ws.commit_operations(de_res.operations, author="test_proj", tenant_id="t_v2_proj")

    projector = SymbolicSceneProjector()
    p1 = projector.project_diff(ws.graph, tenant_id="t_v2_proj", scene_id="proj_s", full=True)
    assert p1.base_revision == 0
    assert p1.target_revision == 1

    # Unchanged graph -> empty ops and target_revision == base_revision
    p2 = projector.project_diff(ws.graph, tenant_id="t_v2_proj", scene_id="proj_s", full=False)
    assert p2.ops == ()
    assert p2.base_revision == 1
    assert p2.target_revision == 1

    # Formal shape-to-shape containment emits LOCATED_IN, never PART_OF
    topo_ops = build_formal_topology_edges(
        [
            {
                "id": "outer",
                "kind": "rect",
                "bbox": (0.0, 0.0, 100.0, 100.0),
                "cx": 50.0,
                "cy": 50.0,
                "area": 10000,
                "props": {},
            },
            {
                "id": "inner",
                "kind": "rect",
                "bbox": (20.0, 20.0, 30.0, 30.0),
                "cx": 35.0,
                "cy": 35.0,
                "area": 900,
                "props": {},
            },
        ],
        [],
        img_w=200,
        img_h=200,
        evidence_ref="visual_blob://t/abc",
        provenance=Provenance(created_by="test", source_node="test"),
    )
    edge_types = {
        str((op.edge_data or {}).get("edge_type")) for op in topo_ops if op.edge_data is not None
    }
    assert HCIREdgeType.LOCATED_IN.value in edge_types
    assert HCIREdgeType.PART_OF.value not in edge_types


def test_ten_field_provenance_and_zero_projection_feedback_loop() -> None:
    """Invariant 5: Promoted entities carry 10-field VisualProvenance and projections never re-ingest as input."""
    ws = HCIRWorkspaceState()
    de_res = ImageToSymbolicDeRenderer().de_render(
        _render_test_png(),
        tenant_id="t_v2_prov",
        scene_id="prov_s",
        commit_mode="hypothesis_only",
    )
    ws.commit_operations(de_res.operations, author="test_prov", tenant_id="t_v2_prov")
    promo = VisualHypothesisCommitter().commit_promotions(
        ws, tenant_id="t_v2_prov", scene_id="prov_s"
    )
    assert promo.promoted_entity_ids

    required_keys = {
        "source_id",
        "source_hash",
        "extractor_id",
        "extractor_version",
        "source_region",
        "coordinate_frame_id",
        "confidence",
        "derived_from",
        "observed_at",
        "schema_version",
    }
    for eid in promo.promoted_entity_ids:
        node = ws.graph.get_node(eid)
        assert isinstance(node, PhysicalEntityNode)
        raw_vprov = node.properties.get("visual_provenance")
        assert isinstance(raw_vprov, dict)
        assert required_keys <= set(raw_vprov.keys())
        vprov = VisualProvenance.from_dict(raw_vprov)
        assert vprov.source_id == de_res.observation_node_id
        assert vprov.schema_version == 2

    hub = CanvasSessionHub()
    for bad_origin in (CanvasEventOrigin.HCIR_PROJECTION, CanvasEventOrigin.SYSTEM_REPLAY):
        accepted, reason, needs_resync = hub.accept_input_event(
            "t_v2_prov",
            "prov_s",
            CanvasInputEvent(
                scene_id="prov_s",
                event="pointer_down",
                world_pos=(10.0, 20.0),
                event_origin=bad_origin,
            ),
        )
        assert accepted is False
        assert needs_resync is False
        assert bad_origin.value in reason

    ok, _, _ = hub.accept_input_event(
        "t_v2_prov",
        "prov_s",
        CanvasInputEvent(
            scene_id="prov_s",
            event="pointer_down",
            world_pos=(10.0, 20.0),
            event_origin=CanvasEventOrigin.USER_INPUT,
            correlation_id="usr_1",
        ),
    )
    assert ok is True
