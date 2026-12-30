"""Acceptance and regression tests for consolidated audit findings HB-099 through HB-139."""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import pytest

# ═══════════════════════════════════════════════════════════════════════════
# Wave D: HB-099, HB-100, HB-101, HB-128, HB-129, HB-130, HB-131
# ═══════════════════════════════════════════════════════════════════════════


def test_hb099_backup_restore_rejects_corruption_traversal_and_preserves_destination(
    tmp_path: Path,
) -> None:
    """HB-099: Backup verification/restore rejects corrupt manifests, unexpected files, and traversal."""
    from hbllm.persistence.backup import BackupManager

    data_dir = tmp_path / "data"
    backup_dir = tmp_path / "backups"
    data_dir.mkdir()
    (data_dir / "state.json").write_text('{"good": 1}', encoding="utf-8")

    mgr = BackupManager(data_dir=data_dir, backup_dir=backup_dir)
    with pytest.raises(ValueError, match="Invalid backup label"):
        mgr.create_backup(label="../escape")
    with pytest.raises(ValueError, match="keep"):
        mgr.cleanup(keep=-1)

    archive = mgr.create_backup(label="clean")
    ver_ok = mgr.verify_backup(archive)
    assert ver_ok["valid"] is True
    assert ver_ok["errors"] == []

    restore_target = tmp_path / "restore_target"
    restore_target.mkdir()
    (restore_target / "state.json").write_text('{"preserved": true}', encoding="utf-8")

    # Tampered archive (content doesn't match manifest checksum)
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(archive, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for member in src.getmembers():
            raw = src.extractfile(member)
            data = raw.read() if raw is not None else b""
            if member.name == "state.json":
                data = b'{"corrupt": 999}'
            info = tarfile.TarInfo(name=member.name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))

    ver_bad = mgr.verify_backup(tampered)
    assert ver_bad["valid"] is False
    with pytest.raises(ValueError, match="integrity verification failed"):
        mgr.restore(tampered, target_dir=restore_target)
    assert (restore_target / "state.json").read_text(encoding="utf-8") == '{"preserved": true}'

    # Unexpected extra member outside manifest
    extra_arch = tmp_path / "extra.tar.gz"
    with tarfile.open(archive, "r:gz") as src, tarfile.open(extra_arch, "w:gz") as dst:
        for member in src.getmembers():
            raw = src.extractfile(member)
            data = raw.read() if raw is not None else b""
            info = tarfile.TarInfo(name=member.name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
        extra_bytes = b"unexpected"
        extra_info = tarfile.TarInfo(name="rogue.txt")
        extra_info.size = len(extra_bytes)
        dst.addfile(extra_info, io.BytesIO(extra_bytes))

    ver_extra = mgr.verify_backup(extra_arch)
    assert ver_extra["valid"] is False
    assert any("Unexpected archive member" in e for e in ver_extra["errors"])
    with pytest.raises(ValueError, match="integrity verification failed"):
        mgr.restore(extra_arch, target_dir=restore_target)
    assert not (restore_target / "rogue.txt").exists()

    # Manifest with path traversal member name must fail verification safely
    trav_arch = tmp_path / "trav_manifest.tar.gz"
    victim = tmp_path / "outside.txt"
    victim.write_text("host", encoding="utf-8")
    manifest_payload = json.dumps(
        {
            "backup_id": "b1",
            "created_at": "2026-12-14T00:00:00",
            "data_dir": str(data_dir),
            "files": [
                {
                    "name": "../outside.txt",
                    "size": 4,
                    "checksum": hashlib.sha256(b"host").hexdigest(),
                }
            ],
            "total_size": 4,
            "checksum": "",
        }
    ).encode("utf-8")
    with tarfile.open(trav_arch, "w:gz") as dst:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_payload)
        dst.addfile(info, io.BytesIO(manifest_payload))
    ver_trav = mgr.verify_backup(trav_arch)
    assert ver_trav["valid"] is False
    with pytest.raises(ValueError, match="integrity verification failed"):
        mgr.restore(trav_arch, target_dir=restore_target)


@pytest.mark.asyncio
async def test_hb100_workspace_manager_enforces_tenant_and_lifecycle_binding(
    tmp_path: Path,
) -> None:
    """HB-100: Cross-tenant and archived/deleted workspace activation & mutation are rejected."""
    from hbllm.serving.workspace_manager import WorkspaceManager

    wm = WorkspaceManager(data_dir=str(tmp_path))
    await wm.init_db()

    ws_a1 = await wm.create("tenant_a", "A Primary")
    ws_a2 = await wm.create("tenant_a", "A Secondary")
    ws_b = await wm.create("tenant_b", "B Only")

    # Cross-tenant activation & reads/mutations rejected
    with pytest.raises(PermissionError):
        await wm.set_active("tenant_b", ws_a1.id)
    assert await wm.get(ws_a1.id, tenant_id="tenant_b") is None
    with pytest.raises(PermissionError):
        await wm.archive(ws_a1.id, tenant_id="tenant_b")
    with pytest.raises(PermissionError):
        await wm.update(ws_b.id, tenant_id="tenant_a", name="hijacked")

    # Activating a valid owned workspace works, and sync scope resolves without AttributeError
    await wm.set_active("tenant_a", ws_a2.id)
    scope = wm.get_hcir_scope(tenant_id="tenant_a")
    assert scope.tenant_id == "tenant_a"
    assert scope.workspace_id == ws_a2.id

    # Archiving active workspace evicts active binding immediately and persists across restart
    assert await wm.archive(ws_a2.id, tenant_id="tenant_a") is True
    assert await wm.get_active("tenant_a") is None
    with pytest.raises(ValueError, match="archived"):
        await wm.set_active("tenant_a", ws_a2.id)

    wm_restarted = WorkspaceManager(data_dir=str(tmp_path))
    await wm_restarted.init_db()
    assert await wm_restarted.get_active("tenant_a") is None
    assert await wm_restarted.get_active_id("tenant_a") == "default"

    # Deleting workspace prevents reactivation and updates
    assert await wm_restarted.delete(ws_a1.id, tenant_id="tenant_a") is True
    with pytest.raises(ValueError, match="deleted"):
        await wm_restarted.set_active("tenant_a", ws_a1.id)
    with pytest.raises(ValueError, match="deleted"):
        await wm_restarted.update(ws_a1.id, tenant_id="tenant_a", name="revived")


@pytest.mark.asyncio
async def test_hb101_hbpkg_manifest_and_packager_confine_paths_to_package_root(
    tmp_path: Path,
) -> None:
    """HB-101: Manifest and Packager reject path traversal names/dirs without mutating host files."""
    from hbllm.hbpkg.manifest import HBPkgManifest
    from hbllm.hbpkg.packager import Packager

    bad_name_manifest = HBPkgManifest(name="../../victim", version="1.0.0")
    assert any("Invalid package name" in e for e in bad_name_manifest.validate())

    bad_dir_manifest = HBPkgManifest(name="good-pkg", version="1.0.0", skills_dir="../outside")
    assert any("Unsafe asset directory" in e for e in bad_dir_manifest.validate())

    install_dir = tmp_path / "installed"
    install_dir.mkdir()
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    (victim_dir / "keep.txt").write_text("intact", encoding="utf-8")

    # Pre-install legitimate package
    valid_src = tmp_path / "valid_pkg_src"
    valid_src.mkdir()
    (valid_src / "hbpkg.yaml").write_text(
        "name: safe-agent\nversion: 1.0.0\nskills_dir: skills\n",
        encoding="utf-8",
    )
    packager = Packager(install_dir=install_dir)
    ok_res = await packager.install(valid_src)
    assert ok_res.success is True
    assert (install_dir / "safe-agent" / "hbpkg.yaml").exists()

    # Traversal package in directory must fail before any read/write or victim deletion
    evil_src = tmp_path / "evil_pkg_src"
    evil_src.mkdir()
    (evil_src / "hbpkg.yaml").write_text(
        "name: ../victim\nversion: 1.0.0\nskills_dir: ../../victim\n",
        encoding="utf-8",
    )
    bad_res = await packager.install(evil_src)
    assert bad_res.success is False
    assert (victim_dir / "keep.txt").read_text(encoding="utf-8") == "intact"
    assert (install_dir / "safe-agent" / "hbpkg.yaml").exists()

    # Traversal uninstall must reject without deleting victim or install_dir
    for bad_pkg in ("", ".", "..", "../victim", "/tmp/victim"):
        with pytest.raises(ValueError, match="Invalid package name"):
            await packager.uninstall(bad_pkg)
    assert (victim_dir / "keep.txt").read_text(encoding="utf-8") == "intact"
    assert (install_dir / "safe-agent" / "hbpkg.yaml").exists()


def test_hb128_geodesic_blocks_forbidden_goal_and_swept_collisions_in_python_and_rust() -> None:
    """HB-128: Geodesic pathfinder rejects blocked goals & swept collisions consistently in Python & Rust."""
    import hbllm_hcir_graph as rust_graph

    from hbllm.hcir.algorithms.geodesic import compute_geodesic_path, compute_geodesic_path_result

    # 1. Blocked goal must NOT be removed from barriers
    for use_native in (False, True):
        res = compute_geodesic_path_result(
            start=(0, 0),
            goal=(0, 2),
            blocked_nodes={(0, 2)},
            grid_shape=(3, 3),
            step_size=1,
            use_native=use_native,
        )
        assert res.reached_goal is False
        assert res.status == "unreachable"
        assert res.path == []

    # 2. Swept intermediate barrier (0, 1) at step_size=2 must block direct jump (0, 0) -> (0, 2)
    for use_native in (False, True):
        res_swept = compute_geodesic_path_result(
            start=(0, 0),
            goal=(0, 2),
            blocked_nodes={(0, 1)},
            grid_shape=(1, 3),
            step_size=2,
            use_native=use_native,
        )
        assert res_swept.reached_goal is False
        assert res_swept.path == []

    # 3. Standoff mode stops next to blocked target cleanly when explicitly requested
    for use_native in (False, True):
        standoff_res = compute_geodesic_path_result(
            start=(0, 0),
            goal=(0, 2),
            blocked_nodes={(0, 2)},
            grid_shape=(3, 3),
            step_size=1,
            standoff_goal=True,
            use_native=use_native,
        )
        assert standoff_res.reached_goal is True
        assert standoff_res.status == "standoff"
        assert standoff_res.path == [(0, 0), (0, 1)]

    # 4. Partial path vs reachable complete path parity between Python and Rust
    py_detour = compute_geodesic_path(
        start=(0, 0),
        goal=(0, 2),
        blocked_nodes={(0, 1)},
        grid_shape=(3, 3),
        step_size=1,
        use_native=False,
    )
    rs_detour = compute_geodesic_path(
        start=(0, 0),
        goal=(0, 2),
        blocked_nodes={(0, 1)},
        grid_shape=(3, 3),
        step_size=1,
        use_native=True,
    )
    assert py_detour == rs_detour == [(0, 0), (1, 0), (1, 1), (1, 2), (0, 2)]
    assert rust_graph.fast_geodesic_astar(3, 3, (0, 0), (0, 2), [(0, 2)], 1, 100) == []


def test_hb129_dijkstra_rejects_negative_and_nan_weights_and_handles_zero_weights() -> None:
    """HB-129: Dijkstra rejects negative/NaN weights and finds true shortest paths for non-negative weights."""
    from hbllm.hcir.algorithms.paths import dijkstra
    from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIREdgeType

    g_neg = CognitiveGraph()
    for nid in ("s", "a", "b", "t"):
        g_neg.add_node(ConceptNode(id=nid, label=nid))
    g_neg.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["s"], targets=["a"], weight=1.0)
    )
    g_neg.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["s"], targets=["b"], weight=2.0)
    )
    g_neg.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["b"], targets=["a"], weight=-3.0)
    )
    g_neg.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["a"], targets=["t"], weight=2.0)
    )

    with pytest.raises(ValueError, match="non-negative"):
        dijkstra(g_neg, "s", "t")

    g_nan = CognitiveGraph()
    for nid in ("s", "t"):
        g_nan.add_node(ConceptNode(id=nid, label=nid))
    g_nan.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["s"], targets=["t"], weight=float("nan"))
    )
    with pytest.raises(ValueError, match="finite"):
        dijkstra(g_nan, "s", "t")

    # Zero weights remain valid
    g_zero = CognitiveGraph()
    for nid in ("s", "m", "t"):
        g_zero.add_node(ConceptNode(id=nid, label=nid))
    g_zero.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["s"], targets=["m"], weight=0.0)
    )
    g_zero.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["m"], targets=["t"], weight=2.5)
    )
    dist, prev = dijkstra(g_zero, "s", "t")
    assert dist["t"] == pytest.approx(2.5)
    assert prev == {"m": "s", "t": "m"}


def test_hb130_chinese_postman_handles_infeasible_disconnected_and_parallel_edges() -> None:
    """HB-130: CPP rejects disconnected/non-SCC graphs and prices parallel multiedges exactly."""
    from hbllm.hcir.algorithms.paths import chinese_postman_tour
    from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIREdgeType

    # Disconnected directed cycles -> infeasible closed covering tour -> (inf, [])
    g_disc = CognitiveGraph(enable_native_substrate=False)
    for nid in ("a", "b", "c", "d"):
        g_disc.add_node(ConceptNode(id=nid, label=nid))
    g_disc.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["a"], targets=["b"], weight=1.0)
    )
    g_disc.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["b"], targets=["a"], weight=2.0)
    )
    g_disc.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["c"], targets=["d"], weight=1.0)
    )
    g_disc.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["d"], targets=["c"], weight=2.0)
    )
    cost_d, tour_d = chinese_postman_tour(g_disc)
    assert math.isinf(cost_d)
    assert tour_d == []

    # Parallel edges with distinct weights 1, 3, 2, 4 -> exact Eulerian tour weight = 10.0
    g_par = CognitiveGraph(enable_native_substrate=False)
    for nid in ("x", "y"):
        g_par.add_node(ConceptNode(id=nid, label=nid))
    g_par.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["x"], targets=["y"], weight=1.0)
    )
    g_par.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["x"], targets=["y"], weight=3.0)
    )
    g_par.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["y"], targets=["x"], weight=2.0)
    )
    g_par.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["y"], targets=["x"], weight=4.0)
    )
    cost_p, tour_p = chinese_postman_tour(g_par)
    assert cost_p == pytest.approx(10.0)
    assert len(tour_p) == 4
    assert tour_p[0][0] == tour_p[-1][1]
    assert all(tour_p[i][1] == tour_p[i + 1][0] for i in range(len(tour_p) - 1))


def test_hb131_transitive_reduction_preserves_cyclic_reachability_and_validates_strict_dag() -> (
    None
):
    """HB-131: Transitive reduction preserves all reachability on cyclic graphs and supports strict_dag."""
    from hbllm.hcir.algorithms.spans_and_trees import transitive_closure, transitive_reduction
    from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIREdgeType

    # 3-node complete directed graph (6 edges, single SCC)
    g_cyc = CognitiveGraph(enable_native_substrate=False)
    for nid in ("A", "B", "C"):
        g_cyc.add_node(ConceptNode(id=nid, label=nid))
    for u in ("A", "B", "C"):
        for v in ("A", "B", "C"):
            if u != v:
                g_cyc.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=[u], targets=[v]))

    with pytest.raises(ValueError, match="cycle"):
        transitive_reduction(g_cyc, strict_dag=True)

    reduced_edges = transitive_reduction(g_cyc)
    assert 3 <= len(reduced_edges) <= 4  # Prunes redundant edges while preserving cyclic SCC

    g_red = CognitiveGraph(enable_native_substrate=False)
    for nid in ("A", "B", "C"):
        g_red.add_node(ConceptNode(id=nid, label=nid))
    for u, v in reduced_edges:
        g_red.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=[u], targets=[v]))

    orig_reach = {(u, v) for u, v in transitive_closure(g_cyc) if u != v}
    red_reach = {(u, v) for u, v in transitive_closure(g_red) if u != v}
    assert red_reach == orig_reach


# ═══════════════════════════════════════════════════════════════════════════
# Wave E: HB-132, HB-133, HB-134, HB-135, HB-136, HB-137, HB-138, HB-139
# ═══════════════════════════════════════════════════════════════════════════


def test_hb132_world_state_snapshot_and_digital_twin_isolation() -> None:
    """HB-132: WorldStateSnapshot deep-freezes telemetry/arrays; DigitalTwin rejects cognitive sources & aliasing."""
    import numpy as np

    from hbllm.hcir.world.digital_twin import DigitalTwinRegistry
    from hbllm.hcir.world.world_state_snapshot import (
        StateDifferenceComputer,
        TemporalStateBuffer,
        WorldStateSnapshot,
    )

    arr = np.array([[1, 2], [3, 4]], dtype=np.int32)
    nested = {"inner": [1, 2]}
    snap1 = WorldStateSnapshot(
        world_id="w1",
        variables={"nested": nested, "grid": arr},
        entity_states={"pump": "active"},
    )
    nested["inner"].append(999)
    arr[0, 0] = 999
    snap2 = WorldStateSnapshot(
        world_id="w1",
        variables={"nested": {"inner": [1, 2]}, "grid": np.array([[1, 2], [3, 4]], dtype=np.int32)},
        entity_states={"pump": "active"},
    )
    assert snap1.state_hash == snap2.state_hash
    assert snap1.full_state_hash == snap2.full_state_hash
    with pytest.raises(TypeError):
        snap1.variables["nested"] = {}  # type: ignore[index]
    with pytest.raises(ValueError):
        snap1.variables["grid"][0, 0] = 5

    # Absent vs explicit None key distinction
    s_empty = WorldStateSnapshot(world_id="w1", variables={})
    s_null = WorldStateSnapshot(world_id="w1", variables={"k": None})
    diff = StateDifferenceComputer.compute_difference(s_empty, s_null)
    assert diff.is_identical is False
    assert diff.changed_variables["k"] == ("<absent>", None)

    with pytest.raises(ValueError):
        TemporalStateBuffer(capacity=0)

    twin = DigitalTwinRegistry(world_id="w_twin")
    with pytest.raises(ValueError, match="non-empirical cognitive source"):
        twin.sync_sensor_telemetry("temp", 99.0, source="prediction")
    with pytest.raises(ValueError, match="finite"):
        twin.sync_sensor_telemetry("temp", float("nan"), source="sensor_1")

    twin.sync_sensor_telemetry("nested", {"x": [1]}, source="sensor_board_1")
    got = twin.get_variable("nested")
    got["x"].append(999)
    assert twin.get_variable("nested") == {"x": [1]}


def test_hb133_hb134_axioms_evidence_polarity_and_governed_set_atomicity() -> None:
    """HB-133 & HB-134: Negated text never escalates to TERMINAL_REWARD; GovernedSetView intercepts all ops atomically."""
    from hbllm.hcir.world.causal.axioms import GovernedSetView, OntologyEvidenceRank, parse_evidence

    for bad_ev in ("terminal_failure", "no reward", "unsuccessful", "not_lethal", "unverified", ""):
        rank, _ = parse_evidence(bad_ev)
        assert rank == OntologyEvidenceRank.UNVERIFIED

    assert parse_evidence("heuristic")[0] == OntologyEvidenceRank.HEURISTIC
    assert parse_evidence(True)[0] == OntologyEvidenceRank.UNVERIFIED
    assert parse_evidence(999999)[0] == OntologyEvidenceRank.UNVERIFIED
    assert parse_evidence({"rank": -5})[0] == OntologyEvidenceRank.UNVERIFIED
    assert parse_evidence("terminal_success")[0] == OntologyEvidenceRank.TERMINAL_REWARD

    seen_adds: list[int] = []
    seen_discards: list[int] = []

    def _on_add(item: int) -> None:
        if item == 99:
            raise PermissionError("blocked add")
        seen_adds.append(item)

    def _on_discard(item: int) -> None:
        if item == 1:
            raise PermissionError("blocked discard")
        seen_discards.append(item)

    gs = GovernedSetView([1, 2], on_add=_on_add, on_discard=_on_discard)
    gs |= {3}
    assert 3 in gs and seen_adds == [3]

    # Rejected callback leaves set untouched (no mutate-before-callback)
    with pytest.raises(PermissionError, match="blocked add"):
        gs |= {99}
    assert 99 not in gs

    with pytest.raises(PermissionError, match="blocked discard"):
        gs.discard(1)
    assert 1 in gs

    gs.remove(2)
    assert seen_discards == [2]
    # Popping element blocked by _on_discard leaves set untouched
    with pytest.raises(PermissionError, match="blocked discard"):
        gs.pop()
    assert 1 in gs and 3 in gs
    gs_free = GovernedSetView([10], on_discard=_on_discard)
    assert gs_free.pop() == 10 and 10 in seen_discards


def test_hb135_hb136_predicates_trivalent_not_and_lossless_roundtrip() -> None:
    """HB-135 & HB-136: Missing values evaluate UNKNOWN (NOT(UNKNOWN) -> False); round-trip preserves confidence & status."""
    from hbllm.hcir.world.causal.predicates import CausalPredicate, LogicOperator, TruthValue

    pred_not = CausalPredicate(
        logic_op=LogicOperator.NOT,
        children=[CausalPredicate(variable="safe", operator="==", value=False)],
    )
    assert pred_not.evaluate_trivalent({}) is TruthValue.UNKNOWN
    assert pred_not.evaluate({}) is False
    assert pred_not.evaluate({"safe": False}) is False
    assert pred_not.evaluate({"safe": True}) is True

    # Empty NOT must raise ValueError rather than evaluating True
    with pytest.raises(ValueError, match="exactly 1 child"):
        CausalPredicate(logic_op=LogicOperator.NOT, children=[]).evaluate({})

    # Type-safe equality & bool vs numeric guard
    assert (
        CausalPredicate(variable="mass", operator="<", value=5.0).evaluate({"mass": True}) is False
    )
    assert (
        CausalPredicate(variable="count", operator="==", value=5).evaluate({"count": "5"}) is False
    )
    assert (
        CausalPredicate(variable="count", operator="==", value=5).evaluate({"count": 5.0}) is True
    )

    # Roundtrip preserves falsification state, confidence, and evidence metadata
    orig = CausalPredicate(
        variable="switch",
        operator="==",
        value=True,
        causal_status="FALSIFIED",
        confidence=0.15,
        metadata={"evidence": "trial_42"},
    )
    restored = CausalPredicate.from_dict(orig.to_dict())
    assert restored.causal_status == "FALSIFIED"
    assert restored.confidence == pytest.approx(0.15)
    assert restored.metadata == {"evidence": "trial_42"}


def test_hb137_predictive_reality_honest_confidence_and_real_disagreement() -> None:
    """HB-137: Unseen actions receive low calibrated confidence; divergent ensemble predictors report real disagreement."""
    from hbllm.hcir.world.predictive_reality import PredictiveRealityModel
    from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot

    model = PredictiveRealityModel()
    snap = WorldStateSnapshot(world_id="w_pred", variables={"temp": 25.0})

    unseen = model.predict(snap, "never_seen_action", transition_kb=None)
    assert 0.0 < unseen.confidence < 0.5
    assert unseen.calibrated_confidence < 0.5
    assert unseen.predicted_state["prediction_status"] == "unknown_unseen"

    report = model.disagreement_analyzer.analyze_disagreement(
        {
            "predictor_a": ({"predicted_effects": ["cool"], "lethal_prob": 0.0}, 0.9),
            "predictor_b": ({"predicted_effects": ["explode"], "lethal_prob": 0.95}, 0.1),
        }
    )
    assert report.high_disagreement is True
    assert report.max_divergence > 0.35
    assert report.disagreement_index > 0.35
    assert set(report.conflicting_predictors) == {"predictor_a", "predictor_b"}


def test_predictive_reality_does_not_conflate_action_ids_with_int_feature_beliefs() -> None:
    """Numeric motor action IDs (e.g. '2', '3') must never inherit lethal beliefs from int feature keys."""
    from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome
    from hbllm.hcir.world.predictive_reality import PredictiveRealityModel
    from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot

    kb = TransitionKnowledgeBase()
    for _ in range(4):
        kb.record_outcome(2, TransitionOutcome.TERMINAL_FAIL, scope="feature")
        kb.record_outcome(3, TransitionOutcome.TRAVERSED, scope="feature")
    kb.record_outcome("open_valve", TransitionOutcome.TRAVERSED, scope="feature")

    model = PredictiveRealityModel()
    snap = WorldStateSnapshot(world_id="w_pred_ns")

    # Action IDs "2" and 2 must remain unknown_unseen instead of colliding with feature 2
    for action_id in ("2", "3", 2):
        pred = model.predict(snap, action_id, transition_kb=kb)  # type: ignore[arg-type]
        assert pred.predicted_state["prediction_status"] == "unknown_unseen"
        assert "lethal_prob" not in pred.predicted_state
        assert pred.confidence < 0.5

    # Named string intent lookup continues to resolve cleanly
    named = model.predict(snap, "open_valve", transition_kb=kb)
    assert named.predicted_state["prediction_status"] == "grounded"
    assert named.predicted_state["traversability_posterior"] > 0.5


def test_hb138_world_state_interpreter_validates_nan_unknown_and_exports_confidence() -> None:
    """HB-138: Non-finite/unknown telemetry never gets nominal 0.95 confidence; exports preserve confidence & go to causal_predicates."""
    from hbllm.hcir.world.world_state_interpreter import WorldStateInterpreter
    from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot

    snap = WorldStateSnapshot(
        world_id="w_interp",
        variables={
            "sensor_nan": float("nan"),
            "mystery_gauge": 42.0,
            "bool_vib": True,
        },
    )
    interp = WorldStateInterpreter()
    hyps = {h.subject: h for h in interp.interpret_snapshot(snap)}

    assert hyps["sensor_nan"].value == "non_finite_reading"
    assert hyps["sensor_nan"].confidence == 0.0
    assert hyps["mystery_gauge"].value == "unknown_variable"
    assert hyps["mystery_gauge"].confidence < 0.5
    assert hyps["bool_vib"].predicate == "state"

    preds = interp.export_causal_predicates(snap)
    nan_pred = next(p for p in preds if p.variable.startswith("sensor_nan_"))
    assert nan_pred.confidence == 0.0
    assert nan_pred.evaluate({"sensor_nan_sensor_fault": "non_finite_reading"}) is True

    theory = interp.to_world_theory(snap)
    assert len(theory.causal_predicates) == 3
    assert len(theory.goal_predicates) == 0


def test_hb139_theory_protects_lethal_features_from_unverified_candidates_and_persists_ontology() -> (
    None
):
    """HB-139: Unverified candidate goals cannot clear lethal classification; full ontology persists & hydrates."""
    from hbllm.hcir.workspace import HCIRWorkspaceState
    from hbllm.hcir.world.causal.predicates import CausalPredicate
    from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory

    theory = HCIRSymbolicWorldTheory(world_id="w_ont")
    theory.lethal_features.add(3)

    accepted = theory.induce_candidate_goal(3, evidence="hypothesis")
    assert accepted is False
    assert 3 in theory.lethal_features
    assert 3 not in theory.goal_features

    theory.induce_goal(8, evidence="terminal_success")
    theory.barrier_features.add(5)
    theory.record_causal_predicate(CausalPredicate(variable="door", operator="==", value="open"))

    ws = HCIRWorkspaceState(tenant_id="t_ont")
    committed = theory.sync_to_workspace(ws)
    assert committed > 0

    hydrated = HCIRSymbolicWorldTheory(world_id="w_ont")
    hydrated.hydrate_from_workspace(ws)
    assert 3 in hydrated.lethal_features
    assert 8 in hydrated.goal_features
    assert 5 in hydrated.barrier_features
    assert len(hydrated.causal_predicates) == 1


# ═══════════════════════════════════════════════════════════════════════════
# Wave F: HB-119, HB-120, HB-121, HB-122, HB-123, HB-124, HB-125, HB-126, HB-127
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_hb119_hb127_cognition_contracts_and_symbolic_adapter_evaluation() -> None:
    """HB-119 & HB-127: Contracts reject invalid budgets/metrics; SymbolicCognitionAdapter rejects contradictions, missing evidence, & 0 budget."""
    from pydantic import ValidationError

    from hbllm.runtime.adapters.cognition.symbolic_adapter import SymbolicCognitionAdapter
    from hbllm.runtime.providers.cognition import CognitionRequest, ThoughtResult

    # HB-127: Negative budgets, NaN/out-of-range confidence, negative tokens/latency rejected
    with pytest.raises(ValidationError):
        CognitionRequest(latency_budget_ms=-1)
    with pytest.raises(ValidationError):
        CognitionRequest(reasoning_budget_tokens=-5)
    with pytest.raises(ValidationError):
        ThoughtResult(confidence=float("nan"))
    with pytest.raises(ValidationError):
        ThoughtResult(tokens_used=-1)
    with pytest.raises(ValidationError):
        ThoughtResult(latency_ms=-0.5)

    adapter = SymbolicCognitionAdapter()

    # Zero latency budget prohibits work cleanly
    res_zero = await adapter.reason(
        CognitionRequest(
            intent="plan",
            cognitive_state_summary={"flag": True},
            latency_budget_ms=0,
        )
    )
    assert res_zero.confidence == 0.0
    assert res_zero.tokens_used == 0

    # Contradictory constraints fail closed
    res_contra = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"mode": "safe"},
            constraints=["mode == safe", "mode == unsafe"],
        )
    )
    assert res_contra.confidence == 0.0

    # Missing evidence fails closed
    res_missing_ev = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"mode": "safe"},
            evidence_refs=["nonexistent_ev"],
        )
    )
    assert res_missing_ev.confidence == 0.0

    # Consistent grounded state + satisfied constraints + present claim-bound evidence produces verified result
    res_ok = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={
                "mode": "safe",
                "ev_1": {"ok": True, "proposition": "mode", "value": "safe"},
            },
            constraints=["mode == safe"],
            evidence_refs=["ev_1"],
        )
    )
    assert 0.5 <= res_ok.confidence <= 0.95
    assert res_ok.evidence_produced == ["sym_ev_1"]

    # HB-119 residuals: string "false" truthiness, typed mismatches, refuting evidence, invariant confidence
    res_str_false = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"flag": "false"},
            constraints=["flag"],
        )
    )
    assert res_str_false.confidence == 0.0

    res_type_mismatch = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"count": 5},
            constraints=["count == '5'"],
        )
    )
    assert res_type_mismatch.confidence == 0.0

    res_cross_contra = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"flag": False},
            constraints=["flag == False", "flag"],
        )
    )
    assert res_cross_contra.confidence == 0.0

    res_refuting_ev = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={
                "mode": "safe",
                "ev_bad": {"supports": False, "proposition": "mode", "value": "safe"},
            },
            constraints=["mode == safe"],
            evidence_refs=["ev_bad"],
        )
    )
    assert res_refuting_ev.confidence == 0.0
    assert res_refuting_ev.evidence_produced == []
    assert "contradicted" in res_refuting_ev.conclusion

    # Confidence must remain strictly invariant under irrelevant state keys and duplicate evidence_refs
    res_inflated = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={
                "mode": "safe",
                "ev_1": {"ok": True, "proposition": "mode", "value": "safe"},
                "noise_a": 1,
                "noise_b": "two",
                "noise_c": [3, 4],
            },
            constraints=["mode == safe"],
            evidence_refs=["ev_1", "ev_1", "ev_1"],
        )
    )
    assert res_inflated.confidence == res_ok.confidence
    assert res_inflated.evidence_produced == ["sym_ev_1"]

    # Dotted nested state path & configured exact claim/scope/tenant-bound evidence_store
    res_nested = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"robot": {"mode": "safe"}},
            constraints=["robot.mode == safe"],
        )
    )
    assert 0.5 <= res_nested.confidence <= 0.95

    store_adapter = SymbolicCognitionAdapter(
        evidence_store={
            "unbound_ev": {"verified": True},
            "auth_ev": {
                "verified": True,
                "proposition": "robot_safe",
                "tenant_id": "tenant_a",
                "scope": "world_1",
            },
        }
    )
    # Unbound {'verified': True} without proposition/scope MUST fail closed (confidence == 0.0)
    res_unbound = await store_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={
                "tenant_id": "tenant_a",
                "scope": "world_1",
                "proposition": "robot_safe",
            },
            evidence_refs=["unbound_ev"],
        )
    )
    assert res_unbound.confidence == 0.0

    res_store_only = await store_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={
                "tenant_id": "tenant_a",
                "scope": "world_1",
                "proposition": "robot_safe",
            },
            evidence_refs=["auth_ev"],
        )
    )
    assert 0.5 <= res_store_only.confidence <= 0.95
    assert res_store_only.evidence_produced == ["sym_auth_ev"]

    # Ungrounded random state without constraints or evidence cannot claim verified inference
    res_random_only = await adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"irrelevant_1": "x", "irrelevant_2": "y"},
        )
    )
    assert res_random_only.confidence == 0.0

    # HB-119 P1: empty dict {}, bare bools/strings, substring proposition, NaN expiry, missing tenant on request, unrelated refutation
    for bad_ev in (
        {},
        True,
        "verified",
        "unrelated",
        {"foo": "bar"},
        {"verified": True, "proposition": "robot_safe", "expires_at": float("nan")},
        {"verified": True, "proposition": "robot_safe", "timestamp": float("nan"), "ttl_s": 5.0},
        {"verified": True, "proposition": "robot_safe", "expires_at": 1.0},
        {"verified": True, "proposition": "robot_safe", "timestamp": 1.0, "ttl_s": 5.0},
        {
            "verified": True,
            "proposition": "robot",
            "tenant_id": "tenant_a",
            "scope": "scope_a",
        },  # substring cannot match!
        {
            "verified": True,
            "proposition": "robot_safe",
            "tenant_id": "tenant_other",
            "scope": "scope_a",
        },
        {
            "verified": True,
            "proposition": "robot_safe",
            "tenant_id": "tenant_a",
            "scope": "scope_other",
        },
        {
            "verified": True,
            "proposition": "robot_safe",
            "tenant_id": "tenant_a",
            "scope": "scope_a",
            "trusted": False,
        },
        {
            "verified": True,
            "proposition": "robot_safe",
            "intent": "unrelated_intent",
            "tenant_id": "tenant_a",
            "scope": "scope_a",
        },
    ):
        bad_adapter = SymbolicCognitionAdapter(evidence_store={"bad_ev": bad_ev})
        bad_res = await bad_adapter.reason(
            CognitionRequest(
                intent="verify",
                cognitive_state_summary={
                    "tenant_id": "tenant_a",
                    "scope": "scope_a",
                    "proposition": "robot_safe",
                },
                evidence_refs=["bad_ev"],
            )
        )
        assert bad_res.confidence == 0.0
        assert bad_res.evidence_produced == []

    # Evidence for another tenant when request omits tenant_id/scope MUST NOT be accepted
    omitted_scope_res = await store_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"proposition": "robot_safe"},
            evidence_refs=["auth_ev"],
        )
    )
    assert omitted_scope_res.confidence == 0.0

    # Unrelated negative evidence cannot veto/contradict a different proposition (returns unknown, not contradicted)
    unrelated_neg = await SymbolicCognitionAdapter(
        evidence_store={"neg_ev": {"supports": False, "proposition": "unrelated_claim"}}
    ).reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"proposition": "robot_safe"},
            evidence_refs=["neg_ev"],
        )
    )
    assert unrelated_neg.confidence == 0.0
    assert not unrelated_neg.conclusion.startswith("contradicted")

    # require_freshness=True rejects valid-looking evidence missing finite expiry
    fresh_adapter = SymbolicCognitionAdapter(
        evidence_store={"auth_ev": {"verified": True, "proposition": "robot_safe"}},
        require_freshness=True,
    )
    stale_res = await fresh_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"proposition": "robot_safe"},
            evidence_refs=["auth_ev"],
        )
    )
    assert stale_res.confidence == 0.0


@pytest.mark.asyncio
async def test_hb119_exact_claim_operator_value_and_polarity_counterexamples() -> None:
    """HB-119 counterexamples: inequality contradiction, missing value/polarity, & multi-constraint conflicts."""
    from hbllm.runtime.adapters.cognition.symbolic_adapter import SymbolicCognitionAdapter
    from hbllm.runtime.providers.cognition import CognitionRequest

    # 1. Inequality constraint x != 1 with observed value 1 must NOT be classified as supporting!
    ineq_adapter = SymbolicCognitionAdapter(
        evidence_store={
            "ev_eq1": {
                "proposition": "x",
                "value": 1,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_no_val": {
                "proposition": "x",
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_flag_no_pol": {
                "proposition": "active",
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
        }
    )

    res_ineq_contra = await ineq_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"x": 2, "tenant_id": "t1", "scope": "s1"},
            constraints=["x != 1"],
            evidence_refs=["ev_eq1"],
        )
    )
    assert res_ineq_contra.confidence == 0.0
    assert res_ineq_contra.evidence_produced == []

    # 2. Missing value for value-comparison constraint (x == 2) cannot be treated as support
    res_missing_val = await ineq_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"x": 2, "tenant_id": "t1", "scope": "s1"},
            constraints=["x == 2"],
            evidence_refs=["ev_no_val"],
        )
    )
    assert res_missing_val.confidence == 0.0
    assert res_missing_val.evidence_produced == []

    # 3. Boolean negated constraint ('not active') with missing polarity/value cannot support
    res_missing_pol = await ineq_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"active": False, "tenant_id": "t1", "scope": "s1"},
            constraints=["not active"],
            evidence_refs=["ev_flag_no_pol"],
        )
    )
    assert res_missing_pol.confidence == 0.0
    assert res_missing_pol.evidence_produced == []

    # 4. Multiple constraints for same subject (x != 1 and x == 2) with ev_eq1 (value=1) fails closed
    res_multi = await ineq_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"x": 2, "tenant_id": "t1", "scope": "s1"},
            constraints=["x != 1", "x == 2"],
            evidence_refs=["ev_eq1"],
        )
    )
    assert res_multi.confidence == 0.0
    assert res_multi.evidence_produced == []

    # 5. Authenticated adapter tenant/scope rejects spoofed caller summary tenant mismatch
    auth_adapter = SymbolicCognitionAdapter(
        evidence_store={
            "ev_good": {
                "proposition": "x",
                "operator": "==",
                "value": 2,
                "supports": True,
                "tenant_id": "real_tenant",
                "scope": "real_scope",
            }
        },
        trusted_tenant_id="real_tenant",
        trusted_scope="real_scope",
    )
    spoofed_res = await auth_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"x": 2, "tenant_id": "other_tenant", "scope": "real_scope"},
            constraints=["x == 2"],
            evidence_refs=["ev_good"],
        )
    )
    assert spoofed_res.confidence == 0.0

    # 6. HB-119 residual Boolean operator/polarity/value consistency & refutation checks
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"operator": "!=", "value": True, "supports": True}, "==", True
        )
        is False
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"operator": "!=", "value": True, "supports": True}, "bool", True
        )
        is False
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"polarity": True, "operator": "!=", "value": True, "supports": True}, "bool", True
        )
        is False
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"polarity": True, "operator": "==", "value": False, "supports": True}, "==", True
        )
        is False
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"polarity": True, "value": 1, "supports": True}, "==", True
        )
        is False
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"polarity": True, "supports": True}, "==", True
        )
        is True
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"polarity": True, "supports": True}, "bool", True
        )
        is True
    )
    assert (
        SymbolicCognitionAdapter._evidence_matches_constraint(
            {"operator": "==", "value": True, "supports": False}, "==", True
        )
        is True
    )

    bool_adapter = SymbolicCognitionAdapter(
        evidence_store={
            "ev_neq_true": {
                "proposition": "active",
                "operator": "!=",
                "value": True,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_inverse_false": {
                "proposition": "active",
                "operator": "==",
                "value": False,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_inconsistent_pol_op": {
                "proposition": "active",
                "polarity": True,
                "operator": "!=",
                "value": True,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_inconsistent_no_val": {
                "proposition": "active",
                "polarity": True,
                "operator": "!=",
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_int_not_bool": {
                "proposition": "active",
                "operator": "==",
                "value": 1,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_valid_atom": {
                "proposition": "active",
                "polarity": True,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_match_refute": {
                "proposition": "active",
                "operator": "==",
                "value": True,
                "supports": False,
                "tenant_id": "t1",
                "scope": "s1",
            },
            "ev_valid_multi": {
                "proposition": "active",
                "operator": "==",
                "value": True,
                "polarity": True,
                "supports": True,
                "tenant_id": "t1",
                "scope": "s1",
            },
        }
    )

    # Contradictory, inverse false, malformed, and coerced int must NEVER give support/uplift
    for bad_ref in (
        "ev_neq_true",
        "ev_inverse_false",
        "ev_inconsistent_pol_op",
        "ev_inconsistent_no_val",
        "ev_int_not_bool",
    ):
        res_bad = await bool_adapter.reason(
            CognitionRequest(
                intent="verify",
                cognitive_state_summary={"active": True, "tenant_id": "t1", "scope": "s1"},
                constraints=["active == true"],
                evidence_refs=[bad_ref],
            )
        )
        assert res_bad.confidence == 0.0, f"{bad_ref} leaked confidence {res_bad.confidence}"
        assert res_bad.evidence_produced == []

    # Inconsistent claim rejected even without constraints
    res_no_constraint_bad = await bool_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"proposition": "active", "tenant_id": "t1", "scope": "s1"},
            evidence_refs=["ev_inconsistent_pol_op"],
        )
    )
    assert res_no_constraint_bad.confidence == 0.0
    assert res_no_constraint_bad.evidence_produced == []

    # Valid positive Boolean atom supports both `active == true` and `active`
    for c_list in (["active == true"], ["active"]):
        res_atom = await bool_adapter.reason(
            CognitionRequest(
                intent="verify",
                cognitive_state_summary={"active": True, "tenant_id": "t1", "scope": "s1"},
                constraints=c_list,
                evidence_refs=["ev_valid_atom"],
            )
        )
        assert 0.5 <= res_atom.confidence <= 0.95
        assert res_atom.evidence_produced == ["sym_ev_valid_atom"]

    # Matching refutation yields contradicted and zero confidence
    res_refute = await bool_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"active": True, "tenant_id": "t1", "scope": "s1"},
            constraints=["active == true"],
            evidence_refs=["ev_match_refute"],
        )
    )
    assert res_refute.confidence == 0.0
    assert res_refute.evidence_produced == []
    assert res_refute.conclusion.startswith("contradicted")

    # Multiple constraints + exact typed equality check (`active == true`, `active != false`)
    res_multi_bool = await bool_adapter.reason(
        CognitionRequest(
            intent="verify",
            cognitive_state_summary={"active": True, "tenant_id": "t1", "scope": "s1"},
            constraints=["active == true", "active != false"],
            evidence_refs=["ev_valid_multi"],
        )
    )
    assert 0.5 <= res_multi_bool.confidence <= 0.95
    assert res_multi_bool.evidence_produced == ["sym_ev_valid_multi"]


@pytest.mark.asyncio
async def test_hb120_hb121_hb122_perception_adapters_honest_ranking_provenance_and_egress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HB-120, HB-121, HB-122: Honest empty-candidate uncertainty, real audio provenance, & speech local-only policy."""
    from hbllm.perception.providers.audio_evidence import AcousticSceneEvidence
    from hbllm.perception.providers.moonshine_speech_provider import MoonshineSpeechProvider
    from hbllm.perception.providers.types import VisualEmbedding
    from hbllm.runtime.adapters.perception.audio_event_adapter import AudioEventPerceptionAdapter
    from hbllm.runtime.adapters.perception.speech_adapter import SpeechPerceptionAdapter
    from hbllm.runtime.adapters.perception.vision_adapter import VisionPerceptionAdapter

    # HB-120: Vision adapter with zero retrieved candidates preserves max ambiguity and 0 label provenance
    class _StubVisionProv:
        async def initialize(self) -> None:
            pass

        async def shutdown(self) -> None:
            pass

        async def encode(self, _data: Any) -> VisualEmbedding:
            return VisualEmbedding(
                vector=[0.2, 0.3],
                model_id="stub-siglip-actual",
                space_id="stub",
                embedding_type="semantic",
                dimensions=2,
            )

    vis = VisionPerceptionAdapter(underlying_provider=_StubVisionProv())  # type: ignore[arg-type]
    vis_out = await vis.observe(b"img")
    assert len(vis_out) == 1
    assert vis_out[0].candidate_concepts == []
    assert vis_out[0].ranking.best_score == 0.0
    assert vis_out[0].ranking.ambiguity == 1.0
    assert vis_out[0].epistemic_profile.label_provenance == 0.0
    assert vis_out[0].evidence.provenance.engine == "stub-siglip-actual"

    # HB-121: Empty PCM must NOT fabricate indoor=True at 0.85 confidence as yamnet-onnx
    audio_adapter = AudioEventPerceptionAdapter()
    await audio_adapter.initialize()
    empty_audio_ev = await audio_adapter.observe(b"")
    assert empty_audio_ev == []

    # Non-empty signal in heuristic mode carries ambient_heuristic provenance, never yamnet-onnx
    import numpy as np

    pcm_loud = (np.sin(np.linspace(0, 50, 3200)) * 16000).astype(np.int16).tobytes()
    real_audio_ev = await audio_adapter.observe(pcm_loud)
    assert len(real_audio_ev) >= 1
    for item in real_audio_ev:
        assert item.provider_provenance.provider == "ambient_heuristic"
        assert item.provider_provenance.model != "yamnet-onnx"
    scenes = [x for x in real_audio_ev if isinstance(x, AcousticSceneEvidence)]
    if scenes:
        assert scenes[0].confidence < 0.85

    # HB-122: Local-only speech adapter declares requires_network=False & blocks cloud fallback even if env enabled
    monkeypatch.setenv("HBLLM_ENABLE_CLOUD_ASR", "true")
    monkeypatch.setenv("NVIDIA_API_KEY", "fake-key")
    cloud_calls: list[int] = []

    speech_prov = MoonshineSpeechProvider(allow_cloud_fallback=False)

    async def _fail_if_called(*_a: Any, **_kw: Any) -> str:
        cloud_calls.append(1)
        return "cloud leak"

    monkeypatch.setattr(speech_prov, "_transcribe_nvidia_pcm", _fail_if_called)
    speech_adapter = SpeechPerceptionAdapter(
        underlying_provider=speech_prov, allow_cloud_fallback=False
    )
    assert speech_adapter.capability.requires_network is False
    speech_out = await speech_adapter.observe(pcm_loud)
    assert cloud_calls == []
    assert speech_out == []


@pytest.mark.asyncio
async def test_hb123_hb124_hb125_hb126_network_resilience_ownership_and_transport_isolation() -> (
    None
):
    """HB-123..126: Router ownership, CircuitBreaker cancel safety, Fallback no-chain breaker, RIL/Redis hardening."""
    import asyncio

    from hbllm.network.circuit_breaker import CircuitBreaker, CircuitState
    from hbllm.network.cognition_router import CognitionRouter, CognitionTask
    from hbllm.network.fallback import FallbackManager
    from hbllm.network.messages import Message, MessageType
    from hbllm.network.registry import ServiceRegistry
    from hbllm.network.routing.ril import RoutingIntelligenceLayer
    from hbllm.network.transports.inprocess import InProcessTransport
    from hbllm.network.transports.redis import RedisTransport

    # HB-123: Reservation-token bound ownership, ABA protection, and monotonic generation fencing
    router = CognitionRouter()
    reg_w1 = router.register_worker("w1", ["reasoning"], capacity=1)
    assert reg_w1.generation == 1
    t1 = CognitionTask(task_id="t1", domain="reasoning")
    assigned = router.route(t1)
    assert assigned is not None and assigned.current_load == 1
    assert t1.reservation_token is not None and t1.assigned_generation == 1
    tok1 = t1.reservation_token
    # Returned worker is a detached snapshot (mutating it does not alter router state)
    assigned.current_load = 0
    assert router._workers["w1"].current_load == 1
    assert router.release("w1", "unrelated_task_id", tok1) is False
    assert router.release("w1", "t1", "wrong_token") is False
    assert router._workers["w1"].current_load == 1
    assert router.route(CognitionTask(task_id="t2", domain="reasoning")) is None
    assert router.release("w1", "t1", tok1, success=True) is True
    assert router._workers["w1"].current_load == 0
    assert router.release("w1", "t1", tok1) is False  # Idempotent: duplicate release ignored

    # ABA test: replace w1, reuse task_id='t1', stale tok1 cannot settle new gen-2 reservation
    t_old = CognitionTask(task_id="t_aba", domain="reasoning")
    assert router.route(t_old) is not None
    stale_tok = t_old.reservation_token
    assert stale_tok is not None
    router.register_worker("w1", ["reasoning"], capacity=1)
    assert router._workers["w1"].generation == 2
    t_new = CognitionTask(task_id="t_aba", domain="reasoning")
    assert router.route(t_new) is not None
    assert t_new.reservation_token is not None and t_new.reservation_token != stale_tok
    perf_before = dict(router._workers["w1"].performance)
    assert router.release("w1", "t_aba", stale_tok, success=False) is False
    assert router._workers["w1"].current_load == 1
    assert router._workers["w1"].performance == perf_before
    assert router.release("w1", "t_aba", t_new.reservation_token, success=True) is True
    assert router._workers["w1"].current_load == 0

    # Deregister + re-register never reuses generation 2, and stale heartbeat is fenced
    router.deregister_worker("w1")
    w1_gen3 = router.register_worker("w1", ["reasoning"], capacity=1)
    assert w1_gen3.generation == 3
    router._workers["w1"].is_healthy = False
    assert router.heartbeat("w1", generation=1) is False
    assert router._workers["w1"].is_healthy is False
    assert router.heartbeat("w1", generation=3) is True
    assert router._workers["w1"].is_healthy is True
    # History entries redact live tokens
    assert all(hist.reservation_token is None for hist in router._task_history)

    # HB-124: Cancelled HALF_OPEN probe does not strand recovery slot
    cb = CircuitBreaker("n1", failure_threshold=1, recovery_timeout=0.005, half_open_max_calls=1)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    await asyncio.sleep(0.02)
    assert cb.state == CircuitState.HALF_OPEN

    async def _cancellable_op() -> str:
        await asyncio.sleep(10)
        return "ok"

    task = asyncio.create_task(cb.call(_cancellable_op))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cb.can_execute() is True
    ok_val = await cb.call(asyncio.sleep, 0, result="recovered")
    assert ok_val == "recovered"

    # HB-125: No-chain fallback discovery skips OPEN circuits & returns None if all blocked
    from hbllm.network.circuit_breaker import CircuitBreakerRegistry
    from hbllm.network.node import HealthStatus, NodeHealth, NodeInfo, NodeType

    reg = ServiceRegistry()
    await reg.start()
    await reg.register(
        NodeInfo(node_id="solo_node", node_type=NodeType.DOMAIN_MODULE, capabilities=["translate"])
    )
    await reg.update_health(NodeHealth(node_id="solo_node", status=HealthStatus.HEALTHY))
    cbs = CircuitBreakerRegistry(failure_threshold=1)
    fm = FallbackManager(reg, cbs)
    assert (await fm.resolve("translate")) is not None
    cbs.get("solo_node").record_failure()
    assert cbs.get("solo_node").state == CircuitState.OPEN
    assert (await fm.resolve("translate")) is None
    await reg.stop()

    # HB-126: Composite subscribe/unsubscribe clears ALL transports, & Redis enforces HMAC + tenant + wildcards
    ril = RoutingIntelligenceLayer()
    t_ipc = InProcessTransport(transport_id="ipc1")

    class _FakeRedisClient:
        def __init__(self) -> None:
            self.published: list[tuple[str, str]] = []

        async def publish(self, topic: str, wire: str) -> None:
            self.published.append((topic, wire))

        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            pass

    t_red = RedisTransport(transport_id="red1", auth_secret="super-secret")
    t_red.client = _FakeRedisClient()
    t_red._running = True
    await t_ipc.start()
    ril.register_transport(t_ipc, priority=0)
    ril.register_transport(t_red, priority=10)

    received: list[str] = []

    async def _handler(msg: Message) -> None:
        received.append(msg.id)

    comp_sub = await ril.subscribe("alerts.*", _handler, tenant_id="tenant_a")
    assert t_ipc.has_subscribers("alerts.fire") is True
    assert t_ipc.has_subscribers("alerts_evil") is False
    assert t_red.has_subscribers("alerts.fire") is True
    assert t_red.has_subscribers("alerts_evil") is False

    # Unsigned or cross-tenant delivery on RedisTransport is dropped
    unsigned_msg = Message(
        type=MessageType.EVENT,
        source_node_id="attacker",
        tenant_id="",
        topic="alerts.fire",
    ).model_dump_json()

    class _FakePubSub:
        def __init__(self, frames: list[dict[str, Any]]) -> None:
            self._frames = frames

        async def get_message(self, **_kw: Any) -> dict[str, Any] | None:
            if self._frames:
                return self._frames.pop(0)
            t_red._running = False
            return None

    msg_other_tenant = Message(
        type=MessageType.EVENT,
        source_node_id="peer_b",
        tenant_id="tenant_b",
        topic="alerts.fire",
        is_security_cleared=True,
    )
    msg_ok = Message(
        type=MessageType.EVENT,
        source_node_id="peer_a",
        tenant_id="tenant_a",
        topic="alerts.fire",
        is_security_cleared=True,
    )
    seen_cleared_flags: list[bool] = []
    received.clear()

    async def _check_handler(msg: Message) -> None:
        received.append(msg.id)
        seen_cleared_flags.append(msg.is_security_cleared)

    await ril.unsubscribe(comp_sub)
    comp_sub = await ril.subscribe("alerts.*", _check_handler, tenant_id="tenant_a")

    raw_b = msg_other_tenant.model_dump_json()
    raw_ok = msg_ok.model_dump_json()
    t_red.pubsub = _FakePubSub(
        [
            {"type": "message", "channel": "alerts.fire", "data": unsigned_msg},
            {"type": "message", "channel": "alerts.fire", "data": f"{t_red._sign(raw_b)}|{raw_b}"},
            {
                "type": "message",
                "channel": "alerts.fire",
                "data": f"{t_red._sign(raw_ok)}|{raw_ok}",
            },
        ]
    )
    await t_red._dispatch_loop()
    await asyncio.gather(*list(t_red._active_tasks), return_exceptions=True)
    assert received == [msg_ok.id]
    assert seen_cleared_flags == [False]  # Stripped forged remote security claim
    await ril.unsubscribe(comp_sub)
    assert t_ipc.has_subscribers("alerts.fire") is False
    assert t_red.has_subscribers("alerts.fire") is False
    await t_ipc.stop()


def test_hb123_high_concurrency_capacity_and_reservation_token_safety() -> None:
    """HB-123: 16 threads routing/releasing never oversubscribe worker capacity or duplicate task IDs."""
    from concurrent.futures import ThreadPoolExecutor

    from hbllm.network.cognition_router import CognitionRouter, CognitionTask

    router = CognitionRouter()
    router.register_worker("w_conc", ["reasoning"], capacity=3)

    def _worker(tid: int) -> None:
        task = CognitionTask(task_id=f"conc_{tid}", domain="reasoning")
        w = router.route(task)
        status = router.get_cluster_status()
        assert status["active_tasks"] <= 3
        if w is not None and task.reservation_token is not None:
            assert (
                router.release("w_conc", task.task_id, task.reservation_token, success=True) is True
            )

    with ThreadPoolExecutor(max_workers=16) as pool:
        for fut in [pool.submit(_worker, i) for i in range(80)]:
            fut.result(timeout=5.0)
    assert router._workers["w_conc"].current_load == 0
    assert router.get_cluster_status()["active_tasks"] == 0
