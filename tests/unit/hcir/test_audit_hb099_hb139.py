"""Acceptance and regression tests for consolidated audit findings HB-099 through HB-139."""

from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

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
