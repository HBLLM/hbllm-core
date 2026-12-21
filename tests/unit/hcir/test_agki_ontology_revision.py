"""AGKI R19–R24 & S01/S03/S05/S06/S07/S09/S11 regression suite."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController
from hbllm.hcir.graph import HCIREdge, HCIREdgeType
from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.language.core.ephemeral_evidence import ground_and_answer_ephemeral
from hbllm.hcir.nodes import HCIRNode, PhysicalEntityNode
from hbllm.hcir.reasoning.operators.analogy import AnalogyOperator, StructuralMapping
from hbllm.hcir.reasoning.operators.base import FrozenGraphView
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.types import Scope, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState

# ── R19 / AGKI-009: Depth cache, atomic full-batch cycle rejection & upsert_many ──


def test_r19_is_a_cache_respects_max_depth_and_reports_truncation(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "ont.db")
    assert (
        st.upsert_hypernyms([("en", "a", "b", "s"), ("en", "b", "c", "s"), ("en", "c", "d", "s")])
        == 3
    )
    assert st.upsert_hypernyms([("en", "a", "b", "s"), ("en", "b", "c", "s")]) == 0

    assert st.is_a("a", "d", max_depth=1) is False
    assert st.is_a_detailed("a", "d", max_depth=1)["status"] == "truncated"
    assert st.is_a("a", "d", max_depth=8) is True
    det = st.is_a_detailed("a", "d", max_depth=8)
    assert det["status"] == "true"
    assert det["path"] == ["a", "b", "c", "d"]
    assert st.is_a("a", "d", max_depth=1) is False
    assert st.is_a_detailed("d", "a", max_depth=8)["status"] == "false"


def test_r19_atomic_cycle_rejection_in_upsert_hypernyms_and_upsert_many(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "cyc.db")
    chain = [("en", f"n{i}", f"n{i + 1}", "s") for i in range(18)]
    assert st.upsert_hypernyms(chain) == 18
    rev_before = st.revision
    assert st.upsert_hypernyms([("en", "n18", "n0", "s")]) == 0
    assert st.revision == rev_before

    # Atomic rejection: NEITHER edge of a 2-edge or 3-edge cycle may be inserted!
    assert st.upsert_hypernyms([("en", "x", "y", "s"), ("en", "y", "x", "s")]) == 0
    assert st.is_a("x", "y") is False
    assert st.is_a("y", "x") is False
    assert st.revision == rev_before

    assert (
        st.upsert_hypernyms([("en", "p", "q", "s"), ("en", "q", "r", "s"), ("en", "r", "p", "s")])
        == 0
    )
    assert st.is_a("p", "q") is False
    assert st.revision == rev_before

    # upsert_many MUST also reject cyclic batches atomically!
    rec_a = SimpleNamespace(
        language="en",
        lemma="cyc_a",
        pos="noun",
        definition="test a",
        hypernyms=["cyc_b"],
        synonyms=[],
        thematic_roles=[],
        domain="general",
        frequency=1,
    )
    rec_b = SimpleNamespace(
        language="en",
        lemma="cyc_b",
        pos="noun",
        definition="test b",
        hypernyms=["cyc_a"],
        synonyms=[],
        thematic_roles=[],
        domain="general",
        frequency=1,
    )
    assert st.upsert_many([rec_a, rec_b], source="test") == (0, 0)
    assert st.is_a("cyc_a", "cyc_b") is False
    assert st.is_a("cyc_b", "cyc_a") is False
    assert st.revision == rev_before


# ── R20 / AGKI-012: Durable revision across reopen & per-source support semantics ──


def test_r20_durable_revision_and_same_source_downward_revision(tmp_path: Path) -> None:
    db_file = tmp_path / "rev.db"
    st = LexicalOntologyStore(db_file)
    r0 = st.revision
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", float("nan"), "s1")]) == 0
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", float("inf"), "s1")]) == 0
    assert st.revision == r0

    # Same source revising 0.8 -> 0.2 MUST actually lower effective weight to 0.2!
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", 0.8, "s1")]) == 1
    assert math.isclose(st.get_relations("a", relation="RelatedTo")[0][2], 0.8)
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", 0.2, "s1")]) == 1
    assert math.isclose(st.get_relations("a", relation="RelatedTo")[0][2], 0.2)

    # Independent corroborator s2=0.7 preserves 0.7 even if s1 drops to 0.0 (revoked).
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", 0.7, "s2")]) == 1
    st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", 0.0, "s1")])
    assert math.isclose(st.get_relations("a", relation="RelatedTo")[0][2], 0.7)

    # Revision MUST persist durably across SQLite close & reopen!
    saved_rev = st.revision
    assert saved_rev > r0
    st.close()
    reopened = LexicalOntologyStore(db_file)
    assert reopened.revision == saved_rev
    reopened.close()


# ── R21 / AGKI-017/020/044: Fail-closed ack, valid members & event dedup ──


def test_r21_registry_fail_closed_members_and_event_dedup() -> None:
    ws = HCIRWorkspaceState()

    class _BadWS:
        def __init__(self, ret: Any) -> None:
            self.graph = ws.graph
            self._ret = ret

        def commit_operations(self, _ops: Any, author: str = "") -> Any:
            return self._ret

    for bad_ack in (None, SimpleNamespace(), SimpleNamespace(is_committed=False)):
        reg = GroundedConceptRegistry(_BadWS(bad_ack))
        assert reg.register({"color": 1.0}, [], concept_name="bad_c") == ""
        assert not reg._prediction_history

    # Non-empty member_ids with zero valid in-graph members fails closed!
    ok_reg = GroundedConceptRegistry(ws)
    assert ok_reg.register({"color": 1.0}, ["ghost_1", "ghost_2"], concept_name="ghost_c") == ""

    # Valid commit + duplicate event_id replay never inflates prediction_count!
    cid = ok_reg.register({"color": 1.0}, [], concept_name="good_c")
    assert cid != ""
    ok_reg.record_prediction(cid, True, event_id="evt_1")
    ok_reg.record_prediction(cid, True, event_id="evt_1")
    concept = ok_reg.get_concept(cid)
    assert concept is not None and concept.prediction_count == 1
    for i in range(45):
        ok_reg.record_prediction(cid, i % 2 == 0, event_id=f"loop_{i}")
    assert len(ok_reg._prediction_history[cid]) <= 20
    ok_reg.record_prediction("nonexistent_concept_id", True)
    assert "nonexistent_concept_id" not in ok_reg._prediction_history


# ── R22 / AGKI-013: Preserve semantic qualifiers & reject distinct-stem mismatches ──


def test_r22_preserves_qualifiers_and_rejects_distinct_stem_ids() -> None:
    def _tm(pairs: list[tuple[str, str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        return {
            sid: {
                "acl_scope": "public",
                "content_digest": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                **extra,
            }
            for sid, txt, extra in pairs
        }

    pub = frozenset({"public"})
    # Distinct non-matching stems (alpha_1 vs beta_2) MUST abstain!
    t_b2 = "beta_2 voltage is 12 V."
    r_stem = ground_and_answer_ephemeral(
        "What is the voltage of alpha_1?",
        [{"source_id": "b2", "content": t_b2}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("b2", t_b2, {})]),
        require_trusted_metadata=True,
    )
    assert r_stem.is_known is False

    # Meaningful qualifier ("minimum" vs "maximum") MUST NOT be stripped!
    t_max = "unit_1 maximum voltage is 24 V."
    r_qual = ground_and_answer_ephemeral(
        "What is the minimum voltage of unit_1?",
        [{"source_id": "m1", "content": t_max}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("m1", t_max, {})]),
        require_trusted_metadata=True,
    )
    assert r_qual.is_known is False

    # Reversed taxonomy query MUST abstain.
    t1, t2 = "Every vexilon is a kestral.", "Every kestral is a polyform."
    r_rev = ground_and_answer_ephemeral(
        "Given the taxonomy, is polyform a vexilon?",
        [{"source_id": "r1", "content": t1}, {"source_id": "r2", "content": t2}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("r1", t1, {}), ("r2", t2, {})]),
        require_trusted_metadata=True,
    )
    assert r_rev.is_known is False and r_rev.reason_code == "taxonomic_relation_not_entailed"

    # Multi-token qualified entities ("Sensor A voltage" vs "Sensor B voltage") do NOT contradict.
    sa, sb = "Sensor A voltage is 18 V.", "Sensor B voltage is 9 V."
    r_sa = ground_and_answer_ephemeral(
        "What is the voltage of Sensor A?",
        [{"source_id": "sa", "content": sa}, {"source_id": "sb", "content": sb}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("sa", sa, {}), ("sb", sb, {})]),
        require_trusted_metadata=True,
    )
    assert r_sa.is_known is True and r_sa.is_contradicted is False
    assert "18 v" in r_sa.answer_text.lower()


# ── R23 / AGKI-006/034: Same URL different content preserves distinct versions & concept def ──


def test_r23_curiosity_preserves_versions_and_original_concept_def() -> None:
    ws = HCIRWorkspaceState()
    eng = EpistemicCuriosityController(capability_resolver=None, tiered_workspace=ws)
    assert eng._commit_summary_belief("quasarite", "Version 1 snippet.", "https://a.example/doc")
    assert eng._commit_summary_belief("quasarite", "Version 2 snippet.", "https://a.example/doc")
    assert eng._commit_summary_belief("quasarite", "Other source.", "https://b.example/doc")
    web_beliefs = [
        n
        for n in ws.graph.nodes.values()
        if "web_curiosity" in (getattr(n, "tags", None) or ())
        and getattr(n, "node_type", "") == "belief"
    ]
    assert len(web_beliefs) == 3
    cnode = ws.graph.get_node("web_concept_quasarite")
    assert cnode is not None
    assert getattr(cnode, "definition", "") == "Version 1 snippet."


# ── R24: Analogy rejects reversed asymmetric IS_A while allowing CAUSES feedback loops ──


def test_r24_analogy_asymmetric_vs_feedback_relations() -> None:
    sc = Scope(tenant_id="t", security_level=SecurityLevel.TENANT)
    nodes: dict[str, HCIRNode] = {
        "s1": PhysicalEntityNode(id="s1", name="s1", scope=sc),
        "s2": PhysicalEntityNode(id="s2", name="s2", scope=sc),
        "t1": PhysicalEntityNode(id="t1", name="t1", scope=sc),
        "t2": PhysicalEntityNode(id="t2", name="t2", scope=sc),
    }
    mapping = StructuralMapping(entity_map={"s1": "t1", "s2": "t2"}, relation_map={}, score=0.9)

    rev_part = HCIREdge(edge_type=HCIREdgeType.PART_OF, sources=["t2"], targets=["t1"])
    view_part = FrozenGraphView(nodes=nodes, edges={rev_part.id: rev_part}, scope=sc)
    assert (
        AnalogyOperator._transfer_inferences(
            view_part, mapping, [("s1", HCIREdgeType.PART_OF.value, "s2")], {"t1", "t2"}
        )
        == []
    )

    rev_causes = HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["t2"], targets=["t1"])
    view_causes = FrozenGraphView(nodes=nodes, edges={rev_causes.id: rev_causes}, scope=sc)
    assert (
        len(
            AnalogyOperator._transfer_inferences(
                view_causes, mapping, [("s1", HCIREdgeType.CAUSES.value, "s2")], {"t1", "t2"}
            )
        )
        == 1
    )


def test_r19_is_a_detailed_enforces_traversal_and_deadline_bounds(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "bounds.db")
    # Build a wide fanout + deep chain without cycles.
    edges = [
        ("en", "root", "b1", "s"),
        ("en", "root", "b2", "s"),
        ("en", "b1", "b1_1", "s"),
        ("en", "b1", "b1_2", "s"),
        ("en", "b2", "b2_1", "s"),
        ("en", "b2_1", "leaf", "s"),
    ]
    assert st.upsert_hypernyms(edges) == len(edges)
    assert st.is_a_detailed("root", "leaf", max_edges=1)["status"] == "truncated"
    assert st.is_a_detailed("root", "leaf", max_visited=2)["status"] == "truncated"
    assert st.is_a_detailed("root", "leaf", deadline_mono=0.0)["status"] == "truncated"
    assert st.is_a_detailed("root", "leaf", max_depth=8)["status"] == "true"


def test_r25_agki_v2_suite_size_and_seed_disjointness() -> None:
    from benchmarks.iiec.families.agki_v2 import build_agki_v2_dev_cases

    c101 = build_agki_v2_dev_cases(seed=101)
    c202 = build_agki_v2_dev_cases(seed=202)
    assert len(c101) == 120
    assert len(c202) == 120
    ids101 = {c.task.episode_id for c in c101}
    ids202 = {c.task.episode_id for c in c202}
    assert len(ids101) == 120
    assert len(ids202) == 120
    assert ids101.isdisjoint(ids202)
    # At least 105/120 full (family, goal, observation) tuples differ across seeds.
    pairs101 = {
        (c.task.family_id, c.task.goal, str([o.content for o in c.task.observations])) for c in c101
    }
    pairs202 = {
        (c.task.family_id, c.task.goal, str([o.content for o in c.task.observations])) for c in c202
    }
    assert len(pairs101 & pairs202) <= 15
