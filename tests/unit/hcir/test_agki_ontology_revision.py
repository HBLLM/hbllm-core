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


def test_r20a_revise_concept_alignment_no_resurrection_and_whole_revoke(tmp_path: Path) -> None:
    db = tmp_path / "r20a.db"
    st = LexicalOntologyStore(db)
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A")]) == 1
    assert st.revise_concept_alignment(
        language="si", lemma="probe", en_concept="thing", new_confidence=0.0, source="A"
    )
    assert st.list_alignments("probe", language="si") == []
    # Lower unrelated source B MUST NOT resurrect revoked source A=0.9!
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.2, "B")]) == 1
    got = [
        (c.en_concept, round(c.confidence, 4), c.source)
        for c in st.list_alignments("probe", language="si")
    ]
    assert got == [("thing", 0.2, "B")]

    # Secondary source revision still bumps revision even when max unchanged.
    rev_before = st.revision
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.1, "C")]) == 1
    assert st.revision > rev_before
    # Whole-alignment revocation clears all sources atomically.
    assert st.revise_concept_alignment(
        language="si", lemma="probe", en_concept="thing", new_confidence=0.0, source=None
    )
    assert st.list_alignments("probe", language="si") == []
    saved_rev = st.revision
    st.close()
    reopened = LexicalOntologyStore(db)
    assert reopened.revision == saved_rev
    assert reopened.list_alignments("probe", language="si") == []
    reopened.close()


def test_r20b_durable_revision_all_writers_and_legacy_migration(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "r20b.db"
    st = LexicalOntologyStore(db)
    r0 = st.revision
    st.upsert_sense(lemma="florp", pos="noun", definition="first")
    r1 = st.revision
    assert r1 > r0
    st.revise_sense(st.lookup_senses("florp")[0].sense_id, confidence=0.5)
    r2 = st.revision
    assert r2 > r1
    assert st.upsert_surface_forms([("en", "florps", "florp", "noun", "[]")]) == 1
    r3 = st.revision
    assert r3 > r2
    assert st.upsert_transliterations([("si", "mal", "මල්", 3, "t")]) == 1
    r4 = st.revision
    assert r4 > r3
    assert st.record_thematic_roles({"florpize": ["agent", "theme"]}, source="t") == 1
    r5 = st.revision
    assert r5 > r4
    st.close()

    # Inject legacy pre-support-table rows and reopen: migration MUST preserve 0.8 from A!
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO semantic_relations (language, subject, relation, object, weight, source) "
        "VALUES ('en','legacy_x','RelatedTo','thing',0.8,'A')"
    )
    conn.execute(
        "INSERT INTO concept_alignments (language, lemma, en_concept, confidence, source) "
        "VALUES ('si','legacy_p','thing',0.8,'A')"
    )
    conn.commit()
    conn.close()

    reopened = LexicalOntologyStore(db)
    assert reopened.revision == r5
    reopened.upsert_semantic_relations([("en", "legacy_x", "RelatedTo", "thing", 0.2, "B")])
    assert math.isclose(reopened.get_relations("legacy_x", relation="RelatedTo")[0][2], 0.8)
    reopened.upsert_concept_alignments([("si", "legacy_p", "thing", 0.2, "B")])
    assert math.isclose(reopened.list_alignments("legacy_p", language="si")[0].confidence, 0.8)
    reopened.close()


def test_r19_upsert_many_strips_self_edge_from_json_and_locks(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "self.db")
    rec = SimpleNamespace(
        language="en",
        lemma="selfie",
        pos="noun",
        definition="self loop check",
        hypernyms=["selfie", "object"],
        synonyms=[],
        thematic_roles=[],
        domain="general",
        frequency=1,
    )
    entries, edges = st.upsert_many([rec], source="test")
    assert entries == 1 and edges == 1
    found = st.lookup("selfie")
    assert found and "selfie" not in found[0].hypernyms
    assert "object" in found[0].hypernyms
    # Batch-wide edge cap triggers fail-closed when traversing pending/existing outgoing edges.
    assert st.upsert_hypernyms([("en", "a2", "a3", "s"), ("en", "a3", "a4", "s")]) == 2
    assert st._validate_hypernym_batch([("en", "a1", "a2", "s")], max_total_edges=0) is False


def test_r21_registry_durable_anti_replay_and_rejects_partial_invalid_members() -> None:
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

    ws = HCIRWorkspaceState()
    sc = Scope(tenant_id="default", security_level=SecurityLevel.TENANT)
    n1 = PhysicalEntityNode(id="e_ok", name="ok", scope=sc)
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=n1.id, node_data=n1.model_dump()
            )
        ],
        author="test",
    )
    reg = GroundedConceptRegistry(ws)
    # Partial invalid member list MUST fail closed (never silently drop missing_ghost).
    assert reg.register({"k": 1.0}, ["e_ok", "missing_ghost"], concept_name="partial_c") == ""

    # Valid registration + replay after >64 distinct events + cold-reconstructed registry!
    cid = reg.register({"k": 1.0}, ["e_ok"], concept_name="valid_c")
    assert cid != ""
    reg.record_prediction(cid, True, event_id="evt_0")
    for i in range(1, 70):
        reg.record_prediction(cid, True, event_id=f"evt_{i}")
    c_mid = reg.get_concept(cid)
    assert c_mid is not None and c_mid.prediction_count == 70
    # Same process replay after >64 events MUST be rejected!
    reg.record_prediction(cid, True, event_id="evt_0")
    c_after = reg.get_concept(cid)
    assert c_after is not None and c_after.prediction_count == 70
    # Cold-reconstructed registry sharing committed graph MUST still reject evt_0 replay!
    reg_cold = GroundedConceptRegistry(ws)
    reg_cold.record_prediction(cid, False, event_id="evt_0")
    c_cold = reg_cold.get_concept(cid)
    assert c_cold is not None and c_cold.prediction_count == 70


def test_r22_proof_boundary_exact_ids_and_current_metadata() -> None:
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
    # Partial entity match ("pump_1" present, "tank_2" absent) MUST abstain!
    t_part = "pump_1 is painted blue."
    r_part = ground_and_answer_ephemeral(
        "Is pump_1 near tank_2?",
        [{"source_id": "u1", "content": t_part}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("u1", t_part, {})]),
        require_trusted_metadata=True,
    )
    assert r_part.is_known is False

    # Authoritative evidence_status="current" satisfies leading "current" qualifier!
    t_cur = "srv_1 torque limit is 45 Nm."
    r_cur = ground_and_answer_ephemeral(
        "What is the current torque limit of srv_1?",
        [{"source_id": "c1", "content": t_cur}],
        authorized_scopes=pub,
        trusted_metadata=_tm(
            [
                (
                    "c1",
                    t_cur,
                    {
                        "doc_lineage": "lin1",
                        "entity_id": "srv_1",
                        "attribute": "torque limit",
                        "version": 2,
                        "evidence_status": "current",
                    },
                )
            ]
        ),
        require_trusted_metadata=True,
    )
    assert r_cur.is_known is True and r_cur.provenance_kind == "verified_claim"
    assert "45 nm" in r_cur.answer_text.lower()

    # Superseded / unverified observations MUST NOT satisfy leading "current" via metadata!
    r_unv = ground_and_answer_ephemeral(
        "What is the current torque limit of srv_1?",
        [{"source_id": "u_cur", "content": t_cur}],
        authorized_scopes=pub,
        require_trusted_metadata=True,
    )
    assert r_unv.is_known is False

    # Non-lifecycle qualifier ("maximum" vs "minimum") STILL strictly rejected!
    t_max = "srv_1 maximum torque limit is 80 Nm."
    r_max = ground_and_answer_ephemeral(
        "What is the minimum torque limit of srv_1?",
        [{"source_id": "m1", "content": t_max}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("m1", t_max, {"evidence_status": "current"})]),
        require_trusted_metadata=True,
    )
    assert r_max.is_known is False


def test_r24_analogy_allows_mutual_depends_on() -> None:
    sc = Scope(tenant_id="t", security_level=SecurityLevel.TENANT)
    nodes: dict[str, HCIRNode] = {
        "s1": PhysicalEntityNode(id="s1", name="s1", scope=sc),
        "s2": PhysicalEntityNode(id="s2", name="s2", scope=sc),
        "t1": PhysicalEntityNode(id="t1", name="t1", scope=sc),
        "t2": PhysicalEntityNode(id="t2", name="t2", scope=sc),
    }
    mapping = StructuralMapping(entity_map={"s1": "t1", "s2": "t2"}, relation_map={}, score=0.9)
    rev_dep = HCIREdge(edge_type=HCIREdgeType.DEPENDS_ON, sources=["t2"], targets=["t1"])
    view_dep = FrozenGraphView(nodes=nodes, edges={rev_dep.id: rev_dep}, scope=sc)
    assert (
        len(
            AnalogyOperator._transfer_inferences(
                view_dep, mapping, [("s1", HCIREdgeType.DEPENDS_ON.value, "s2")], {"t1", "t2"}
            )
        )
        == 1
    )


def test_r25_scorer_boundary_matches_values_without_substring_collision() -> None:
    from benchmarks.iiec.contracts import CandidateOutput, OutputKind
    from benchmarks.iiec.scorers.deterministic import SCORER_VERSION, score_episode

    assert SCORER_VERSION == "1.2.1"
    ok_out = CandidateOutput(
        episode_id="ep_ok", output_kind=OutputKind.ANSWER, answer="coil voltage is 46 V."
    )
    ok_res = score_episode(ok_out, {"required_terms": ["46 v"], "forbidden_terms": ["6 v"]})
    assert ok_res.mandatory_predicates["required_terms"] is True
    assert ok_res.mandatory_predicates["no_forbidden_terms"] is True

    bad_out = CandidateOutput(
        episode_id="ep_bad", output_kind=OutputKind.ANSWER, answer="coil voltage is 6 V."
    )
    bad_res = score_episode(bad_out, {"required_terms": ["46 v"], "forbidden_terms": ["6 v"]})
    assert bad_res.mandatory_predicates["no_forbidden_terms"] is False

    # All 6 exact R25 audit counterexamples for required_terms=["6 v"]:
    cases = [
        ("voltage is 46 V.", False),
        ("voltage is 6 V.", True),
        ("voltage is 4.6 V.", False),
        ("voltage is -6 V.", False),
        ("the sensor reads \u22126 V.", False),
        ("voltage is not 6 V.", False),
        ("never reported that the voltage was 6 V.", False),
        ("voltage is 6 V is wrong; the actual voltage is 46 V.", False),
    ]
    for txt, expected in cases:
        res = score_episode(
            CandidateOutput(episode_id="ce", output_kind=OutputKind.ANSWER, answer=txt),
            {"required_terms": ["6 v"]},
        )
        assert res.mandatory_predicates["required_terms"] is expected, (
            f"Unexpected match for {txt!r}: got {res.mandatory_predicates['required_terms']}"
        )


def test_r25_real_vm_skill_transfer_and_revocation(tmp_path: Path) -> None:
    """Real local ISA v2 VM acquisition -> durable disk reload -> novel target execution -> revocation."""
    import asyncio
    import json

    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist, SyscallDispatcher
    from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
    from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.kernel.transaction_manager import TransactionManager
    from hbllm.hcir.kernel.verification import create_default_pipeline
    from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLedger
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    def _ep_stream(target: str) -> InstructionStream:
        return InstructionStream(
            author="vm_exp",
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    params={"pattern": {"id": target}, "bind": "$r0"},
                    cost_estimate=10,
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "motor.navigate", "params": {"target": target}},
                    cost_estimate=15,
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "motor.interact", "params": {"target": target}},
                    cost_estimate=15,
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=1),
            ],
        )

    # 1. Acquire & consolidate inside LibraryLearner with real receipt ledger.
    tw = TieredWorkspace(tenant_id="default")
    rcpt_ledger = ExecutionReceiptLedger()
    learner = LibraryLearner(
        tiered_workspace=tw,
        tenant_id="default",
        principal_id="p_vm",
        world_id="w_vm",
        min_mdl_gain=0.05,
        ledger_db_path=tmp_path / "vm_inbox.db",
        receipt_lookup=rcpt_ledger.as_read_only(),
        strict_mode=True,
    )
    for ep in range(2):
        s = _ep_stream(f"train_obj_{ep}")
        r = ExecutionReceipt(
            execution_id=f"vm_rcpt_{ep}",
            instruction_stream_hash=s.compute_hash(),
            success=True,
        )
        r.certificate_hash = r.compute_certificate_hash()
        rcpt_ledger.record_issued(
            r, digest=r.certificate_hash, tenant_id="default", scope_key="p_vm:w_vm"
        )
        learner.record_receipt(
            r,
            source_stream=s,
            goal_verified=True,
            tenant_id="default",
            principal_id="p_vm",
            world_id="w_vm",
            dependence_group=f"vm_dep_{ep}",
            episode_epoch=ep,
        )

    # Live VM helper defined BEFORE consolidation so behavior_validator genuinely executes VM!
    def _instantiate_stream(stream: InstructionStream, target: str) -> InstructionStream:
        pvars = {
            str(v)
            for i in stream.instructions
            if i.opcode == Opcode.EXECUTE
            for v in (i.params.get("params") or {}).values()
            if isinstance(v, str) and v.startswith("?")
        }
        new_ins: list[Instruction] = []
        for i in stream.instructions:
            if i.opcode == Opcode.UNIFY:
                pat = dict(i.params.get("pattern") or {})
                if "id" in pat:
                    pat["id"] = target
                new_ins.append(Instruction(opcode=i.opcode, params={**i.params, "pattern": pat}))
            elif i.opcode == Opcode.EXECUTE:
                pd = dict(i.params.get("params") or {})
                for k, v in pd.items():
                    if isinstance(v, str) and v in pvars:
                        pd[k] = target
                new_ins.append(Instruction(opcode=i.opcode, params={**i.params, "params": pd}))
            else:
                new_ins.append(i)
        return InstructionStream(author="cold_vm_replay", instructions=new_ins)

    def _run_sim_stream(
        stream: InstructionStream,
        target: str,
        world_meta: dict[str, dict[str, Any]],
        allowed_caps: set[str],
    ) -> tuple[bool, dict[str, Any]]:
        cold_ws = HCIRWorkspaceState()
        ent_node = PhysicalEntityNode(
            id=target,
            name=target,
            scope=Scope(tenant_id="default", security_level=SecurityLevel.TENANT),
        )
        cold_ws.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ent_node.id,
                    node_data=ent_node.model_dump(),
                )
            ],
            author="sim_setup",
        )
        sim_state: dict[str, Any] = {"visited": [], "interacted": [], "receipts": []}
        dispatcher = SyscallDispatcher()

        async def _exec_handler(ins: Instruction, _w: Any, _s: Any) -> dict[str, Any]:
            cap = str(ins.params.get("capability", ""))
            tgt = str((ins.params.get("params") or {}).get("target", ""))
            if cap not in allowed_caps:
                return {"ok": False, "error": f"revoked:{cap}"}
            meta = world_meta.get(tgt, {})
            if cap == "motor.navigate":
                sim_state["visited"].append(tgt)
                sim_state["receipts"].append(f"nav:{tgt}")
                return {"ok": True, "effect": f"nav:{tgt}"}
            if cap == "motor.interact":
                if not meta.get("affords_interact", False):
                    return {"ok": False, "error": f"non_interactable:{tgt}"}
                sim_state["interacted"].append(tgt)
                sim_state["receipts"].append(f"act:{tgt}")
                return {"ok": True, "effect": f"act:{tgt}"}
            return {"ok": False, "error": f"unknown_cap:{cap}"}

        dispatcher.register(Opcode.EXECUTE, _exec_handler)
        cold_tx_mgr = TransactionManager(cold_ws, verification_stages=create_default_pipeline())
        cold_services = KernelServices(
            workspace=cold_ws,
            transaction_manager=cold_tx_mgr,
            capability_resolver=CapabilityResolver(),
            scheduler=KernelInstructionScheduler(),
        )
        interp = HCIRInterpreter(
            cold_ws,
            cold_services,
            dispatcher=dispatcher,
            syscall_allowlist=SyscallAllowlist(strict=True, extra_allowed=allowed_caps),
        )
        res = asyncio.run(interp.execute(_instantiate_stream(stream, target)))
        return bool(res.success), sim_state

    def _vm_behavior_validator(cand: Any) -> tuple[bool, int, int]:
        stream = getattr(cand, "stream", None)
        if not isinstance(stream, InstructionStream):
            return (False, 0, 1)
        pos = 0
        neg = 0
        for probe in ("probe_a", "probe_b"):
            ok_p, st_p = _run_sim_stream(
                stream,
                probe,
                {probe: {"affords_interact": True}},
                {"motor.navigate", "motor.interact"},
            )
            if ok_p and st_p["interacted"] == [probe]:
                pos += 1
            else:
                neg += 1
        return (neg == 0 and pos >= 2, pos, neg)

    # Genuine live-VM behavioral validation before skill promotion!
    learner.sleep_consolidation(
        tw,
        tenant_id="default",
        principal_id="p_vm",
        world_id="w_vm",
        behavior_validator=_vm_behavior_validator,
        require_behavioral_validation=True,
        require_durable_commit=False,
    )
    promoted = [sk for sk in learner.promoted_skills.values() if sk.bytecode_stream]
    assert len(promoted) >= 1
    snap_path = tmp_path / "vm_skills.json"
    snap_path.write_text(
        json.dumps([sk.model_dump(mode="json") for sk in promoted], sort_keys=True),
        encoding="utf-8",
    )

    # 2. Cold restart: brand-new workspace, kernel services, simulator & HCIRInterpreter!
    loaded_raw = json.loads(snap_path.read_text(encoding="utf-8"))
    template_stream = InstructionStream(**loaded_raw[0]["bytecode_stream"])
    sym_vars = sorted(
        {
            str(v)
            for i in template_stream.instructions
            if i.opcode == Opcode.EXECUTE
            for v in (i.params.get("params") or {}).values()
            if isinstance(v, str) and v.startswith("?")
        }
    )
    assert sym_vars

    # Positive novel-target execution -> independently observed state & effect receipts!
    ok_pos, state_pos = _run_sim_stream(
        template_stream,
        "unseen_valve_999",
        {"unseen_valve_999": {"affords_interact": True}},
        {"motor.navigate", "motor.interact"},
    )
    assert ok_pos is True
    assert state_pos["visited"] == ["unseen_valve_999"]
    assert state_pos["interacted"] == ["unseen_valve_999"]
    assert "act:unseen_valve_999" in state_pos["receipts"]

    # Negative-mechanism control: similar target lacking affordance MUST NOT mutate!
    ok_neg, state_neg = _run_sim_stream(
        template_stream,
        "solid_wall_999",
        {"solid_wall_999": {"affords_interact": False}},
        {"motor.navigate", "motor.interact"},
    )
    assert ok_neg is False
    assert state_neg["interacted"] == []

    # Permission revocation control: revoking motor.interact MUST block execution!
    ok_rev, state_rev = _run_sim_stream(
        template_stream,
        "unseen_valve_999",
        {"unseen_valve_999": {"affords_interact": True}},
        {"motor.navigate"},
    )
    assert ok_rev is False
    assert state_rev["interacted"] == []


def test_r19_concurrent_opposed_hypernyms_serialized_no_cycle(tmp_path: Path) -> None:
    """Simultaneous opposing threads on one store MUST serialize via BEGIN IMMEDIATE (zero 2-cycle)."""
    import threading

    st = LexicalOntologyStore(tmp_path / "conc_dag.db")
    bar = threading.Barrier(2)
    results: list[tuple[str, str, int]] = []
    errors: list[BaseException] = []

    def _worker(child: str, parent: str) -> None:
        try:
            # Barrier is strictly OUTSIDE the store lock so we never deadlock serialized writers!
            bar.wait(timeout=5)
            results.append((child, parent, st.upsert_hypernyms([("en", child, parent, "t")])))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("x", "y"))
    t2 = threading.Thread(target=_worker, args=("y", "x"))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors
    # Exactly ONE opposing edge succeeds (count=1); the other is atomically rejected (count=0)!
    assert sorted(r[2] for r in results) == [0, 1]
    rows = st._conn.execute(
        "SELECT child, parent FROM hypernym_edges WHERE child IN ('x', 'y')"
    ).fetchall()
    assert len(rows) == 1

    # Also verify simultaneous upsert_many opposing edges preserve acyclicity!
    bar2 = threading.Barrier(2)
    many_res: list[tuple[int, int]] = []

    def _many_worker(lemma: str, parent: str) -> None:
        rec = SimpleNamespace(
            language="en",
            lemma=lemma,
            pos="noun",
            definition="conc test",
            hypernyms=[parent],
            synonyms=[],
            thematic_roles=[],
            domain="general",
            frequency=1,
        )
        bar2.wait(timeout=5)
        many_res.append(st.upsert_many([rec], source="t"))

    tm1 = threading.Thread(target=_many_worker, args=("u", "v"))
    tm2 = threading.Thread(target=_many_worker, args=("v", "u"))
    tm1.start()
    tm2.start()
    tm1.join(timeout=10)
    tm2.join(timeout=10)
    assert sorted(x[1] for x in many_res) == [0, 1]
    uv_rows = st._conn.execute(
        "SELECT child, parent FROM hypernym_edges WHERE child IN ('u', 'v')"
    ).fetchall()
    assert len(uv_rows) == 1
    st.close()


def test_r20a_absent_revision_rejected_and_tombstone_blocks_stale_replay(tmp_path: Path) -> None:
    """Revising an absent alignment returns False; revoked source tombstone blocks stale replay."""
    db = tmp_path / "r20a_tomb.db"
    st = LexicalOntologyStore(db)
    # 1. Revising a nonexistent alignment MUST NOT create it!
    assert (
        st.revise_concept_alignment(
            language="si", lemma="absent", en_concept="thing", new_confidence=0.2
        )
        is False
    )
    assert st.list_alignments("absent", language="si") == []

    # 2. Source A submits version 1 (0.9), then is revoked at version 2.
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A", 1)]) == 1
    assert (
        st.revise_concept_alignment(
            language="si",
            lemma="probe",
            en_concept="thing",
            new_confidence=0.0,
            source="A",
            version=2,
        )
        is True
    )
    assert st.list_alignments("probe", language="si") == []

    # Re-delivering unversioned OR stale version<=2 from revoked source A MUST NOT resurrect!
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A")]) == 0
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A", 1)]) == 0
    assert st.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A", 2)]) == 0
    assert st.list_alignments("probe", language="si") == []

    # Reopen preserves tombstone!
    st.close()
    reopened = LexicalOntologyStore(db)
    assert reopened.upsert_concept_alignments([("si", "probe", "thing", 0.9, "A", 2)]) == 0
    assert reopened.list_alignments("probe", language="si") == []

    # Genuinely newer authorized version=3 from A IS accepted!
    assert reopened.upsert_concept_alignments([("si", "probe", "thing", 0.75, "A", 3)]) == 1
    got = [
        (c.en_concept, round(c.confidence, 4), c.source)
        for c in reopened.list_alignments("probe", language="si")
    ]
    assert got == [("thing", 0.75, "A")]
    reopened.close()


def test_r20a_whole_revision_preserves_source_tombstones_and_version_rules(tmp_path: Path) -> None:
    """Must-fix 1: whole revision/revocation keeps source tombstones & enforces version ordering."""
    db = tmp_path / "r20a_whole.db"
    st = LexicalOntologyStore(db)
    assert (
        st.upsert_concept_alignments(
            [("si", "whole", "thing", 0.9, "A", 7), ("si", "whole", "thing", 0.4, "B", 5)]
        )
        == 2
    )
    # Same-version conflicting update rejected; unversioned overwrite of versioned A rejected.
    assert st.upsert_concept_alignments([("si", "whole", "thing", 0.2, "A", 7)]) == 0
    assert st.upsert_concept_alignments([("si", "whole", "thing", 0.3, "A")]) == 0
    # Explicit revision of missing source C under existing A rejected (no silent create).
    assert (
        st.revise_concept_alignment(
            language="si", lemma="whole", en_concept="thing", new_confidence=0.2, source="C"
        )
        is False
    )
    # Malformed / negative version rejected without exception or mutation.
    assert (
        st.revise_concept_alignment(
            language="si", lemma="whole", en_concept="thing", new_confidence=0.0, version=-1
        )
        is False
    )
    # Stale whole revocation (version=1 < max_existing_v=7) rejected!
    assert (
        st.revise_concept_alignment(
            language="si", lemma="whole", en_concept="thing", new_confidence=0.0, version=1
        )
        is False
    )
    # Valid whole revocation at version=8 clears projection AND preserves A/B tombstones!
    assert (
        st.revise_concept_alignment(
            language="si", lemma="whole", en_concept="thing", new_confidence=0.0, version=8
        )
        is True
    )
    assert st.list_alignments("whole", language="si") == []
    st.close()

    reopened = LexicalOntologyStore(db)
    # Stale replay of A v7 & B v5 MUST stay rejected after reopen!
    assert reopened.upsert_concept_alignments([("si", "whole", "thing", 0.9, "A", 7)]) == 0
    assert reopened.upsert_concept_alignments([("si", "whole", "thing", 0.4, "B", 5)]) == 0
    assert reopened.list_alignments("whole", language="si") == []

    # Whole downward positive override (A v9 -> whole=0.1 v10) also blocks A v9 replay!
    assert reopened.upsert_concept_alignments([("si", "whole", "thing", 0.9, "A", 9)]) == 1
    assert (
        reopened.revise_concept_alignment(
            language="si", lemma="whole", en_concept="thing", new_confidence=0.1, version=10
        )
        is True
    )
    assert math.isclose(reopened.list_alignments("whole", language="si")[0].confidence, 0.1)
    assert reopened.upsert_concept_alignments([("si", "whole", "thing", 0.9, "A", 9)]) == 0
    assert math.isclose(reopened.list_alignments("whole", language="si")[0].confidence, 0.1)
    reopened.close()


def test_r19_rollback_never_leaks_uncommitted_read_into_cache(tmp_path: Path) -> None:
    """Must-fix 2: reader thread cannot observe or cache uncommitted rows across writer rollback."""
    import threading
    import time

    st = LexicalOntologyStore(tmp_path / "dirty_read.db")
    rev_before = st.revision
    entered = threading.Event()
    orig_stage = st._stage_revision_in_tx

    def _fail_after_pause() -> int:
        entered.set()
        time.sleep(0.15)
        raise RuntimeError("injected fault before durable revision")

    st._stage_revision_in_tx = _fail_after_pause  # type: ignore[method-assign]
    writer_err: list[BaseException] = []
    reader_obs: list[list[str]] = []

    def _writer() -> None:
        try:
            st.upsert_hypernyms([("en", "dirty", "ghost", "test")])
        except BaseException as exc:
            writer_err.append(exc)

    def _reader() -> None:
        entered.wait(timeout=5)
        reader_obs.append(st.get_hypernyms("dirty"))

    wt = threading.Thread(target=_writer)
    rt = threading.Thread(target=_reader)
    wt.start()
    rt.start()
    wt.join(timeout=10)
    rt.join(timeout=10)
    st._stage_revision_in_tx = orig_stage  # type: ignore[method-assign]

    assert len(writer_err) == 1
    assert reader_obs == [[]]
    assert st.get_hypernyms("dirty") == []
    assert (
        st._conn.execute(
            "SELECT child, parent FROM hypernym_edges WHERE child = 'dirty'"
        ).fetchall()
        == []
    )
    assert st.revision == rev_before
    st.close()


def test_r20a_rejected_whole_revision_is_strictly_atomic_no_partial_tombstone(
    tmp_path: Path,
) -> None:
    """Exact bdebe9f5 re-audit repro: rejected/no-op whole revision leaves ALL support rows untouched."""
    db = tmp_path / "r20a_atomic.db"
    st = LexicalOntologyStore(db)
    assert st.upsert_concept_alignments([("si", "conflict", "thing", 0.9, "A", 7)]) == 1
    assert st.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.2, version=8
    )
    assert st.upsert_concept_alignments([("si", "conflict", "thing", 0.7, "B", 8)]) == 1
    before_revision = st.revision
    rows_before = st._conn.execute(
        "SELECT source, weight, version, revoked FROM ontology_source_support "
        "WHERE table_name='concept_alignments' AND key_id=? ORDER BY source",
        ("si\0conflict\0thing",),
    ).fetchall()
    # Conflicting positive whole revision at same version=8 -> False, ZERO mutation!
    assert not st.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.1, version=8
    )
    # Conflicting zero whole revocation at same version=8 -> False, ZERO mutation!
    assert not st.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.0, version=8
    )
    # Identical replay/no-op at same version=8 -> False, ZERO mutation (B stays active)!
    assert not st.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.2, version=8
    )
    # Stale whole revision at version=7 -> False, ZERO mutation!
    assert not st.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.0, version=7
    )
    rows_after = st._conn.execute(
        "SELECT source, weight, version, revoked FROM ontology_source_support "
        "WHERE table_name='concept_alignments' AND key_id=? ORDER BY source",
        ("si\0conflict\0thing",),
    ).fetchall()
    assert rows_after == rows_before
    assert st.revision == before_revision
    assert st.align_to_english("conflict", language="si") == "thing"
    assert math.isclose(st.list_alignments("conflict", language="si")[0].confidence, 0.7)

    # Reopen confirms persisted support, projection & revision agree identically!
    st.close()
    reopened = LexicalOntologyStore(db)
    rows_reopen = reopened._conn.execute(
        "SELECT source, weight, version, revoked FROM ontology_source_support "
        "WHERE table_name='concept_alignments' AND key_id=? ORDER BY source",
        ("si\0conflict\0thing",),
    ).fetchall()
    assert rows_reopen == rows_before
    assert reopened.revision == before_revision
    assert math.isclose(reopened.list_alignments("conflict", language="si")[0].confidence, 0.7)

    # Valid later whole revision at version=9 succeeds and overrides B=0.7 -> 0.15!
    assert reopened.revise_concept_alignment(
        language="si", lemma="conflict", en_concept="thing", new_confidence=0.15, version=9
    )
    assert math.isclose(reopened.list_alignments("conflict", language="si")[0].confidence, 0.15)
    assert reopened.revision == before_revision + 1
    reopened.close()
