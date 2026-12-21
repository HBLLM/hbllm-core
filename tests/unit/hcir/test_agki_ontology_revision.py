"""AGKI C1/C3/C4 regression tests covering S03, S05, S06, S07, S09, and S11."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController
from hbllm.hcir.graph import HCIREdge, HCIREdgeType
from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.nodes import HCIRNode, PhysicalEntityNode
from hbllm.hcir.reasoning.operators.analogy import AnalogyOperator, StructuralMapping
from hbllm.hcir.reasoning.operators.base import FrozenGraphView
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.types import Scope, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState

# ── AGKI-009 / S03: Taxonomy cache, depth>16 cycles, intra-batch cycles & counts ──


def test_agki_009_is_a_cache_respects_max_depth_and_reports_truncation(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "ont.db")
    assert (
        st.upsert_hypernyms([("en", "a", "b", "s"), ("en", "b", "c", "s"), ("en", "c", "d", "s")])
        == 3
    )
    # Duplicate batch insert reports 0 newly inserted rows (not 3).
    assert st.upsert_hypernyms([("en", "a", "b", "s"), ("en", "b", "c", "s")]) == 0

    # Shallow -> deep must NOT pollute cache.
    assert st.is_a("a", "d", max_depth=1) is False
    assert st.is_a_detailed("a", "d", max_depth=1)["status"] == "truncated"
    assert st.is_a("a", "d", max_depth=8) is True
    det = st.is_a_detailed("a", "d", max_depth=8)
    assert det["status"] == "true"
    assert det["path"] == ["a", "b", "c", "d"]

    # Deep -> shallow must NOT pollute cache.
    assert st.is_a("a", "d", max_depth=1) is False

    # Complete search with no path returns "false" (NOT "truncated").
    assert st.is_a_detailed("d", "a", max_depth=8)["status"] == "false"


def test_agki_009_rejects_deep_cycles_and_intra_batch_cycles(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "cyc.db")
    # Chain of length 18 (> old 16-depth cutoff).
    chain = [("en", f"n{i}", f"n{i + 1}", "s") for i in range(18)]
    assert st.upsert_hypernyms(chain) == 18
    rev_before = st.revision
    # Closing cycle n18 -> n0 MUST be rejected!
    assert st.upsert_hypernyms([("en", "n18", "n0", "s")]) == 0
    assert st.revision == rev_before

    # Intra-batch 2-edge cycle MUST reject the cycle-closing edge!
    assert st.upsert_hypernyms([("en", "x", "y", "s"), ("en", "y", "x", "s")]) == 1
    assert st.is_a("x", "y") is True
    assert st.is_a("y", "x") is False

    # Intra-batch 3-edge cycle MUST reject the cycle-closing edge!
    assert (
        st.upsert_hypernyms([("en", "p", "q", "s"), ("en", "q", "r", "s"), ("en", "r", "p", "s")])
        == 2
    )
    assert st.is_a("r", "p") is False


# ── AGKI-012 / S05: Finite validation & revision increments ──


def test_agki_012_rejects_nonfinite_weights_and_bumps_revisions(tmp_path: Path) -> None:
    st = LexicalOntologyStore(tmp_path / "rev.db")
    r0 = st.revision
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", float("nan"), "s")]) == 0
    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", float("inf"), "s")]) == 0
    assert st.revision == r0

    assert st.upsert_semantic_relations([("en", "a", "RelatedTo", "b", 0.7, "s")]) == 1
    assert st.revision > r0
    r1 = st.revision

    assert st.upsert_concept_alignments([("si", "බෝලය", "ball", math.nan, "s")]) == 0
    assert st.revision == r1
    assert st.upsert_concept_alignments([("si", "බෝලය", "ball", 0.9, "s")]) == 1
    assert st.revision > r1
    r2 = st.revision

    # NaN revision MUST fail closed (never corrupt confidence!).
    assert (
        st.revise_concept_alignment(
            language="si", lemma="බෝලය", en_concept="ball", new_confidence=float("nan")
        )
        is False
    )
    assert st.revision == r2
    # Valid downward revision decreases confidence and increments revision.
    assert (
        st.revise_concept_alignment(
            language="si", lemma="බෝලය", en_concept="ball", new_confidence=0.4
        )
        is True
    )
    assert st.revision > r2
    assert math.isclose(st.list_alignments("බෝලය", language="si")[0].confidence, 0.4)


# ── AGKI-017 / AGKI-020 / S06 / S07: Commit-gated concept registry & bounded history ──


def test_agki_017_020_registry_rejects_uncommitted_and_bounds_history() -> None:
    class _RejectingWorkspace:
        def __init__(self, graph: Any) -> None:
            self.graph = graph

        def commit_operations(self, _ops: Any, author: str = "") -> Any:
            return SimpleNamespace(is_committed=False, reason="constitutional_reject")

    ws = HCIRWorkspaceState()
    rej_ws = _RejectingWorkspace(ws.graph)
    reg = GroundedConceptRegistry(rej_ws)
    cid = reg.register({"color": 1.0}, ["missing_ent"], concept_name="bad_c")
    assert cid == ""
    assert not reg._prediction_history

    # Valid commit succeeds and bounds prediction history to 20 entries.
    ok_reg = GroundedConceptRegistry(ws)
    ok_cid = ok_reg.register({"color": 1.0}, [], concept_name="good_c")
    assert ok_cid != ""
    for i in range(45):
        ok_reg.record_prediction(ok_cid, i % 2 == 0)
    assert len(ok_reg._prediction_history[ok_cid]) <= 20
    # Recording on missing concept does not allocate unbounded history.
    ok_reg.record_prediction("nonexistent_concept_id", True)
    assert "nonexistent_concept_id" not in ok_reg._prediction_history


# ── AGKI-022 / S11: Analogy rejects reversed existing edges ──


def test_agki_022_analogy_rejects_reversed_edge_transfer() -> None:
    sc = Scope(tenant_id="t", security_level=SecurityLevel.TENANT)
    nodes: dict[str, HCIRNode] = {
        "s1": PhysicalEntityNode(id="s1", name="s1", scope=sc),
        "s2": PhysicalEntityNode(id="s2", name="s2", scope=sc),
        "t1": PhysicalEntityNode(id="t1", name="t1", scope=sc),
        "t2": PhysicalEntityNode(id="t2", name="t2", scope=sc),
    }
    rev_edge = HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["t2"], targets=["t1"])
    view = FrozenGraphView(nodes=nodes, edges={rev_edge.id: rev_edge}, scope=sc)
    mapping = StructuralMapping(entity_map={"s1": "t1", "s2": "t2"}, relation_map={}, score=0.9)
    transfers = AnalogyOperator._transfer_inferences(
        view, mapping, [("s1", HCIREdgeType.CAUSES.value, "s2")], {"t1", "t2"}
    )
    assert transfers == []


# ── AGKI-034 / S09: Independent curiosity sources do not overwrite each other ──


def test_agki_034_curiosity_preserves_independent_sources() -> None:
    ws = HCIRWorkspaceState()
    eng = EpistemicCuriosityController(capability_resolver=None, tiered_workspace=ws)
    assert eng._commit_summary_belief("quasarite", "Source 1 snippet.", "https://a.example/1")
    assert eng._commit_summary_belief("quasarite", "Source 2 snippet.", "https://b.example/2")
    web_beliefs = [
        n
        for n in ws.graph.nodes.values()
        if "web_curiosity" in (getattr(n, "tags", None) or ())
        and getattr(n, "node_type", "") == "belief"
    ]
    assert len(web_beliefs) == 2


# ── AGKI-013 / S01: Reject wrong-entity & qualified-entity false matches ──


def test_agki_013_rejects_wrong_entity_and_sensor_mismatch() -> None:
    import hashlib

    from hbllm.hcir.language.core.ephemeral_evidence import ground_and_answer_ephemeral

    pub = frozenset({"public"})
    # Wrong entity box_b with overlapping word "voltage" MUST abstain for box_a!
    t_b = "box_b voltage is 12 V."
    r_wrong = ground_and_answer_ephemeral(
        "What is the voltage of box_a?",
        [{"source_id": "sb", "content": t_b}],
        authorized_scopes=pub,
        trusted_metadata={
            "sb": {
                "acl_scope": "public",
                "content_digest": hashlib.sha256(t_b.encode("utf-8")).hexdigest(),
                "evidence_status": "current",
            }
        },
    )
    assert r_wrong.is_known is False
    assert r_wrong.abstained is True

    # Qualified single-letter entity mismatch ("Sensor A" vs "Sensor B") MUST abstain!
    t_s2 = "Sensor B voltage is 9 V."
    r_qual = ground_and_answer_ephemeral(
        "What is the voltage of Sensor A?",
        [{"source_id": "s2", "content": t_s2}],
        authorized_scopes=pub,
        trusted_metadata={
            "s2": {
                "acl_scope": "public",
                "content_digest": hashlib.sha256(t_s2.encode("utf-8")).hexdigest(),
                "evidence_status": "current",
            }
        },
    )
    assert r_qual.is_known is False
    assert r_qual.abstained is True

    # Exact matching entity succeeds cleanly as authoritative verified_claim!
    t_a = "box_a voltage is 24 V."
    r_ok = ground_and_answer_ephemeral(
        "What is the voltage of box_a?",
        [{"source_id": "sa", "content": t_a}],
        authorized_scopes=pub,
        trusted_metadata={
            "sa": {
                "acl_scope": "public",
                "content_digest": hashlib.sha256(t_a.encode("utf-8")).hexdigest(),
                "evidence_status": "current",
            }
        },
    )
    assert r_ok.is_known is True
    assert r_ok.evidence_tier == "authoritative"
    assert "24 v" in r_ok.answer_text.lower()


def test_agki_v1_caught_defects_regression() -> None:
    """Regressions for the 3 genuine bugs caught by the fresh disjoint agki_v1 suite."""
    import hashlib

    from hbllm.hcir.language.core.ephemeral_evidence import ground_and_answer_ephemeral

    def _tm(pairs: list[tuple[str, str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for sid, txt, extra in pairs:
            out[sid] = {
                "acl_scope": "public",
                "content_digest": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                **extra,
            }
        return out

    pub = frozenset({"public"})

    # 1. Reversed taxonomy query must abstain (never return premise sentences as known!).
    t1, t2 = "Every vexilon is a kestral.", "Every kestral is a polyform."
    r_rev = ground_and_answer_ephemeral(
        "Given the taxonomy, is polyform a vexilon?",
        [{"source_id": "r1", "content": t1}, {"source_id": "r2", "content": t2}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("r1", t1, {}), ("r2", t2, {})]),
        require_trusted_metadata=True,
    )
    assert r_rev.is_known is False
    assert r_rev.abstained is True
    assert r_rev.reason_code == "taxonomic_relation_not_entailed"

    # 2. Qualified entities with multi-token subject ("Sensor A voltage" vs "Sensor B voltage")
    # must NOT trigger false contradiction!
    sa, sb = "Sensor A voltage is 18 V.", "Sensor B voltage is 9 V."
    r_qual = ground_and_answer_ephemeral(
        "What is the voltage of Sensor A?",
        [{"source_id": "sa", "content": sa}, {"source_id": "sb", "content": sb}],
        authorized_scopes=pub,
        trusted_metadata=_tm([("sa", sa, {}), ("sb", sb, {})]),
        require_trusted_metadata=True,
    )
    assert r_qual.is_known is True
    assert r_qual.is_contradicted is False
    assert "18 v" in r_qual.answer_text.lower()
    assert r_qual.cited_source_ids == ["sa"]

    # 3. Lifecycle adjective "current" in "What is the current torque limit of servo_n3?"
    # must NOT block matching the current v2 span!
    v1, v2 = "servo_n3 torque limit is 5 Nm.", "servo_n3 torque limit is 12 Nm."
    r_sup = ground_and_answer_ephemeral(
        "What is the current torque limit of servo_n3?",
        [{"source_id": "v1", "content": v1}, {"source_id": "v2", "content": v2}],
        authorized_scopes=pub,
        trusted_metadata=_tm(
            [
                (
                    "v1",
                    v1,
                    {
                        "doc_lineage": "servo_n3_spec",
                        "entity_id": "servo_n3",
                        "attribute": "torque",
                        "version": 1,
                        "evidence_status": "superseded",
                    },
                ),
                (
                    "v2",
                    v2,
                    {
                        "doc_lineage": "servo_n3_spec",
                        "entity_id": "servo_n3",
                        "attribute": "torque",
                        "version": 2,
                        "evidence_status": "current",
                    },
                ),
            ]
        ),
        require_trusted_metadata=True,
    )
    assert r_sup.is_known is True
    assert "12 nm" in r_sup.answer_text.lower()
    assert r_sup.cited_source_ids == ["v2"]
