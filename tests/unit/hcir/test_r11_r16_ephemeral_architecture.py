"""Regression suite for IIEC Final Cognitive Architecture Remediation (R11–R16)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.language.core.ephemeral_evidence import (
    ground_and_answer_ephemeral,
    resolve_authorized_evidence_scopes,
)
from hbllm.hcir.nodes import BeliefNode, FactNode
from hbllm.hcir.types import Provenance, Scope, SecurityLevel, TrustTier
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _member(pid: str = "alice") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _admin(pid: str = "root_admin") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="admin",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )


# ── R12: Evidence Authorization & Tenant/Principal/World Isolation ──


def test_r12_no_implicit_public_default_and_no_scope_escalation() -> None:
    # Calling without authorized_scopes fails closed (ZERO implicit public access!).
    res_default = ground_and_answer_ephemeral(
        "Where is the sphere?",
        [{"source_id": "s1", "content": "The sphere is on the desk.", "acl_scope": "public"}],
    )
    assert res_default.is_known is False
    assert res_default.abstained is True
    assert res_default.unauthorized_spans_excluded == 1

    # Unauthenticated / untrusted principal gets empty scope set.
    assert resolve_authorized_evidence_scopes(None, tenant_id="acme") == frozenset()
    anon = PrincipalContext(
        principal_id="anonymous",
        role_tag="guest",
        trust_tier=TrustTier.UNTRUSTED,
        auth_method="none",
    )
    assert resolve_authorized_evidence_scopes(anon, tenant_id="acme") == frozenset()

    # Caller-requested escalation ("internal", "tenant:other") is stripped!
    derived = resolve_authorized_evidence_scopes(
        _member("alice"),
        tenant_id="acme",
        requested_scopes=frozenset({"public", "internal", "tenant:other"}),
    )
    assert derived == frozenset({"public"})

    # Missing, blank, malformed ACL, or foreign tenant_id fail closed.
    res_bad = ground_and_answer_ephemeral(
        "What is the code?",
        [
            {"source_id": "m1", "content": "The code is AAAA."},
            {"source_id": "m2", "content": "The code is BBBB.", "acl_scope": "   "},
            {"source_id": "m3", "content": "The code is CCCC.", "acl_scope": "public;drop"},
            {
                "source_id": "m4",
                "content": "The code is DDDD.",
                "acl_scope": "public",
                "tenant_id": "foreign_tenant",
            },
            {
                "source_id": "m5",
                "content": "The code is EEEE.",
                "acl_scope": "public",
                "evidence_status": "bogus_status",
            },
        ],
        authorized_scopes=frozenset({"public"}),
        tenant_id="acme",
    )
    assert res_bad.is_known is False
    assert res_bad.unauthorized_spans_excluded == 5


def test_r12_ro_graph_recall_tenant_principal_world_and_lifecycle_isolation() -> None:
    sys_rt = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="world_alpha",
            tenant_id="tenant_a",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
        )
    )
    try:
        g = sys_rt.tiered_workspace.persistent.graph
        # Foreign tenant node
        g.add_node(
            FactNode(
                id="n_foreign_tenant",
                claim="The copper relay is in sector nine.",
                scope=Scope(tenant_id="tenant_b", security_level=SecurityLevel.TENANT),
                provenance=Provenance(created_by="test"),
            )
        )
        # Same tenant, private to bob (not alice)
        g.add_node(
            FactNode(
                id="n_bob_private",
                claim="The silver beacon is in bunker seven.",
                scope=Scope(
                    tenant_id="tenant_a",
                    user_id="bob",
                    security_level=SecurityLevel.USER,
                ),
                provenance=Provenance(created_by="test"),
                properties={"owner_principal_id": "bob", "private_to_principal": True},
            )
        )
        # Same tenant, foreign world
        g.add_node(
            FactNode(
                id="n_foreign_world",
                claim="The emerald valve is in vault three.",
                scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.TENANT),
                provenance=Provenance(created_by="test"),
                properties={"world_id": "world_beta"},
            )
        )
        # Same tenant, superseded lifecycle
        g.add_node(
            BeliefNode(
                id="n_superseded",
                claim="The amber switch is in hallway five.",
                scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.TENANT),
                provenance=Provenance(created_by="test"),
                properties={"superseded": True, "world_id": "world_alpha"},
            )
        )
        # Authorized matching node
        g.add_node(
            FactNode(
                id="n_valid",
                claim="The cobalt wrench is on workbench four.",
                scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.TENANT),
                provenance=Provenance(created_by="test"),
                properties={"world_id": "world_alpha"},
            )
        )

        alice = _member("alice")
        for blocked_q in (
            "Where is the copper relay?",
            "Where is the silver beacon?",
            "Where is the emerald valve?",
            "Where is the amber switch?",
        ):
            r = sys_rt.process_dialogue(
                blocked_q, speaker_id="alice", principal=alice, read_only=True
            )
            assert not r.cited_source_ids, (
                f"Leaked node for query {blocked_q!r}: {r.cited_source_ids}"
            )

        ok = sys_rt.process_dialogue(
            "Where is the cobalt wrench?", speaker_id="alice", principal=alice, read_only=True
        )
        assert ok.cited_source_ids == ["n_valid"]
        assert "workbench four" in ok.response_text.lower()
        assert ok.provenance_kind == "retrieved_evidence"
        assert ok.confidence_kind == "heuristic"

        # Same-tenant admin can inspect private node (never foreign tenant/world/superseded).
        bob_priv = sys_rt.process_dialogue(
            "Where is the silver beacon?", speaker_id="root", principal=_admin(), read_only=True
        )
        assert bob_priv.cited_source_ids == ["n_bob_private"]
    finally:
        sys_rt.close()


# ── R13: Lineage / Entity / Attribute Version Supersession ──


def test_r13_unrelated_lineages_and_no_reactivation_of_superseded_or_revoked() -> None:
    pub = frozenset({"public"})
    # Unrelated documents with different version numbers do NOT supersede each other.
    res_unrel = ground_and_answer_ephemeral(
        "What is the pressure of compressor_k?",
        [
            {
                "source_id": "a1",
                "content": "compressor_k pressure is 8 bar.",
                "acl_scope": "public",
                "doc_lineage": "lin_a",
                "entity_id": "compressor_k",
                "attribute": "pressure",
                "version": 1,
                "evidence_status": "current",
            },
            {
                "source_id": "b5",
                "content": "chiller_m flow is 14 Lpm.",
                "acl_scope": "public",
                "doc_lineage": "lin_b",
                "entity_id": "chiller_m",
                "attribute": "flow",
                "version": 5,
                "evidence_status": "current",
            },
        ],
        authorized_scopes=pub,
    )
    assert res_unrel.is_known is True
    assert "8 bar" in res_unrel.answer_text
    assert res_unrel.cited_source_ids == ["a1"]

    # Superseded-only with NO current doc MUST abstain (never reactivate!).
    res_sup_only = ground_and_answer_ephemeral(
        "What is the voltage of inverter_9?",
        [
            {
                "source_id": "old",
                "content": "inverter_9 voltage is 48V.",
                "acl_scope": "public",
                "doc_lineage": "inv9",
                "entity_id": "inverter_9",
                "attribute": "voltage",
                "version": 1,
                "evidence_status": "superseded",
            }
        ],
        authorized_scopes=pub,
    )
    assert res_sup_only.is_known is False
    assert res_sup_only.abstained is True
    assert res_sup_only.superseded_spans_dropped == 1


# ── R14: Typed SPO Semantic Contradiction Detection ──


def test_r14_si_units_temporal_entities_modality_quantifiers_and_same_source() -> None:
    pub = frozenset({"public"})
    # SI equivalence: 24 V == 24000 mV -> NOT a contradiction!
    eq = ground_and_answer_ephemeral(
        "What is the voltage of battery_1?",
        [
            {"source_id": "s1", "content": "battery_1 voltage is 24 V.", "acl_scope": "public"},
            {"source_id": "s2", "content": "battery_1 voltage is 24000 mV.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert eq.is_contradicted is False
    assert eq.is_known is True

    # SI conflict: 24 V vs 12000 mV -> CONTRADICTION!
    cf = ground_and_answer_ephemeral(
        "What is the voltage of battery_1?",
        [
            {"source_id": "s1", "content": "battery_1 voltage is 24 V.", "acl_scope": "public"},
            {"source_id": "s2", "content": "battery_1 voltage is 12000 mV.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert cf.is_contradicted is True
    assert cf.provenance_kind == "conflicted"

    # Unrelated entities with differing values -> NOT a contradiction!
    unrel = ground_and_answer_ephemeral(
        "What is the voltage of box_a?",
        [
            {"source_id": "a", "content": "box_a voltage is 24 V.", "acl_scope": "public"},
            {"source_id": "b", "content": "box_b voltage is 12 V.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert unrel.is_contradicted is False
    assert "24 v" in unrel.answer_text.lower()

    # Single-letter qualified entities ("Sensor A" vs "Sensor B") -> NOT a contradiction!
    sensors = ground_and_answer_ephemeral(
        "What is the state of Sensor A?",
        [
            {"source_id": "sa", "content": "Sensor A is open.", "acl_scope": "public"},
            {"source_id": "sb", "content": "Sensor B is closed.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert sensors.is_contradicted is False

    # Disjoint temporal contexts (2024 vs 2025) -> NOT a contradiction!
    temp = ground_and_answer_ephemeral(
        "What was the limit in 2025?",
        [
            {"source_id": "t24", "content": "In 2024 the limit was 10 A.", "acl_scope": "public"},
            {"source_id": "t25", "content": "In 2025 the limit was 20 A.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert temp.is_contradicted is False
    assert "20 a" in temp.answer_text.lower()

    # Hedged modality vs certain fact -> NOT a hard contradiction!
    hedge = ground_and_answer_ephemeral(
        "What is the state of relay_x?",
        [
            {"source_id": "h1", "content": "The relay_x is online.", "acl_scope": "public"},
            {"source_id": "h2", "content": "The relay_x might be offline.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert hedge.is_contradicted is False

    # Quantifier conflict ("All pumps" vs "No pumps") -> CONTRADICTION!
    qc = ground_and_answer_ephemeral(
        "Are pumps active?",
        [
            {"source_id": "q1", "content": "All pumps are active.", "acl_scope": "public"},
            {"source_id": "q2", "content": "No pumps are active.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert qc.is_contradicted is True

    # Same-source contradiction -> DETECTED!
    ss = ground_and_answer_ephemeral(
        "What is the status of hatch_4?",
        [
            {
                "source_id": "one_doc",
                "content": "hatch_4 is locked. hatch_4 is unlocked.",
                "acl_scope": "public",
            }
        ],
        authorized_scopes=pub,
    )
    assert ss.is_contradicted is True
    assert ss.cited_source_ids == ["one_doc"]


# ── R15: Hard Resource & Cancellation Enforcement ──


def test_r15_limits_ast_dos_deadline_and_concurrent_cancellation() -> None:
    pub = frozenset({"public"})
    # Oversized item count
    many = [
        {"source_id": f"i{k}", "content": f"fact {k}.", "acl_scope": "public"} for k in range(130)
    ]
    r_cnt = ground_and_answer_ephemeral("fact 1", many, authorized_scopes=pub)
    assert r_cnt.partial_aborted is True
    assert r_cnt.is_known is False

    # Oversized total bytes
    big = [{"source_id": "big", "content": "x " * 150_000, "acl_scope": "public"}]
    r_bytes = ground_and_answer_ephemeral("x", big, authorized_scopes=pub)
    assert r_bytes.partial_aborted is True
    assert r_bytes.is_known is False

    # Expired deadline
    r_dl = ground_and_answer_ephemeral(
        "Where is x?",
        [{"source_id": "s1", "content": "x is on y.", "acl_scope": "public"}],
        authorized_scopes=pub,
        deadline_mono=time.monotonic() - 1.0,
    )
    assert r_dl.partial_aborted is True
    assert r_dl.reason_code == "wall_budget_exceeded"

    # Tiny step budget
    r_step = ground_and_answer_ephemeral(
        "Where is x?",
        [
            {"source_id": f"s{k}", "content": f"item_{k} is ok.", "acl_scope": "public"}
            for k in range(10)
        ],
        authorized_scopes=pub,
        max_steps=3,
    )
    assert r_step.partial_aborted is True
    assert r_step.reason_code == "step_budget_exceeded"

    # AST exponent DoS rejected
    r_pow = ground_and_answer_ephemeral(
        "What does boom(9) return?",
        [{"source_id": "c", "content": "def boom(x): return x ** 999999", "acl_scope": "public"}],
        authorized_scopes=pub,
    )
    assert r_pow.is_known is False

    # Concurrent cancellation produces zero unjustified conclusions
    cancel = threading.Event()
    cancel.set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                ground_and_answer_ephemeral,
                "Where is the sphere?",
                [
                    {
                        "source_id": "s1",
                        "content": "The sphere is on the desk.",
                        "acl_scope": "public",
                    }
                ],
                authorized_scopes=pub,
                cancel_event=cancel,
            )
            for _ in range(8)
        ]
        for fut in futs:
            res = fut.result()
            assert res.partial_aborted is True
            assert res.is_known is False
            assert res.provenance_kind == "cancelled"


# ── R16: Provenance Classification & Heuristic Confidence Separation ──


def test_r16_provenance_kinds_and_heuristic_confidence() -> None:
    pub = frozenset({"public"})
    ver = ground_and_answer_ephemeral(
        "Where is the red sphere?",
        [
            {
                "source_id": "s1",
                "content": "The red sphere is on the oak shelf.",
                "acl_scope": "public",
            }
        ],
        authorized_scopes=pub,
    )
    assert ver.is_known is True
    assert ver.provenance_kind == "verified_claim"
    assert ver.confidence_kind == "heuristic"
    assert ver.derivation

    inf = ground_and_answer_ephemeral(
        "Is zeph_9 a mineral?",
        [
            {"source_id": "n1", "content": "Every quasarite is a crystal.", "acl_scope": "public"},
            {"source_id": "n2", "content": "Every crystal is a mineral.", "acl_scope": "public"},
            {"source_id": "n3", "content": "zeph_9 is a quasarite.", "acl_scope": "public"},
        ],
        authorized_scopes=pub,
    )
    assert inf.is_known is True
    assert inf.provenance_kind == "inferred_conclusion"
    assert inf.confidence_kind == "heuristic"
    assert inf.cited_source_ids == ["n1", "n2", "n3"]


def test_closure_item1_authoritative_deduction_operator_no_duplicate_bfs() -> None:
    import hbllm.hcir.language.core.ephemeral_evidence as ephem_mod

    assert not hasattr(ephem_mod, "_bfs_is_a_chain")
    res = ground_and_answer_ephemeral(
        "If every alpha is a beta, every beta is a gamma, and node_x is an alpha, is node_x a gamma?",
        [
            {"source_id": "p1", "content": "Every alpha is a beta.", "acl_scope": "public"},
            {"source_id": "p2", "content": "Every beta is a gamma.", "acl_scope": "public"},
            {"source_id": "p3", "content": "node_x is a alpha.", "acl_scope": "public"},
        ],
        authorized_scopes=frozenset({"public"}),
    )
    assert res.is_known is True
    assert res.reason_code == "deductive_operator_verified"
    assert res.provenance_kind == "inferred_conclusion"
    assert res.cited_source_ids == ["p1", "p2", "p3"]
    assert any("DeductionOperator" in d for d in res.derivation)


def test_closure_item2_trusted_metadata_blocks_caller_escalation() -> None:
    # Caller tries to spoof acl_scope="public", tenant_id="acme", evidence_status="current"
    tampered_item = {
        "source_id": "doc_secret",
        "content": "vault_key is 99123.",
        "acl_scope": "public",
        "tenant_id": "acme",
        "world_id": "w_main",
        "evidence_status": "current",
    }
    # Trusted metadata marks it private to bob & foreign tenant — MUST fail closed!
    res_priv = ground_and_answer_ephemeral(
        "What is vault_key?",
        [tampered_item],
        authorized_scopes=frozenset({"public"}),
        tenant_id="acme",
        world_id="w_main",
        principal_id="alice",
        trusted_metadata={
            "doc_secret": {
                "acl_scope": "private",
                "tenant_id": "other_org",
                "world_id": "w_other",
                "owner_principal_id": "bob",
                "private_to_principal": True,
                "evidence_status": "revoked",
            }
        },
    )
    assert res_priv.is_known is False
    assert res_priv.unauthorized_spans_excluded == 1

    # Even without trusted_metadata, foreign world_id on item fails closed.
    res_world = ground_and_answer_ephemeral(
        "What is vault_key?",
        [
            {
                "source_id": "w_doc",
                "content": "vault_key is 777.",
                "acl_scope": "public",
                "world_id": "foreign_world",
            }
        ],
        authorized_scopes=frozenset({"public"}),
        tenant_id="acme",
        world_id="w_main",
        principal_id="alice",
    )
    assert res_world.is_known is False
    assert res_world.unauthorized_spans_excluded == 1


def test_closure_item3_budget_checked_before_every_known_result() -> None:
    pub = frozenset({"public"})
    # Step budget expires during arithmetic evaluation -> MUST NOT emit 42!
    r_ast = ground_and_answer_ephemeral(
        "What value does add(17, 25) return?",
        [{"source_id": "c1", "content": "def add(a, b): return a + b", "acl_scope": "public"}],
        authorized_scopes=pub,
        max_steps=2,
    )
    assert r_ast.is_known is False
    assert r_ast.partial_aborted is True

    # Step budget expires inside final verification/operator stage -> MUST NOT emit known answer!
    r_ver = ground_and_answer_ephemeral(
        "Where is the red sphere?",
        [
            {
                "source_id": "s1",
                "content": "The red sphere is on the oak shelf.",
                "acl_scope": "public",
            }
        ],
        authorized_scopes=pub,
        max_steps=3,
    )
    assert r_ver.is_known is False
    assert r_ver.partial_aborted is True


def test_closure_item4_no_self_comparison_semantic_verification() -> None:
    pub = frozenset({"public"})
    # Cross-lingual lexical match where English relation parser cannot formally verify predicate
    # MUST be classified honestly as "retrieved_evidence" (NOT "verified_claim" via self-comparison!).
    res_si = ground_and_answer_ephemeral(
        "රතු බෝලය කොහෙද?",
        [{"source_id": "si1", "content": "රතු බෝලය මේසය මත තියෙනවා.", "acl_scope": "public"}],
        authorized_scopes=pub,
    )
    assert res_si.is_known is True
    assert res_si.provenance_kind == "retrieved_evidence"
    assert res_si.confidence_kind == "heuristic"
    assert "rel=" in res_si.derivation[0]
