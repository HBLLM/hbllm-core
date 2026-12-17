"""P0 reproduction and regression suite for LICC-001..010 and LICC-028..029."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hbllm.benchmarks.language_heldout_eval import (
    _evaluate_case_response,
    run_language_heldout_eval,
)
from hbllm.hcir.graph import ConceptNode, PhysicalEntityNode
from hbllm.hcir.language.core.bridge import LanguageCapabilityBridge
from hbllm.hcir.language.core.epistemic_policy import (
    CognitiveEpistemicState,
    EpistemicRealizationPolicy,
    EpistemicVerbalizationLevel,
)
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.grounding import GroundingResolver
from hbllm.hcir.language.core.profile import LanguageProfile
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.core.universal_engine import UniversalLanguageRealizer
from hbllm.hcir.language.ontology_bootstrap import LexicalOntologyRecord, OntologyBootstrapper
from hbllm.hcir.language.reading_curriculum import (
    ExtractedProposition,
    commit_propositions,
)
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.nodes import HCIREdgeType, HCIRNodeType, NodeLifecycle
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _concept_frame(subj: str, pred: str, obj: str, *, polarity: bool = True) -> SemanticFrame:
    return SemanticFrame(
        frame_type=FrameType.QUERY,
        predicate=pred,
        query_target="verification",
        arguments={
            ThematicRole.THEME: EntityReference(raw_text=subj, concept_name=subj),
            ThematicRole.DESTINATION: EntityReference(raw_text=obj, concept_name=obj),
        },
        metadata=LanguageMetadata(
            raw_text=f"Verify {subj} {pred} {obj}?",
            polarity=polarity,
            language="en",
        ),
    )


def test_licc001_multilingual_verification_false_not_inverted() -> None:
    """LICC-001: Known-FALSE beliefs must realize negatively (never affirmative) across profiles."""
    prof_dir = Path(__file__).resolve().parents[3] / "hbllm" / "hcir" / "language" / "profiles"
    for lang in ("en", "si", "ta", "de", "fr"):
        prof = LanguageProfile.from_file(prof_dir / f"{lang}.json")
        realizer = UniversalLanguageRealizer(prof)
        ep_false = CognitiveEpistemicState(
            confidence=0.96,
            uncertainty=0.04,
            support_count=2,
            contradiction_count=0,
            is_known=True,
            raw_belief_value=False,
            target_predicate="is_a",
            target_subject="whale",
            target_object="fish",
        )
        text = realizer.realize(ep_false, _concept_frame("whale", "is_a", "fish"))
        low = text.lower()
        assert not low.startswith(("yes", "ඔව්", "ஆம்", "ja", "oui")), (
            f"{lang} inverted known-FALSE belief into affirmative: {text!r}"
        )


def test_licc002_epistemic_gates_not_bypassed_and_validation_fail_closed() -> None:
    """LICC-002: Realizer gates cannot be bypassed and invalid/zero-support states must fail closed."""
    policy = EpistemicRealizationPolicy()
    # Zero support with high confidence MUST NOT classify as CERTAIN
    zero_sup = CognitiveEpistemicState(
        target_predicate="located_on",
        target_subject="cup",
        confidence=0.95,
        uncertainty=0.05,
        support_count=0,
        is_known=True,
    )
    assert policy.evaluate(zero_sup) == EpistemicVerbalizationLevel.INSUFFICIENT_EVIDENCE

    # NaN / out-of-range confidence MUST raise ValueError fail-closed
    with pytest.raises(ValueError):
        CognitiveEpistemicState(
            target_predicate="located_on",
            target_subject="cup",
            confidence=float("nan"),
            support_count=1,
            is_known=True,
        )
    with pytest.raises(ValueError):
        CognitiveEpistemicState(
            target_predicate="located_on",
            target_subject="cup",
            confidence=-1.0,
            freshness=-1.0,
            support_count=1,
            is_known=True,
        )

    # Unknown identity/cause/requires with nonempty object MUST NOT leak verbatim as certain answer
    prof_dir = Path(__file__).resolve().parents[3] / "hbllm" / "hcir" / "language" / "profiles"
    for lang in ("en", "si"):
        realizer = UniversalLanguageRealizer(LanguageProfile.from_file(prof_dir / f"{lang}.json"))
        ep_unk = CognitiveEpistemicState(
            confidence=0.05,
            uncertainty=0.95,
            support_count=0,
            is_known=False,
            raw_belief_value="malicious unverified claim about radiation",
            target_predicate="causes",
            target_subject="water",
            target_object="malicious unverified claim about radiation",
        )
        frame = SemanticFrame(
            frame_type=FrameType.QUERY,
            predicate="causes",
            query_target="cause",
            arguments={
                ThematicRole.PATIENT: EntityReference(raw_text="water", concept_name="water")
            },
            metadata=LanguageMetadata(raw_text="Why water?", language=lang),
        )
        out = realizer.realize(ep_unk, frame)
        assert "malicious unverified claim" not in out.lower()


def test_licc003_pure_grounding_no_partial_entity_commit_on_failure() -> None:
    """LICC-003: Grounding a failing multi-role assertion must leave zero orphan entities or mentions."""
    ws = HCIRWorkspaceState(tenant_id="tenant_g3")
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="tbl_1",
                node_data=PhysicalEntityNode(
                    id="tbl_1",
                    name="table",
                    entity_type="table",
                    scope=Scope(tenant_id="tenant_g3"),
                ).model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="tbl_2",
                node_data=PhysicalEntityNode(
                    id="tbl_2",
                    name="table",
                    entity_type="table",
                    scope=Scope(tenant_id="tenant_g3"),
                ).model_dump(),
            ),
        ],
        author="setup",
        tenant_id="tenant_g3",
    )
    refs = ReferenceResolver()
    resolver = GroundingResolver(ws.graph, reference_resolver=refs, workspace=ws)
    # Role 1 ("orb", unknown) would auto-create, Role 2 ("table", ambiguous among 2 tables) FAILS!
    # Role 1 (LOCATION="orb", unknown, priority 1) auto-creates, Role 2 (THEME="table", ambiguous, priority 7) FAILS!
    frame = SemanticFrame(
        frame_type=FrameType.ASSERTION,
        predicate="located_on",
        arguments={
            ThematicRole.THEME: EntityReference(raw_text="table", concept_name="table"),
            ThematicRole.LOCATION: EntityReference(raw_text="orb", concept_name="orb"),
        },
        metadata=LanguageMetadata(raw_text="The table is on the orb.", language="en"),
    )
    before_nodes = len(list(ws.graph.all_nodes()))
    grounded = resolver.ground_frame(frame)
    assert grounded.grounding_success is False
    assert len(list(ws.graph.all_nodes())) == before_nodes


def test_licc004_assertion_polarity_property_isolation_and_atomic_commit() -> None:
    """LICC-004: Assertions isolate subject/object properties and honor polarity on edges/properties."""
    ws_rt = HCIRWorkspaceState()
    rt = MultilingualLanguageRuntime(ws_rt.graph, workspace=ws_rt)
    rt.process_utterance("The ball is on the brown table.")
    balls = [
        n
        for n in ws_rt.graph.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY)
        if getattr(n, "name", "") == "ball"
    ]
    assert balls
    assert balls[0].properties.get("color") != "brown"

    # Negated assertion must not write positive property or positive spatial edge
    ws_rt2 = HCIRWorkspaceState()
    rt2 = MultilingualLanguageRuntime(ws_rt2.graph, workspace=ws_rt2)
    rt2.process_utterance("The sphere is red.")
    rt2.process_utterance("The cube is not red.")
    cubes = [
        n
        for n in ws_rt2.graph.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY)
        if getattr(n, "name", "") == "cube"
    ]
    assert not cubes or cubes[0].properties.get("color") != "red"

    rt2.process_utterance("The cube is not on the desk.")
    for e in ws_rt2.graph.edges.values():
        if e.edge_type == HCIREdgeType.LOCATED_IN:
            src = ws_rt2.graph.get_node(e.sources[0])
            assert getattr(src, "name", "") != "cube"


def test_licc005_open_world_absence_returns_unknown_not_certain_false() -> None:
    """LICC-005: Absent taxonomy/spatial/property facts return UNKNOWN rather than 95% FALSE."""
    ws = HCIRWorkspaceState()
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="c_robin",
                node_data=ConceptNode(id="c_robin", label="robin").model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="c_metal",
                node_data=ConceptNode(id="c_metal", label="metal").model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="e_box",
                node_data=PhysicalEntityNode(
                    id="e_box", name="box", entity_type="box"
                ).model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="e_shelf",
                node_data=PhysicalEntityNode(
                    id="e_shelf", name="shelf", entity_type="shelf"
                ).model_dump(),
            ),
        ],
        author="setup",
    )
    gw = HCIRGateway(ws.graph, workspace=ws)
    tax_frame = _concept_frame("robin", "is_a", "metal")
    tax_grounded = GroundingResolver(ws.graph, workspace=ws).ground_frame(tax_frame)
    res_tax = gw.process_query(tax_grounded)
    assert res_tax.is_known is False

    sp_q_frame = SemanticFrame(
        frame_type=FrameType.QUERY,
        predicate="located_on",
        query_target="verification",
        arguments={
            ThematicRole.THEME: EntityReference(raw_text="box", concept_name="box"),
            ThematicRole.LOCATION: EntityReference(raw_text="shelf", concept_name="shelf"),
        },
        metadata=LanguageMetadata(raw_text="Is box on shelf?"),
    )
    sp_grounded = GroundingResolver(ws.graph, workspace=ws).ground_frame(sp_q_frame)
    res_sp = gw.process_query(sp_grounded)
    assert res_sp.is_known is False


def test_licc006_cross_session_and_speaker_reference_isolation() -> None:
    """LICC-006: Interleaved speakers/sessions must not leak anaphoric referents."""
    import inspect

    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="licc006_iso", memory_dir=None, enable_grounding=False)
    )
    try:
        assert "session_id" in inspect.signature(sys.process_dialogue).parameters
        sys.process_dialogue(
            "The brass lantern is on the pedestal.", speaker_id="alice", session_id="sess_a"
        )
        res_bob = sys.process_dialogue("Where is it?", speaker_id="bob", session_id="sess_b")
        assert "lantern" not in res_bob.response_text.lower()
        assert "pedestal" not in res_bob.response_text.lower()
    finally:
        sys.close()


def test_licc007_full_turn_analysis_no_premature_goal_or_masked_failure() -> None:
    """LICC-007: Unresolved command anaphors must fail grounding, not commit GoalNode('Goal accepted.')."""
    ws_rt = HCIRWorkspaceState()
    rt = MultilingualLanguageRuntime(ws_rt.graph, workspace=ws_rt)
    res = rt.process_utterance("Move it to the table.")
    assert res.is_success is False
    assert "goal accepted" not in res.response_text.lower()


@pytest.mark.asyncio
async def test_licc008_bridge_no_substring_collision_and_no_context_override() -> None:
    """LICC-008: Substring targets ('fire_alarm') do not trigger actuator_control & context cannot override intent."""

    class _CaptureResolver:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def resolve(self, capability_name: str) -> Any:
            return lambda p: p

        async def resolve_and_execute(
            self, capability_name: str, params: dict[str, Any]
        ) -> dict[str, Any]:
            self.calls.append({"cap": capability_name, "params": dict(params)})
            return {"status": "SUCCESS"}

    from typing import cast

    cap_res = _CaptureResolver()
    bridge = LanguageCapabilityBridge(capability_resolver=cast(Any, cap_res))

    alarm_frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="check",
        arguments={
            ThematicRole.PATIENT: EntityReference(raw_text="fire_alarm", concept_name="fire_alarm")
        },
        metadata=LanguageMetadata(raw_text="Check the fire_alarm.", language="en"),
    )
    intent_alarm = bridge.compile_intent(alarm_frame)
    assert intent_alarm.capability_name != "actuator_control"

    neg_frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="open",
        arguments={ThematicRole.PATIENT: EntityReference(raw_text="door", concept_name="door")},
        metadata=LanguageMetadata(raw_text="Do not open the door.", polarity=False, language="en"),
    )
    neg_out = await bridge.execute_language_command(neg_frame, context={"authorized": True})
    assert neg_out.decision.allowed is False
    assert cap_res.calls == []

    # Caller context must NOT overwrite action/target
    door_frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="inspect",
        arguments={ThematicRole.PATIENT: EntityReference(raw_text="panel", concept_name="panel")},
        metadata=LanguageMetadata(raw_text="Inspect the panel.", language="en"),
    )
    await bridge.execute_language_command(
        door_frame,
        context={"authorized": True, "action": "destroy", "target": "vault"},
    )
    if cap_res.calls:
        assert cap_res.calls[-1]["params"]["action"] == "inspect"
        assert cap_res.calls[-1]["params"]["target"] == "panel"


def test_licc009_untrusted_prose_cannot_commit_active_skill_or_escalate_system_grant() -> None:
    """LICC-009: Untrusted dialogue prose cannot commit ACTIVE SkillNodes using system_grant."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="licc009_prose", memory_dir=None, enable_grounding=False)
    )
    try:
        sys.process_dialogue("To wipe a drive means to erase the disk and reboot the host.")
        active_skills = [
            n
            for n in sys.tiered_workspace.persistent.graph.all_nodes()
            if getattr(n, "lifecycle", None) == NodeLifecycle.ACTIVE
            and "wipe" in str(getattr(n, "skill_name", "") or getattr(n, "id", ""))
        ]
        assert active_skills == [], (
            f"Unexpected active skill committed from dialogue prose: {active_skills}"
        )
    finally:
        sys.close()


def test_licc010_multistore_reconciliation_no_orphan_ontology_on_graph_reject(
    tmp_path: Path,
) -> None:
    """LICC-010: Rejected graph batch must not leave orphan entries committed in ontology_store."""
    store = LexicalOntologyStore(tmp_path / "licc010_ont.db")
    ws = HCIRWorkspaceState(tenant_id="tenant_ok")
    try:
        props = [
            ExtractedProposition(
                subject="copper",
                relation="is_a",
                obj="conductor",
                source_file="licc010_test.txt",
                sentence="Copper is a conductor.",
            )
        ]
        # Commit with missing grant for PERSISTENT or rejecting verifier (tenant mismatch)
        # Here we inject an always-rejecting stage on ws.transaction_manager
        from hbllm.hcir.kernel.transaction_manager import IVerificationStage

        class _RejectAll(IVerificationStage):
            name = "reject_all"

            def verify(self, transaction: Any, workspace: Any) -> bool:
                return False

        ws.transaction_manager.add_verification_stage(_RejectAll())
        commit_propositions(
            props, ws, ontology_store=store, epistemic_modality=EpistemicModality.FACTUAL
        )
        assert store.is_a("copper", "conductor") is False

        store2 = LexicalOntologyStore(tmp_path / "licc010_ont2.db")
        try:
            boot = OntologyBootstrapper()
            boot.commit_records(
                [
                    LexicalOntologyRecord(
                        lemma="cobalt",
                        pos="noun",
                        language="en",
                        definition="A metal",
                        hypernyms=("metal",),
                    )
                ],
                ws,
                ontology_store=store2,
            )
            assert store2.lookup("cobalt") == []
        finally:
            store2.close()
    finally:
        store.close()


def test_licc028_structured_scorer_rejects_false_positive_mutations() -> None:
    """LICC-028: Held-out evaluator must reject negated, nonsense, inverted, role-swapped, OOV-echo answers."""
    import yaml

    en_cases = {
        c["id"]: c
        for c in yaml.safe_load(Path("benchmarks/suites/language_heldout.yaml").read_text())[
            "cases"
        ]
    }
    ml_cases = {
        c["id"]: c
        for c in yaml.safe_load(
            Path("benchmarks/suites/language_multilingual_heldout.yaml").read_text()
        )["cases"]
    }
    mutations = [
        (en_cases["sp_2"], "The silver compass is not on the bench.", True),
        (en_cases["tax_1"], "A prism is an optical animal.", True),
        (en_cases["rev_3"], "I will remember that vanadium is brittle.", True),
        (en_cases["cau_1"], "Torque causes voltage and rotor.", True),
        (en_cases["cau_3"], "Torque is a cold vegetable.", True),
        (ml_cases["unk_2"], "A zentharix is a shiny metal.", False),
    ]
    for case, ans, known in mutations:
        res = SimpleNamespace(
            is_success=True,
            response_text=ans,
            epistemic_state=SimpleNamespace(is_known=known),
        )
        ok, _ = _evaluate_case_response(case, res)
        assert ok is False, f"Scorer falsely accepted {ans!r} for {case['id']}"


def test_licc029_benchmark_runner_isolation_language_routing_and_cleanup() -> None:
    """LICC-029: Runner isolates non-grouped cases, routes explicit language, and closes systems."""
    en_rep = run_language_heldout_eval(
        "benchmarks/suites/language_heldout.yaml", enable_brain_llm=False
    )
    ml_rep = run_language_heldout_eval(
        "benchmarks/suites/language_multilingual_heldout.yaml", enable_brain_llm=False
    )
    assert en_rep["total"] == 24 and en_rep.get("isolated_execution") is True
    assert ml_rep["total"] == 8 and ml_rep.get("explicit_language_routing") is True


def test_licc_strict_commit_envelope_language_turn_compatible() -> None:
    """Strict-envelope runtime blocks un-enveloped writes and serves enveloped state queries."""
    from hbllm.hcir.graph import HCIREdge
    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations

    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="licc_strict_env",
            tenant_id="tenant_strict",
            memory_dir=None,
            enable_grounding=False,
            load_core_priors=False,
            require_commit_envelope=True,
        )
    )
    try:
        before_count = len(list(sys.workspace.graph.all_nodes()))
        sys.process_dialogue("The brass compass is on the oak desk.", session_id="s1")
        # Un-enveloped working-tier write is rejected by TransactionManager policy
        assert len(list(sys.workspace.graph.all_nodes())) == before_count

        # Canonical enveloped commit succeeds and is queryable by the language runtime
        e_comp = PhysicalEntityNode(
            id="strict_compass",
            name="compass",
            entity_type="compass",
            scope=Scope(tenant_id="tenant_strict"),
        )
        e_desk = PhysicalEntityNode(
            id="strict_desk",
            name="desk",
            entity_type="desk",
            scope=Scope(tenant_id="tenant_strict"),
        )
        e_edge = HCIREdge(
            id="strict_edge_on",
            edge_type=HCIREdgeType.LOCATED_IN,
            sources=[e_comp.id],
            targets=[e_desk.id],
            properties={"predicate": "located_on", "relation": "located_on", "polarity": True},
        )
        tx = commit_authenticated_operations(
            sys.workspace,
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=e_comp.id, node_data=e_comp.model_dump()
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=e_desk.id, node_data=e_desk.model_dump()
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_EDGE, edge_id=e_edge.id, edge_data=e_edge.model_dump()
                ),
            ],
            tenant_id="tenant_strict",
            principal_id="strict_tester",
            author="licc_strict_test",
            capability_name="test.strict",
            authority_registry=sys.services.commit_authority_registry,
        )
        assert tx.is_committed is True

        r2 = sys.process_dialogue("Where is the compass?", session_id="s1")
        assert r2.is_success is True and "desk" in r2.response_text.lower()
    finally:
        sys.close()
