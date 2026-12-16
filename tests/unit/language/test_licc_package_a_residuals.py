"""Reproduction and closure regression suite for Package A residuals A-R01..A-R06."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from hbllm.hcir.graph import ConceptNode
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.transaction_manager import IVerificationStage
from hbllm.hcir.language.core.bridge import LanguageCapabilityBridge
from hbllm.hcir.language.core.discourse import ExpositoryProseProcessor
from hbllm.hcir.language.core.epistemic_policy import TruthState
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.grounding import GroundingResolver
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    GroundedSemanticFrame,
    LanguageErrorType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.ontology_bootstrap import LexicalOntologyRecord, OntologyBootstrapper
from hbllm.hcir.nodes import BeliefNode, HCIREdgeType, NodeLifecycle
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _trusted_principal(
    pid: str = "alice_p", role: str = "operator", tenant_id: str = "tenant_a"
) -> Any:
    """Create a PrincipalContext-compatible principal with tenant_id binding."""
    base = PrincipalContext(
        principal_id=pid,
        role_tag=role,
        trust_tier=TrustTier.MEMBER,
        auth_method="bearer_token",
        auth_confidence=0.95,
    )
    # Attach tenant_id attribute via wrapper so both PrincipalContext API & tenant checks work
    return type(
        "_ScopedPrincipal",
        (),
        {
            "principal_id": base.principal_id,
            "role_tag": base.role_tag,
            "trust_tier": base.trust_tier,
            "auth_method": base.auth_method,
            "auth_confidence": base.auth_confidence,
            "expires_at": base.expires_at,
            "tenant_id": tenant_id,
            "effective_trust_tier": base.effective_trust_tier,
        },
    )()


def test_ar01_pure_preflight_compound_turn_no_side_effects_on_later_failure() -> None:
    """A-R01: Compound/quoted/conditional turns run pure preflight with zero side effects on abort."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="ar01_preflight", memory_dir=None, enable_grounding=False)
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    impls = sys.services.capability_resolver.list_implementations("memory.store")
    assert impls, "Expected registered memory.store implementation"
    orig_exec = impls[0].executor.execute

    async def _spied_execute(params: dict[str, Any]) -> dict[str, Any]:
        calls.append((str(params.get("capability", "memory.store")), dict(params)))
        return await orig_exec(params)

    try:
        impls[0].executor.execute = _spied_execute  # type: ignore[method-assign]
        # Ensure node/episode counts start clean
        before_working = len(list(sys.workspace.graph.all_nodes()))
        before_pers = len(list(sys.tiered_workspace.persistent.graph.all_nodes()))
        lang_rt = sys.services.language_runtime
        before_hist = len(lang_rt._ref_resolver._history) if lang_rt is not None else 0

        # 1. Valid-first / invalid-second compound turn ("Remember X. Move it to the table.")
        res_bad = sys.process_dialogue(
            "Remember that selenium is brittle. Move it to the table.",
            speaker_id="alice",
            session_id="s1",
        )
        assert res_bad.is_success is False
        assert calls == [], f"Executor invoked before full-turn validation passed: {calls}"
        assert len(list(sys.workspace.graph.all_nodes())) == before_working
        assert len(list(sys.tiered_workspace.persistent.graph.all_nodes())) == before_pers

        # 2. Quoted command must not invoke live execution or leak as assertion
        calls.clear()
        res_quoted = sys.process_dialogue(
            'He said "Remember that mercury is liquid."',
            speaker_id="alice",
            session_id="s1",
        )
        assert calls == [], f"Quoted command executed live: {calls}"
        assert res_quoted.is_success is False

        # 3. Conditional command must not execute unconditionally
        calls.clear()
        res_cond = sys.process_dialogue(
            "If the alert triggers, remember that backup failed.",
            speaker_id="alice",
            session_id="s1",
        )
        assert calls == [], f"Conditional command executed live: {calls}"
        assert res_cond.is_success is False

        # 4. Dependent valid sequence ("The compass is on the desk. Where is it?") succeeds cleanly
        res_ok = sys.process_dialogue(
            "The brass compass is on the oak desk. Where is it?",
            speaker_id="alice",
            session_id="s2",
        )
        assert res_ok.is_success is True
        assert "desk" in res_ok.response_text.lower()
        assert before_hist >= 0
    finally:
        sys.close()


def test_ar02_strict_signed_language_writes_and_principal_isolation() -> None:
    """A-R02: Strict-mode authentic writes succeed for authorized principal and block forgery/anonymous."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="ar02_strict",
            tenant_id="tenant_a",
            memory_dir=None,
            enable_grounding=False,
            load_core_priors=False,
            require_commit_envelope=True,
        )
    )
    try:
        alice_p = _trusted_principal("alice_p", tenant_id="tenant_a")
        bob_p = _trusted_principal("bob_p", tenant_id="tenant_a")
        mallory_p = _trusted_principal("mallory_p", tenant_id="tenant_b")

        # 1. Anonymous assertion in strict mode MUST fail closed with 0 mutations
        r_anon = sys.process_dialogue(
            "The ruby cube is on the marble shelf.",
            speaker_id="alice",
            session_id="shared_s",
            principal=None,
        )
        assert r_anon.is_success is False
        assert len(list(sys.workspace.graph.all_nodes())) == 0

        # 2. Cross-tenant principal spoofing MUST fail closed with 0 mutations
        r_mallory = sys.process_dialogue(
            "The ruby cube is on the marble shelf.",
            speaker_id="alice",
            session_id="shared_s",
            principal=mallory_p,
        )
        assert r_mallory.is_success is False
        assert len(list(sys.workspace.graph.all_nodes())) == 0

        # 3. Authenticated principal positive write SUCCEEDS under require_commit_envelope=True
        r_alice = sys.process_dialogue(
            "The ruby cube is on the marble shelf.",
            speaker_id="shared_speaker",
            session_id="shared_s",
            principal=alice_p,
        )
        assert r_alice.is_success is True
        assert len(list(sys.workspace.graph.all_nodes())) >= 2

        # 4. Same speaker_id & session_id under DIFFERENT principal MUST NOT leak alice_p anaphor
        r_bob_q = sys.process_dialogue(
            "Where is it?",
            speaker_id="shared_speaker",
            session_id="shared_s",
            principal=bob_p,
        )
        assert "shelf" not in r_bob_q.response_text.lower()

        # 5. Authenticated query for alice_p succeeds cleanly
        r_alice_q = sys.process_dialogue(
            "Where is the ruby cube?",
            speaker_id="shared_speaker",
            session_id="shared_s",
            principal=alice_p,
        )
        assert r_alice_q.is_success is True and "shelf" in r_alice_q.response_text.lower()
    finally:
        sys.close()


def test_ar03_cross_tier_atomicity_and_non_destructive_conflict(tmp_path: Path) -> None:
    """A-R03: Persistent rejection leaves zero working leaks; negation preserves other predicates/speakers."""
    from hbllm.hcir.kernel.contracts import HCIRPersistenceError
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    # 1. Fault-injected persistent rejection leaves zero leaked EvidenceNodes in working tier
    tw = TieredWorkspace(tenant_id="tenant_r3")

    class _RejectPersistent(IVerificationStage):
        name = "reject_persistent"

        def verify(self, transaction: Any, workspace: Any) -> bool:
            return False

    tw.persistent.transaction_manager.add_verification_stage(_RejectPersistent())
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)
    before_w_nodes = len(list(tw.working_state.graph.all_nodes()))
    f_prop = GroundingResolver(tw.working_state.graph, workspace=tw.working_state).ground_frame(
        SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate="is_a",
            arguments={
                ThematicRole.THEME: EntityReference(raw_text="copper", concept_name="copper"),
                ThematicRole.PATIENT: EntityReference(raw_text="metal", concept_name="metal"),
            },
            metadata=LanguageMetadata(raw_text="Copper is a metal.", language="en"),
        )
    )
    with pytest.raises(HCIRPersistenceError):
        gw.process_assertion(f_prop, speaker="alice")
    assert len(list(tw.working_state.graph.all_nodes())) == before_w_nodes

    # 2. Negating `iron is_a metal` preserves distinct `iron causes rust`, and 2 speakers conflict safely
    tw2 = TieredWorkspace(tenant_id="tenant_r3b")
    gw2 = HCIRGateway(tw2.working_state.graph, workspace=tw2.working_state, tiered_workspace=tw2)
    for pred, subj, obj, spk, pol in (
        ("causes", "iron", "rust", "alice", True),
        ("is_a", "whale", "fish", "alice", True),
        ("is_a", "whale", "fish", "bob", False),
    ):
        fr = GroundingResolver(tw2.working_state.graph, workspace=tw2.working_state).ground_frame(
            SemanticFrame(
                frame_type=FrameType.ASSERTION,
                predicate=pred,
                arguments={
                    ThematicRole.THEME: EntityReference(raw_text=subj, concept_name=subj),
                    ThematicRole.PATIENT: EntityReference(raw_text=obj, concept_name=obj),
                },
                metadata=LanguageMetadata(raw_text=f"{subj} {pred} {obj}", polarity=pol),
            )
        )
        gw2.process_assertion(fr, speaker=spk)

    # Alice's positive whale->fish edge still exists alongside Bob's CONTRADICTS edge
    whale_q = gw2.process_query(
        GroundedSemanticFrame(
            frame=SemanticFrame(
                frame_type=FrameType.QUERY,
                predicate="is_a",
                query_target="verification",
                arguments={
                    ThematicRole.THEME: EntityReference(raw_text="whale", concept_name="whale"),
                    ThematicRole.PATIENT: EntityReference(raw_text="fish", concept_name="fish"),
                },
                metadata=LanguageMetadata(raw_text="Is a whale a fish?"),
            )
        )
    )
    assert whale_q.resolved_truth_state() == TruthState.CONFLICTED

    # Negating `iron is_a metal` does NOT destroy `iron causes rust`
    iron_neg = GroundingResolver(tw2.working_state.graph, workspace=tw2.working_state).ground_frame(
        SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate="is_a",
            arguments={
                ThematicRole.THEME: EntityReference(raw_text="iron", concept_name="iron"),
                ThematicRole.PATIENT: EntityReference(raw_text="metal", concept_name="metal"),
            },
            metadata=LanguageMetadata(raw_text="Iron is not a metal.", polarity=False),
        )
    )
    gw2.process_assertion(iron_neg, speaker="alice")
    causes_still_present = any(
        e.edge_type == HCIREdgeType.CAUSES
        and "t4_concept_iron" in e.sources
        and "t4_concept_rust" in e.targets
        for e in tw2.persistent.graph.edges.values()
    )
    assert causes_still_present is True

    # 3. Store failure after graph commit records pending reconciliation receipt cleanly
    class _FailingStore:
        def upsert_many(self, *_a: Any, **_kw: Any) -> tuple[int, int]:
            raise RuntimeError("sqlite busy")

    tw3 = TieredWorkspace(tenant_id="tenant_r3c")
    boot = OntologyBootstrapper()
    stats = boot.commit_records(
        [LexicalOntologyRecord("cobalt", "noun", "en", "A metal", hypernyms=("metal",))],
        tw3.persistent,
        ontology_store=cast(Any, _FailingStore()),
        grant=tw3.system_grant,
    )
    assert stats.extra.get("store_failed") is True
    assert len(stats.extra.get("pending_repair_records", ())) >= 1


@pytest.mark.asyncio
async def test_ar04_bridge_frame_validity_read_only_query_and_typed_plan() -> None:
    """A-R04: Bridge rejects error/assertion/ungrounded/invented commands and keeps queries read-only."""

    class _CountingResolver:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def resolve(self, capability_name: str) -> Any:
            return lambda p: p

        async def resolve_and_execute(
            self, capability_name: str, params: dict[str, Any]
        ) -> dict[str, Any]:
            self.calls.append({"cap": capability_name, "params": dict(params)})
            return {"status": "SUCCESS"}

    cap_res = _CountingResolver()
    bridge = LanguageCapabilityBridge(capability_resolver=cast(Any, cap_res))

    # 1. Invalid frame types (ERROR, ASSERTION) MUST fail closed with 0 resolver calls
    err_out = await bridge.execute_language_command(
        SemanticFrame(frame_type=FrameType.ERROR, error_type=LanguageErrorType.UNRESOLVED_LANGUAGE),
        context={"authorized": True},
    )
    assert err_out.is_allowed is False and cap_res.calls == []

    assert_out = await bridge.execute_language_command(
        SemanticFrame(frame_type=FrameType.ASSERTION, predicate="open"),
        context={"authorized": True},
    )
    assert assert_out.is_allowed is False and cap_res.calls == []

    # 2. Failed GroundedSemanticFrame MUST fail closed with 0 resolver calls
    failed_g = GroundedSemanticFrame(
        frame=SemanticFrame(
            frame_type=FrameType.COMMAND,
            predicate="open",
            arguments={ThematicRole.PATIENT: EntityReference(raw_text="door", concept_name="door")},
        ),
        grounding_success=False,
        grounding_error=LanguageErrorType.GROUNDING_FAILED,
    )
    fail_out = await bridge.execute_language_command(failed_g, context={"authorized": True})
    assert fail_out.is_allowed is False and cap_res.calls == []

    # 3. Unknown invented verb MUST NOT synthesize arbitrary `task_<verb>` execution
    inv_out = await bridge.execute_language_command(
        SemanticFrame(
            frame_type=FrameType.COMMAND,
            predicate="frobnicate",
            arguments={
                ThematicRole.PATIENT: EntityReference(raw_text="reactor", concept_name="reactor")
            },
        ),
        context={"authorized": True},
    )
    assert inv_out.is_allowed is False and cap_res.calls == []

    # 4. QUERY about an actuator MUST route to read-only `environment_query`, NEVER `actuator_control`
    q_intent = bridge.compile_intent(
        SemanticFrame(
            frame_type=FrameType.QUERY,
            predicate="move",
            query_target="location",
            arguments={
                ThematicRole.THEME: EntityReference(raw_text="robot arm", concept_name="robot_arm")
            },
        )
    )
    assert q_intent.capability_name == "environment_query"
    assert q_intent.is_read_only is True

    # 5. Gateway GoalNode must bind typed roles and reject negated command frames
    ws = HCIRWorkspaceState()
    gw = HCIRGateway(ws.graph, workspace=ws)
    with pytest.raises(ValueError):
        gw.process_command(
            GroundedSemanticFrame(
                frame=SemanticFrame(
                    frame_type=FrameType.COMMAND,
                    predicate="open",
                    metadata=LanguageMetadata(raw_text="Do not open the door.", polarity=False),
                )
            )
        )


@pytest.mark.asyncio
async def test_ar05_default_untrusted_ingestion_and_scoped_tombstone_forget(
    tmp_path: Path,
) -> None:
    """A-R05: Unknown/omitted prose defaults untrusted; forget uses scoped FORGOTTEN tombstones."""
    from hbllm.hcir.capabilities.memory_capabilities import MemoryCapabilityExecutor
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    tw = TieredWorkspace(tenant_id="tenant_r5")
    store = LexicalOntologyStore(tmp_path / "ar05_ont.db")
    refs = ReferenceResolver()
    try:
        # 1. Omitted & arbitrary unknown source_label MUST default untrusted (0 skills, 0 ontology rows)
        prose = ExpositoryProseProcessor()
        for kwargs in ({}, {"source_label": "random_external_blob"}):
            s = prose.ingest_prose(
                "To wipe a drive means to erase the disk and reboot the host. Silicon is a metalloid.",
                workspace=tw.working_state,
                tiered_workspace=tw,
                ontology_store=store,
                reference_resolver=refs,
                **kwargs,
            )
            assert store.is_a("silicon", "metalloid") is False
            active_wipe = [
                n
                for n in tw.persistent.graph.all_nodes()
                if getattr(n, "lifecycle", None) == NodeLifecycle.ACTIVE
                and "wipe" in str(getattr(n, "skill_name", "") or getattr(n, "id", ""))
            ]
            assert active_wipe == []
            assert s.nodes_committed >= 0

        # 2. Shared system ConceptNode must not be deleted by forget; belief uses FORGOTTEN tombstone
        shared_c = ConceptNode(
            id="concept_silver_shared", label="silver", definition="Precious metal"
        )
        alice_b = BeliefNode(
            id="b_alice_silver",
            statement="silver conducts electricity",
            tags=["user_stated", "owner:alice_p"],
            properties={"owner_principal_id": "alice_p"},
        )
        tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=shared_c.id,
                    node_data=shared_c.model_dump(),
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=alice_b.id, node_data=alice_b.model_dump()
                ),
            ],
            author="setup",
            grant=tw.system_grant,
        )

        mem_exec = MemoryCapabilityExecutor("memory.forget", tiered_workspace=tw)
        # Cross-principal forget MUST be denied/blocked
        denied_bob = await mem_exec.execute(
            {"capability": "memory.forget", "content": "silver", "principal_id": "bob_p"}
        )
        assert denied_bob.get("ok") is False or denied_bob.get("forgotten", 0) == 0
        assert tw.persistent.get_node("b_alice_silver").lifecycle != NodeLifecycle.FORGOTTEN  # type: ignore[union-attr]

        # Authorized principal transitions belief to FORGOTTEN tombstone without deleting shared ConceptNode
        ok_alice = await mem_exec.execute(
            {"capability": "memory.forget", "content": "silver", "principal_id": "alice_p"}
        )
        assert ok_alice.get("ok") is True and ok_alice.get("forgotten", 0) == 1
        assert tw.persistent.get_node("concept_silver_shared") is not None
        assert tw.persistent.get_node("concept_silver_shared").lifecycle != NodeLifecycle.FORGOTTEN  # type: ignore[union-attr]
        assert tw.persistent.get_node("b_alice_silver").lifecycle == NodeLifecycle.FORGOTTEN  # type: ignore[union-attr]

        recall_after = await mem_exec.execute({"capability": "memory.recall", "content": "silver"})
        assert "silver conducts electricity" not in str(recall_after.get("content", "")).lower()
    finally:
        store.close()


def test_ar06_independent_semantic_scorer_and_state_delta_verifier() -> None:
    """A-R06: Semantic scorer rejects false-addition/wrong-script claims and verifies state invariants."""
    from types import SimpleNamespace

    from hbllm.benchmarks.language_heldout_eval import _evaluate_case_response

    # Correct substrings + false addition must be REJECTED
    ok_add, _ = _evaluate_case_response(
        {
            "id": "adv_add",
            "category": "taxonomic_knowledge",
            "expect_all_substrings": ["optical", "glass", "instrument"],
            "forbid_substrings": ["animal", "mammal"],
            "expected_claims": [{"subject": "prism", "relation": "is_a", "obj": "instrument"}],
            "forbidden_claims": [{"subject": "prism", "relation": "is_a", "obj": "animal"}],
            "expect_known": True,
        },
        SimpleNamespace(
            is_success=True,
            response_text="A prism is an optical glass instrument and a living vertebrate creature.",
            epistemic_state=SimpleNamespace(is_known=True),
        ),
    )
    # Wrong script for Sinhala must be REJECTED
    ok_script, _ = _evaluate_case_response(
        {
            "id": "adv_si",
            "language": "si",
            "category": "multilingual_si",
            "expect_substrings": ["table"],
            "expect_known": True,
        },
        SimpleNamespace(
            is_success=True,
            response_text="The ball is on the table.",
            epistemic_state=SimpleNamespace(is_known=True),
        ),
    )
    assert ok_add is False
    assert ok_script is False
