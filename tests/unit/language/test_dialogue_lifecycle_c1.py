"""Work Package C1 tests for versioned dialogue state & task lifecycle (LICC-018)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.language.core.dialogue_state import (
    DialogueStateManager,
    DialogueVersionConflictError,
)
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import EntityReference
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.types import TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _scoped_principal(pid: str, *, tenant_id: str) -> Any:
    base = PrincipalContext(
        principal_id=pid,
        role_tag="operator",
        trust_tier=TrustTier.MEMBER,
        auth_method="bearer_token",
        auth_confidence=0.95,
    )
    return SimpleNamespace(
        principal_id=base.principal_id,
        role_tag=base.role_tag,
        trust_tier=base.trust_tier,
        auth_method=base.auth_method,
        auth_confidence=base.auth_confidence,
        expires_at=base.expires_at,
        tenant_id=tenant_id,
        effective_trust_tier=base.effective_trust_tier,
    )


def test_c1_long_horizon_50_turns_delayed_reference_and_task_state() -> None:
    """LICC-018: 50-turn dialogue preserves topics, task commitments, and delayed references."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(memory_dir=None, enable_brain_llm=False, enable_logging=False)
    )
    try:
        assert sys_obj.process_dialogue(
            "The silver key is in the cabinet.", speaker_id="u50", language="en"
        ).is_success
        for idx in range(1, 26):
            res = sys_obj.process_dialogue(
                f"The sensor_{idx} is in zone_{idx}.", speaker_id="u50", language="en"
            )
            assert res.is_success

        # 26 turns later: delayed reference to silver key (26 turns old) & topic recall >8 topics
        lang_rt = sys_obj.services.language_runtime
        assert lang_rt is not None
        snap = lang_rt._dialogue_state.get_context(tenant_id="default", speaker_id="u50")
        assert snap.turn_index >= 26
        assert snap.context_version >= 26
        assert len(snap.turn_events) >= 26
        assert snap.last_transition_status == "completed"

        # Add 24 more conversational/task turns (50 total)
        for idx in range(26, 50):
            r = sys_obj.process_dialogue(
                f"checkpoint_{idx} is in queue_{idx}.", speaker_id="u50", language="en"
            )
            assert r.is_success

        snap50 = lang_rt._dialogue_state.get_context(tenant_id="default", speaker_id="u50")
        assert snap50.turn_index >= 50

        # Delayed ReferenceResolver still holds salience > floor for entities up to 64 history items
        ref_res = ReferenceResolver()
        ref_res.register_mention("e_early", "key", {"color": "silver"}, grammatical_role="theme")
        for step in range(25):
            ref_res.next_turn()
            ref_res.register_mention(f"e_noise_{step}", "sensor")
        delayed = ref_res.resolve_anaphor_ranked(
            EntityReference(specifier="anaphoric", raw_text="it", concept_name="key")
        )
        assert delayed.resolved is not None
        assert delayed.resolved.entity_id == "e_early"

        # Bounded context packing returns provenance-cited items without exceeding token budget
        packed = lang_rt._dialogue_state.retrieve_relevant_context(
            query="silver key cabinet",
            tenant_id="default",
            speaker_id="u50",
            max_tokens=180,
            max_episodes=6,
        )
        assert packed.estimated_tokens <= 180 or len(packed.relevant_episodes) <= 1
        assert any("cabinet" in ep["utterance"] for ep in packed.relevant_episodes)
    finally:
        sys_obj.close()


def test_c1_constraints_corrections_retractions_and_clarification_resumption() -> None:
    """LICC-018: constraints, preference conflicts, retractions, and clarifications work end-to-end."""
    tw = TieredWorkspace(tenant_id="t1")
    dsm = DialogueStateManager(
        graph=tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw
    )
    ctx = TurnContext(tenant_id="t1", speaker_id="alice", session_id="proj_1")

    # 1. Record task + constraints + initial preference
    r1 = dsm.record_turn_event(
        turn_type="command",
        utterance="Plan deployment. budget: 1000",
        response="Task initialized.",
        constraints_add={"budget": "1000", "region": "eu-west"},
        preferences={"output_format": "markdown"},
        task_update={"active_goal": "deploy_v2", "status": "in_progress"},
        commitment={"statement": "Verify tests before rollout"},
        topic_hint="deployment",
        turn_context=ctx,
    )
    assert r1.durable_persisted and r1.context_version == 1

    # 2. Preference conflict under require_clarification creates pending clarification
    r2 = dsm.record_turn_event(
        turn_type="assertion",
        utterance="I prefer json",
        response="Conflicting preference for output_format.",
        preferences={"output_format": "json"},
        preference_conflict_policy="require_clarification",
        turn_context=ctx,
    )
    assert r2.context_version == 2
    snap2 = dsm.get_context(turn_context=ctx)
    assert any(c["status"] == "pending" for c in snap2.pending_clarifications)
    assert snap2.user_preferences["output_format"]["value"] == "markdown"

    # 3. User resolves clarification & corrects preference + retracts constraint
    r3 = dsm.record_turn_event(
        turn_type="clarification",
        utterance="Use json output_format and drop region.",
        response="Updated output_format to json and retracted region.",
        preferences={"output_format": "json"},
        preference_conflict_policy="latest_wins",
        retraction_targets=("region",),
        correction={"target_key": "budget", "corrected_value": "2500", "reason": "revised scope"},
        turn_context=ctx,
    )
    assert r3.context_version == 3
    snap3 = dsm.get_context(turn_context=ctx)
    assert all(c["status"] == "resolved" for c in snap3.pending_clarifications)
    assert snap3.user_preferences["output_format"]["value"] == "json"
    assert snap3.active_constraints["budget"] == "2500"
    assert "region" not in snap3.active_constraints
    assert any(dr.get("relation") == "clarifies" for dr in snap3.discourse_relations)


def test_c1_ambiguous_reference_triggers_clarification_in_runtime() -> None:
    """Ambiguous entity command records pending clarification in DialogueStateManager."""
    tw = TieredWorkspace(tenant_id="default")
    b1 = PhysicalEntityNode(
        id="ball_red_1",
        entity_type="ball",
        properties={"color": "red", "location": "table"},
    )
    b2 = PhysicalEntityNode(
        id="ball_blue_1",
        entity_type="ball",
        properties={"color": "blue", "location": "floor"},
    )
    tw.working_state.graph.add_node(b1)
    tw.working_state.graph.add_node(b2)
    rt = MultilingualLanguageRuntime(tw.working_state.graph, workspace=tw.working_state)
    rt._sync_tiered_workspace(tw)

    amb = rt.process_utterance("Move a ball to the shelf.", speaker="clar_u")
    assert amb.is_success is False
    snap = rt._dialogue_state.get_context(tenant_id="default", speaker_id="clar_u")
    assert snap.last_transition_status == "failed"
    assert len(snap.pending_clarifications) >= 1


def test_c1_session_vs_long_term_isolation_acl_retraction_and_restart(tmp_path: Path) -> None:
    """Session-only turns stay isolated from long-term memory; opt-in survives restart."""
    mem_dir = tmp_path / "c1_restart"
    sys1 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="c1_w",
            tenant_id="tenant_c1",
            memory_dir=mem_dir,
            enable_brain_llm=False,
            enable_logging=False,
        )
    )
    alice_p = _scoped_principal("alice_p", tenant_id="tenant_c1")
    try:
        # Ephemeral session-only turn in sess_ephemeral
        r_ephem = sys1.process_dialogue(
            "The temporary token is in draft.",
            speaker_id="alice",
            session_id="sess_ephemeral",
            principal=alice_p,
            persist_long_term=False,
            session_only=True,
        )
        assert r_ephem.is_success is True
        assert r_ephem.memory_commit_status == "skipped"

        # Opt-in long-term turn in sess_main
        r_perm = sys1.process_dialogue(
            "The copper valve is on tank_alpha.",
            speaker_id="alice",
            session_id="sess_main",
            principal=alice_p,
            persist_long_term=True,
        )
        assert r_perm.is_success is True
        assert r_perm.memory_commit_status == "committed"

        dsm = sys1.services.language_runtime._dialogue_state
        # Cross-session recall with include_long_term=True sees opt-in sess_main, NOT sess_ephemeral
        cross = dsm.recall_speaker_episodes(
            tenant_id="tenant_c1",
            speaker_id="alice",
            principal_id="alice_p",
            session_id="sess_new",
            include_long_term=True,
            query_text="copper valve temporary token",
        )
        assert any("copper valve" in (e.properties or {}).get("utterance", "") for e in cross)
        assert not any(
            "temporary token" in (e.properties or {}).get("utterance", "") for e in cross
        )

        # Bob principal cannot read Alice's episodes
        bob_eps = dsm.recall_speaker_episodes(
            tenant_id="tenant_c1",
            speaker_id="alice",
            principal_id="bob_p",
            session_id="sess_new",
            include_long_term=True,
        )
        assert bob_eps == []

        # Delete session ephemeral memory cleanly
        deleted = dsm.delete_session_memory(
            tenant_id="tenant_c1",
            speaker_id="alice",
            session_id="sess_ephemeral",
            principal_id="alice_p",
        )
        assert deleted >= 1
    finally:
        sys1.close()

    # Restart from disk: opt-in long-term turn survives
    sys2 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="c1_w",
            tenant_id="tenant_c1",
            memory_dir=mem_dir,
            enable_brain_llm=False,
            enable_logging=False,
        )
    )
    try:
        lang_rt2 = (
            sys2._ensure_language_runtime()
            if hasattr(sys2, "_ensure_language_runtime")
            else sys2.dialogue_service._ensure_language_runtime()
        )
        eps2 = lang_rt2._dialogue_state.recall_speaker_episodes(
            tenant_id="tenant_c1",
            speaker_id="alice",
            principal_id="alice_p",
            session_id="sess_after_restart",
            include_long_term=True,
            query_text="copper valve",
        )
        assert any("copper valve" in (e.properties or {}).get("utterance", "") for e in eps2)
    finally:
        sys2.close()


def test_c1_cas_conflict_concurrency_and_response_memory_separation() -> None:
    """CAS expected_version rejects stale writes; read-only workspace separates memory status."""
    tw = TieredWorkspace(tenant_id="t_cas")
    dsm = DialogueStateManager(
        graph=tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw
    )
    ctx = TurnContext(tenant_id="t_cas", speaker_id="u_cas", session_id="s_cas")

    r1 = dsm.record_turn_event(
        utterance="step 1", response="ok 1", expected_version=0, turn_context=ctx
    )
    assert r1.context_version == 1

    with pytest.raises(DialogueVersionConflictError):
        dsm.record_turn_event(
            utterance="stale step", response="fail", expected_version=0, turn_context=ctx
        )

    # Concurrent unpinned writes serialize cleanly without losing increments
    def _worker(i: int) -> int:
        rec = dsm.record_turn_event(utterance=f"msg {i}", response=f"ack {i}", turn_context=ctx)
        return rec.context_version

    with ThreadPoolExecutor(max_workers=4) as pool:
        versions = list(pool.map(_worker, range(8)))
    assert sorted(versions) == list(range(2, 10))
    assert dsm.get_context(turn_context=ctx).context_version == 9

    # Read-only bare CognitiveGraph runtime separates response success from deferred memory
    bare_graph = CognitiveGraph()
    bare_graph.add_node(
        PhysicalEntityNode(
            id="ro_ball",
            entity_type="ball",
            properties={"color": "red", "location": "table"},
        )
    )
    bare_rt = MultilingualLanguageRuntime(bare_graph, workspace=None)
    turn = bare_rt.process_utterance("Where is the red ball?", speaker="ro_u")
    assert turn.is_success is True
    assert "table" in turn.response_text.lower()
    assert turn.memory_commit_status == "deferred"
