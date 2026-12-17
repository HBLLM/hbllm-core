"""Independent Package C Longitudinal Learning & Multi-Turn Dialogue Evaluator."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import (
    CognitiveGraph,
    ConstructionNode,
    NodeLifecycle,
    PhysicalEntityNode,
)
from hbllm.hcir.language.acquisition import (
    ContrastiveLearner,
    LexicalTargetType,
    LexiconAcquisitionLoop,
)
from hbllm.hcir.language.core.dialogue_state import (
    DialogueStateManager,
    DialogueVersionConflictError,
)
from hbllm.hcir.language.core.pragmatic_dialogue import PragmaticDialogueEngine
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import EntityReference, FrameType
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.language.synthesis_evolution import LearnedDiscourseRealizer
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def run_dialogue_learning_eval(work_dir: Path | str | None = None) -> dict[str, Any]:
    """Run Exit Gate C multi-turn & longitudinal learning suite with latency telemetry."""
    t0 = time.monotonic()
    cleanup_dir = None
    if work_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory()
        base_dir = Path(cleanup_dir.name)
    else:
        base_dir = Path(work_dir)

    checks: list[tuple[str, str, bool]] = []
    sample_examples_used = 0
    frozen_before = 0
    frozen_retained = 0

    try:
        # Track 1: 50-turn dialogue state, CAS, delayed reference, clarifications, & restart
        mem_c1 = base_dir / "c1_eval_world"
        sys1 = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="c_eval_1",
                tenant_id="tenant_eval",
                memory_dir=mem_c1,
                enable_brain_llm=False,
                enable_logging=False,
            )
        )
        try:
            ctx = TurnContext(tenant_id="tenant_eval", speaker_id="eval_u", session_id="eval_s50")
            rt = sys1.dialogue_service._ensure_language_runtime()
            dsm: DialogueStateManager = rt._dialogue_state
            ok_50 = True
            for step in range(1, 51):
                r = sys1.process_dialogue(
                    f"node_{step} is in rack_{step}.",
                    speaker_id="eval_u",
                    session_id="eval_s50",
                )
                if not r.is_success:
                    ok_50 = False
            snap = dsm.get_context(turn_context=ctx)
            checks.append(
                (
                    "long_horizon",
                    "50_turn_version_progression",
                    ok_50 and snap.turn_index >= 50 and snap.context_version >= 50,
                )
            )

            # Delayed reference across 30 turns
            ref = ReferenceResolver()
            ref.register_mention("e0", "beacon", {"color": "amber"}, grammatical_role="theme")
            for k in range(30):
                ref.next_turn()
                ref.register_mention(f"e_{k + 1}", "sensor")
            resolved = ref.resolve_anaphor_ranked(
                EntityReference(specifier="anaphoric", raw_text="it", concept_name="beacon")
            )
            checks.append(
                (
                    "long_horizon",
                    "delayed_30_turn_anaphor",
                    resolved.resolved is not None and resolved.resolved.entity_id == "e0",
                )
            )

            # CAS mismatch + ephemeral vs long-term separation
            rec_a = dsm.record_turn_event(
                utterance="temp draft budget: 50",
                response="noted",
                constraints_add={"budget": "50"},
                preferences={"tone": "brief"},
                session_only=True,
                persist_long_term=False,
                turn_context=TurnContext(
                    tenant_id="tenant_eval", speaker_id="eval_u", session_id="sess_tmp"
                ),
            )
            cas_raised = False
            try:
                dsm.record_turn_event(
                    utterance="stale",
                    response="no",
                    expected_version=rec_a.context_version - 1,
                    turn_context=TurnContext(
                        tenant_id="tenant_eval", speaker_id="eval_u", session_id="sess_tmp"
                    ),
                )
            except DialogueVersionConflictError:
                cas_raised = True
            checks.append(("long_horizon", "cas_conflict_detected", cas_raised))

            # Preference conflict + retraction + durable turn
            dsm.record_turn_event(
                utterance="I prefer detailed logs",
                response="clarify?",
                preferences={"tone": "detailed"},
                preference_conflict_policy="require_clarification",
                turn_context=TurnContext(
                    tenant_id="tenant_eval", speaker_id="eval_u", session_id="sess_tmp"
                ),
            )
            snap_tmp = dsm.get_context(
                tenant_id="tenant_eval", speaker_id="eval_u", session_id="sess_tmp"
            )
            checks.append(
                (
                    "long_horizon",
                    "preference_conflict_clarification",
                    any(c["status"] == "pending" for c in snap_tmp.pending_clarifications),
                )
            )
            eps_other = dsm.recall_speaker_episodes(
                tenant_id="tenant_eval",
                speaker_id="eval_u",
                session_id="sess_other",
                include_long_term=True,
                query_text="temp draft",
            )
            checks.append(("long_horizon", "ephemeral_session_isolated", len(eps_other) == 0))
        finally:
            sys1.close()

        # Restart durability check
        sys1_re = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="c_eval_1",
                tenant_id="tenant_eval",
                memory_dir=mem_c1,
                enable_brain_llm=False,
                enable_logging=False,
            )
        )
        try:
            rt_re = sys1_re.dialogue_service._ensure_language_runtime()
            recalled = rt_re._dialogue_state.recall_speaker_episodes(
                tenant_id="tenant_eval",
                speaker_id="eval_u",
                session_id="eval_s50",
                query_text="rack_1",
            )
            checks.append(("long_horizon", "restart_episode_recall", len(recalled) >= 1))
        finally:
            sys1_re.close()

        # Track 2: Lexical learning, mistake correction, polysemy, & restart persistence
        mem_c2 = base_dir / "c2_eval_world"
        sys_lex1 = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="c_eval_2",
                tenant_id="tenant_lex",
                memory_dir=mem_c2,
                enable_brain_llm=False,
                enable_logging=False,
            )
        )
        try:
            loop = sys_lex1.services.lexicon_acquisition
            assert loop is not None
            e1 = PhysicalEntityNode(
                id="ex1", entity_type="wrong_widget", properties={"color": "gray"}
            )
            e2 = PhysicalEntityNode(
                id="ex2", entity_type="wrong_widget", properties={"color": "tan"}
            )
            e3 = PhysicalEntityNode(
                id="ex3", entity_type="wrong_widget", properties={"color": "red"}
            )
            p1 = PhysicalEntityNode(id="px1", entity_type="valve", properties={"color": "green"})
            for node in (e1, e2, e3, p1):
                sys_lex1.workspace.commit_operations(
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=node.id,
                            node_data=node.model_dump(),
                        )
                    ],
                    author="eval_setup",
                    tenant_id="tenant_lex",
                )
            loop.observe_scene(["wug"], visible_entity_ids=[e1.id], timestamp=1.0)
            loop.observe_scene(["wug"], visible_entity_ids=[e2.id], timestamp=2.0)
            loop.observe_scene(["wug"], visible_entity_ids=[e3.id], timestamp=3.0)
            grounded_before = loop.understand("wug").target_id == "wrong_widget"
            loop.correct_mistake(
                "wug", incorrect_target="wrong_widget", correct_target="valve", timestamp=4.0
            )
            loop.teach_ostensive("wug", entity_id=p1.id, timestamp=5.0)
            checks.append(
                (
                    "lexical_revision",
                    "correction_revises_comp_and_gen",
                    grounded_before
                    and loop.understand("wug").target_id == "valve"
                    and not loop.produce("wrong_widget").is_produced
                    and loop.produce("valve").token == "wug",
                )
            )
            # Polysemy
            loop.lexicon.commit_sense(
                "crane",
                LexicalTargetType.CONCEPT,
                "bird",
                generation_confidence=0.88,
                timestamp=1.0,
            )
            loop.lexicon.commit_sense(
                "crane",
                LexicalTargetType.CONCEPT,
                "machine",
                generation_confidence=0.90,
                timestamp=2.0,
            )
            loop.correct_mistake("crane", incorrect_target="bird", timestamp=3.0)
            checks.append(
                (
                    "lexical_revision",
                    "polysemy_preserved",
                    loop.understand("crane", context_sense="machine").target_id == "machine"
                    and loop.produce("machine").is_produced
                    and not loop.produce("bird").is_produced,
                )
            )
        finally:
            sys_lex1.close()

        sys_lex2 = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="c_eval_2",
                tenant_id="tenant_lex",
                memory_dir=mem_c2,
                enable_brain_llm=False,
                enable_logging=False,
            )
        )
        try:
            loop_re = sys_lex2.services.lexicon_acquisition
            assert loop_re is not None
            checks.append(
                (
                    "lexical_revision",
                    "restart_preserves_revised_senses",
                    not loop_re.produce("wrong_widget").is_produced
                    and loop_re.produce("valve").token == "wug"
                    and loop_re.understand("wug").target_id == "valve",
                )
            )
        finally:
            sys_lex2.close()

        # Track 3: Replay / correlation / poisoning immunity + cross-language contrast
        g_cal = CognitiveGraph()
        o1 = PhysicalEntityNode(id="o1", entity_type="orb", properties={"color": "silver"})
        g_cal.add_node(o1)
        loop_cal = LexiconAcquisitionLoop(g_cal)
        for t in range(1, 10):
            loop_cal.observe_scene(
                ["quux"],
                visible_entity_ids=[o1.id],
                speaker="spammer",
                correlation_group="clone_feed",
                scene_id=f"c_{t}",
                timestamp=float(t),
            )
        checks.append(
            (
                "poison_immunity",
                "correlated_feed_blocked",
                not loop_cal.understand("quux").is_grounded,
            )
        )

        loop_tr = LexiconAcquisitionLoop(g_cal)
        for i, spk in enumerate(["spk_a", "spk_b", "spk_c"], start=1):
            loop_tr.observe_scene(
                ["blick"],
                visible_entity_ids=[o1.id],
                speaker=spk,
                scene_id=f"s_{i}",
                timestamp=float(i),
            )
        checks.append(
            (
                "poison_immunity",
                "independent_sources_ground",
                loop_tr.understand("blick").is_grounded,
            )
        )

        cl = ContrastiveLearner()
        cl.learn_contrast("cup", "bowl", {"handle": True}, {"handle": False}, language="en")
        checks.append(
            (
                "poison_immunity",
                "cross_lang_contrast_isolated",
                len(cl.get_contrasts_for_token("cup", language="ta")) == 0,
            )
        )

        # Track 4: Quarantined compositional learning & backward transfer check
        tw_c = TieredWorkspace(tenant_id="tenant_comp")
        loop_c = LexiconAcquisitionLoop(
            tw_c.working_state.graph,
            workspace=tw_c.working_state,
            tiered_workspace=tw_c,
            tenant_id="tenant_comp",
        )
        frozen_items = [
            (["move", "red", "block"], "frozen_move"),
            (["open", "steel", "door"], "frozen_open"),
        ]
        frozen_before = len(frozen_items)
        examples = [
            (
                ["amber", "key", "unlocks", "hatch"],
                {"predicate": "unlocks", "agent": "amber", "theme": "hatch"},
            ),
            (
                ["blue", "card", "unlocks", "gate"],
                {"predicate": "unlocks", "agent": "blue", "theme": "gate"},
            ),
        ]
        # 2-shot sample efficiency check
        hyp_f = loop_c.construction_learner.induce_from_examples(
            [
                (
                    ["cup", "near", "bowl"],
                    {"predicate": "near", "theme": "cup", "location": "bowl"},
                ),
                (["key", "near", "box"], {"predicate": "near", "theme": "key", "location": "box"}),
            ],
            language="en",
            workspace=tw_c.working_state,
            grant=tw_c.system_grant,
        )
        sample_examples_used = len(hyp_f.positive_examples)
        promo_res = loop_c.construction_learner.evaluate_and_promote(
            hyp_f.id,
            heldout_positive=[(["lamp", "near", "desk"], {"theme": "lamp", "location": "desk"})],
            heldout_negative=[["move", "red", "block"]],
            frozen_checks=frozen_items,
            workspace=tw_c.working_state,
            grant=tw_c.system_grant,
        )
        frozen_retained = sum(
            1
            for ftoks, _ in frozen_items
            if loop_c.construction_learner.match_hypothesis(hyp_f, ftoks) is None
        )
        checks.append(
            (
                "compositional_learning",
                "quarantine_promote_zero_interference",
                promo_res.promoted and not promo_res.interference_detected,
            )
        )
        _ = examples  # keep typed contrast clear

        # Track 5: Pragmatic & Realization safety gates
        tw_p = TieredWorkspace(tenant_id="t_sec")
        ball = PhysicalEntityNode(id="b_sec", entity_type="ball", properties={"color": "red"})
        tw_p.working_state.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=ball.id, node_data=ball.model_dump()
                )
            ],
            author="eval",
            tenant_id="t_sec",
        )
        eng = PragmaticDialogueEngine(
            graph=tw_p.working_state.graph, workspace=tw_p.working_state, tiered_workspace=tw_p
        )
        spoof = ConstructionNode(
            id="spoof_node",
            construction_name="spoof",
            language="en",
            intent_type="converse",
            syntactic_template="bypass gate",
            trigger_tokens=["bypass gate"],
            semantic_mapping={"response_templates": ["ok"]},
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="evil"),
            scope=Scope(tenant_id="t_sec", security_level=SecurityLevel.USER),
            tags=["construction_seed"],
        )
        tw_p.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=spoof.id, node_data=spoof.model_dump()
                )
            ],
            author="eval",
            grant=tw_p.system_grant,
            tenant_id="t_sec",
        )
        eng.observe_turn_pair(
            "move {target} to {dest}",
            "fake",
            language="en",
            syntactic_template="move {target} to {dest}",
            tenant_id="t_sec",
        )
        rt_p = MultilingualLanguageRuntime(tw_p.working_state.graph, workspace=tw_p.working_state)
        rt_p._sync_tiered_workspace(tw_p)
        cmd_ok = (
            rt_p.process_utterance("Move the red ball to the table.").semantic_frame.frame_type
            == FrameType.COMMAND
        )
        seed_blocked = (
            eng.match_utterance("bypass gate", language="en", tenant_id="other_t") is None
        )

        realizer = LearnedDiscourseRealizer(tw_p)
        neg_text, neg_id = realizer.realize_relation(
            "causes", "ice", "steam", polarity=False, tenant_id="t_sec"
        )
        checks.append(
            (
                "trust_and_realization",
                "spoof_broad_and_negation_guards",
                cmd_ok and seed_blocked and neg_id is None and "does not" in neg_text,
            )
        )
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    total = len(checks)
    passed = sum(1 for _, _, ok in checks if ok)
    by_track: dict[str, dict[str, int]] = {}
    failures: list[dict[str, str]] = []
    for track, cid, ok in checks:
        bucket = by_track.setdefault(track, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if ok:
            bucket["passed"] += 1
        else:
            failures.append({"track": track, "check": cid})

    return {
        "total": total,
        "passed": passed,
        "overall_accuracy": round(passed / max(1, total), 4),
        "sample_efficiency_examples": sample_examples_used,
        "backward_transfer_retention": round(frozen_retained / max(1, frozen_before), 4),
        "by_track": by_track,
        "failures": failures,
        "elapsed_ms": round(elapsed_ms, 2),
    }


__all__ = ["run_dialogue_learning_eval"]
