"""Unit tests proving one uniform bottom-up LibraryLearner across planning & language."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.discourse_composer import DiscourseComposer
from hbllm.hcir.graph import ConceptNode, ConstructionNode, HCIREdge, NodeLifecycle, SkillNode
from hbllm.hcir.language.synthesis_evolution import LearnedDiscourseRealizer
from hbllm.hcir.nodes import HCIREdgeType, HCIRNodeType
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _planning_step_pair(entity_id: str, coord: list[int], role: str) -> list[Instruction]:
    return [
        Instruction(
            opcode=Opcode.UNIFY,
            cost_estimate=5,
            params={"pattern": {"role": role, "id": entity_id}, "bind": "$r0"},
        ),
        Instruction(
            opcode=Opcode.EXECUTE,
            cost_estimate=10,
            params={
                "capability": "motor.navigate",
                "params": {"target": entity_id, "pos": coord},
            },
        ),
        Instruction(
            opcode=Opcode.EXECUTE,
            cost_estimate=10,
            params={"capability": "motor.interact", "params": {"target": entity_id}},
        ),
    ]


def _language_realize_step(relation: str, subject: str, obj: str) -> Instruction:
    return Instruction(
        opcode=Opcode.CALL,
        cost_estimate=10,
        params={
            "goal_pattern": {
                "intent": "realize",
                "relation": relation,
                "subject": subject,
                "object": obj,
            },
            "bind": "$r0",
        },
    )


def _make_level1_language_skill(relation: str, tenant_id: str) -> SkillNode:
    stream = InstructionStream(
        author="test_seed",
        description=f"Level-1 realize skill for {relation}",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                cost_estimate=5,
                params={
                    "pattern": {"relation": relation, "subject": "?subj", "object": "?obj"},
                    "bind": "$r0",
                },
            ),
            _language_realize_step(relation, "?subj", "?obj"),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    return SkillNode(
        id=f"skill_lang_l1_{relation}",
        skill_name=f"realize_{relation}",
        description=f"Realize {relation} proposition",
        parameters=[
            {"name": "subj", "role": "subject", "required": True, "default": None},
            {"name": "obj", "role": "object", "required": True, "default": None},
        ],
        bytecode_stream=stream.model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        success_rate=0.75,
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="test_seed"),
        scope=Scope(tenant_id=tenant_id),
        properties={"hierarchy_level": 1},
    )


def test_planning_bottom_up_composition_level1_to_level2() -> None:
    """Pre-learned Level-1 planning SkillNodes fold into Level-2 CALL compositions."""
    tenant = "t_plan_bu"
    ws = TieredWorkspace(tenant_id=tenant)

    # First consolidate Level-1 acquire/use skill in TieredWorkspace
    l1_learner = LibraryLearner(tiered_workspace=ws, tenant_id=tenant)
    for eid, pos in (("key_alpha_1", [1, 2]), ("key_beta_2", [3, 4])):
        l1_learner.record_stream(
            InstructionStream(
                author="wake",
                instructions=[
                    *_planning_step_pair(eid, pos, "key"),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            ),
            tenant_id=tenant,
            domain="planning",
        )
    res_l1 = l1_learner.sleep_consolidation(ws, tenant_id=tenant)
    assert res_l1["promoted_count"] >= 1
    l1_skill_id = res_l1["skill_ids"][0]

    # Now a fresh LibraryLearner sees composite 2-phase traces (approach+use twice)
    l2_learner = LibraryLearner(tiered_workspace=ws, tenant_id=tenant)
    for (k_id, k_pos), (d_id, d_pos) in (
        (("key_red_1", [2, 2]), ("key_red_door_1", [6, 2])),
        (("key_blue_2", [1, 5]), ("key_blue_door_2", [7, 5])),
    ):
        l2_learner.record_stream(
            InstructionStream(
                author="wake",
                instructions=[
                    *_planning_step_pair(k_id, k_pos, "key"),
                    *_planning_step_pair(d_id, d_pos, "key"),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            ),
            tenant_id=tenant,
            domain="planning",
        )
    res_l2 = l2_learner.sleep_consolidation(ws, tenant_id=tenant)
    assert res_l2["promoted_count"] >= 1
    assert res_l2["max_hierarchy_level"] >= 2

    persisted = {n.id: n for n in ws.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)}
    composed = [
        n
        for n in persisted.values()
        if isinstance(n, SkillNode) and int((n.properties or {}).get("hierarchy_level", 1)) >= 2
    ]
    assert composed
    sk2 = composed[0]
    assert "composed_skill" in sk2.tags
    assert l1_skill_id in (sk2.properties or {}).get("callee_skills", [])
    call_ins = [
        ins
        for ins in InstructionStream.model_validate(sk2.bytecode_stream).instructions
        if ins.opcode == Opcode.CALL
    ]
    assert len(call_ins) == 2
    assert all(ins.params.get("skill_id") == l1_skill_id for ins in call_ins)


def test_language_bottom_up_composition_level1_to_level2(tmp_path: Path) -> None:
    """Exact same LibraryLearner composes Level-1 language skills into Level-2 discourse."""
    tenant = "t_lang_bu"
    system = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="lang_bu_world",
            tenant_id=tenant,
            memory_dir=tmp_path / "mem",
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        ws = system.tiered_workspace
        l1_is_a = _make_level1_language_skill("is_a", tenant)
        l1_causes = _make_level1_language_skill("causes", tenant)
        cxn_is_a = ConstructionNode(
            id="cxn_realize_is_a_bu",
            name="realize_is_a_bu",
            construction_name="realize_is_a_bu",
            language="en",
            intent_type="realize",
            syntactic_template="{?subj} is {?obj}.",
            trigger_tokens=["is_a"],
            semantic_mapping={"relation": "is_a"},
            alpha_success=5.0,
            beta_failure=1.0,
            scope=Scope(tenant_id=tenant),
        )
        cxn_causes = ConstructionNode(
            id="cxn_realize_causes_bu",
            name="realize_causes_bu",
            construction_name="realize_causes_bu",
            language="en",
            intent_type="realize",
            syntactic_template="{?subj} causes {?obj}.",
            trigger_tokens=["causes"],
            semantic_mapping={"relation": "causes"},
            alpha_success=5.0,
            beta_failure=1.0,
            scope=Scope(tenant_id=tenant),
        )
        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump()
            )
            for node in (l1_is_a, l1_causes, cxn_is_a, cxn_causes)
        ]
        tx = ws.persistent.commit_operations(
            ops, author="test_seed", grant=ws.system_grant, tenant_id=tenant
        )
        assert tx.is_committed

        learner = LibraryLearner(tiered_workspace=ws, tenant_id=tenant)
        for subj, cls, eff in (
            ("solar heating", "thermal process", "evaporation"),
            ("seismic faulting", "geological event", "earthquakes"),
        ):
            learner.record_stream(
                InstructionStream(
                    author="language_wake",
                    instructions=[
                        _language_realize_step("is_a", subj, cls),
                        _language_realize_step("causes", subj, eff),
                        Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                    ],
                ),
                tenant_id=tenant,
                domain="language",
            )
        res = learner.sleep_consolidation(
            ws,
            tenant_id=tenant,
            require_behavioral_validation=True,
            behavior_validator=lambda _cand: (True, 4, 0),
        )
        assert res["promoted_count"] >= 1
        assert res["max_hierarchy_level"] >= 2

        composed = [
            n
            for n in ws.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)
            if isinstance(n, SkillNode) and int((n.properties or {}).get("hierarchy_level", 1)) >= 2
        ]
        assert composed
        callee_ids = (composed[0].properties or {}).get("callee_skills", [])
        assert l1_is_a.id in callee_ids and l1_causes.id in callee_ids

        # LearnedDiscourseRealizer recursively resolves the composed CALL chain
        realizer = LearnedDiscourseRealizer(ws)
        arc, chosen_id = realizer.select_discourse_arc("expository")
        assert chosen_id == composed[0].id
        assert arc == ["is_a", "causes"]

        # And DiscourseComposer uses that composed Level-2 skill on stored HCIR concepts/edges
        c_evap = ConceptNode(
            id="concept_evaporation",
            label="evaporation",
            definition="phase change from liquid to vapor",
            scope=Scope(tenant_id=tenant),
        )
        c_phase = ConceptNode(
            id="concept_phase_change",
            label="phase change",
            scope=Scope(tenant_id=tenant),
        )
        c_cloud = ConceptNode(
            id="concept_cloud_formation",
            label="cloud formation",
            scope=Scope(tenant_id=tenant),
        )
        e_is_a = HCIREdge(
            id="edge_evap_is_a",
            edge_type=HCIREdgeType.GENERALIZES,
            sources=[c_evap.id],
            targets=[c_phase.id],
            properties={"relation": "is_a"},
            scope=Scope(tenant_id=tenant),
        )
        e_causes = HCIREdge(
            id="edge_evap_causes",
            edge_type=HCIREdgeType.CAUSES,
            sources=[c_evap.id],
            targets=[c_cloud.id],
            properties={"relation": "causes"},
            scope=Scope(tenant_id=tenant),
        )
        fact_tx = ws.persistent.commit_operations(
            [
                *[
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump()
                    )
                    for n in (c_evap, c_phase, c_cloud)
                ],
                *[
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE, edge_id=e.id, edge_data=e.model_dump()
                    )
                    for e in (e_is_a, e_causes)
                ],
            ],
            author="test_seed",
            grant=ws.system_grant,
            tenant_id=tenant,
        )
        assert fact_tx.is_committed

        composer = DiscourseComposer(tiered_workspace=ws)
        out = composer.compose(topic="evaporation", style="expository", tenant_id=tenant)
        assert out["ok"] is True
        assert composed[0].id in out["learned_skills_used"]
        assert "phase change" in out["content"]
        assert "cloud formation" in out["content"]
    finally:
        system.close()


def test_single_learner_handles_planning_and_language_uniformly() -> None:
    """One LibraryLearner instance promotes both planning and language SkillNodes uniformly."""
    tenant = "t_uniform"
    ws = TieredWorkspace(tenant_id=tenant)
    learner = LibraryLearner(tiered_workspace=ws, tenant_id=tenant)

    for eid, pos in (("key_1", [1, 1]), ("key_2", [3, 2])):
        learner.record_stream(
            InstructionStream(
                author="wake",
                instructions=[
                    *_planning_step_pair(eid, pos, "key"),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            ),
            tenant_id=tenant,
            domain="planning",
        )
    for subj, cls, eff in (
        ("gravity", "force", "orbital motion"),
        ("friction", "force", "heat dissipation"),
    ):
        learner.record_stream(
            InstructionStream(
                author="wake",
                instructions=[
                    _language_realize_step("is_a", subj, cls),
                    _language_realize_step("causes", subj, eff),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            ),
            tenant_id=tenant,
            domain="language",
        )

    res = learner.sleep_consolidation(ws, tenant_id=tenant)
    assert res["promoted_count"] >= 2
    persisted = [
        n
        for n in ws.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)
        if isinstance(n, SkillNode) and n.id.startswith("skill_ws_")
    ]
    assert len(persisted) >= 2
    assert all(n.scope.tenant_id == tenant and n.bytecode_stream is not None for n in persisted)
    all_instructions = [
        ins for n in persisted for ins in (n.bytecode_stream or {}).get("instructions", [])
    ]
    assert any(
        str(ins.get("opcode", "")).upper() == "EXECUTE"
        and ins.get("params", {}).get("capability") == "motor.navigate"
        for ins in all_instructions
    )
    assert any(
        str(ins.get("opcode", "")).upper() == "CALL"
        and (ins.get("params", {}).get("goal_pattern") or {}).get("intent") == "realize"
        for ins in all_instructions
    )


def test_skill_compiler_sanitization_and_unified_learner_bridges() -> None:
    """Verify SkillCompiler sanitization, learner emit bridges, folding, and open relations."""
    from dataclasses import dataclass

    from hbllm.hcir.abi import ExecutionMetrics
    from hbllm.hcir.capabilities.discourse_composer import (
        _resolve_style_cues,
        extract_topic_and_style,
    )
    from hbllm.hcir.graph import ActionModality, ActionNode
    from hbllm.hcir.language.synthesis_evolution import LanguageSynthesisLearner
    from hbllm.hcir.learning_loop import SkillCompiler
    from hbllm.hcir.planning.universal import (
        PlannedExecution,
        PlannedStep,
        compile_symbolic_plan_to_stream,
    )
    from hbllm.hcir.reasoning.operators.skill_chunker import SkillMacroChunker
    from hbllm.hcir.receipt import ExecutionReceipt
    from hbllm.hcir.skills.induction import SkillInductionEngine
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery

    # 1. SkillCompiler strips raw concrete surface IDs & coords into typed parameters
    raw_stream = InstructionStream(
        author="wake",
        instructions=[
            *_planning_step_pair("key_red_9", [4, 7], "key"),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    receipt = ExecutionReceipt(
        execution_id="rcpt_san",
        author="t_bridge",
        success=True,
        capabilities_used=["motor.navigate", "motor.interact"],
        metrics=ExecutionMetrics(tokens_consumed=10),
    )
    compiled = SkillCompiler().compile_receipt_to_skill(
        receipt, "san_macro", tenant_id="t_bridge", source_stream=raw_stream
    )
    dumped = str(compiled.bytecode_stream)
    assert "key_red_9" not in dumped
    assert "[4, 7]" not in dumped
    assert "surface_sanitized" in compiled.tags

    # 2. SkillInductionEngine, SkillMacroChunker & SymbolicOptionDiscovery feed LibraryLearner
    ws = TieredWorkspace(tenant_id="t_bridge")
    learner = LibraryLearner(tiered_workspace=ws, tenant_id="t_bridge")

    ind = SkillInductionEngine()
    ind.emit_to_library_learner(
        [("move", {"target": "a"}), ("press", {"target": "a"})], learner, tenant_id="t_bridge"
    )
    ind.emit_to_library_learner(
        [("move", {"target": "b"}), ("press", {"target": "b"})], learner, tenant_id="t_bridge"
    )

    chunker = SkillMacroChunker()
    for lbl in ("alpha", "beta"):
        chunker.record_trace(
            [
                ActionNode(
                    id=f"n_{lbl}",
                    intent=f"navigate_to(obj_{lbl})",
                    modality=ActionModality.LOCOMOTION,
                ),
                ActionNode(
                    id=f"u_{lbl}", intent=f"toggle(obj_{lbl})", modality=ActionModality.MANIPULATION
                ),
            ],
            goal_achieved=f"toggled_{lbl}",
        )
    assert chunker.emit_traces_to_library_learner(learner, tenant_id="t_bridge") == 2

    import asyncio

    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

    exec_ws = TieredWorkspace(tenant_id="t_bridge")
    exec_services = KernelServices.create_default(exec_ws.working_state, tiered_workspace=exec_ws)
    opt_eng = SymbolicOptionDiscovery(receipt_lookup=exec_services.receipt_lookup)
    opt = opt_eng.induce_option(bottleneck="panel_1", subgoal_sequence=("check", "reset"))
    opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
    exec_ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(id="g_opt", description="reach panel").model_dump(),
            )
        ],
        author="test",
    )
    interp = HCIRInterpreter(
        exec_ws.working_state, exec_services, syscall_allowlist=SyscallAllowlist(strict=True)
    )

    async def _run_twice() -> tuple[ExecutionReceipt, ExecutionReceipt]:
        res1, r1 = await interp.execute_with_receipt(opt_stream)
        res2, r2 = await interp.execute_with_receipt(opt_stream)
        assert res1.success and res2.success
        return r1, r2

    rcpt_1, rcpt_2 = asyncio.run(_run_twice())
    opt_eng.emit_to_library_learner(
        opt,
        learner,
        tenant_id="t_bridge",
        verified_receipt=rcpt_1,
        expected_scope=rcpt_1.outputs["scope_key"],
        expected_outcome=rcpt_1.outputs["return_value"],
    )
    opt_eng.emit_to_library_learner(
        opt,
        learner,
        tenant_id="t_bridge",
        verified_receipt=rcpt_2,
        expected_scope=rcpt_2.outputs["scope_key"],
        expected_outcome=rcpt_2.outputs["return_value"],
    )

    res = learner.sleep_consolidation(ws, tenant_id="t_bridge")
    assert res["promoted_count"] >= 2

    # 3. SymbolicPlan.to_skill_node folds pre-learned SkillNodes when matching
    l1_skills = [
        n for n in ws.persistent.graph.nodes_by_type(HCIRNodeType.SKILL) if isinstance(n, SkillNode)
    ]
    sample_plan = PlannedExecution(
        steps=[
            PlannedStep(action_id="move", params={"target": "gamma"}),
            PlannedStep(action_id="press", params={"target": "gamma"}),
        ],
        goal_id="toggled_gamma",
        instruction_stream=compile_symbolic_plan_to_stream(
            [
                PlannedStep(action_id="move", params={"target": "gamma"}),
                PlannedStep(action_id="press", params={"target": "gamma"}),
            ],
            goal_id="toggled_gamma",
        ),
    )
    folded_plan_skill = sample_plan.to_skill_node(existing_skills=l1_skills)
    assert folded_plan_skill.bytecode_stream is not None

    # 4. Open non-whitelisted relations ('diagnoses', 'repairs') & graph style cues
    @dataclass
    class _Prop:
        relation: str
        subject: str
        obj: str
        sentence: str
        source_file: str = "tech_manual.txt"
        paragraph_idx: int = 0
        sentence_idx: int = 0

    props = [
        _Prop(
            relation="diagnoses",
            subject="technician",
            obj="pump fault",
            sentence="Technician diagnoses pump fault carefully.",
            sentence_idx=0,
        ),
        _Prop(
            relation="repairs",
            subject="technician",
            obj="drain valve",
            sentence="Technician repairs drain valve quickly.",
            sentence_idx=1,
        ),
    ]
    synth_res = LanguageSynthesisLearner().mine_and_evolve(
        ws, props, grant=ws.system_grant, tenant_id="t_bridge"
    )
    assert synth_res.constructions_committed >= 1
    assert synth_res.skills_committed >= 1

    cxn_style = ConstructionNode(
        id="cxn_style_diag",
        name="style_diag",
        construction_name="style_diag",
        language="en",
        intent_type="compose",
        syntactic_template="{?topic}",
        trigger_tokens=["manual"],
        semantic_mapping={"style_cues": {"diagnostic": ["troubleshoot", "service manual"]}},
        scope=Scope(tenant_id="t_bridge"),
    )
    ws.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=cxn_style.id,
                node_data=cxn_style.model_dump(),
            )
        ],
        author="test_seed",
        grant=ws.system_grant,
        tenant_id="t_bridge",
    )
    merged_cues = _resolve_style_cues(ws)
    assert "troubleshoot" in merged_cues.get("diagnostic", ())
    _, detected_style = extract_topic_and_style("troubleshoot drain pump", style_cues=merged_cues)
    assert detected_style == "diagnostic"

    # 5. Morphological open-relation filter & pure-adjective modifier detection
    from hbllm.hcir.language.english.morphology import EnglishMorphology
    from hbllm.hcir.language.reading_curriculum import _is_pure_modifier_object
    from hbllm.hcir.language.synthesis_evolution import _is_valid_open_relation

    morph = EnglishMorphology()
    assert _is_valid_open_relation("may", morph) is False
    assert _is_valid_open_relation("from", morph) is False
    assert _is_valid_open_relation("diagnoses", morph) is True
    assert _is_valid_open_relation("repairs", morph) is True
    assert _is_valid_open_relation("located_in", morph) is True
    assert _is_valid_open_relation("is_a", morph) is True
    assert _is_pure_modifier_object("large") is True
    assert _is_pure_modifier_object("painter") is False
