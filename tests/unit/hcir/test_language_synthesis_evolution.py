"""Unit & persistence tests for self-evolving homoiconic language synthesis."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.capabilities.discourse_composer import DiscourseComposer
from hbllm.hcir.language.synthesis_evolution import LearnedDiscourseRealizer
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer import HFDatasetConfig, HFHCIRTrainer, run_hf_training


def test_hf_training_mines_constructions_and_evolves_discourse_skills() -> None:
    """Corpus ingestion abstracts ConstructionNodes and evolves executable discourse SkillNodes."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="test_synth_evolve",
            tenant_id="tenant_evolve",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        records = [
            {
                "id": "bio_text",
                "text": (
                    "Chlorophyll is a pigment inside plant leaves. "
                    "Chlorophyll enables photosynthesis during sunlight exposure. "
                    "Solar heating causes evaporation over warm oceans. "
                    "Photosynthesis requires water and carbon dioxide."
                ),
            }
        ]
        HFHCIRTrainer().train(
            HFDatasetConfig(
                dataset_name="synthetic/evolve",
                id_field="id",
                max_docs=5,
                world_id="test_synth_evolve",
                tenant_id="tenant_evolve",
            ),
            record_source=records,
            system=sys_obj,
        )

        p_graph = sys_obj.tiered_workspace.persistent.graph
        synth_cxns = [
            n
            for n in p_graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)
            if str(getattr(n, "intent_type", "")) == "realize"
        ]
        assert len(synth_cxns) >= 2
        for cxn in synth_cxns:
            assert "{?subj}" in cxn.syntactic_template
            assert "{?obj}" in cxn.syntactic_template
            assert cxn.bytecode_stream is not None
            assert len(cxn.bytecode_stream.get("instructions", [])) >= 2

        discourse_skills = [
            n
            for n in p_graph.nodes_by_type(HCIRNodeType.SKILL)
            if str(getattr(n, "id", "")).startswith(("skill_ws_", "skill_discourse_"))
            and n.bytecode_stream is not None
        ]
        assert len(discourse_skills) >= 1
        for sk in discourse_skills:
            ins_list = sk.bytecode_stream.get("instructions", [])
            assert len(ins_list) >= 3
            assert any(
                str(ins.get("opcode", "")).upper() == "CALL"
                or (
                    str(ins.get("opcode", "")).upper() == "EXECUTE"
                    and ins.get("params", {}).get("capability") == "language.realize"
                )
                for ins in ins_list
            )
        realizer = LearnedDiscourseRealizer(sys_obj.tiered_workspace)
        arc, arc_skill_id = realizer.select_discourse_arc("expository")
        assert arc_skill_id is not None
        assert len(arc) >= 2
        composed_skills = [
            sk
            for sk in discourse_skills
            if int((sk.properties or {}).get("hierarchy_level", 1)) >= 2
        ]
        assert composed_skills
        assert any(
            str(cid).startswith("skill_lang_l1_")
            for cid in (composed_skills[0].properties or {}).get("callee_skills", [])
        )

        # Composer uses learned constructions & skills automatically
        composer = DiscourseComposer(
            tiered_workspace=sys_obj.tiered_workspace,
            ontology_store=sys_obj.services.ontology_store,
            span_store=sys_obj.services.span_store,
            hybrid_span_index=sys_obj.services.hybrid_span_index,
        )
        res = composer.compose(topic="chlorophyll", style="expository", tenant_id="tenant_evolve")
        assert res["ok"] is True
        assert res["constructions_used"]
        assert res["learned_skills_used"]
        assert "Chlorophyll" in res["content"]
    finally:
        sys_obj.close()


def test_feedback_evolves_construction_selection_and_persists(tmp_path: Path) -> None:
    """Beta feedback updates node posteriors transactionally and reloads cleanly after reboot."""
    mem_dir = tmp_path / "evolve_world"
    records = [
        {
            "id": "climate_pair",
            "text": (
                "Warming triggers melting across polar regions. "
                "Evaporation causes precipitation along coastal mountains. "
                "Precipitation enables farming in fertile valleys."
            ),
        }
    ]
    run_hf_training(
        HFDatasetConfig(
            dataset_name="synthetic/feedback",
            id_field="id",
            max_docs=5,
            world_id="evolve_world",
            tenant_id="tenant_fb",
            memory_dir=mem_dir,
        ),
        record_source=records,
    )

    reloaded = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="evolve_world",
            tenant_id="tenant_fb",
            memory_dir=mem_dir,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        p_graph = reloaded.tiered_workspace.persistent.graph
        realizer = LearnedDiscourseRealizer(reloaded.tiered_workspace)
        arc, skill_id = realizer.select_discourse_arc("expository")
        assert skill_id is not None
        assert arc

        causes_cxns = [
            n
            for n in p_graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)
            if str(getattr(n, "intent_type", "")) == "realize"
            and "causes" in (getattr(n, "trigger_tokens", None) or [])
        ]
        assert len(causes_cxns) >= 2
        first_sent, first_id = realizer.realize_relation("causes", "heat", "expansion")
        assert first_id is not None
        assert "Heat" in first_sent and "expansion" in first_sent

        # Downvote winner twice & upvote an alternate twice -> evolved winner flips!
        other = next(c for c in causes_cxns if c.id != first_id)
        for _ in range(3):
            assert realizer.record_feedback(
                reloaded.tiered_workspace,
                first_id,
                positive=False,
                grant=reloaded.tiered_workspace.system_grant,
                tenant_id="tenant_fb",
            )
            assert realizer.record_feedback(
                reloaded.tiered_workspace,
                other.id,
                positive=True,
                grant=reloaded.tiered_workspace.system_grant,
                tenant_id="tenant_fb",
            )

        second_sent, second_id = realizer.realize_relation("causes", "heat", "expansion")
        assert second_id == other.id
        assert "heat" in second_sent.lower() and "expansion" in second_sent.lower()
    finally:
        reloaded.close()
