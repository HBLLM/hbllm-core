"""Tests for Pure-HCIR DiscourseComposer and natural article/clause realization."""

from __future__ import annotations

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer import HFDatasetConfig, HFHCIRTrainer


def test_discourse_compose_and_natural_article_realization() -> None:
    """Verify mass-noun article suppression, deduplicated taxonomy, and discourse.compose."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="test_discourse_compose",
            tenant_id="tenant_dc",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        records = [
            {
                "id": "climate_doc",
                "text": (
                    "Water vapor is an absorber in the infrared spectrum. "
                    "Water vapor causes radiation in the upper troposphere and "
                    "enables radiation balance across planetary climates. "
                    "Meanwhile, the Humboldt current flows northward along the Pacific coast of South America, "
                    "cooling arid coastal deserts and supporting rich marine ecosystems."
                ),
            }
        ]
        HFHCIRTrainer().train(
            HFDatasetConfig(
                dataset_name="synthetic/climate",
                id_field="id",
                max_docs=5,
                world_id="test_discourse_compose",
                tenant_id="tenant_dc",
            ),
            record_source=records,
            system=sys_obj,
        )

        # 1. Natural article agreement ("Water vapor is...", not "A water vapor is...")
        q_vapor = sys_obj.process_dialogue("What is water vapor?")
        assert q_vapor.is_success is True
        assert "Water vapor is" in q_vapor.response_text
        assert not q_vapor.response_text.startswith("A water vapor")
        assert "Taxonomically, it is classified as a type of absorber." not in q_vapor.response_text

        # 2. Creative story composition routed via declarative 'write -> discourse.compose'
        story = sys_obj.process_dialogue("Write a short creative story about the Humboldt current.")
        assert story.is_success is True
        assert story.epistemic_state is not None
        assert story.epistemic_state.is_known is True
        assert "Humboldt current" in story.response_text
        assert "[Grounded in: climate_doc]" in story.response_text

        # 3. Expository essay composition routed via 'compose -> discourse.compose'
        essay = sys_obj.process_dialogue("Compose an essay about water vapor.")
        assert essay.is_success is True
        assert essay.epistemic_state is not None
        assert essay.epistemic_state.is_known is True
        assert "Water vapor is" in essay.response_text
        assert "[Grounded in: climate_doc]" in essay.response_text

        # 4. Unknown topic fails honestly with knowledge-gap epistemic state (zero hallucination)
        unknown = sys_obj.process_dialogue("Draft a summary about fictional unicorns.")
        assert unknown.is_success is True
        assert unknown.epistemic_state is not None
        assert unknown.epistemic_state.is_known is False
        assert "do not have recorded knowledge" in unknown.response_text.lower()
    finally:
        sys_obj.close()
