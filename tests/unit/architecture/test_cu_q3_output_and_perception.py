"""Q3 targeted closure tests: CU-R12 / CU-025 output scaffold separation,
MM-027 vision hash-vector fallback guard, and MM-018 / MM-046 sensory bounds."""

from __future__ import annotations

import ast
import io
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryPacket,
)
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.planning.contract_registry import ContractViolation
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    SynthesisContext,
    UnitStatus,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.messages import Message, MessageType
from hbllm.perception.vision_node import VisionNode


class _CustomSynthesizer:
    def synthesize(self, context: SynthesisContext) -> str:
        return (
            f'"""Module {context.unit.unit_id}."""\n\n'
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n"
        )


class _PassingExternalVerifier:
    verifies_semantics = True

    def verify(
        self,
        unit: ArtifactUnitSpec,
        content: str,
        context: SynthesisContext,
    ) -> Sequence[ContractViolation]:
        ast.parse(content)
        return ()


def _make_png_hex(color: tuple[int, int, int] = (32, 64, 128)) -> str:
    img = Image.new("RGB", (8, 8), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue().hex()


class TestOutputCompilerScaffoldSeparation:
    """CU-R12 / CU-025: explicit scaffold vs substantively verified distinction."""

    def test_default_synthesizer_emits_no_filler_padding_and_marks_python_scaffold(self) -> None:
        bp = ArtifactBlueprint(
            blueprint_id="bp_q3_scaffold",
            tenant_id="t_q3",
            doc_id="doc_q3",
            title="Q3 Scaffold Blueprint",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_md",
                    title="Overview",
                    ordinal=0,
                    artifact_format=ArtifactFormat.MARKDOWN,
                    target_tokens_est=4096,
                    spec_text="Short spec.",
                ),
                ArtifactUnitSpec(
                    unit_id="u_py",
                    title="Worker",
                    ordinal=1,
                    artifact_format=ArtifactFormat.PYTHON,
                    target_tokens_est=4096,
                    exported_symbols=("run_worker",),
                    spec_text="Runs worker.",
                ),
            ),
        )
        ws = HCIRWorkspaceState(tenant_id="t_q3")
        res = OutputCompiler().compile_blueprint(bp, workspace=ws)

        assert res.passed is True
        md_unit = res.units["u_md"]
        py_unit = res.units["u_py"]

        assert md_unit.is_scaffold is True
        assert md_unit.substantive_verified is False
        assert py_unit.is_scaffold is True
        assert py_unit.substantive_verified is False
        assert md_unit.in_memory_content is not None
        assert py_unit.in_memory_content is not None
        assert "Specification trace [" not in md_unit.in_memory_content
        assert "Specification trace [" not in py_unit.in_memory_content
        assert len(md_unit.in_memory_content) < 512
        assert (
            "# ARTIFACT_STATUS: SCAFFOLD (not substantively verified executable)"
            in py_unit.in_memory_content
        )
        ast.parse(py_unit.in_memory_content)

        # Persisted ConceptNode mirrors scaffold metadata
        py_node = ws.graph.get_node("art::bp_q3_scaffold::u_py")
        assert py_node is not None
        assert py_node.properties["is_scaffold"] is True
        assert py_node.properties["substantive_verified"] is False

    def test_opt_in_padding_is_capped_by_max_target_chars(self) -> None:
        synth = DeterministicArtifactSynthesizer(enable_token_padding=True, max_target_chars=1024)
        unit = ArtifactUnitSpec(
            unit_id="u_cap",
            title="Capped",
            ordinal=0,
            artifact_format=ArtifactFormat.MARKDOWN,
            target_tokens_est=50_000,
            spec_text="Short spec.",
        )
        ctx = SynthesisContext(
            blueprint_id="bp_cap",
            tenant_id="t_q3",
            unit=unit,
            contract_slice="",
            upstream_exports={},
            seam_tail="",
            evidence_brief="",
        )
        out = synth.synthesize(ctx)
        assert "Specification trace [" in out
        # Capped at max_target_chars plus at most one final block line
        assert len(out) < 1400

    def test_custom_synthesizer_with_external_verifier_sets_substantive_verified(self) -> None:
        bp = ArtifactBlueprint(
            blueprint_id="bp_q3_verified",
            tenant_id="t_q3",
            doc_id="doc_q3_v",
            title="Substantively Verified Blueprint",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_real",
                    title="Adder",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                ),
            ),
        )
        # Without external verifier -> substantive_verified remains False
        res_no_verifier = OutputCompiler(synthesizer=_CustomSynthesizer()).compile_blueprint(bp)
        assert res_no_verifier.units["u_real"].status == UnitStatus.VERIFIED
        assert res_no_verifier.units["u_real"].is_scaffold is False
        assert res_no_verifier.units["u_real"].substantive_verified is False

        # Self-declared verifies_semantics=True hook without evidence MUST stay False (CU-R12)
        res_noop = OutputCompiler(
            synthesizer=_CustomSynthesizer(),
            verifiers=(_PassingExternalVerifier(),),
        ).compile_blueprint(bp)
        assert res_noop.units["u_real"].is_scaffold is False
        assert res_noop.units["u_real"].substantive_verified is False

        # Genuine two-domain host-evaluated IndependentExecutionVerifier -> substantive_verified is True
        from hbllm.hcir.planning.output_compiler import (
            IndependentExecutionVerifier,
            OracleTestCase,
        )

        res_verified = OutputCompiler(
            synthesizer=_CustomSynthesizer(),
            verifiers=(
                IndependentExecutionVerifier(
                    verifier_id="add_check",
                    cases=[
                        OracleTestCase(case_id="a1", entrypoint="add", args=(2, 3), expected=5),
                        OracleTestCase(case_id="a2", entrypoint="add", args=(-1, 4), expected=3),
                    ],
                ),
            ),
        ).compile_blueprint(bp)
        assert res_verified.units["u_real"].is_scaffold is False
        assert res_verified.units["u_real"].substantive_verified is True


class TestVisionHashEmbeddingGuard:
    """MM-027: fail-closed empty vector instead of silent SHA-256 pseudo-embedding."""

    @pytest.mark.asyncio
    async def test_default_returns_empty_unavailable_embedding(self) -> None:
        node = VisionNode(node_id="v_q3_default")
        node.pipeline = lambda _img: [{"generated_text": "blue square"}]
        msg = Message(
            type=MessageType.QUERY,
            source_node_id="client",
            topic="vision.process",
            tenant_id="t_q3",
            session_id="s1",
            payload={"image_data": _make_png_hex(), "principal_id": "p1"},
        )
        res = await node.handle_message(msg)
        assert res is not None
        assert res.type != MessageType.ERROR
        assert res.payload["embedding"] == []
        assert res.payload["embedding_kind"] == "unavailable"

    @pytest.mark.asyncio
    async def test_explicit_hash_fallback_is_labeled(self) -> None:
        node = VisionNode(node_id="v_q3_hash", allow_hash_embedding_fallback=True)
        node.pipeline = lambda _img: [{"generated_text": "blue square"}]
        msg = Message(
            type=MessageType.QUERY,
            source_node_id="client",
            topic="vision.process",
            tenant_id="t_q3",
            session_id="s2",
            payload={"image_data": _make_png_hex(), "principal_id": "p1"},
        )
        res = await node.handle_message(msg)
        assert res is not None
        assert res.type != MessageType.ERROR
        assert len(res.payload["embedding"]) == 768
        assert res.payload["embedding_kind"] == "hash_fallback"

    @pytest.mark.asyncio
    async def test_real_provider_embedding_is_labeled_semantic(self) -> None:
        class _FakeProvider:
            async def encode(self, _image_input: Any) -> Any:
                return SimpleNamespace(vector=[0.25, 0.5, 0.75, 1.0])

        node = VisionNode(node_id="v_q3_sem", provider=_FakeProvider())  # type: ignore[arg-type]
        node.pipeline = lambda _img: [{"generated_text": "blue square"}]
        msg = Message(
            type=MessageType.QUERY,
            source_node_id="client",
            topic="vision.process",
            tenant_id="t_q3",
            session_id="s3",
            payload={"image_data": _make_png_hex(), "principal_id": "p1"},
        )
        res = await node.handle_message(msg)
        assert res is not None
        assert res.type != MessageType.ERROR
        assert res.payload["embedding"] == [0.25, 0.5, 0.75, 1.0]
        assert res.payload["embedding_kind"] == "semantic"


class TestSensoryDeRendererBounds:
    """MM-018 / MM-046: enforce max_channels and max_samples_per_channel bounds."""

    def test_rejects_excessive_channels(self) -> None:
        pkt = SensoryPacket(
            signals_1d={f"ch_{i}": [1.0, 2.0, 3.0, 4.0] for i in range(5)},
        )
        with pytest.raises(ValueError, match="max_channels"):
            SensoryToSymbolicDeRenderer().de_render(
                pkt,
                tenant_id="t_q3",
                max_channels=4,
                use_native=False,
            )

    def test_rejects_excessive_1d_2d_3d_and_discrete_samples(self) -> None:
        renderer = SensoryToSymbolicDeRenderer()

        with pytest.raises(ValueError, match="max_samples_per_channel"):
            renderer.de_render(
                SensoryPacket(signals_1d={"s1": [0.0] * 17}),
                tenant_id="t_q3",
                max_samples_per_channel=16,
                use_native=False,
            )

        with pytest.raises(ValueError, match="max_samples_per_channel"):
            renderer.de_render(
                SensoryPacket(fields_2d={"f1": [[0.0] * 5 for _ in range(4)]}),
                tenant_id="t_q3",
                max_samples_per_channel=16,
                use_native=False,
            )

        with pytest.raises(ValueError, match="max_samples_per_channel"):
            renderer.de_render(
                SensoryPacket(point_clouds={"pc1": [(0.0, 0.0, 0.0)] * 17}),
                tenant_id="t_q3",
                max_samples_per_channel=16,
                use_native=False,
            )

        with pytest.raises(ValueError, match="max_samples_per_channel"):
            renderer.de_render(
                SensoryPacket(
                    discrete_events=[
                        DiscreteSensorReading(
                            channel_id="sw",
                            modality=ModalitySource.ENVIRONMENTAL_SENSOR,
                            state_value=i % 2,
                            timestamp_s=float(i),
                        )
                        for i in range(17)
                    ]
                ),
                tenant_id="t_q3",
                max_samples_per_channel=16,
                use_native=False,
            )

    def test_accepts_bounded_packet(self) -> None:
        pkt = SensoryPacket(signals_1d={"temp": [20.0 + float(i) * 0.1 for i in range(16)]})
        res = SensoryToSymbolicDeRenderer().de_render(
            pkt,
            tenant_id="t_q3",
            max_channels=4,
            max_samples_per_channel=16,
            use_native=False,
        )
        assert res.observation_node_id.startswith("sen_obs_")
        assert res.signal_primitives_count >= 1
