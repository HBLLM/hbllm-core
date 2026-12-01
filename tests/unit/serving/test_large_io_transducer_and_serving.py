"""Phase P4 tests: Bounded <=16k CognitionProvider transducer, serving LargeIOService,
CognitivePipeline auto-routing, and FastAPI /v1/large-io/* + /v1/chat routes."""

from __future__ import annotations

import json
import time
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.memory import HierarchicalCorpusIndex
from hbllm.hcir.planning import ArtifactBlueprint, ArtifactFormat, ArtifactUnitSpec, OutputCompiler
from hbllm.hcir.stores import InMemorySpanStore, ingest_text
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.bus import InProcessBus
from hbllm.runtime.providers.cognition import CognitionProvider, CognitionRequest
from hbllm.serving.api import _state, app
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.pipeline import CognitivePipeline, PipelineConfig
from plugins.llm_scaffold import (
    MAX_TRANSDUCER_CONTEXT_TOKENS,
    BoundedArtifactUnitSynthesizer,
    BoundedEvidenceRealizer,
    BoundedLLMTransducerProvider,
    BoundedNeuralClaimExtractor,
)


class TestBoundedTransducerPlugin:
    def test_enforces_hard_16k_ceiling_and_protocol(self) -> None:
        with pytest.raises(ValueError, match="16384"):
            BoundedLLMTransducerProvider(max_context_tokens=MAX_TRANSDUCER_CONTEXT_TOKENS + 1)

        captured_prompts: list[str] = []

        def _fake_transport(
            messages: list[dict[str, str]], max_tokens: int, temperature: float
        ) -> str:
            captured_prompts.append(messages[1]["content"])
            return "Synthesized grounded response citing span_0."

        provider = BoundedLLMTransducerProvider(
            max_context_tokens=4096,
            transport_fn=_fake_transport,
        )
        assert isinstance(provider, CognitionProvider)
        assert provider.capability.max_input_tokens == 4096

        # Even if caller stuffs 200k chars into request state, provider clamps prompt <= 4096 tokens
        huge_req = CognitionRequest(
            intent="realize_evidence",
            cognitive_state_summary={"raw_dump": "X" * 200_000},
            reasoning_budget_tokens=4096,
        )
        thought = provider.reason_sync(huge_req)
        assert thought.tokens_used > 0
        assert provider.last_prompt_tokens <= 4096
        assert len(captured_prompts[0]) <= 4096 * 4

    def test_neural_claim_extractor_and_bounded_synthesizer_with_fallback(self) -> None:
        def _extractor_transport(
            messages: list[dict[str, str]], max_tokens: int, temperature: float
        ) -> str:
            body = json.loads(messages[1]["content"])
            text = body["state"]["text"]
            if "never allow stale cache" in text:
                return json.dumps(
                    [
                        {
                            "subject": "stale_cache",
                            "predicate": "is",
                            "object_value": "forbidden",
                            "statement": "Stale cache serving is forbidden.",
                            "polarity": 1,
                        }
                    ]
                )
            if "permits stale cache" in text:
                return json.dumps(
                    [
                        {
                            "subject": "stale_cache",
                            "predicate": "is",
                            "object_value": "allowed",
                            "statement": "Gateway permits stale cache serving.",
                            "polarity": 1,
                        }
                    ]
                )
            return "[]"

        prov = BoundedLLMTransducerProvider(
            max_context_tokens=4096, transport_fn=_extractor_transport
        )
        extractor = BoundedNeuralClaimExtractor(prov, max_chunk_tokens=1024)

        store = InMemorySpanStore()
        ws = HCIRWorkspaceState()
        ingest_text(
            store,
            "# S1\nRouter policy says never allow stale cache in prod.\n\n"
            + ("filler neutral data.\n" * 35)
            + "\n# S2\nEdge override explicitly permits stale cache responses.\n",
            tenant_id="t_p4",
            doc_id="paraphrase_doc",
            target_span_bytes=260,
            min_span_bytes=120,
            overlap_bytes=0,
        )
        hier = HierarchicalCorpusIndex(use_native_graph=True)
        cmap = hier.build_from_span_store(
            store,
            tenant_id="t_p4",
            doc_id="paraphrase_doc",
            workspace=ws,
            candidate_extractor=extractor,
            use_discourse_propositions=False,
        )
        assert len(cmap.contradiction_pairs) >= 1

        # Test BoundedArtifactUnitSynthesizer fallback when endpoint raises RuntimeError
        broken_prov = BoundedLLMTransducerProvider(
            base_url="http://127.0.0.1:59999/v1",
            timeout_s=0.05,
        )
        synth = BoundedArtifactUnitSynthesizer(broken_prov)
        compiler = OutputCompiler(synthesizer=synth)
        bp = ArtifactBlueprint(
            blueprint_id="bp_fallback",
            tenant_id="t_p4",
            doc_id="fallback_doc",
            title="Fallback Test",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_mod",
                    title="Fallback Module",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    exported_symbols=("ping_health",),
                ),
            ),
        )
        res = compiler.compile_blueprint(bp)
        assert res.passed is True
        assert synth.fallback_count >= 1
        assert "def ping_health()" in (res.units["u_mod"].in_memory_content or "")


class TestServingLargeIOIntegration:
    @pytest.mark.asyncio
    async def test_cognitive_pipeline_auto_routes_oversized_input_no_llm_and_bounded_llm(
        self,
    ) -> None:
        bus = InProcessBus()
        cfg = PipelineConfig(auto_route_large_io=True, large_io_threshold_chars=8_000)

        # Oversized ~45k char prompt (> 11k tokens) with embedded needle
        big_text = (
            ("Background telemetry log block nominal.\n" * 650)
            + "\nTARGET_NEEDLE_P4: epoch_quorum_root = 0xCAFEBABE99\n"
            + ("More routine system telemetry block nominal.\n" * 350)
            + "\nQuestion: Find TARGET_NEEDLE_P4 epoch_quorum_root."
        )
        assert len(big_text) > 35_000

        # Mode A: deterministic no_llm (0 LLM tokens)
        svc_det = LargeIOService(auto_threshold_chars=8_000)
        pipe_det = CognitivePipeline(bus=bus, config=cfg, large_io_service=svc_det)
        res_det = await pipe_det.process(big_text, tenant_id="t_pipe", session_id="s1")
        assert res_det.source_node == "hcir-large-io"
        assert res_det.stages_completed == [
            "large_io_ingest",
            "large_io_hierarchy",
            "large_io_navigate",
        ]
        assert res_det.metadata["llm_tokens_used"] == 0
        assert "0xCAFEBABE99" in res_det.text

        # Mode B: bounded_llm transducer attached (bounded tokens << full 11k+ doc tokens)
        def _realize_fn(messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
            payload = json.loads(messages[1]["content"])
            brief = payload["state"]["brief"]
            assert "0xCAFEBABE99" in brief
            assert len(messages[1]["content"]) < 20_000
            return "Verified answer: TARGET_NEEDLE_P4 epoch_quorum_root is 0xCAFEBABE99."

        prov = BoundedLLMTransducerProvider(max_context_tokens=4096, transport_fn=_realize_fn)
        svc_llm = LargeIOService(cognition_provider=prov, auto_threshold_chars=8_000)
        pipe_llm = CognitivePipeline(bus=bus, config=cfg, large_io_service=svc_llm)
        res_llm = await pipe_llm.process(big_text, tenant_id="t_pipe", session_id="s1")
        assert res_llm.source_node == "hcir-large-io"
        assert res_llm.metadata["llm_tokens_used"] > 0
        assert res_llm.metadata["llm_tokens_used"] <= 4096
        assert "0xCAFEBABE99" in res_llm.text

        # BoundedEvidenceRealizer parity check
        bundle = (
            await svc_det.query_document(
                tenant_id="t_pipe", doc_id=res_det.metadata["doc_id"], query="TARGET_NEEDLE_P4"
            )
        )["bundle"]
        r_no_llm = BoundedEvidenceRealizer(None).realize(bundle)
        r_llm = BoundedEvidenceRealizer(prov).realize(bundle)
        assert r_no_llm.tokens_used == 0
        assert r_llm.tokens_used > 0

    def test_fastapi_large_io_endpoints_and_chat_autoroute(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = "test_large_io_jwt_secret_32_characters!"
        monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
        monkeypatch.setenv("HBLLM_ENV", "production")
        monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

        token_a = jwt.encode(
            {"tenant_id": "tenant_lio_a", "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        token_b = jwt.encode(
            {"tenant_id": "tenant_lio_b", "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        prev_svc = _state.get("large_io_service")
        _state["large_io_service"] = LargeIOService(auto_threshold_chars=4_096)

        try:
            client = TestClient(app)
            corpus = (
                "# Spec A\nENDPOINT /api/v1/alpha\n"
                + ("Telemetry steady.\n" * 200)
                + "# Spec B\nENDPOINT /api/v1/beta\n"
            )

            # 1. /v1/large-io/ingest
            r_ing = client.post(
                "/v1/large-io/ingest",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"doc_id": "spec_doc_1", "content": corpus},
            )
            assert r_ing.status_code == 200
            assert r_ing.json()["tenant_id"] == "tenant_lio_a"
            assert r_ing.json()["span_count"] >= 1

            # 2. /v1/large-io/query (global enumeration)
            r_qry = client.post(
                "/v1/large-io/query",
                headers={"Authorization": f"Bearer {token_a}"},
                json={
                    "doc_id": "spec_doc_1",
                    "mode": "global_enumeration",
                    "enum_pattern": r"ENDPOINT\s+(?P<path>/api/\S+)",
                },
            )
            assert r_qry.status_code == 200
            assert r_qry.json()["enumerated_count"] == 2
            assert r_qry.json()["llm_tokens_used"] == 0

            # Tenant isolation: tenant B gets 0 matches on tenant A's doc_id
            r_qry_b = client.post(
                "/v1/large-io/query",
                headers={"Authorization": f"Bearer {token_b}"},
                json={
                    "doc_id": "spec_doc_1",
                    "mode": "global_enumeration",
                    "enum_pattern": r"ENDPOINT\s+(?P<path>/api/\S+)",
                },
            )
            assert r_qry_b.status_code == 200
            assert r_qry_b.json()["enumerated_count"] == 0

            # 3. /v1/large-io/compile
            r_cmp = client.post(
                "/v1/large-io/compile",
                headers={"Authorization": f"Bearer {token_a}"},
                json={
                    "blueprint_id": "bp_api_test",
                    "doc_id": "compiled_api_test",
                    "target_format": "python",
                    "units": [
                        {
                            "unit_id": "u_auth",
                            "title": "Auth Helper",
                            "exported_symbols": ["verify_jwt_claims"],
                            "file_path": "auth_helper.py",
                        }
                    ],
                    "contracts": [
                        {
                            "contract_id": "sym_auth",
                            "kind": "symbol",
                            "target_unit_ids": ["u_auth"],
                            "spec": {"required_symbols": ["verify_jwt_claims"]},
                        }
                    ],
                },
            )
            assert r_cmp.status_code == 200
            data_cmp: dict[str, Any] = r_cmp.json()
            assert data_cmp["passed"] is True
            assert "def verify_jwt_claims()" in data_cmp["files"]["auth_helper.py"]

            # 4. /v1/chat automatically routes >4k threshold payloads through LargeIOService
            big_chat = (
                ("Filler line context window bypass.\n" * 200)
                + "SPECIAL_TOKEN_CHAT_777 active.\n"
                + "Question: Locate SPECIAL_TOKEN_CHAT_777."
            )
            r_chat = client.post(
                "/v1/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"text": big_chat},
            )
            assert r_chat.status_code == 200
            chat_json = r_chat.json()
            assert chat_json["source_node"] == "hcir-large-io"
            assert "SPECIAL_TOKEN_CHAT_777" in chat_json["response_text"]
        finally:
            _state["large_io_service"] = prev_svc
