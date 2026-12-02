"""Tests for Workstreams 1 & 2:
- Out-of-core math corpus -> zero-hardcoded induction, theorem proving, and report compilation.
- Persistent SQLiteSpanStore restart rehydration via LargeIOService.from_env().
- Transducer env attachment, CompilerUnitVerifier targeted repair, and /v1/large-io/discover-math.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.graph import BeliefNode, HCIREdgeType, LearnedRuleNode, SkillNode
from hbllm.hcir.planning import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    OutputCompiler,
)
from hbllm.hcir.reasoning.mathematical_corpus_bridge import MathematicalCorpusEngine
from hbllm.hcir.stores import SQLiteSpanStore, ingest_text
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.api import _state, app
from hbllm.serving.large_io_service import LargeIOService
from plugins.llm_scaffold import attach_bounded_transducer_from_env


def _load_compiler_unit_verifier() -> Any:
    path = (
        Path(__file__).resolve().parents[3]
        / "plugins"
        / "compiler-verification"
        / "compiler_verification.py"
    )
    spec = importlib.util.spec_from_file_location("compiler_verification_plugin", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CompilerUnitVerifier()


class TestMathCorpusTheoryBridge:
    def test_large_corpus_synthesizes_custom_ops_proves_and_falsifies(self, tmp_path: Path) -> None:
        store = SQLiteSpanStore(tmp_path / "math_corpus.db")
        ws = HCIRWorkspaceState()
        filler = "Background prose section: invariant analysis telemetry nominal.\n" * 60

        corpus = (
            "# Chapter 1: Empirical Operator Tables\n"
            "MATH_EXAMPLE: glorp(0, 0) = 0\n"
            "MATH_EXAMPLE: glorp(0, 1) = 1\n"
            "MATH_EXAMPLE: glorp(0, 3) = 3\n"
            "MATH_EXAMPLE: glorp(1, 0) = 1\n"
            "MATH_EXAMPLE: glorp(1, 2) = 3\n"
            "MATH_EXAMPLE: glorp(2, 0) = 2\n"
            "MATH_EXAMPLE: glorp(2, 2) = 4\n"
            "MATH_EXAMPLE: frob(0, 2) = 0\n"
            "MATH_EXAMPLE: frob(1, 0) = 0\n"
            "MATH_EXAMPLE: frob(1, 3) = 3\n"
            "MATH_EXAMPLE: frob(2, 2) = 4\n"
            "MATH_EXAMPLE: frob(2, 3) = 6\n\n"
            + (filler * 12)
            + "\n# Chapter 15: Proposed Identities\n"
            "MATH_CONJECTURE: glorp(x, y) = glorp(y, x)\n"
            "MATH_CONJECTURE: frob(x, zero) = x\n"
        )
        ingest_text(
            store,
            corpus,
            tenant_id="t_math",
            doc_id="proof_notes",
            target_span_bytes=3072,
            min_span_bytes=1024,
            overlap_bytes=0,
            workspace=ws,
        )

        bridge = MathematicalCorpusEngine()
        res = bridge.discover_from_corpus(
            store,
            tenant_id="t_math",
            doc_id="proof_notes",
            workspace=ws,
            discover_theories=True,
            max_proofs=10,
            max_vars=2,
            compile_report=True,
            report_span_store=store,
        )

        assert res.examples_scanned == 12
        assert res.conjectures_scanned == 2
        assert "glorp" in res.synthesized_operators
        assert "frob" in res.synthesized_operators

        # Check proved & falsified conjectures + newly discovered theorems
        proved_claims = {t["claim"] for t in res.proved_theorems}
        assert any("glorp(?x, ?y) = glorp(?y, ?x)" in c for c in proved_claims)
        assert len(res.falsified_conjectures) >= 1
        assert any("frob(?x, 0)" in f["claim"] for f in res.falsified_conjectures)

        # Workspace committed tenant-scoped SkillNodes, LearnedRuleNodes, BeliefNodes + DERIVED_FROM
        skills = [n for n in ws.graph.all_nodes() if isinstance(n, SkillNode)]
        rules = [n for n in ws.graph.all_nodes() if isinstance(n, LearnedRuleNode)]
        beliefs = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, BeliefNode) and n.belief_type == "theorem"
        ]
        assert {s.skill_name for s in skills} >= {"math.glorp", "math.frob"}
        assert all(s.scope.tenant_id == "t_math" for s in skills)
        assert all(bool(s.bytecode_stream) for s in skills)
        assert len(rules) >= 4
        assert len(beliefs) >= 1
        assert any(e.edge_type == HCIREdgeType.DERIVED_FROM for e in ws.graph.all_edges())

        # Verified compilation of mathematical derivation report
        assert res.report_result is not None
        assert res.report_result.passed is True
        rep_text = res.report_result.get_unit_content("u_theorems", span_store=store) or ""
        assert "glorp" in rep_text
        assert "Refuted Conjectures" in rep_text


class TestPersistentBootAndVerifiers:
    @pytest.mark.asyncio
    async def test_sqlite_persistence_rehydrates_after_restart(self, tmp_path: Path) -> None:
        svc1 = LargeIOService.from_env(data_dir=tmp_path, auto_threshold_chars=4096)
        svc1.ingest_document(
            tenant_id="t_persist",
            doc_id="surviving_spec",
            content="# Boot Spec\nNEEDLE_PERSIST_918273: checkpoint recovery invariant.\n",
        )
        svc1.close()

        # Simulate brand-new process boot pointing at the same data directory
        svc2 = LargeIOService.from_env(data_dir=tmp_path, auto_threshold_chars=4096)
        try:
            assert svc2.rehydrated_documents == 1
            res = await svc2.query_document(
                tenant_id="t_persist",
                doc_id="surviving_spec",
                query="NEEDLE_PERSIST_918273",
            )
            assert "NEEDLE_PERSIST_918273" in res["answer"]

            # Env transducer attachment attaches cleanly and obeys <= 16k budget
            prov = attach_bounded_transducer_from_env(
                svc2,
                transport_fn=lambda msgs, _mt, _temp: f"Transduced: {msgs[1]['content'][:120]}",
            )
            assert prov is not None
            res2 = await svc2.query_document(
                tenant_id="t_persist",
                doc_id="surviving_spec",
                query="NEEDLE_PERSIST_918273",
                use_transducer=True,
            )
            assert res2["llm_tokens_used"] > 0
            assert "Transduced:" in res2["answer"]
        finally:
            svc2.close()

    def test_compiler_unit_verifier_catches_syntax_and_repairs_locally(self) -> None:
        from hbllm.hcir.planning import DeterministicArtifactSynthesizer, SynthesisContext

        class _BadPythonFirstAttempt(DeterministicArtifactSynthesizer):
            def synthesize(self, context: SynthesisContext) -> str:
                if context.attempt_number == 1:
                    return "def broken(:\n    pass\n"
                return super().synthesize(context)

        verifier = _load_compiler_unit_verifier()
        compiler = OutputCompiler(
            synthesizer=_BadPythonFirstAttempt(),
            verifiers=[verifier],
            max_repairs_per_unit=2,
        )
        bp = ArtifactBlueprint(
            blueprint_id="bp_comp_ver",
            tenant_id="t_cv",
            doc_id="cv_doc",
            title="Compiler Verifier Test",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_py",
                    title="Validated Module",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    exported_symbols=("run_check",),
                ),
            ),
        )
        res = compiler.compile_blueprint(bp)
        assert res.passed is True
        assert res.units["u_py"].attempt_count == 2
        assert res.total_repairs == 1

    def test_fastapi_discover_math_endpoint(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        secret = "test_discover_math_secret_32_characters!"
        monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
        monkeypatch.setenv("HBLLM_ENV", "production")
        monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
        token = jwt.encode(
            {"tenant_id": "t_api_math", "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        prev = _state.get("large_io_service")
        _state["large_io_service"] = LargeIOService(db_path=tmp_path / "api_math.db")
        try:
            client = TestClient(app)
            r_in = client.post(
                "/v1/large-io/ingest",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "doc_id": "math_api_doc",
                    "content": (
                        "MATH_EXAMPLE: zeta_add(0, 0) = 0\n"
                        "MATH_EXAMPLE: zeta_add(0, 2) = 2\n"
                        "MATH_EXAMPLE: zeta_add(1, 0) = 1\n"
                        "MATH_EXAMPLE: zeta_add(1, 2) = 3\n"
                        "MATH_EXAMPLE: zeta_add(2, 1) = 3\n"
                        "MATH_CONJECTURE: zeta_add(x, y) = zeta_add(y, x)\n"
                    ),
                },
            )
            assert r_in.status_code == 200

            r_dm = client.post(
                "/v1/large-io/discover-math",
                headers={"Authorization": f"Bearer {token}"},
                json={"doc_id": "math_api_doc", "compile_report": True, "max_vars": 2},
            )
            assert r_dm.status_code == 200
            payload = r_dm.json()
            assert "zeta_add" in payload["synthesized_operators"]
            assert any(
                "zeta_add(?x, ?y) = zeta_add(?y, ?x)" in t["claim"]
                for t in payload["proved_theorems"]
            )
            assert payload["report_passed"] is True
        finally:
            _state["large_io_service"].close()
            _state["large_io_service"] = prev
