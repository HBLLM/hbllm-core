"""Tests for Large-I/O Option-2 hardening:

1. Optional ``DenseVectorIndex`` plugin (``OpenAICompatibleDenseVectorIndex``) & ``LargeIOService`` hook.
2. Cross-unit ``ContradictionOperator`` gating, local repair & HCIR ``CONTRADICTS`` provenance in ``OutputCompiler``.
3. Concurrent wave compilation + Tier-2 sandboxed ``CompilerUnitVerifier`` checks.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import HCIREdgeType
from hbllm.hcir.planning.contract_registry import ContractKind
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    SynthesisContext,
    UnitStatus,
)
from hbllm.hcir.stores import SQLiteSpanStore
from hbllm.hcir.stores.hybrid_span_index import DenseVectorIndex
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.large_io_service import LargeIOService
from plugins.llm_scaffold import (
    OpenAICompatibleDenseVectorIndex,
    attach_dense_vector_index_from_env,
)


def _load_compiler_unit_verifier_cls() -> Any:
    path = (
        Path(__file__).resolve().parents[3]
        / "plugins"
        / "compiler-verification"
        / "compiler_verification.py"
    )
    spec = importlib.util.spec_from_file_location("compiler_verification_plugin_opt2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CompilerUnitVerifier


class TestDenseVectorIndexPlugin:
    def test_dense_vector_paraphrase_retrieval_caching_and_fail_open(self, tmp_path: Path) -> None:
        # Semantic embedding space where "myocardial/cardiovascular" aligns with "heart attack"
        # even with zero exact lexical token overlap.
        def _fake_embed(text: str) -> tuple[float, ...]:
            low = text.lower()
            if any(w in low for w in ("myocardial", "cardiovascular", "heart attack", "coronary")):
                return (1.0, 0.0, 0.0)
            if any(w in low for w in ("billing", "invoice", "ledger")):
                return (0.0, 1.0, 0.0)
            return (0.0, 0.0, 1.0)

        svc = LargeIOService(db_path=tmp_path / "dense_spans.db")
        try:
            svc.ingest_document(
                tenant_id="t_dense",
                doc_id="clinical_ops",
                content=(
                    "# Finance\nQuarterly invoice billing reconciliation schedule.\n\n"
                    "# Emergency Protocol\nImmediate cardiovascular myocardial emergency triage steps.\n"
                ),
                target_span_bytes=96,
                min_span_bytes=32,
                overlap_bytes=0,
            )

            encoder = attach_dense_vector_index_from_env(
                svc,
                embed_fn=_fake_embed,
                reindex_existing=True,
            )
            assert encoder is not None
            assert isinstance(encoder, DenseVectorIndex)
            assert encoder.embed_calls >= 1

            # Query with zero overlapping words against target span
            hits = svc.hybrid_index.query(
                tenant_id="t_dense",
                query_text="heart attack",
                top_k=2,
            )
            assert len(hits) >= 1
            assert hits[0].signals["dense"] > 0.9

            # Second identical query hits bounded LRU cache
            calls_before = encoder.embed_calls
            hits_again = svc.hybrid_index.query(
                tenant_id="t_dense",
                query_text="heart attack",
                top_k=2,
            )
            assert hits_again[0].span_id == hits[0].span_id
            assert encoder.embed_calls == calls_before
            assert encoder.cache_hits >= 1
        finally:
            svc.close()

        # Unreachable endpoint should fail-open cleanly when configured
        fail_open_enc = OpenAICompatibleDenseVectorIndex(
            base_url="http://127.0.0.1:1/v1",
            timeout_s=0.2,
            fail_open=True,
        )
        assert fail_open_enc.encode_query("any query") == ()


class TestContradictionOperatorAndSandboxedVerification:
    def test_cross_unit_contradiction_triggers_local_repair_and_commits_on_failure(
        self, tmp_path: Path
    ) -> None:
        compiler = OutputCompiler(
            max_workers=1,
            max_repairs_per_unit=2,
            enable_contradiction_check=True,
        )
        bp = ArtifactBlueprint(
            blueprint_id="bp_contra_repair",
            tenant_id="t_contra",
            doc_id="policy_doc",
            title="Policy Consistency",
            target_format=ArtifactFormat.MARKDOWN,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_policy",
                    title="Policy",
                    ordinal=0,
                    spec_text="Telemetry encryption is enabled.",
                ),
                ArtifactUnitSpec(
                    unit_id="u_summary",
                    title="Summary",
                    ordinal=1,
                    dependencies=("u_policy",),
                    spec_text="Telemetry encryption is not enabled.",
                ),
            ),
        )
        res = compiler.compile_blueprint(bp)
        assert res.passed is True
        assert res.units["u_policy"].attempt_count == 1
        assert res.units["u_summary"].attempt_count == 2
        assert res.units["u_summary"].repair_count == 1
        summary_text = res.get_unit_content("u_summary") or ""
        assert "Telemetry encryption is not enabled." not in summary_text
        assert "Reconciled with [u_policy]" in summary_text

        # Unrepaired contradiction should fail ONLY the contradicting unit & record CONTRADICTS edge
        class _StubbornContradictionSynth(DeterministicArtifactSynthesizer):
            def synthesize(self, context: SynthesisContext) -> str:
                if context.unit.unit_id == "u_policy":
                    return "# Policy\nTelemetry encryption is enabled.\n"
                return "# Summary\nTelemetry encryption is not enabled.\n"

        ws = HCIRWorkspaceState()
        strict_compiler = OutputCompiler(
            synthesizer=_StubbornContradictionSynth(),
            max_workers=1,
            max_repairs_per_unit=0,
            enable_contradiction_check=True,
        )
        failed_res = strict_compiler.compile_blueprint(bp, workspace=ws)
        assert failed_res.passed is False
        assert failed_res.units["u_policy"].status == UnitStatus.VERIFIED
        assert failed_res.units["u_summary"].status == UnitStatus.FAILED
        assert any(v.kind == ContractKind.CLAIM for v in failed_res.units["u_summary"].violations)
        assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())

    def test_concurrent_wave_sqlite_and_sandboxed_compiler_verifier(self, tmp_path: Path) -> None:
        verifier_cls = _load_compiler_unit_verifier_cls()

        class _FailCustomCheckFirstAttempt(DeterministicArtifactSynthesizer):
            def synthesize(self, context: SynthesisContext) -> str:
                body = super().synthesize(context)
                if context.unit.unit_id == "u_mod_a" and context.attempt_number == 1:
                    return body + "\nSHOULD_FAIL_SANDBOX = True\n"
                return body

        # Custom sandboxed check rejects any module containing SHOULD_FAIL_SANDBOX
        verifier = verifier_cls(
            enable_sandbox_checks=True,
            extra_commands={
                ArtifactFormat.PYTHON: (
                    sys.executable,
                    "-c",
                    (
                        "import pathlib, sys; "
                        "txt = pathlib.Path('{filepath}').read_text(); "
                        "sys.exit(2 if 'SHOULD_FAIL_SANDBOX' in txt else 0)"
                    ),
                )
            },
            timeout_seconds=10.0,
        )

        span_db = SQLiteSpanStore(tmp_path / "concurrent_wave.db")
        ws = HCIRWorkspaceState()
        compiler = OutputCompiler(
            synthesizer=_FailCustomCheckFirstAttempt(),
            verifiers=[verifier],
            max_workers=4,
            max_repairs_per_unit=2,
        )
        bp = ArtifactBlueprint(
            blueprint_id="bp_wave_sandbox",
            tenant_id="t_wave",
            doc_id="wave_repo",
            title="Concurrent Wave Repo",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_mod_a",
                    title="Module A",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    file_path="mod_a.py",
                    exported_symbols=("alpha_fn",),
                ),
                ArtifactUnitSpec(
                    unit_id="u_mod_b",
                    title="Module B",
                    ordinal=1,
                    artifact_format=ArtifactFormat.PYTHON,
                    file_path="mod_b.py",
                    exported_symbols=("beta_fn",),
                ),
                ArtifactUnitSpec(
                    unit_id="u_mod_c",
                    title="Module C",
                    ordinal=2,
                    artifact_format=ArtifactFormat.PYTHON,
                    file_path="mod_c.py",
                    exported_symbols=("gamma_fn",),
                ),
                ArtifactUnitSpec(
                    unit_id="u_main",
                    title="Main Integration",
                    ordinal=3,
                    dependencies=("u_mod_a", "u_mod_b", "u_mod_c"),
                    artifact_format=ArtifactFormat.PYTHON,
                    file_path="main.py",
                    exported_symbols=("run_app",),
                ),
            ),
        )
        try:
            res = compiler.compile_blueprint(
                bp,
                workspace=ws,
                span_store=span_db,
                keep_in_memory=False,
            )
            assert res.passed is True
            assert len(res.waves) == 2
            assert set(res.waves[0]) == {"u_mod_a", "u_mod_b", "u_mod_c"}
            assert res.waves[1] == ("u_main",)
            assert res.units["u_mod_a"].attempt_count == 2
            assert res.units["u_mod_a"].repair_count == 1
            assert verifier.sandbox_runs >= 4
            # Verify out-of-core reconstruction works cleanly after concurrent wave commits
            reconstructed = res.get_unit_content("u_main", span_store=span_db)
            assert reconstructed is not None
            assert "def run_app" in reconstructed
        finally:
            span_db.close()
