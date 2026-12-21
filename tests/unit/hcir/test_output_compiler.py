"""Phase P3 tests: ContractRegistry (all 8 contract kinds), DAG wave compilation,
local targeted repair, cross-unit claim consistency, checkpoint/resume, and 500k+ streaming."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from hbllm.hcir.graph import GoalNode, HCIREdgeType
from hbllm.hcir.planning import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    ContractKind,
    ContractRegistry,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    OutputContract,
    SynthesisContext,
    UnitStatus,
    compute_waves,
    serialize_files,
    stream_serialize,
)
from hbllm.hcir.stores import SQLiteSpanStore
from hbllm.hcir.workspace import HCIRWorkspaceState


class _FlakyUnitSynthesizer(DeterministicArtifactSynthesizer):
    """Injects a local defect ONLY on attempt 1 of `u_mid` to test targeted repair."""

    def synthesize(self, context: SynthesisContext) -> str:
        base = super().synthesize(context)
        if context.unit.unit_id == "u_mid" and context.attempt_number == 1:
            # Drop the exported symbol and introduce forbidden terminology alias!
            return (
                "# Module u_mid\n"
                "from __future__ import annotations\n"
                "LEGACY_TOKEN_NOTE = 'deprecated legacy_token usage'\n"
            )
        return base


class TestContractRegistryAndDAG:
    def test_cycle_and_missing_dependency_rejected(self) -> None:
        cyc = ArtifactBlueprint(
            blueprint_id="bp_cycle",
            tenant_id="t1",
            doc_id="doc_c",
            title="Cyclic",
            units=(
                ArtifactUnitSpec(unit_id="a", title="A", ordinal=0, dependencies=("b",)),
                ArtifactUnitSpec(unit_id="b", title="B", ordinal=1, dependencies=("a",)),
            ),
        )
        with pytest.raises(ValueError, match="Cycle"):
            compute_waves(cyc)

        missing = ArtifactBlueprint(
            blueprint_id="bp_missing",
            tenant_id="t1",
            doc_id="doc_m",
            title="Missing",
            units=(ArtifactUnitSpec(unit_id="a", title="A", ordinal=0, dependencies=("ghost",)),),
        )
        with pytest.raises(ValueError, match="unknown unit"):
            compute_waves(missing)

    def test_all_eight_contracts_and_targeted_local_repair(self) -> None:
        reg = ContractRegistry()
        tenant = "t_p3"
        reg.register_many(
            [
                OutputContract(
                    contract_id="c_fmt_py",
                    tenant_id=tenant,
                    kind=ContractKind.FORMAT,
                    target_unit_ids=("u_core", "u_mid", "u_api"),
                    spec={"format": "python"},
                ),
                OutputContract(
                    contract_id="c_sym_core",
                    tenant_id=tenant,
                    kind=ContractKind.SYMBOL,
                    target_unit_ids=("u_core",),
                    spec={"required_symbols": ["boot_kernel"]},
                ),
                OutputContract(
                    contract_id="c_type_core",
                    tenant_id=tenant,
                    kind=ContractKind.TYPE,
                    target_unit_ids=("u_core",),
                    spec={"required_types": ["KernelConfig"]},
                ),
                OutputContract(
                    contract_id="c_sym_mid",
                    tenant_id=tenant,
                    kind=ContractKind.SYMBOL,
                    target_unit_ids=("u_mid",),
                    spec={"required_symbols": ["verify_session"]},
                ),
                OutputContract(
                    contract_id="c_api",
                    tenant_id=tenant,
                    kind=ContractKind.API,
                    target_unit_ids=("u_api",),
                    spec={"endpoints": ["/v1/sessions/verify"]},
                ),
                OutputContract(
                    contract_id="c_term",
                    tenant_id=tenant,
                    kind=ContractKind.TERMINOLOGY,
                    target_unit_ids=(),
                    spec={"canonical": "session_token", "forbidden_aliases": ["legacy_token"]},
                ),
                OutputContract(
                    contract_id="c_dep_api",
                    tenant_id=tenant,
                    kind=ContractKind.DEPENDENCY,
                    target_unit_ids=("u_api",),
                    spec={"required_references": ["boot_kernel", "verify_session"]},
                ),
                OutputContract(
                    contract_id="c_inv_doc",
                    tenant_id=tenant,
                    kind=ContractKind.INVARIANT,
                    target_unit_ids=("u_doc",),
                    spec={"must_match": [r"# Summary"], "min_chars": 80},
                ),
                OutputContract(
                    contract_id="c_claim_quorum",
                    tenant_id=tenant,
                    kind=ContractKind.CLAIM,
                    target_unit_ids=("u_doc",),
                    spec={"subject": "quorum_guard", "predicate_group": "enabled", "polarity": 1},
                ),
            ]
        )

        bp = ArtifactBlueprint(
            blueprint_id="bp_repo",
            tenant_id=tenant,
            doc_id="repo_out",
            title="Multi-Module Verified Repo",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_core",
                    title="Core Kernel Module",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    exported_symbols=("boot_kernel",),
                    exported_types=("KernelConfig",),
                    file_path="src/core.py",
                ),
                ArtifactUnitSpec(
                    unit_id="u_mid",
                    title="Session Verifier",
                    ordinal=1,
                    artifact_format=ArtifactFormat.PYTHON,
                    dependencies=("u_core",),
                    exported_symbols=("verify_session",),
                    file_path="src/session.py",
                ),
                ArtifactUnitSpec(
                    unit_id="u_sib",
                    title="Independent Sibling Metrics",
                    ordinal=2,
                    artifact_format=ArtifactFormat.JSON,
                    file_path="metrics.json",
                ),
                ArtifactUnitSpec(
                    unit_id="u_api",
                    title="Gateway API Adapter",
                    ordinal=3,
                    artifact_format=ArtifactFormat.PYTHON,
                    dependencies=("u_core", "u_mid"),
                    exported_symbols=("serve_gateway",),
                    api_endpoints=("/v1/sessions/verify",),
                    file_path="src/api.py",
                ),
                ArtifactUnitSpec(
                    unit_id="u_doc",
                    title="Summary",
                    ordinal=4,
                    artifact_format=ArtifactFormat.MARKDOWN,
                    dependencies=("u_api",),
                    required_claims=("quorum_guard is enabled across all regions.",),
                    file_path="README.md",
                ),
            ),
        )

        ws = HCIRWorkspaceState()
        compiler = OutputCompiler(
            contract_registry=reg,
            synthesizer=_FlakyUnitSynthesizer(),
            max_workers=2,
            max_repairs_per_unit=2,
        )
        res = compiler.compile_blueprint(bp, workspace=ws)

        assert res.passed is True
        assert res.verified_count == 5
        assert res.failed_count == 0
        # Only u_mid failed attempt 1 and got repaired locally; clean units never regenerated!
        assert res.units["u_core"].attempt_count == 1
        assert res.units["u_sib"].attempt_count == 1
        assert res.units["u_api"].attempt_count == 1
        assert res.units["u_doc"].attempt_count == 1
        assert res.units["u_mid"].attempt_count == 2
        assert res.units["u_mid"].repair_count == 1
        assert res.total_repairs == 1

        # Verify every compiled Python file parses cleanly and multi-file export works.
        files = serialize_files(res)
        assert set(files.keys()) == {
            "src/core.py",
            "src/session.py",
            "metrics.json",
            "src/api.py",
            "README.md",
        }
        for path, body in files.items():
            if path.endswith(".py"):
                ast.parse(body)
        assert isinstance(json.loads(files["metrics.json"]), dict)
        assert "legacy_token" not in files["src/session.py"].lower()

        # Verify JSON streaming serializer produces valid JSON and HCIR GoalNode is marked achieved.
        json_stream = "".join(stream_serialize(res, serializer_format=ArtifactFormat.JSON))
        parsed_stream = json.loads(json_stream)
        assert len(parsed_stream["units"]) == 5
        gnode = ws.graph.get_node("goal_blueprint::bp_repo")
        assert isinstance(gnode, GoalNode) and gnode.resolved is True
        assert any(e.edge_type == HCIREdgeType.DEPENDS_ON for e in ws.graph.all_edges())

    def test_cross_unit_claim_contradiction_fails_unit(self) -> None:
        reg = ContractRegistry()
        bp = ArtifactBlueprint(
            blueprint_id="bp_conflict",
            tenant_id="t_conf",
            doc_id="doc_conf",
            title="Conflicting Claims",
            units=(
                ArtifactUnitSpec(
                    unit_id="u0",
                    title="Spec Early",
                    ordinal=0,
                    required_claims=("strict_isolation is enabled across tenants.",),
                ),
                ArtifactUnitSpec(
                    unit_id="u1",
                    title="Spec Late",
                    ordinal=1,
                    dependencies=("u0",),
                    required_claims=("strict_isolation is not enabled across tenants.",),
                ),
            ),
        )
        compiler = OutputCompiler(contract_registry=reg, max_repairs_per_unit=1)
        res = compiler.compile_blueprint(bp)
        assert res.passed is False
        assert res.units["u0"].status == UnitStatus.VERIFIED
        assert res.units["u1"].status == UnitStatus.FAILED
        assert any("contradiction" in v.reason.lower() for v in res.units["u1"].violations)


class TestCheckpointResumeAnd500kScale:
    def test_checkpoint_resume_and_out_of_core_520k_streaming_output(self, tmp_path: Path) -> None:
        """Compile a >500k-token artifact across 2 resume phases using out-of-core
        SQLiteSpanStore (`keep_in_memory=False`) and stream-serialize cleanly."""
        store = SQLiteSpanStore(tmp_path / "p3_500k_out.db")
        ws = HCIRWorkspaceState()
        reg = ContractRegistry()

        # 56 units x ~9,500 tokens each (~532,000 tokens total across 4 topological waves)
        specs: list[ArtifactUnitSpec] = []
        for i in range(56):
            deps = (f"ch_{i - 14:02d}",) if i >= 14 else ()
            specs.append(
                ArtifactUnitSpec(
                    unit_id=f"ch_{i:02d}",
                    title=f"Architecture Chapter {i:02d}",
                    ordinal=i,
                    artifact_format=ArtifactFormat.MARKDOWN,
                    dependencies=deps,
                    target_tokens_est=9500,
                    file_path=f"chapters/ch_{i:02d}.md",
                )
            )
            reg.register(
                OutputContract(
                    contract_id=f"fmt_{i:02d}",
                    tenant_id="t_500k",
                    kind=ContractKind.FORMAT,
                    target_unit_ids=(f"ch_{i:02d}",),
                    spec={"format": "markdown", "require_heading": True},
                )
            )

        bp = ArtifactBlueprint(
            blueprint_id="bp_500k",
            tenant_id="t_500k",
            doc_id="monograph_500k",
            title="Large-Scale Monograph 500k+",
            target_format=ArtifactFormat.MARKDOWN,
            units=tuple(specs),
        )
        compiler = OutputCompiler(
            contract_registry=reg,
            synthesizer=DeterministicArtifactSynthesizer(enable_token_padding=True),
            max_workers=4,
            max_repairs_per_unit=1,
        )

        # Phase A: Build wave 0 (first 14 chapters) cleanly and stop as checkpoint
        partial = compiler.compile_blueprint(
            bp,
            workspace=ws,
            span_store=store,
            stop_after_wave=1,
            keep_in_memory=False,
        )
        assert partial.verified_count == 14
        assert partial.passed is False
        assert all(u.in_memory_content is None for u in partial.units.values())

        # Phase B: Resume from checkpoint to finish all 56 chapters (> 500,000 tokens)
        final = compiler.compile_blueprint(
            bp,
            workspace=ws,
            span_store=store,
            resume_from=partial,
            keep_in_memory=False,
        )
        assert final.passed is True
        assert final.verified_count == 56
        assert final.resumed_count == 14
        assert final.total_tokens_est >= 500_000
        assert all(u.in_memory_content is None for u in final.units.values())

        # Stream-serialize chunk by chunk directly from SQLiteSpanStore without holding giant buffer
        streamed_chars = 0
        chunk_count = 0
        first_chunk = ""
        for chunk in stream_serialize(final, span_store=store):
            chunk_count += 1
            if chunk_count == 1:
                first_chunk = chunk
            streamed_chars += len(chunk)

        assert chunk_count >= 56
        assert streamed_chars >= 2_000_000
        assert first_chunk.startswith("# Architecture Chapter 00")
