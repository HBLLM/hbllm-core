"""Tests for language- & domain-independent ProcessWorkflow codegen, execution & repair."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from hbllm.hcir.graph import ConceptNode, ConstraintNode, HCIREdge, HCIREdgeType
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.planning import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    LanguageEmissionProfile,
    OutputCompiler,
    ProcessStep,
    ProcessToCodeCompiler,
    ProcessUnitSynthesizer,
    ProcessWorkflow,
    SandboxedProcessVerifier,
    StepKind,
    register_emission_profile,
    resolve_emission_profile,
)
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _python_emission_profile() -> LanguageEmissionProfile:
    return LanguageEmissionProfile(
        profile_id="python_std",
        language_name="Python",
        file_extension=".py",
        indent="    ",
        comment_prefix="# ",
        templates={
            "module_header": "from __future__ import annotations",
            "fn_start": "def {{name}}({{params}}):",
            "fn_end": "",
            "assign": "{{indent}}{{target}} = {{expr}}",
            "invoke": "{{indent}}{{op}}({{args}})",
            "invoke_assign": "{{indent}}{{target}} = {{op}}({{args}})",
            "assert_invariant": "{{indent}}assert {{invariant}}, 'Invariant failed: {{invariant}}'",
            "branch_start": "{{indent}}if {{condition}}:",
            "branch_else": "{{indent}}else:",
            "branch_end": "",
            "loop_start": "{{indent}}for {{item_var}} in {{collection}}:",
            "loop_end": "",
            "return": "{{indent}}return {{expr}}",
            "test_harness": ("from {{entry_stem}} import {{name}}\n{{cases}}\nprint('PASS')\n"),
            "test_case_call": "assert {{name}}({{call_args}}) == {{expected}}",
        },
        runtime_command=(sys.executable, "{{entry_file}}"),
        test_command=(sys.executable, "{{test_file}}"),
    )


def _awk_emission_profile() -> LanguageEmissionProfile:
    awk_bin = shutil.which("awk") or "/usr/bin/awk"
    return LanguageEmissionProfile(
        profile_id="posix_awk",
        language_name="AWK",
        file_extension=".awk",
        indent="  ",
        comment_prefix="# ",
        templates={
            "module_header": "",
            "fn_start": "function {{name}}({{params}}) {",
            "fn_end": "}",
            "assign": "{{indent}}{{target}} = {{expr}};",
            "invoke": "{{indent}}{{op}}({{args}});",
            "invoke_assign": "{{indent}}{{target}} = {{op}}({{args}});",
            "assert_invariant": (
                '{{indent}}if (!({{invariant}})) { print "INVARIANT_FAIL" > "/dev/stderr"; exit 1; }'
            ),
            "branch_start": "{{indent}}if ({{condition}}) {",
            "branch_else": "{{indent}}} else {",
            "branch_end": "{{indent}}}",
            "return": "{{indent}}return {{expr}};",
            "module_footer": "BEGIN { out = {{name}}(10, 2); if (out != 15) exit 2; print out; }",
        },
        runtime_command=(awk_bin, "-f", "{{entry_file}}"),
    )


def test_same_process_workflow_emits_and_runs_across_distinct_languages(tmp_path: Path) -> None:
    """One language- & domain-agnostic ProcessWorkflow emits both Python and AWK and runs cleanly."""
    wf = ProcessWorkflow.from_procedural_steps(
        "compute_adjusted_total",
        (
            "ensure base_value >= 0",
            "if adjustment > 0 then set factor = adjustment + 3 else set factor = 1",
            "set total = base_value + factor",
            "return total",
        ),
        inputs=(("base_value", "number"), ("adjustment", "number")),
    )
    wf = ProcessWorkflow(
        **{
            **wf.to_dict(),
            "workflow_id": wf.workflow_id,
            "name": wf.name,
            "inputs": wf.inputs,
            "steps": wf.steps,
            "invariants": wf.invariants,
            "test_cases": (
                {"inputs": {"base_value": 10, "adjustment": 2}, "expected": 15},
                {"inputs": {"base_value": 10, "adjustment": 0}, "expected": 11},
            ),
        }
    )

    # Roundtrip ProcessWorkflow <-> homoiconic SkillNode bytecode stream
    skill = wf.to_skill_node()
    lowered = ProcessWorkflow.from_skill_node(skill)
    assert len(lowered.steps) == len(wf.steps)
    assert lowered.steps[0].kind == StepKind.ASSERT_INVARIANT

    # Store both profiles in HCIR TieredWorkspace as ConceptNodes
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="codegen_test", memory_dir=None, enable_grounding=False)
    )
    try:
        p_id = register_emission_profile(sys_obj.workspace, _python_emission_profile())
        a_id = register_emission_profile(sys_obj.workspace, _awk_emission_profile())
        assert p_id != a_id

        py_prof = resolve_emission_profile(sys_obj.workspace, "python_std")
        awk_prof = resolve_emission_profile(sys_obj.workspace, "posix_awk")
        assert py_prof is not None and awk_prof is not None

        compiler = ProcessToCodeCompiler()
        py_art = compiler.emit(wf, py_prof, include_tests=True)
        awk_art = compiler.emit(wf, awk_prof, include_tests=False)
        assert "def compute_adjusted_total(base_value, adjustment):" in py_art.source_code
        assert "assert compute_adjusted_total(10, 2) == 15" in py_art.test_code
        assert "function compute_adjusted_total(base_value, adjustment) {" in awk_art.source_code

        # Verify both artifacts execute cleanly in Tier-2 sandbox via OutputCompiler verifier
        verifier = SandboxedProcessVerifier()
        py_unit = ArtifactUnitSpec(
            unit_id="py_mod",
            title="Python workflow",
            ordinal=0,
            artifact_format=ArtifactFormat.PYTHON,
            file_path=py_art.entry_filename,
            metadata={"emission_profile": py_prof, "workflow": wf},
        )
        awk_unit = ArtifactUnitSpec(
            unit_id="awk_mod",
            title="AWK workflow",
            ordinal=1,
            artifact_format=ArtifactFormat.TEXT,
            file_path=awk_art.entry_filename,
            metadata={"emission_profile": awk_prof, "workflow": wf},
        )
        from hbllm.hcir.planning.output_compiler import SynthesisContext

        py_ctx = SynthesisContext(
            blueprint_id="bp1",
            tenant_id="default",
            unit=py_unit,
            contract_slice="",
            upstream_exports={},
            seam_tail="",
            evidence_brief="",
        )
        assert list(verifier.verify(py_unit, py_art.source_code, py_ctx)) == []
        awk_ctx = SynthesisContext(
            blueprint_id="bp1",
            tenant_id="default",
            unit=awk_unit,
            contract_slice="",
            upstream_exports={},
            seam_tail="",
            evidence_brief="",
        )
        assert list(verifier.verify(awk_unit, awk_art.source_code, awk_ctx)) == []
    finally:
        sys_obj.close()


def test_hcir_causal_graph_lowering_and_closed_loop_output_compiler_repair() -> None:
    """Topological HCIR graph lowers to runnable code; failing verifier triggers targeted repair."""
    ws = HCIRWorkspaceState()
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="graph_codegen", memory_dir=None, enable_grounding=False)
    )
    try:
        c_in = ConstraintNode(
            id="con_nonneg",
            name="non_negative_input",
            expression="x >= 0",
            target="step_comp",
            scope=Scope(tenant_id="t_cg"),
        )
        step_node = ConceptNode(
            id="step_comp",
            label="scale_value",
            properties={"step_kind": "assign", "target": "res", "op": "x * 2 + 1"},
            scope=Scope(tenant_id="t_cg"),
        )
        edge = HCIREdge(
            id="e_req_1",
            edge_type=HCIREdgeType.REQUIRES,
            sources=[step_node.id],
            targets=[c_in.id],
            weight=1.0,
        )
        for nid, nd in ((c_in.id, c_in.model_dump()), (step_node.id, step_node.model_dump())):
            sys_obj.workspace.commit_operations(
                [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=nid, node_data=nd)],
                tenant_id="t_cg",
            )
        sys_obj.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_EDGE, edge_id=edge.id, edge_data=edge.model_dump()
                )
            ],
            tenant_id="t_cg",
        )

        wf_from_graph = ProcessWorkflow.from_hcir_graph(
            sys_obj.workspace.graph, [step_node.id], name="graph_scale", tenant_id="t_cg"
        )
        assert [s.kind for s in wf_from_graph.steps[:2]] == [
            StepKind.ASSERT_INVARIANT,
            StepKind.ASSIGN,
        ]

        # Test OutputCompiler closed-loop execution + targeted repair
        bad_wf = ProcessWorkflow(
            workflow_id="wf_repair",
            name="double_plus_one",
            tenant_id="t_cg",
            inputs=(("x", "number"),),
            steps=(
                ProcessStep(step_id="s0", kind=StepKind.RETURN, op="x * 2"),  # Intentional bug!
            ),
            test_cases=({"inputs": {"x": 4}, "expected": 9},),
        )
        fixed_wf = ProcessWorkflow(
            workflow_id="wf_repair",
            name="double_plus_one",
            tenant_id="t_cg",
            inputs=(("x", "number"),),
            steps=(
                ProcessStep(step_id="s0", kind=StepKind.ASSERT_INVARIANT, invariant="x >= 0"),
                ProcessStep(step_id="s1", kind=StepKind.RETURN, op="x * 2 + 1"),
            ),
            test_cases=({"inputs": {"x": 4}, "expected": 9},),
        )
        prof = _python_emission_profile()
        compiler = OutputCompiler(
            synthesizer=ProcessUnitSynthesizer(default_profile=prof),
            verifiers=(SandboxedProcessVerifier(default_profile=prof),),
            max_repairs_per_unit=2,
            enable_contradiction_check=False,
        )
        bp = ArtifactBlueprint(
            blueprint_id="bp_repair",
            tenant_id="t_cg",
            doc_id="doc_repair",
            title="Repair Workflow",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u1",
                    title="double_plus_one",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    exported_symbols=("double_plus_one",),
                    file_path="double_plus_one.py",
                    metadata={"workflow": bad_wf, "repair_workflow": fixed_wf.to_dict()},
                ),
            ),
        )
        compiled = compiler.compile_blueprint(bp)
        assert compiled.passed is True
        assert compiled.total_repairs == 1
        assert "return x * 2 + 1" in (compiled.get_unit_content("u1") or "")
    finally:
        ws.close() if hasattr(ws, "close") else None
        sys_obj.close()


@pytest.mark.asyncio
async def test_sandboxed_workspace_write_and_exec_governance(tmp_path: Path) -> None:
    """``tool.sandboxed.write_file`` and ``tool.sandboxed.exec_process`` enforce path/shell jails."""
    assert SyscallAllowlist().classify("tool.sandboxed.write_file") == "allowed"
    assert SyscallAllowlist().classify("tool.sandboxed.exec_process") == "allowed"

    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(
        ws,
        enable_sandboxed_workspace_tools=True,
        workspace_sandbox_root=tmp_path,
    )
    resolver = services.capability_resolver

    writer = await resolver.resolve("tool.sandboxed.write_file")
    runner = await resolver.resolve("tool.sandboxed.exec_process")
    assert writer is not None and runner is not None

    # Path escape & .git protection rejected
    esc = await writer.execute({"path": "../escape.py", "content": "x=1", "root_dir": "/tmp"})
    assert esc["ok"] is False
    git_wr = await writer.execute({"path": ".git/config", "content": "bad"})
    assert git_wr["ok"] is False

    # Valid sandbox write records HCIR artifact provenance
    ok_wr = await writer.execute(
        {"path": "sub/script.py", "content": "print(6 * 7)\n", "tenant_id": "t_sec"}
    )
    assert ok_wr["ok"] is True
    assert (tmp_path / "sub/script.py").is_file()

    # Interactive shells rejected
    sh_res = await runner.execute({"argv": ["sh", "-c", "echo bad"]})
    assert sh_res["ok"] is False

    # Direct language-agnostic runtime argv runs inside Tier-2 sandbox
    exec_res = await runner.execute({"argv": [sys.executable, "sub/script.py"]})
    assert exec_res["ok"] is True
    assert exec_res["stdout"].strip() == "42"
    assert exec_res["sandboxed"] is True
