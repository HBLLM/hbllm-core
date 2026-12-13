"""Layer-0 cardinality-propagation ALU tests (`math.cardinality_propagate`)."""

from __future__ import annotations

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.math_capabilities import (
    MathCapabilityExecutor,
    compute_cardinality_propagation,
)
from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
from hbllm.hcir.kernel.capability_resolver import (
    CapabilityImplementation,
    CapabilityResolver,
)
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.workspace import HCIRWorkspaceState


class TestComputeCardinalityPropagation:
    def test_minesweeper_style_deduction(self) -> None:
        """Cells {a,b,c} with count=1 and {b} safe -> ...; count full marks hazards."""
        # Classic: exactly 1 hazard in {a,b}, and exactly 1 in {a,b,c} -> c is safe.
        result = compute_cardinality_propagation(
            [
                {"cells": ["a", "b"], "count": 1},
                {"cells": ["a", "b", "c"], "count": 1},
            ]
        )
        assert result["consistent"] is True
        assert "c" in result["safe"]
        # Ambiguous a/b stay undetermined
        assert "a" not in result["safe"] and "a" not in result["hazard"]

    def test_full_count_marks_hazards(self) -> None:
        result = compute_cardinality_propagation(
            [{"cells": ["x", "y"], "count": 2}],
        )
        assert set(result["hazard"]) == {"x", "y"}
        assert result["consistent"] is True

    def test_subset_rule_derives_new_constraint(self) -> None:
        """A ⊂ B derives (B−A, countB−countA): {a} hazard-free narrows {a,b,c}=1."""
        result = compute_cardinality_propagation(
            [
                {"cells": ["a"], "count": 0},
                {"cells": ["a", "b", "c"], "count": 2},
            ]
        )
        assert result["consistent"] is True
        assert "a" in result["safe"]
        # Derived {b,c}=2 -> both hazards
        assert set(result["hazard"]) == {"b", "c"}

    def test_inconsistent_input_flagged(self) -> None:
        result = compute_cardinality_propagation(
            [{"cells": ["a", "b"], "count": 5}],
        )
        assert result["consistent"] is False

    def test_conflicting_derivation_flagged(self) -> None:
        result = compute_cardinality_propagation(
            [{"cells": ["a"], "count": 1}],
            known_safe=["a"],
        )
        assert result["consistent"] is False

    def test_string_and_mixed_ids_domain_blind(self) -> None:
        """Opaque ids work: strings, ints, tuple/list coords, mixed sorts by repr."""
        result = compute_cardinality_propagation(
            [{"cells": [[1, 2], "zone-x", 7], "count": 3}],
        )
        assert result["consistent"] is True
        assert set(result["hazard"]) == {(1, 2), "zone-x", 7}


@pytest.mark.asyncio
class TestCardinalityPropagateViaInterpreter:
    async def test_execute_capability_under_strict_allowlist(self) -> None:
        """`EXECUTE math.cardinality_propagate` resolves through the strict syscall allowlist."""
        ws = HCIRWorkspaceState()
        tx_mgr = TransactionManager(ws)
        resolver = CapabilityResolver()
        resolver.register(
            CapabilityImplementation(
                capability_name="math.cardinality_propagate",
                implementation_id="math_cardinality_propagate_exec",
                executor=MathCapabilityExecutor(default_capability="math.cardinality_propagate"),
                description="Stateless Layer-0 cardinality propagation ALU",
                tags=["safe", "internal"],
            )
        )
        services = KernelServices(
            workspace=ws,
            transaction_manager=tx_mgr,
            capability_resolver=resolver,
            scheduler=KernelInstructionScheduler(),
        )
        interpreter = HCIRInterpreter(ws, services, syscall_allowlist=SyscallAllowlist(strict=True))
        stream = InstructionStream(
            author="test",
            instructions=[
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "math.cardinality_propagate",
                        "params": {
                            "constraints": [
                                {"cells": ["a", "b"], "count": 2},
                            ]
                        },
                        "bind": "$r0",
                    },
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ],
        )
        result = await interpreter.execute(stream)
        assert result.success is True
        assert not result.errors
