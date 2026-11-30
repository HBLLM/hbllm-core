"""
Cognitive Kernel Protocol & Contracts — HCIR §10.

Defines the abstract ``CognitiveKernelProtocol`` interface contract that all
kernel implementations (LocalKernel, CloudKernel, SwarmKernel, SimulationKernel)
must satisfy.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class HCIRPersistenceError(RuntimeError):
    """A durable-tier commit was rejected by the kernel or raised by the event store.

    Raised by write-path callers (e.g. the language gateway) when a
    persistent-tier ``commit_operations`` transaction comes back REJECTED or
    the event store raises mid-commit.
    """

    def __init__(self, tx_id: str, reason: str) -> None:
        super().__init__(f"Persistence failed for transaction {tx_id or '<none>'}: {reason}")
        self.tx_id = tx_id
        self.reason = reason


@runtime_checkable
class CognitiveKernelProtocol(Protocol):
    """Abstract protocol for Cognitive OS kernel implementations."""

    def execute(
        self,
        capability_name: str,
        arguments: dict[str, Any],
        context: Any,
    ) -> Any:
        """Execute a capability call through the 9-stage kernel pipeline."""
        ...
