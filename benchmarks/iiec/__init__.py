"""HBLLM Independent Intelligence Evaluation & Certification (IIEC) Harness.

Strictly external to the cognitive core (``hbllm/``). Implements independent,
oracle-separated, replayable evaluation contracts, isolated worker supervision,
public dev task families, matched controls, metrics, and claim verification.

Independent external certification is ``False`` unless executed and attested by
a separate authorized custodian outside this implementation workspace.
"""

from __future__ import annotations

__all__ = ["SCHEMA_VERSION"]

SCHEMA_VERSION = "1.0"
