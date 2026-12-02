"""HCIR Hierarchical Memory Package — Phase P1 Out-of-Core Structure & Cross-Span Graph."""

from __future__ import annotations

from hbllm.hcir.memory.hierarchical_index import (
    CandidateClaim,
    CandidateClaimExtractor,
    ContradictionLink,
    CrossSpanGraph,
    ExtractedClaim,
    GlobalCorpusMap,
    HierarchicalCorpusIndex,
    PythonCrossSpanGraph,
    SectionSummary,
    SpanExtractionResult,
    extract_span_structure,
)

__all__ = [
    "CandidateClaim",
    "CandidateClaimExtractor",
    "ContradictionLink",
    "CrossSpanGraph",
    "ExtractedClaim",
    "GlobalCorpusMap",
    "HierarchicalCorpusIndex",
    "PythonCrossSpanGraph",
    "SectionSummary",
    "SpanExtractionResult",
    "extract_span_structure",
]
