"""Protocol definitions for A16 language engines.

Decouples the core cognitive runtime from language-specific implementations.
Any language frontend (English, Sinhala, Japanese, etc.) implements these protocols.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
from hbllm.hcir.language.core.semantic_frame import SemanticFrame


def parse_to_result(parser: LanguageParser, text: str) -> Any:
    """Invoke ``parser.parse_meaning(text)`` if implemented, else wrap ``parse(text)``."""
    fn = getattr(parser, "parse_meaning", None)
    if callable(fn):
        return fn(text)

    from hbllm.hcir.language.core.meaning_ir import (
        MeaningIR,
        ParseResult,
        ParseStatus,
    )
    from hbllm.hcir.language.core.tokenization import tokenize_lossless

    frame = parser.parse(text)
    tok = tokenize_lossless(text, language=getattr(frame.metadata, "language", "en"))
    if frame.meaning_ir is not None and isinstance(frame.meaning_ir, MeaningIR):
        status = ParseStatus(frame.parse_status) if frame.parse_status else ParseStatus.COMPLETE
        return ParseResult(
            raw_text=text,
            language=frame.metadata.language,
            status=status,
            primary_meaning=frame.meaning_ir,
            token_coverage=1.0 if status == ParseStatus.COMPLETE else 0.5,
            tokenization=tok,
            legacy_frame=frame,
        )
    if frame.is_error:
        return ParseResult(
            raw_text=text,
            language=frame.metadata.language,
            status=ParseStatus.UNSUPPORTED,
            diagnostics=(frame.error_detail or "parse_error",),
            token_coverage=0.0,
            tokenization=tok,
            legacy_frame=frame,
        )
    mir = MeaningIR.from_semantic_frame(frame)
    return ParseResult(
        raw_text=text,
        language=frame.metadata.language,
        status=ParseStatus.COMPLETE,
        primary_meaning=mir,
        token_coverage=1.0,
        tokenization=tok,
        legacy_frame=frame,
    )


@runtime_checkable
class LanguageParser(Protocol):
    """Protocol for parsing a natural language string into a SemanticFrame."""

    def parse(self, text: str) -> SemanticFrame:
        """Parse raw utterance text into a language-neutral SemanticFrame."""
        ...


@runtime_checkable
class LanguageRealizer(Protocol):
    """Protocol for verbalizing cognitive epistemic states into natural text."""

    def realize(
        self,
        epistemic_state: CognitiveEpistemicState,
        original_frame: SemanticFrame | None = None,
    ) -> str:
        """Generate natural language utterance from EpistemicState."""
        ...

    def realize_frame(self, frame: SemanticFrame) -> str:
        """Generate natural language directly from a SemanticFrame (e.g. for translation)."""
        ...
