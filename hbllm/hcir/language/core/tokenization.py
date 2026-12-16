"""Lossless Unicode NFC Tokenization, Grapheme Segmentation & Protected Literal Spans.

Satisfies LICC-015 / ADR 0019 tokenization contracts cleanly with zero external
dependencies:
- NFC normalization preserving reversible character offset mapping back to raw input
- Unicode combining-mark / ZWJ-aware grapheme clustering
- Protected literal recognition (URLs, filesystem paths, code/backtick literals,
  dotted/snake/hex identifiers, numbers with units) exempt from typo rewriting
- Multi-candidate lexical hypotheses with explicit provenance & calibration
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceSpan:
    """Exact character span in source text (start inclusive, end exclusive)."""

    start: int
    end: int
    text: str = ""

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid SourceSpan bounds: ({self.start}, {self.end})")


@dataclass(frozen=True)
class UnconsumedSpan:
    """Non-punctuation span not consumed by a candidate parse."""

    start: int
    end: int
    text: str
    reason: str = "unparsed_tail"


@dataclass(frozen=True)
class LexicalCandidate:
    """Single lemma/POS/sense hypothesis for a normalized token."""

    lemma: str
    pos: str
    sense_id: str = ""
    confidence: float = 1.0
    provenance: str = "lexicon"


@dataclass(frozen=True)
class NormalizedToken:
    """Lossless normalized token anchored to original raw source offsets."""

    surface: str
    normalized: str
    raw_span: SourceSpan
    nfc_span: SourceSpan
    grapheme_count: int
    script: str
    is_protected: bool = False
    protected_kind: str = ""
    candidates: tuple[LexicalCandidate, ...] = ()
    repaired_from: str | None = None
    repair_confidence: float | None = None

    @property
    def primary_lemma(self) -> str:
        if self.candidates:
            return self.candidates[0].lemma
        return self.normalized.lower()


@dataclass(frozen=True)
class ProtectedLiteral:
    """Protected span that must never be rewritten by typo/stemming heuristics."""

    kind: str  # "url", "path", "code", "identifier", "quantity"
    span: SourceSpan
    value: str
    unit: str = ""


@dataclass(frozen=True)
class TokenizationResult:
    """Complete lossless tokenization & Unicode normalization record."""

    raw_text: str
    nfc_text: str
    language: str
    tokens: tuple[NormalizedToken, ...] = ()
    protected_literals: tuple[ProtectedLiteral, ...] = ()
    script_counts: dict[str, int] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    @property
    def meaningful_tokens(self) -> tuple[NormalizedToken, ...]:
        """Return tokens excluding pure punctuation."""
        return tuple(
            tok
            for tok in self.tokens
            if tok.is_protected or not all(_is_punct_char(c) for c in tok.surface)
        )


_PROTECTED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)),
    ("code", re.compile(r"`[^`]+`")),
    (
        "path",
        re.compile(
            r"(?<![A-Za-z0-9])(?:[A-Za-z]:)?(?:/[^\s,;!?\"')]+|\./[^\s,;!?\"')]+|\.\./[^\s,;!?\"')]+)"
        ),
    ),
    (
        "quantity",
        re.compile(
            r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?:\s*(?:ms|s|kg|g|mg|km|m|cm|mm|l|ml|%|hz|khz|mhz|ghz|kb|mb|gb|tb))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identifier",
        re.compile(
            r"(?<![A-Za-z0-9])(?:0x[0-9a-fA-F]+|[A-Za-z]+[A-Za-z0-9]*_[A-Za-z0-9_]+|[A-Za-z]+::[A-Za-z0-9_:]+|[A-Za-z0-9]+\.[A-Za-z0-9_.]+)"
        ),
    ),
)

_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _is_punct_char(ch: str) -> bool:
    if not ch:
        return False
    cat = unicodedata.category(ch)
    return cat.startswith("P") or cat in ("Zs",)


def split_graphemes(text: str) -> list[str]:
    """Segment a Unicode string into extended-like grapheme clusters (marks & ZWJ)."""
    if not text:
        return []
    clusters: list[str] = []
    cur = text[0]
    zwj = "\u200d"
    for ch in text[1:]:
        cat = unicodedata.category(ch)
        is_mark = cat in ("Mn", "Mc", "Me")
        if cur.endswith(zwj) or ch == zwj or is_mark:
            cur += ch
        else:
            clusters.append(cur)
            cur = ch
    clusters.append(cur)
    return clusters


def detect_char_script(ch: str) -> str:
    """Classify dominant script of a character without false ASCII coercion."""
    cp = ord(ch)
    if 0x0D80 <= cp <= 0x0DFF:
        return "Sinhala"
    if 0x0B80 <= cp <= 0x0BFF:
        return "Tamil"
    if (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
        return "Latin"
    if 0x0600 <= cp <= 0x06FF:
        return "Arabic"
    if 0x0400 <= cp <= 0x04FF:
        return "Cyrillic"
    if ch.isdigit():
        return "Common"
    return "Other"


def dominant_span_script(text: str) -> str:
    """Return dominant alphabetic script in a span."""
    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            sc = detect_char_script(ch)
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return "Common"
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def normalize_nfc_with_map(raw_text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize raw text to NFC while returning raw (start, end) map per NFC codepoint."""
    nfc_chars: list[str] = []
    nfc_to_raw: list[tuple[int, int]] = []
    clusters = split_graphemes(raw_text)
    raw_pos = 0
    for cluster in clusters:
        c_end = raw_pos + len(cluster)
        norm_c = unicodedata.normalize("NFC", cluster)
        for ch in norm_c:
            nfc_chars.append(ch)
            nfc_to_raw.append((raw_pos, c_end))
        raw_pos = c_end
    return "".join(nfc_chars), nfc_to_raw


def tokenize_lossless(
    raw_text: str,
    *,
    language: str = "en",
    lexicon: Any | None = None,
) -> TokenizationResult:
    """Tokenize *raw_text* into NFC-normalized tokens with exact reversible raw spans."""
    if not raw_text:
        return TokenizationResult(raw_text="", nfc_text="", language=language)

    nfc_text, offset_map = normalize_nfc_with_map(raw_text)
    protected_spans: list[tuple[int, int, str, ProtectedLiteral]] = []

    occupied = [False] * len(nfc_text)
    for kind, pattern in _PROTECTED_PATTERNS:
        for m in pattern.finditer(nfc_text):
            s, e = m.start(), m.end()
            if s == e or any(occupied[i] for i in range(s, e)):
                continue
            raw_start = offset_map[s][0]
            raw_end = offset_map[e - 1][1]
            unit = ""
            if kind == "quantity":
                u_m = re.search(r"([a-zA-Z%]+)$", m.group(0).strip())
                unit = u_m.group(1) if u_m else ""
            lit = ProtectedLiteral(
                kind=kind,
                span=SourceSpan(start=raw_start, end=raw_end, text=raw_text[raw_start:raw_end]),
                value=m.group(0),
                unit=unit,
            )
            protected_spans.append((s, e, kind, lit))
            for i in range(s, e):
                occupied[i] = True

    protected_spans.sort(key=lambda item: item[0])
    protected_by_start = {s: (e, kind, lit) for s, e, kind, lit in protected_spans}

    tokens: list[NormalizedToken] = []
    script_counts: dict[str, int] = {}

    i = 0
    n = len(nfc_text)
    while i < n:
        if i in protected_by_start:
            e, kind, lit = protected_by_start[i]
            surface = nfc_text[i:e]
            raw_start = offset_map[i][0]
            raw_end = offset_map[e - 1][1]
            tokens.append(
                NormalizedToken(
                    surface=raw_text[raw_start:raw_end],
                    normalized=surface,
                    raw_span=SourceSpan(raw_start, raw_end, raw_text[raw_start:raw_end]),
                    nfc_span=SourceSpan(i, e, surface),
                    grapheme_count=len(split_graphemes(surface)),
                    script=dominant_span_script(surface),
                    is_protected=True,
                    protected_kind=kind,
                    candidates=(
                        LexicalCandidate(
                            lemma=surface,
                            pos="NUM" if kind == "quantity" else "LIT",
                            sense_id=f"protected:{kind}",
                            confidence=1.0,
                            provenance="protected_literal",
                        ),
                    ),
                )
            )
            i = e
            continue

        ch = nfc_text[i]
        if ch.isspace():
            i += 1
            continue

        if _is_punct_char(ch):
            e = i + 1
            raw_start, raw_end = offset_map[i][0], offset_map[e - 1][1]
            surf = raw_text[raw_start:raw_end]
            tokens.append(
                NormalizedToken(
                    surface=surf,
                    normalized=nfc_text[i:e],
                    raw_span=SourceSpan(raw_start, raw_end, surf),
                    nfc_span=SourceSpan(i, e, nfc_text[i:e]),
                    grapheme_count=1,
                    script="Common",
                    candidates=(
                        LexicalCandidate(
                            lemma=surf, pos="PUNCT", confidence=1.0, provenance="tokenizer"
                        ),
                    ),
                )
            )
            i = e
            continue

        # Consume word / number / hyphenated or apostrophe-joined lexical token
        j = i + 1
        while j < n and j not in protected_by_start:
            cj = nfc_text[j]
            if cj.isspace():
                break
            if cj in ("-", "'", "\u2019") and j + 1 < n and not nfc_text[j + 1].isspace():
                if not _is_punct_char(nfc_text[j + 1]):
                    j += 1
                    continue
            if _is_punct_char(cj):
                break
            j += 1

        nfc_tok = nfc_text[i:j]
        raw_start, raw_end = offset_map[i][0], offset_map[j - 1][1]
        raw_surf = raw_text[raw_start:raw_end]
        script = dominant_span_script(nfc_tok)
        if script in ("Latin", "Sinhala", "Tamil", "Arabic", "Cyrillic"):
            script_counts[script] = script_counts.get(script, 0) + 1

        cands: list[LexicalCandidate] = []
        if _NUMBER_RE.match(nfc_tok):
            cands.append(
                LexicalCandidate(lemma=nfc_tok, pos="NUM", confidence=1.0, provenance="numeric")
            )
        elif lexicon is not None and hasattr(lexicon, "lookup_candidates"):
            for cand in lexicon.lookup_candidates(nfc_tok):
                cands.append(
                    LexicalCandidate(
                        lemma=str(getattr(cand, "lemma", nfc_tok.lower())),
                        pos=str(getattr(cand, "pos", "UNKNOWN")),
                        sense_id=str(getattr(cand, "sense_id", "")),
                        confidence=float(getattr(cand, "confidence", 0.85)),
                        provenance=str(getattr(cand, "provenance", "lexicon")),
                    )
                )
        else:
            cands.append(
                LexicalCandidate(
                    lemma=nfc_tok.lower(),
                    pos="PROPN" if raw_surf[:1].isupper() and not nfc_tok.isupper() else "UNKNOWN",
                    confidence=0.6 if raw_surf[:1].isupper() else 0.5,
                    provenance="surface",
                )
            )

        tokens.append(
            NormalizedToken(
                surface=raw_surf,
                normalized=nfc_tok,
                raw_span=SourceSpan(raw_start, raw_end, raw_surf),
                nfc_span=SourceSpan(i, j, nfc_tok),
                grapheme_count=len(split_graphemes(nfc_tok)),
                script=script,
                is_protected=raw_surf[:1].isupper() and i > 0,
                protected_kind="proper_noun" if raw_surf[:1].isupper() and i > 0 else "",
                candidates=tuple(cands),
            )
        )
        i = j

    return TokenizationResult(
        raw_text=raw_text,
        nfc_text=nfc_text,
        language=language,
        tokens=tuple(tokens),
        protected_literals=tuple(lit for _, _, _, lit in protected_spans),
        script_counts=script_counts,
    )
