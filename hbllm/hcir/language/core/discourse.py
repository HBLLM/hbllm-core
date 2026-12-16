"""Multi-Clause Discourse Segmentation & Expository Prose Processor.

Zero-LLM deterministic segmentation of paragraphs, instruction lists, and
compound utterances, plus transactional expository knowledge extraction.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from hbllm.hcir.language.english.normalizer import CLOSED_CLASS_VOCAB, COMMAND_VERB_VOCAB
from hbllm.hcir.language.reading_curriculum import (
    ExtractedProposition,
    commit_procedural_definitions,
    commit_propositions,
    extract_propositions_from_text,
)

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"'()]+[^\s<>\"'().,!?;:]")
_FILE_OR_DECIMAL_RE = re.compile(
    r"\b[A-Za-z0-9_./-]*[A-Za-z0-9_/-]+\.[A-Za-z0-9]{1,8}\b|\b\d+\.\d+\b"
)
_ABBREV_RE = re.compile(r"\b(?:e\.g\.|i\.e\.|etc\.|vs\.|dr\.|mr\.|mrs\.|ms\.|prof\.)", flags=re.I)

_DEFAULT_SEQ_CONNECTOR_RE = r"\s*,?\s*\b(?:and\s+then|after\s+that|then)\b\s*,?\s*"


@lru_cache(maxsize=1)
def _lexical_rules() -> dict[str, Any]:
    from hbllm.hcir.seed.loader import load_constructions_spec

    return dict(load_constructions_spec("en").get("lexical_rules") or {})


@lru_cache(maxsize=1)
def _clause_starters() -> frozenset[str]:
    rules = _lexical_rules()
    q_starters = frozenset(str(w).lower() for w in (rules.get("question_starters") or ()))
    extra = frozenset(str(w).lower() for w in (rules.get("clause_starters_extra") or ()))
    return COMMAND_VERB_VOCAB | q_starters | extra


@lru_cache(maxsize=1)
def _single_turn_verbs() -> frozenset[str]:
    rules = _lexical_rules()
    verb_map = rules.get("verb_capability_map") or {}
    return frozenset(str(v).lower() for v, cap in verb_map.items() if str(cap).startswith("math."))


@lru_cache(maxsize=1)
def _sequential_connector_re() -> re.Pattern[str]:
    rules = _lexical_rules()
    raw_pat = str(rules.get("sequential_connector_regex") or _DEFAULT_SEQ_CONNECTOR_RE)
    return re.compile(raw_pat, flags=re.IGNORECASE)


@dataclass
class ExpositoryIngestionSummary:
    """Result of deterministically ingesting expository prose into HCIR."""

    propositions: list[ExtractedProposition] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    nodes_committed: int = 0
    edges_committed: int = 0
    summary_text: str = ""
    status: str = "committed"
    is_success: bool = True
    proposed: int = 0
    committed: int = 0
    failed: int = 0
    store_failed: bool = False


class DiscourseSegmenter:
    """Segments multi-sentence paragraphs, lists, and sequential instruction sets."""

    MAX_INPUT_BYTES: int = 200_000
    MAX_PLACEHOLDERS: int = 512
    MAX_SEGMENTS: int = 512

    @classmethod
    def segment(cls, text: str) -> list[str]:
        """Split *text* into bounded ordered clauses while protecting URLs/paths/decimals."""
        raw = text.strip()
        if not raw:
            return []
        raw_bytes = len(raw.encode("utf-8", errors="ignore"))
        if raw_bytes > cls.MAX_INPUT_BYTES:
            raw = raw.encode("utf-8", errors="ignore")[: cls.MAX_INPUT_BYTES].decode(
                "utf-8", errors="ignore"
            )

        placeholders: dict[str, str] = {}

        def _protect(pattern: re.Pattern[str], source: str, prefix: str) -> str:
            def _sub(match: re.Match[str]) -> str:
                if len(placeholders) >= cls.MAX_PLACEHOLDERS:
                    return match.group(0)
                token = f"__{prefix}_{len(placeholders)}__"
                placeholders[token] = match.group(0)
                return token

            return pattern.sub(_sub, source)

        restore_re = (
            re.compile("|".join(re.escape(tok) for tok in placeholders)) if placeholders else None
        )

        def _restore(piece: str) -> str:
            if not placeholders:
                return piece
            nonlocal restore_re
            if restore_re is None:
                restore_re = re.compile("|".join(re.escape(tok) for tok in placeholders))
            return restore_re.sub(lambda m: placeholders[m.group(0)], piece)

        protected = _protect(_URL_RE, raw, "URL")
        protected = _protect(_ABBREV_RE, protected, "ABBR")
        protected = _protect(_FILE_OR_DECIMAL_RE, protected, "PATH")
        if placeholders:
            restore_re = re.compile("|".join(re.escape(tok) for tok in placeholders))

        # Turn inline numbered steps ("1. ... 2. ...") and bullet lines into newline boundaries,
        # skipping closing digits inside parenthesized expressions like "(10 + 5) * 2".
        def _replace_step_marker(match: re.Match[str]) -> str:
            before = protected[: match.start()]
            if before.count("(") > before.count(")"):
                return match.group(0)
            return "\n"

        protected = re.sub(r"(?:^|(?<=[\s.!?;]))\s*(?:\d+[.)])\s+", _replace_step_marker, protected)
        protected = re.sub(r"(?:^|\n)\s*[-*•]\s+", "\n", protected)

        # Preserve single-turn math/discovery commands containing `;`-separated equations
        first_word = re.sub(r"[^a-zA-Z]", "", raw.split()[0]).lower() if raw.split() else ""
        if first_word in _single_turn_verbs():
            return [_restore(protected).strip()]

        # First split on newlines and semicolons
        primary_chunks: list[str] = []
        for line in re.split(r"[\n;]+", protected):
            line = line.strip()
            if not line:
                continue
            # Split sentences ending with . ! ? followed by whitespace
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if s:
                    primary_chunks.append(s)

        # Next split sequential instruction connectors declared in language seed rules
        sequential_chunks: list[str] = []
        seq_re = _sequential_connector_re()
        for chunk in primary_chunks:
            parts = seq_re.split(chunk)
            if len(parts) > 1 and all(len(p.strip().split()) >= 2 for p in parts):
                sequential_chunks.extend(p.strip() for p in parts if p.strip())
            else:
                sequential_chunks.append(chunk)

        # Finally split clause-level 'and' ONLY when RHS starts a new action/query clause
        clause_starters = _clause_starters()
        final_segments: list[str] = []
        for chunk in sequential_chunks:
            and_parts = re.split(r"\s*,?\s*\band\b\s+", chunk, flags=re.IGNORECASE)
            if len(and_parts) > 1:
                merged: list[str] = [and_parts[0].strip()]
                for rhs in and_parts[1:]:
                    rhs_clean = rhs.strip()
                    rhs_words = rhs_clean.split()
                    if not rhs_words:
                        continue
                    first_tok = re.sub(r"[^a-zA-Z]", "", rhs_words[0]).lower()
                    # Check if previous part had >=2 words and RHS looks like a standalone clause
                    if (
                        len(merged[-1].split()) >= 2
                        and len(rhs_words) >= 2
                        and (
                            first_tok in clause_starters
                            or (
                                first_tok in CLOSED_CLASS_VOCAB
                                and len(rhs_words) >= 4
                                and "?" in rhs_clean
                            )
                        )
                    ):
                        merged.append(rhs_clean)
                    else:
                        merged[-1] = f"{merged[-1]} and {rhs_clean}"
                final_segments.extend(m for m in merged if m)
            else:
                final_segments.append(chunk)

        return [_restore(seg).strip() for seg in final_segments if _restore(seg).strip()][
            : cls.MAX_SEGMENTS
        ]


def _humanize_relation(rel: str) -> str:
    """Format an internal relation key into natural English prose (no internal tokens)."""
    r = rel.strip().lower()
    if r == "is_a":
        return "is"
    if r == "has_property":
        return "is"
    if r == "not_is_a":
        return "is not"
    if r == "not_has_property":
        return "is not"
    if r.startswith("not_"):
        return f"does not {r[4:].replace('_', ' ')}"
    return r.replace("_", " ")


class ExpositoryProseProcessor:
    """Extracts and transactionally commits propositions from long expository prose/essays."""

    def ingest_prose(
        self,
        text: str,
        *,
        workspace: Any,
        tiered_workspace: Any | None = None,
        ontology_store: Any | None = None,
        reference_resolver: Any | None = None,
        parser: Any | None = None,
        source_label: str = "expository_prose",
        turn_context: Any | None = None,
        origin: Any | None = None,
    ) -> ExpositoryIngestionSummary:
        """Extract extended propositions and commit Concept/Belief/Edge nodes transactionally."""
        from hbllm.hcir.language.reading_curriculum import IngestionOrigin

        # Untrusted by default: only an explicit TRUSTED_CURRICULUM origin grants trusted writes.
        eff_origin = (
            origin
            if isinstance(origin, IngestionOrigin)
            and origin in (IngestionOrigin.TRUSTED_CURRICULUM, IngestionOrigin.DIALOGUE_PROSE)
            else IngestionOrigin.DIALOGUE_PROSE
        )
        trusted = eff_origin == IngestionOrigin.TRUSTED_CURRICULUM
        props = extract_propositions_from_text(
            text,
            source_file=source_label,
            include_extended=True,
            parser=parser,
            ontology_store=ontology_store,
        )
        target_ws = (
            tiered_workspace.persistent if tiered_workspace is not None else workspace
        ) or workspace
        grant = (
            tiered_workspace.system_grant
            if tiered_workspace is not None
            else getattr(workspace, "system_grant", None)
        )
        proc_committed = commit_procedural_definitions(
            text,
            target_ws,
            grant=None if not trusted else grant,
            author="discourse_expository",
            source_label=source_label,
            origin=eff_origin,
        )
        if not props:
            if tiered_workspace is not None and proc_committed > 0:
                tiered_workspace.notify_commit()
            return ExpositoryIngestionSummary(
                nodes_committed=proc_committed,
                summary_text=f"Learned {proc_committed // 2} procedural constructions."
                if proc_committed
                else "",
                status="committed" if proc_committed else "empty",
                is_success=True,
                proposed=0,
                committed=proc_committed,
            )

        nodes_committed, edges_committed, _ = commit_propositions(
            props,
            target_ws,
            ontology_store=ontology_store if trusted else None,
            grant=grant,
            author="discourse_expository",
            origin=(IngestionOrigin.USER_ASSERTION if not trusted else eff_origin),
        )
        nodes_committed += proc_committed
        if tiered_workspace is not None and hasattr(tiered_workspace, "notify_commit"):
            tiered_workspace.notify_commit()

        proposed_count = len(props)
        if nodes_committed == 0 and edges_committed == 0:
            return ExpositoryIngestionSummary(
                propositions=props,
                concepts=[],
                nodes_committed=0,
                edges_committed=0,
                summary_text="Failed to store extracted facts in memory.",
                status="failed",
                is_success=False,
                proposed=proposed_count,
                committed=0,
                failed=proposed_count,
            )

        # Collect distinct concepts and register them for follow-up coreference
        concepts: list[str] = []
        seen_c: set[str] = set()
        for p in props:
            for raw_term in (p.subject, p.obj):
                clean = raw_term.replace("_", " ").strip()
                if clean and clean not in seen_c:
                    seen_c.add(clean)
                    concepts.append(clean)

        if reference_resolver is not None and nodes_committed > 0:
            for concept in reversed(concepts[:5]):
                reference_resolver.register_topic(concept, turn_context=turn_context)

        sample_str = "; ".join(
            f"{p.subject.replace('_', ' ')} {_humanize_relation(p.relation)} {p.obj.replace('_', ' ')}"
            for p in props[:4]
        )
        summary = f"Understood. Extracted and stored {len(props)} structured facts ({sample_str})."
        return ExpositoryIngestionSummary(
            propositions=props,
            concepts=concepts,
            nodes_committed=nodes_committed,
            edges_committed=edges_committed,
            summary_text=summary,
            status="committed",
            is_success=True,
            proposed=proposed_count,
            committed=proposed_count,
            failed=0,
        )
