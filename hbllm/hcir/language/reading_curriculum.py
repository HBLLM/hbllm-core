"""Track T4: Open-Ontology Reading Curriculum Ingestor for HCIR.

Reads local documentation, textbooks, and prose corpora, deterministically
extracts taxonomic (``is-a``), causal (``causes`` / ``triggers`` / ``leads to``),
and dependency (``requires`` / ``depends on``) propositions, and commits them
transactionally into ``TieredWorkspace.persistent`` and ``LexicalOntologyStore``.

Zero LLM dependencies; 100% deterministic CPU execution.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConstructionNode, HCIREdge, SkillNode
from hbllm.hcir.language.english.morphology import (
    INVARIANT_S_NOUNS,
    singularize_noun,
)
from hbllm.hcir.language.ontology_bootstrap import LexicalOntologyRecord
from hbllm.hcir.nodes import BeliefNode, ConceptNode, HCIREdgeType, NodeLifecycle
from hbllm.hcir.seed.loader import load_constructions_spec
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

logger = logging.getLogger(__name__)


class IngestionOrigin(StrEnum):
    """Trust tier indicating where ingested text/propositions originated."""

    TRUSTED_CURRICULUM = "trusted_curriculum"
    DIALOGUE_PROSE = "dialogue_prose"
    EXTERNAL_WEB = "external_web"
    USER_ASSERTION = "user_assertion"


@dataclass(frozen=True)
class IngestionWritePolicy:
    """Governance policy controlling durable commits per ingestion origin."""

    allow_active_skills: bool = True
    allow_system_grant_fallback: bool = True
    allow_persistent_commit: bool = True
    allow_ontology_store_write: bool = True
    default_skill_lifecycle: NodeLifecycle = NodeLifecycle.ACTIVE

    @classmethod
    def for_origin(cls, origin: IngestionOrigin) -> IngestionWritePolicy:
        if origin == IngestionOrigin.TRUSTED_CURRICULUM:
            return cls(
                allow_active_skills=True,
                allow_system_grant_fallback=True,
                allow_persistent_commit=True,
                allow_ontology_store_write=True,
                default_skill_lifecycle=NodeLifecycle.ACTIVE,
            )
        return cls(
            allow_active_skills=False,
            allow_system_grant_fallback=False,
            allow_persistent_commit=True,
            allow_ontology_store_write=False,
            default_skill_lifecycle=NodeLifecycle.CREATED,
        )


@dataclass(frozen=True)
class StoreReconciliationCounts:
    """Diagnostics tracking graph-first commit and synchronized ontology store writes."""

    nodes_committed: int = 0
    edges_committed: int = 0
    store_entries_upserted: int = 0
    store_hypernyms_added: int = 0
    graph_commit_failed: bool = False
    store_failed: bool = False
    store_error: str = ""
    pending_repair_records: tuple[Any, ...] = ()


@dataclass
class PendingStoreRepairEntry:
    """Scoped graph-to-ontology store reconciliation record."""

    repair_key: str
    tenant_id: str
    store_id: str
    content_hash: str
    records: list[Any]
    retry_count: int = 0
    status: str = "pending"


_PENDING_STORE_REPAIRS: dict[str, PendingStoreRepairEntry] = {}


def _resolve_store_id(ontology_store: Any, store_id: str | None = None) -> str:
    if store_id:
        return str(store_id).strip()
    if ontology_store is None:
        return "default"
    sid = getattr(ontology_store, "store_id", None) or getattr(ontology_store, "db_path", None)
    return str(sid).strip() if sid else "default"


def queue_pending_store_repair(
    records: Sequence[Any],
    *,
    tenant_id: str = "default",
    store_id: str = "default",
) -> str:
    """Record failed ontology-store upserts under a scoped dedup key."""
    if not records:
        return ""
    lemmas = sorted(str(getattr(r, "lemma", r)) for r in records)
    content_hash = hashlib.blake2b(
        f"{tenant_id}\0{store_id}\0{'|'.join(lemmas)}".encode(), digest_size=12
    ).hexdigest()
    key = f"{tenant_id}:{store_id}:{content_hash}"
    _PENDING_STORE_REPAIRS[key] = PendingStoreRepairEntry(
        repair_key=key,
        tenant_id=str(tenant_id or "default"),
        store_id=str(store_id or "default"),
        content_hash=content_hash,
        records=list(records),
    )
    return key


def repair_pending_store_records(
    ontology_store: Any,
    *,
    tenant_id: str | None = None,
    store_id: str | None = None,
) -> int:
    """Idempotently replay scoped ontology-store records matching (tenant_id, store_id)."""
    if ontology_store is None or not _PENDING_STORE_REPAIRS:
        return 0
    eff_store_id = _resolve_store_id(ontology_store, store_id=store_id)
    matching_keys = [
        k
        for k, entry in _PENDING_STORE_REPAIRS.items()
        if (tenant_id is None or entry.tenant_id == tenant_id)
        and (store_id is None or entry.store_id == eff_store_id)
        and entry.status == "pending"
    ]
    replayed = 0
    for key in matching_keys:
        entry = _PENDING_STORE_REPAIRS[key]
        try:
            ontology_store.upsert_many(entry.records, source="store_repair", preserve_existing=True)
            replayed += len(entry.records)
            _PENDING_STORE_REPAIRS.pop(key, None)
        except Exception as exc:
            entry.retry_count += 1
            logger.warning("Ontology store repair still failing for %s: %s", key, exc)
    return replayed


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_IS_A_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|are)\s+(?:a|an)?\s*(.+)$",
    re.IGNORECASE,
)
_CAUSES_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:causes|triggers|leads\s+to|produces)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b",
    re.IGNORECASE,
)
_REQUIRES_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:requires|depends\s+on|needs)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b",
    re.IGNORECASE,
)
_GLOSSARY_IS_A_RE = re.compile(
    r"^\*?\s*\*\*([a-zA-Z0-9_\s-]{2,40})\*\*:\s*(.+)$",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:is|are|was|were)\s+not\b|\bnever\b", re.IGNORECASE)
_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|can)\s+(?:cause|trigger|lead|produce|require|need)\b",
    re.IGNORECASE,
)
_GARBAGE_OBJ = frozenset(
    "the a an if when must determines requiring every only no is are deep neural level high type kind form".split()
)
_INTRO_STRIP_RE = re.compile(
    r"^(?:however|furthermore|moreover|therefore|consequently|additionally|meanwhile|"
    r"in\s+addition|in\s+fact|in\s+general|typically|generally)\s*,\s*",
    re.IGNORECASE,
)
_EXEMPLIFY_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_-]{2,28}(?:\s+[a-zA-Z][a-zA-Z0-9_-]{2,28})?)\s+"
    r"(?:such\s+as|including|like)\s+"
    r"([^.!?;]+?)(?:\s+\bto\s+(?:maintain|ensure|achieve|prevent|enable|improve|support|reduce)\b|$)",
    re.IGNORECASE,
)
_PURPOSE_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_-]{2,28}(?:\s+[a-zA-Z][a-zA-Z0-9_-]{2,28})?)\s+"
    r"(?:(?:such\s+as|including|like)\s+[^.!?;]+?\s+)?"
    r"\bto\s+(?:maintain|ensure|achieve|prevent|enable|improve|support|reduce)\s+"
    r"(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b",
    re.IGNORECASE,
)
_ENABLES_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+"
    r"(?:(?:can|may|will)\s+)?(?:improves?|enables?|maintains?|supports?|reduces?|prevents?|faces?|designs?)\s+"
    r"(?:the\s+|a\s+|an\s+|their\s+|its\s+|many\s+|often\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b",
    re.IGNORECASE,
)
_REL_CLAUSE_ENABLES_RE = re.compile(
    r"\b(?:who|that|which)\s+(?:practice|use|apply|build|design)\s+([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+"
    r"(?:improves?|enables?|maintains?|supports?|reduces?|prevents?)\s+"
    r"(?:the\s+|a\s+|an\s+|their\s+|its\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b",
    re.IGNORECASE,
)
_SKIP_SUBJECTS = frozenset(
    "this that there here which what when where they these those it he she we you who whom "
    "whose i me him her us them and or but with from for to at by about more some many such "
    "each every all both either neither very also then thus".split()
)
_CONTRACTION_FRAGMENTS = frozenset({"ve", "re", "ll", "d", "m", "t", "s"})
_NOISY_CONCEPT_TERMS = frozenset(
    "the a an one only only_one able other another none nothing something anything "
    "everything someone anyone everyone no_one this_one that_one each_other".split()
)


def _is_valid_concept_term(term: str) -> bool:
    """Reject pronouns, bare determiners, contraction fragments, and noisy stubs."""
    if (
        not term
        or len(term) < 2
        or term.isdigit()
        or _TRAILING_DIGITS_RE.search(term)
        or term in _SKIP_SUBJECTS
        or term in _NOISY_CONCEPT_TERMS
    ):
        return False
    tokens = [t for t in term.split("_") if t]
    if not tokens:
        return False
    if any(t in _CONTRACTION_FRAGMENTS for t in tokens):
        return False
    if all(t in (_SKIP_SUBJECTS | _NOISY_CONCEPT_TERMS) for t in tokens):
        return False
    return True


_SAFE_PROCEDURE_METACHAR_RE = re.compile(r"[;|&$`<>\\]")
_BANNED_PROCEDURE_VERBS = frozenset(
    {"rm", "sudo", "eval", "exec", "curl", "wget", "bash", "sh", "chmod", "chown", "kill", "dd"}
)
_TEMPORAL_SCOPE_RE = re.compile(
    r"\b(?:in\s+(?:19\d{2}|20\d{2})|since\s+(?:19\d{2}|20\d{2})|before\s+(?:19\d{2}|20\d{2})|"
    r"after\s+(?:19\d{2}|20\d{2})|during\s+[A-Za-z0-9_-]{3,24}|currently|today|yesterday)\b",
    re.IGNORECASE,
)
_TEMPORAL_LEAD_RE = re.compile(
    r"^(?:in\s+(?:19\d{2}|20\d{2})|since\s+(?:19\d{2}|20\d{2})|before\s+(?:19\d{2}|20\d{2})|"
    r"after\s+(?:19\d{2}|20\d{2})|during\s+[A-Za-z0-9_-]{3,24}|currently|today|yesterday)\s*,\s*",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(
    r"^(?:according\s+to\s+(?P<src1>[^,]+),\s*(?P<body>.+)|"
    r"(?P<src2>[A-Z][A-Za-z0-9_.\s-]{1,40})\s+(?:said|stated|claimed|reported|wrote)\s+(?:that\s+)?[\"\u201c]?(?P<q>.+?)[\"\u201d]?)$",
    re.IGNORECASE,
)
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")


@dataclass(frozen=True)
class ObservationProvenance:
    """Exact source span, attribution, temporal scope, and language of a single proposition hit."""

    source_file: str
    full_sentence: str
    language: str = "en"
    span_start: int = 0
    span_end: int = 0
    temporal_scope: str = ""
    attribution: str = ""
    modality: str = "direct"
    paragraph_idx: int = 0
    sentence_idx: int = 0


@dataclass(frozen=True)
class ExtractedProposition:
    """A structured taxonomic, causal, dependency, or SVO proposition with full provenance."""

    subject: str
    relation: (
        str  # "is_a" | "causes" | "requires" | "enables" | "has_property" | <verb> | "not_<rel>"
    )
    obj: str
    source_file: str
    sentence: str
    polarity: bool = True
    modifiers: tuple[tuple[str, str], ...] = ()
    paragraph_idx: int = 0
    sentence_idx: int = 0
    language: str = "en"
    temporal_scope: str = ""
    attribution: str = ""
    modality: str = "direct"
    span_start: int = 0
    span_end: int = 0
    observations: tuple[ObservationProvenance, ...] = ()


@dataclass
class ReadingCurriculumStats:
    """Summary metrics for a Track T4 reading run."""

    files_read: int = 0
    sentences_scanned: int = 0
    taxonomic_extracted: int = 0
    causal_extracted: int = 0
    dependency_extracted: int = 0
    relational_extracted: int = 0
    nodes_committed: int = 0
    edges_committed: int = 0
    store_hypernyms_added: int = 0
    spans_scanned: int = 0
    spans_skipped_resumed: int = 0
    contradictions_flagged: int = 0
    decode_errors: int = 0
    observations_retained: int = 0
    rejected_procedures: int = 0
    elapsed_ms: float = 0.0
    sample_propositions: list[dict[str, str]] = field(default_factory=list)


def _clean_term(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\u0D80-\u0DFF\u0B80-\u0BFF-]+", "_", raw.strip().lower()).strip(
        "_-"
    )


def _singularize_basic(term: str) -> str:
    return singularize_noun(term)


_NP_BOUNDARY_RE = re.compile(
    r"\s+(?:that|which|who|whom|whose|where|when|because|while|although|though|"
    r"with|toward|towards|from|for|by|in|on|at|into|to|through|across|between|under|over)\b|[,;]",
    re.IGNORECASE,
)


def _extract_head_from_np(np_text: str) -> str:
    """Extract semantic head noun from noun phrase, truncating relative/PP clauses & 'type of'."""
    m_type = re.search(
        r"\b(?:type|kind|form|sort)\s+of\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9_-]+)",
        np_text,
        re.IGNORECASE,
    )
    if m_type:
        return _singularize_basic(_clean_term(m_type.group(1)))
    head_span = _NP_BOUNDARY_RE.split(np_text, maxsplit=1)[0]
    if " of " in head_span:
        head_span = head_span.split(" of ", 1)[0]
    words = re.findall(r"[a-zA-Z0-9_-]+", head_span)
    content_words = [
        w
        for w in words
        if w.lower() not in {"a", "an", "the", "this", "that", "these", "those", "very", "quite"}
    ]
    if not content_words:
        return ""
    return _singularize_basic(_clean_term(content_words[-1]))


def _extract_np_modifiers(np_text: str) -> tuple[tuple[str, str], ...]:
    """Extract pre-head adjectival/nominal modifiers from a noun phrase."""
    head_span = _NP_BOUNDARY_RE.split(np_text, maxsplit=1)[0]
    if " of " in head_span:
        head_span = head_span.split(" of ", 1)[0]
    words = [
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9_-]+", head_span)
        if w.lower()
        not in {
            "a",
            "an",
            "the",
            "this",
            "that",
            "these",
            "those",
            "very",
            "quite",
            "type",
            "kind",
            "form",
            "sort",
            "of",
        }
    ]
    if len(words) <= 1:
        return ()
    return tuple(("adj", _clean_term(w)) for w in words[:-1] if len(w) >= 2)


_PROTECTED_ABBREV_RE = re.compile(
    r"\b(mr|mrs|ms|dr|prof|st|e\.g|i\.e|vs|etc)\.",
    re.IGNORECASE,
)


def _split_sentences_safe(text: str) -> list[str]:
    """Split prose into sentences while preserving honorifics & abbreviations (Mr., Dr., e.g.)."""
    holders: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        tok = f"__ABBR{len(holders)}__"
        holders[tok] = match.group(0)
        return tok

    masked = _PROTECTED_ABBREV_RE.sub(_mask, text)
    parts = _SENT_SPLIT_RE.split(masked)
    out: list[str] = []
    for part in parts:
        restored = part
        for tok, orig in holders.items():
            restored = restored.replace(tok, orig)
        if restored.strip():
            out.append(restored.strip())
    return out


_CORE_PARSER_SINGLETON: Any | None = None
_CORE_MORPH_SINGLETON: Any | None = None
_PARSER_CACHE: dict[tuple[str, int], Any] = {}


def _get_english_morphology() -> Any:
    global _CORE_MORPH_SINGLETON
    if _CORE_MORPH_SINGLETON is None:
        from hbllm.hcir.language.english.morphology import EnglishMorphology

        _CORE_MORPH_SINGLETON = EnglishMorphology()
    return _CORE_MORPH_SINGLETON


def _is_pure_modifier_object(obj: str, ontology_store: Any | None = None) -> bool:
    """Return True when single-word English object is purely an adjective/adverb (not a noun)."""
    clean = obj.strip().lower()
    if not clean or "_" in clean or " " in clean or not clean.isalpha():
        return False
    mt = _get_english_morphology().analyze(clean, _allow_fuzzy=False)
    pos = str(getattr(mt.pos, "value", mt.pos))
    alt_vals = {p.strip() for p in str(mt.features.get("alt_pos", "")).split(",") if p.strip()}
    if pos in ("adj", "adv") and "noun" not in alt_vals:
        return True
    if ontology_store is not None:
        entries = ontology_store.lookup(clean, language="en")
        if entries:
            pos_tags = {str(getattr(e, "pos", "")).lower() for e in entries}
            mod_tags = {"a", "s", "adj", "adjective", "r", "adv", "adverb"}
            if (pos_tags & mod_tags) and not (pos_tags & {"n", "noun"}):
                return True
    return False


def _detect_script_language(text: str) -> str:
    """Detect whether *text* is predominantly Sinhala, Tamil, or English script."""
    si_count = 0
    ta_count = 0
    for ch in text:
        cp = ord(ch)
        if 0x0D80 <= cp <= 0x0DFF:
            si_count += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            ta_count += 1
    if si_count > 0 and si_count >= ta_count:
        return "si"
    if ta_count > 0:
        return "ta"
    return "en"


def _get_parser(
    parser: Any | None,
    *,
    ontology_store: Any | None = None,
    language: str = "en",
) -> Any:
    global _CORE_PARSER_SINGLETON
    if language == "en" and parser is not None:
        return parser
    if language == "en" and ontology_store is None:
        if _CORE_PARSER_SINGLETON is None:
            from hbllm.hcir.language.english.parser import EnglishParser

            _CORE_PARSER_SINGLETON = EnglishParser()
        return _CORE_PARSER_SINGLETON

    store_key = id(ontology_store) if ontology_store is not None else 0
    cache_key = (language, store_key)
    cached = _PARSER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if len(_PARSER_CACHE) >= 8:
        _PARSER_CACHE.clear()

    if language == "si":
        from hbllm.hcir.language.sinhala.lexicon import SinhalaLexicon
        from hbllm.hcir.language.sinhala.parser import SinhalaParser

        built: Any = SinhalaParser(lexicon=SinhalaLexicon(ontology_store=ontology_store))
    elif language == "ta":
        from hbllm.hcir.language.tamil.lexicon import TamilLexicon
        from hbllm.hcir.language.tamil.parser import TamilParser

        built = TamilParser(lexicon=TamilLexicon(ontology_store=ontology_store))
    else:
        from hbllm.hcir.language.english.lexicon import EnglishLexicon
        from hbllm.hcir.language.english.parser import EnglishParser

        built = EnglishParser(lexicon=EnglishLexicon(ontology_store=ontology_store))

    _PARSER_CACHE[cache_key] = built
    return built


def _split_coordinated_vps(sent: str, parser: Any) -> list[str]:
    """Split 'Subj VP1 and VP2' into ['Subj VP1', 'Subj VP2'] when RHS starts with a verb."""
    if " and " not in sent.lower():
        return [sent]
    from hbllm.hcir.language.english.lexicon import EnglishPOS

    tokens = parser._morphology.lemmatize_sequence(sent)
    content = [t for t in tokens if t.pos != EnglishPOS.PUNCT]
    # Find subject NP span (Det? Adj* Noun+) before first VERB/AUX
    subj_end = -1
    for i, t in enumerate(content):
        if i > 0 and t.pos in (EnglishPOS.VERB, EnglishPOS.AUX):
            subj_end = i
            break
    if subj_end <= 0:
        return [sent]

    subject_surface = " ".join(t.surface for t in content[:subj_end])
    rest = content[subj_end:]
    # Pass 1: Prefer "and" followed strictly by a primary VERB (e.g. "... and releases oxygen")
    for i in range(1, len(rest) - 1):
        if rest[i].surface.lower() == "and" and rest[i + 1].pos == EnglishPOS.VERB:
            lhs = f"{subject_surface} " + " ".join(t.surface for t in rest[:i])
            rhs = f"{subject_surface} " + " ".join(t.surface for t in rest[i + 1 :])
            return [lhs.strip(), rhs.strip()]
    # Pass 2: Fall back to verb-capable token only if not a noun inside a coordinated NP
    for i in range(2, len(rest) - 1):
        if rest[i].surface.lower() == "and":
            nxt = rest[i + 1]
            if (
                "verb" in nxt.features.get("alt_pos", "")
                and nxt.pos != EnglishPOS.NOUN
                and i + 2 < len(rest)
                and rest[i + 2].pos != EnglishPOS.PREP
            ):
                lhs = f"{subject_surface} " + " ".join(t.surface for t in rest[:i])
                rhs = f"{subject_surface} " + " ".join(t.surface for t in rest[i + 1 :])
                return [lhs.strip(), rhs.strip()]
    return [sent]


def _extract_subject_label(ref: Any) -> str:
    if ref is None:
        return ""
    raw = (getattr(ref, "raw_text", "") or "").strip()
    concept = (getattr(ref, "concept_name", "") or "").strip()
    # Preserve multi-word proper names like "Elizabeth Bennet" or "Mr. Darcy"
    if concept and " " in concept:
        return _clean_term(concept)
    # If raw_text has 2+ capitalized tokens (e.g. "Elizabeth Bennet"), keep full proper name
    raw_words = [
        w
        for w in re.findall(r"[A-Za-z0-9_'-]+", raw)
        if w.lower() not in {"a", "an", "the", "this", "that"}
    ]
    if len(raw_words) >= 2 and all(w[0].isupper() for w in raw_words):
        return _clean_term("_".join(raw_words))
    # Preserve compound subjects when raw has Adj + Noun only for proper/capitalized compounds;
    # for common nouns like "heavy rain", include compound modifier when needed or keep concept_name.
    cleaned = _clean_term(concept or (raw_words[-1] if raw_words else ""))
    if cleaned in INVARIANT_S_NOUNS:
        return cleaned
    if raw_words and raw_words[-1][0].isupper() and cleaned.endswith(("as", "os")):
        return cleaned
    return _singularize_basic(cleaned)


def _extract_object_label(ref: Any, *, preserve_head: bool = False) -> str:
    if ref is None:
        return ""
    raw = (getattr(ref, "raw_text", "") or "").strip()
    concept = (getattr(ref, "concept_name", "") or "").strip()
    if preserve_head and raw:
        head = _extract_head_from_np(raw)
        if head:
            return head
    cleaned = _clean_term(concept or raw)
    if cleaned in INVARIANT_S_NOUNS:
        return cleaned
    return _singularize_basic(cleaned)


_INTRO_PREPS = frozenset(
    "in on at by for with during while when because since although though if unless".split()
)


def _strip_intro_clause(sent: str) -> str:
    """Strip single leading adverb/PP or subordinate clause before the first comma."""
    stripped = _INTRO_STRIP_RE.sub("", sent).strip()
    if "," in stripped:
        prefix, rest = stripped.split(",", 1)
        first_word = prefix.strip().split()[0].lower() if prefix.strip() else ""
        if first_word in _INTRO_PREPS and len(rest.strip().split()) >= 3:
            return rest.strip()
    return stripped


_TRAILING_DIGITS_RE = re.compile(r"_\d+$")
_NOISY_FRONTMATTER_RE = re.compile(
    r"^(?:copyright|chapter|part|book|volume|frontispiece|illustrations?\b|"
    r"contents\b|table\s+of\s+contents|appendix\b|index\b)\b",
    re.IGNORECASE,
)
_ISA_SUBJ_NOISE_WORDS = frozenset(
    "i me my myself you your we our he she they where when why how who but and said know".split()
)


def _is_noisy_prose_line(line: str) -> bool:
    """Return True for captions, frontmatter metadata, dividers, ALL-CAPS headers, or digit-heavy lines."""
    s = line.strip()
    if not s:
        return True
    if s.startswith("[") and "]" in s:
        return True
    if set(s) <= set("-*=~_ \t"):
        return True
    alpha_chars = [ch for ch in s if ch.isalpha()]
    if len(alpha_chars) >= 6 and s.isupper():
        return True
    digits = sum(1 for ch in s if ch.isdigit())
    if digits / max(1, len(s)) > 0.25:
        return True
    if _NOISY_FRONTMATTER_RE.match(s) and len(s) < 60:
        return True
    return False


def extract_propositions_from_text(
    text: str,
    source_file: str = "",
    *,
    include_extended: bool = False,
    parser: Any | None = None,
    ontology_store: Any | None = None,
) -> list[ExtractedProposition]:
    """Deterministically extract SVO, taxonomic, causal, and property propositions via parsers.

    Extracts subject-verb-object triples with explicit polarity (``not_<rel>`` when
    negated), thematic role modifiers (recipient, instrument, source, location),
    intra-paragraph pronoun coreference, and Sinhala/Tamil declarative assertions.
    """
    from hbllm.hcir.language.core.semantic_frame import FrameType, ThematicRole
    from hbllm.hcir.language.discourse_structure import (
        DocumentBlock,
        expand_sentence_structures,
        preprocess_structured_document,
    )

    found: list[ExtractedProposition] = []
    seen_idx: dict[tuple[str, str, str, bool, str, str, str], int] = {}
    max_len = 600 if include_extended else 240
    active_parser = _get_parser(parser, ontology_store=ontology_store, language="en")

    def _detect_clause_lang(s_txt: str) -> str:
        if any("\u0d80" <= c <= "\u0dff" for c in s_txt):
            return "si"
        if any("\u0b80" <= c <= "\u0bff" for c in s_txt):
            return "ta"
        return "en"

    def _add(
        subj_raw: str,
        rel: str,
        obj_raw: str,
        sentence: str,
        *,
        polarity: bool = True,
        modifiers: tuple[tuple[str, str], ...] = (),
        paragraph_idx: int = 0,
        sentence_idx: int = 0,
        language: str | None = None,
        temporal_scope: str = "",
        attribution: str = "",
        modality: str = "direct",
        span_start: int = 0,
        span_end: int = 0,
        allow_numeric_obj: bool = False,
    ) -> bool:
        subj = _clean_term(subj_raw)
        obj = _clean_term(obj_raw)
        obj_valid = _is_valid_concept_term(obj) or (allow_numeric_obj and obj.isdigit())
        if (
            not _is_valid_concept_term(subj)
            or not obj_valid
            or subj == obj
            or not rel
            or len(rel) < 2
            or rel in _CONTRACTION_FRAGMENTS
        ):
            return False
        final_rel = rel if polarity or rel.startswith("not_") else f"not_{rel}"
        eff_lang = language or _detect_clause_lang(sentence)
        t_scope = temporal_scope
        if not t_scope:
            tm = _TEMPORAL_SCOPE_RE.search(sentence)
            if tm:
                t_scope = tm.group(0).strip()
        eff_attr = attribution
        eff_mod = modality
        if not eff_attr:
            sent_for_attr = _TEMPORAL_LEAD_RE.sub("", sentence.strip()).strip()
            am = _ATTRIBUTION_RE.match(sentence.strip()) or _ATTRIBUTION_RE.match(sent_for_attr)
            if am:
                eff_attr = (am.group("src1") or am.group("src2") or "").strip()
                eff_mod = "reported"
        if span_end <= span_start and sentence:
            pos = text.find(sentence)
            if pos >= 0:
                span_start = pos
                span_end = pos + len(sentence)

        obs = ObservationProvenance(
            source_file=source_file,
            full_sentence=sentence,
            language=eff_lang,
            span_start=span_start,
            span_end=span_end,
            temporal_scope=t_scope,
            attribution=eff_attr,
            modality=eff_mod,
            paragraph_idx=paragraph_idx,
            sentence_idx=sentence_idx,
        )
        key = (subj, final_rel, obj, polarity, t_scope, eff_attr, eff_mod)
        if key in seen_idx:
            idx_prev = seen_idx[key]
            prev = found[idx_prev]
            found[idx_prev] = ExtractedProposition(
                subject=prev.subject,
                relation=prev.relation,
                obj=prev.obj,
                source_file=prev.source_file,
                sentence=prev.sentence,
                polarity=prev.polarity,
                modifiers=prev.modifiers,
                paragraph_idx=prev.paragraph_idx,
                sentence_idx=prev.sentence_idx,
                language=prev.language,
                temporal_scope=prev.temporal_scope,
                attribution=prev.attribution,
                modality=prev.modality,
                span_start=prev.span_start,
                span_end=prev.span_end,
                observations=(*prev.observations, obs),
            )
            return True
        seen_idx[key] = len(found)
        found.append(
            ExtractedProposition(
                subject=subj,
                relation=final_rel,
                obj=obj,
                source_file=source_file,
                sentence=sentence,
                polarity=polarity,
                modifiers=modifiers,
                paragraph_idx=paragraph_idx,
                sentence_idx=sentence_idx,
                language=eff_lang,
                temporal_scope=t_scope,
                attribution=eff_attr,
                modality=eff_mod,
                span_start=span_start,
                span_end=span_end,
                observations=(obs,),
            )
        )
        return True

    # Extract Markdown table row/column aligned propositions before prose splitting
    table_headers: list[str] = []
    for raw_ln in text.splitlines():
        tm = _MD_TABLE_ROW_RE.match(raw_ln)
        if not tm:
            table_headers = []
            continue
        cells = [c.strip() for c in tm.group(1).split("|")]
        if all(set(c.replace("-", "").replace(":", "").strip()) == set() for c in cells):
            continue
        if not table_headers:
            table_headers = [_clean_term(c) or f"col_{i}" for i, c in enumerate(cells)]
            continue
        if len(cells) >= 2 and len(table_headers) >= 2:
            row_subj = cells[0]
            for col_i in range(1, min(len(cells), len(table_headers))):
                col_rel = table_headers[col_i]
                cell_val = cells[col_i]
                if row_subj and col_rel and cell_val:
                    _add(
                        row_subj,
                        col_rel,
                        cell_val,
                        raw_ln.strip(),
                        language=_detect_clause_lang(raw_ln),
                        allow_numeric_obj=True,
                    )

    def _extract_clause_via_parser(
        clause: str,
        orig_sent: str,
        *,
        active_lang_parser: Any | None = None,
        paragraph_idx: int = 0,
        sentence_idx: int = 0,
    ) -> bool:
        added_any = False
        clause_parser = active_lang_parser or active_parser
        frame = clause_parser.parse(clause)
        if frame.is_error or frame.frame_type != FrameType.ASSERTION:
            return False

        frame_lang = getattr(frame.metadata, "language", "en")
        is_non_english = frame_lang != "en"
        polarity = bool(getattr(frame.metadata, "polarity", True))
        subj_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        subj = _extract_subject_label(subj_ref)
        if not subj:
            return False

        pat_ref = frame.get_role(ThematicRole.PATIENT)
        rec_ref = frame.get_role(ThematicRole.RECIPIENT)
        src_ref = frame.get_role(ThematicRole.SOURCE)
        loc_ref = frame.get_role(ThematicRole.LOCATION)
        dest_ref = frame.get_role(ThematicRole.DESTINATION)
        inst_ref = frame.get_role(ThematicRole.INSTRUMENT)

        mod_list: list[tuple[str, str]] = []
        if rec_ref is not None and rec_ref.concept_name:
            rec_mod = _clean_term(rec_ref.concept_name)
            if rec_mod:
                mod_list.append(("recipient", rec_mod))
        if src_ref is not None and src_ref.concept_name:
            src_mod = _clean_term(src_ref.concept_name)
            if src_mod:
                mod_list.append(("from", src_mod))
        for role_ref in (loc_ref, dest_ref, inst_ref):
            if role_ref is not None and role_ref.concept_name and frame.predicate != "is_property":
                prep = str(role_ref.properties.get("prep", "")).strip().lower()
                tgt_mod = _clean_term(role_ref.concept_name)
                if prep and tgt_mod:
                    mod_list.append((prep, tgt_mod))

        if frame.predicate == "is_a" and pat_ref is not None:
            if is_non_english and pat_ref.concept_name:
                obj = _extract_object_label(pat_ref, preserve_head=False)
                adj_mods: tuple[tuple[str, str], ...] = ()
            else:
                pat_raw = pat_ref.raw_text or pat_ref.concept_name or ""
                obj = _extract_head_from_np(pat_raw) or _extract_object_label(pat_ref)
                adj_mods = _extract_np_modifiers(pat_raw)
            if obj and obj not in _GARBAGE_OBJ:
                rel_out = (
                    "has_property"
                    if not is_non_english
                    and _is_pure_modifier_object(obj, ontology_store=ontology_store)
                    else "is_a"
                )
                if _add(
                    subj,
                    rel_out,
                    obj,
                    orig_sent,
                    polarity=polarity,
                    modifiers=tuple([*adj_mods, *mod_list]),
                    paragraph_idx=paragraph_idx,
                    sentence_idx=sentence_idx,
                ):
                    added_any = True
            return added_any

        def _emit(s: str, r: str, o: str, mods: tuple[tuple[str, str], ...] = ()) -> bool:
            return _add(
                s,
                r,
                o,
                orig_sent,
                polarity=polarity,
                modifiers=mods,
                paragraph_idx=paragraph_idx,
                sentence_idx=sentence_idx,
            )

        if frame.predicate == "is_property" and loc_ref is not None:
            prop_val = loc_ref.concept_name or (
                str(next(iter(loc_ref.properties.values()))) if loc_ref.properties else ""
            )
            prop_clean = _clean_term(prop_val)
            if prop_clean and prop_clean not in _GARBAGE_OBJ:
                added_any |= _emit(subj, "has_property", prop_clean)
            return added_any

        if frame.predicate in ("causes", "requires", "enables") and pat_ref is not None:
            obj = _extract_object_label(pat_ref, preserve_head=not is_non_english)
            inf_verb = str(pat_ref.properties.get("infinitive_verb", "")).strip().lower()
            if inf_verb and frame.predicate == "causes":
                raw_sc = _clean_term(subj_ref.raw_text) if (subj_ref and subj_ref.raw_text) else ""
                for s_lbl in (subj, *([raw_sc] if raw_sc and raw_sc != subj else [])):
                    if obj:
                        added_any |= _emit(s_lbl, "causes", f"{obj}_{inf_verb}")
                    added_any |= _emit(s_lbl, "causes", inf_verb)
            elif obj:
                added_any |= _emit(subj, frame.predicate, obj, tuple(mod_list))
            return added_any

        if frame.predicate.startswith("located_") or frame.predicate in ("below", "above", "near"):
            if loc_ref is not None and (loc_obj := _extract_object_label(loc_ref)):
                added_any |= _emit(subj, frame.predicate, loc_obj, tuple(mod_list))
            return added_any

        verb_rel = _clean_term(frame.predicate or "")
        if not verb_rel or verb_rel in ("be", "do", "have"):
            return False

        mods_tup = tuple(mod_list)
        if pat_ref is not None:
            pat_raw = pat_ref.raw_text or ""
            if " and " in pat_raw.lower():
                for op in (
                    p.strip() for p in re.split(r"\band\b", pat_raw, flags=re.I) if p.strip()
                ):
                    if op_head := _extract_head_from_np(op):
                        added_any |= _emit(subj, verb_rel, op_head, mods_tup)
            else:
                obj = _extract_object_label(pat_ref, preserve_head=not is_non_english)
                if obj and obj not in _GARBAGE_OBJ:
                    added_any |= _emit(subj, verb_rel, obj, mods_tup)
            for prep, tgt in mod_list:
                if prep == "into" and verb_rel in ("convert", "turn", "transform"):
                    added_any |= _emit(subj, "produce", tgt)
        elif loc_ref is not None or dest_ref is not None:
            if obl_obj := _extract_object_label(loc_ref or dest_ref):
                added_any |= _emit(subj, verb_rel, obl_obj, mods_tup)

        return added_any

    if include_extended:
        blocks = preprocess_structured_document(text)
    else:
        raw_paras = [p for p in re.split(r"\n\s*\n+", text) if p.strip()] or [text]
        blocks = [
            DocumentBlock(text=p, section_topic="", block_kind="paragraph") for p in raw_paras
        ]

    prev_section_topic = ""
    prev_para_subject = ""
    prev_para_plural = ""

    for p_idx, block in enumerate(blocks):
        if block.section_topic != prev_section_topic:
            prev_section_topic = block.section_topic
            prev_para_subject = ""
            prev_para_plural = ""

        fallback_topic = (
            block.section_topic
            if block.section_topic and len(block.section_topic.split()) <= 4
            else ""
        )
        last_subject_raw = prev_para_subject or fallback_topic
        last_plural_subject_raw = prev_para_plural
        last_person_subject_raw = ""
        last_object_raw = ""

        raw_sentences: list[str] = []
        for s_raw in _split_sentences_safe(block.text):
            if include_extended and _detect_script_language(s_raw.strip()) not in ("si", "ta"):
                raw_sentences.extend(expand_sentence_structures(s_raw))
            else:
                raw_sentences.append(s_raw)

        for s_idx, raw_sent in enumerate(raw_sentences):
            raw_trimmed = raw_sent.strip()
            if not raw_trimmed:
                continue

            lang = _detect_script_language(raw_trimmed)
            if lang in ("si", "ta"):
                lang_parser = _get_parser(None, ontology_store=ontology_store, language=lang)
                _extract_clause_via_parser(
                    raw_trimmed,
                    raw_trimmed,
                    active_lang_parser=lang_parser,
                    paragraph_idx=p_idx,
                    sentence_idx=s_idx,
                )
                continue

            if _is_noisy_prose_line(raw_trimmed):
                continue

            if _HEDGE_RE.search(raw_trimmed):
                continue

            gm = _GLOSSARY_IS_A_RE.match(raw_trimmed)
            if gm:
                term = gm.group(1).strip()
                body = gm.group(2).strip()
                first = body.split()[0].lower() if body.split() else ""
                if term:
                    last_subject_raw = term
                    t_words = term.split()
                    if (
                        t_words[-1].lower().endswith("s")
                        and t_words[-1].lower() not in INVARIANT_S_NOUNS
                    ):
                        last_plural_subject_raw = term
                m_def = re.match(
                    r"^(?:is\s+(?:a|an)\s+|are\s+|(?:a|an)\s+)(.+)$", body, re.IGNORECASE
                )
                if m_def:
                    obj = _extract_head_from_np(m_def.group(1))
                    if obj and obj not in _GARBAGE_OBJ:
                        _add(
                            _singularize_basic(_clean_term(term)),
                            "is_a",
                            obj,
                            raw_trimmed[:120],
                            paragraph_idx=p_idx,
                            sentence_idx=s_idx,
                        )
                elif (
                    include_extended
                    and first
                    and first not in _GARBAGE_OBJ
                    and first not in {"if", "determines", "the", "must", "when"}
                ):
                    _extract_clause_via_parser(
                        f"{term} {body}",
                        raw_trimmed[:200],
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )
                continue

            sent = raw_trimmed.lstrip("#>-*` ")
            if len(sent) < 10 or len(sent) > max_len:
                continue

            sent_no_temp = _TEMPORAL_LEAD_RE.sub("", sent.strip()).strip()
            attrib_match = _ATTRIBUTION_RE.match(sent.strip()) or _ATTRIBUTION_RE.match(
                sent_no_temp
            )
            if attrib_match is not None:
                sent_clean = (attrib_match.group("body") or attrib_match.group("q") or sent).strip()
            else:
                sent_clean = (
                    _strip_intro_clause(sent) if include_extended else _INTRO_STRIP_RE.sub("", sent)
                )

            # Intra-paragraph & cross-paragraph pronoun / demonstrative / possessive coreference
            if include_extended:
                m_pron = re.match(r"^(it|he|she|they)\s+(.+)$", sent_clean, re.IGNORECASE)
                if m_pron:
                    pron = m_pron.group(1).lower()
                    if pron in ("he", "she"):
                        antecedent = last_person_subject_raw or last_subject_raw
                    elif pron == "they":
                        antecedent = last_plural_subject_raw or last_subject_raw
                    else:
                        antecedent = last_subject_raw or last_object_raw
                    if antecedent:
                        sent_clean = f"{antecedent} {m_pron.group(2)}"
                else:
                    m_dem = re.match(
                        r"^(this|these|such)(?:\s+([a-zA-Z][a-zA-Z0-9_-]{1,24}))?\s+"
                        r"((?:is|are|was|were|has|have|can|may|will|causes|requires|enables|"
                        r"contains|produces|converts|stores|allows|prevents|triggers|turns|"
                        r"breaks|moves|transfers|forms|uses|takes)\b.+)$",
                        sent_clean,
                        re.IGNORECASE,
                    )
                    if m_dem:
                        det = m_dem.group(1).lower()
                        antecedent = (
                            (last_plural_subject_raw or last_subject_raw)
                            if det == "these"
                            else (last_subject_raw or fallback_topic)
                        )
                        if antecedent:
                            sent_clean = f"{antecedent} {m_dem.group(3)}"
                    else:
                        m_poss = re.match(
                            r"^(its|their)\s+([a-zA-Z][a-zA-Z0-9_-]{1,28})\s+"
                            r"((?:is|are|contains|stores|produces|causes|requires|enables|"
                            r"converts|protects|regulates|controls|generates)\b.+)$",
                            sent_clean,
                            re.IGNORECASE,
                        )
                        if m_poss:
                            det_p = m_poss.group(1).lower()
                            part_noun = m_poss.group(2).strip()
                            antecedent = (
                                (last_plural_subject_raw or last_subject_raw)
                                if det_p == "their"
                                else (last_subject_raw or fallback_topic)
                            )
                            if antecedent:
                                sent_clean = f"{antecedent} {part_noun} {m_poss.group(3)}"

                sp_idx = sent_clean.find(" ")
                if sp_idx > 0:
                    head_part = sent_clean[:sp_idx]
                    tail_part = sent_clean[sp_idx:]
                    if last_object_raw and last_object_raw.lower() != head_part.lower():
                        tail_part = re.sub(
                            r"\b(?:it|them)\b",
                            last_object_raw,
                            tail_part,
                            flags=re.IGNORECASE,
                        )
                    if (
                        last_person_subject_raw
                        and last_person_subject_raw.lower() != head_part.lower()
                    ):
                        tail_part = re.sub(
                            r"\bhim\b",
                            last_person_subject_raw,
                            tail_part,
                            flags=re.IGNORECASE,
                        )
                        tail_part = re.sub(
                            r"\bher(?=\s*(?:$|[.,;!?]|\b(?:to|for|in|on|at|with|from|by|and|the|a|an)\b))",
                            last_person_subject_raw,
                            tail_part,
                            flags=re.IGNORECASE,
                        )
                    sent_clean = head_part + tail_part

            m_rc = re.match(
                r"^((?:the\s+|a\s+|an\s+)?[a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|are)\s+(.+?)\s+(?:that|which|who)\s+(.+)$",
                sent_clean,
                re.IGNORECASE,
            )
            if m_rc:
                subj_phrase = m_rc.group(1).strip()
                head_np = m_rc.group(2).strip()
                rel_vp = m_rc.group(3).strip()
                subj_clean = _singularize_basic(
                    _clean_term(re.sub(r"^(?:the|a|an)\s+", "", subj_phrase, flags=re.I))
                )
                obj_head = _extract_head_from_np(head_np)
                if subj_clean and obj_head and obj_head not in _GARBAGE_OBJ:
                    _add(
                        subj_clean,
                        "is_a",
                        obj_head,
                        sent,
                        modifiers=_extract_np_modifiers(head_np),
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )
                    last_subject_raw = subj_phrase
                _extract_clause_via_parser(
                    f"{subj_phrase} {rel_vp}",
                    sent,
                    paragraph_idx=p_idx,
                    sentence_idx=s_idx,
                )
                continue

            sub_clauses = (
                _split_coordinated_vps(sent_clean, active_parser)
                if include_extended
                else [sent_clean]
            )

            clause_matched = False
            for clause in sub_clauses:
                if _extract_clause_via_parser(
                    clause,
                    sent,
                    paragraph_idx=p_idx,
                    sentence_idx=s_idx,
                ):
                    clause_matched = True

            if not clause_matched and not _NEGATION_RE.search(sent_clean):
                m_isa = _IS_A_RE.match(sent_clean)
                if m_isa:
                    subj_words = [
                        w.lower() for w in re.findall(r"[a-zA-Z0-9_'-]+", m_isa.group(1).strip())
                    ]
                    subj = _singularize_basic(_clean_term(m_isa.group(1)))
                    obj = _extract_head_from_np(m_isa.group(2))
                    if (
                        subj
                        and obj
                        and subj != obj
                        and obj not in _GARBAGE_OBJ
                        and len(subj_words) <= 4
                        and not (_ISA_SUBJ_NOISE_WORDS & set(subj_words))
                    ):
                        if _add(
                            subj,
                            "is_a",
                            obj,
                            sent,
                            modifiers=_extract_np_modifiers(m_isa.group(2)),
                            paragraph_idx=p_idx,
                            sentence_idx=s_idx,
                        ):
                            clause_matched = True

                if not clause_matched:
                    for rel, pattern in (
                        ("causes", _CAUSES_RE),
                        ("requires", _REQUIRES_RE),
                        ("enables", _ENABLES_RE),
                    ):
                        m = pattern.match(sent_clean)
                        if m and _add(
                            m.group(1),
                            rel,
                            m.group(2),
                            sent,
                            paragraph_idx=p_idx,
                            sentence_idx=s_idx,
                        ):
                            clause_matched = True
                            break

            if clause_matched and found:
                parsed_last = active_parser.parse(sent_clean)
                s_ref = parsed_last.get_role(ThematicRole.THEME) or parsed_last.get_role(
                    ThematicRole.AGENT
                )
                cand_subj = (
                    (s_ref.raw_text or s_ref.concept_name or "").strip()
                    if s_ref is not None
                    else ""
                )
                if cand_subj:
                    raw_split = cand_subj.split()
                    cand_words = [
                        w for w in raw_split if w.lower() not in {"a", "an", "the", "this", "that"}
                    ]
                    if cand_words and cand_words[0].lower() not in _SKIP_SUBJECTS:
                        last_subject_raw = cand_subj
                        if (
                            raw_split[0][:1].isupper()
                            and raw_split[0].lower() not in {"a", "an", "the", "this", "that"}
                            and not (len(cand_words) == 1 and cand_words[0].lower().endswith("s"))
                        ):
                            last_person_subject_raw = cand_subj
                        if (
                            cand_words[-1].lower().endswith("s")
                            and cand_words[-1].lower() not in INVARIANT_S_NOUNS
                        ):
                            last_plural_subject_raw = cand_subj

                p_ref = parsed_last.get_role(ThematicRole.PATIENT)
                if p_ref is not None:
                    obj_cand = (p_ref.raw_text or p_ref.concept_name or "").strip()
                    if obj_cand and obj_cand.lower() not in _SKIP_SUBJECTS:
                        last_object_raw = obj_cand

            if not include_extended:
                continue

            if not clause_matched:
                if (m_rel := _REL_CLAUSE_ENABLES_RE.search(sent_clean)) is not None:
                    _add(
                        m_rel.group(1),
                        "enables",
                        m_rel.group(2),
                        sent,
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )
                elif (m_en := _ENABLES_RE.match(sent_clean)) is not None:
                    _add(
                        m_en.group(1),
                        "enables",
                        m_en.group(2),
                        sent,
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )

            for m_ex in _EXEMPLIFY_RE.finditer(sent_clean):
                ex_skip = {"many", "several", "various", "some", "these", "those", "the", "other"}
                head_words = [w for w in m_ex.group(1).strip().split() if w.lower() not in ex_skip]
                if not head_words:
                    continue
                head_singular = _singularize_basic("_".join(head_words).lower())
                head_tail = _singularize_basic(head_words[-1].lower())
                for item_raw in re.split(r",|\band\b|\bor\b", m_ex.group(2), flags=re.IGNORECASE):
                    iw = [
                        w
                        for w in item_raw.strip().strip(".,;:").split()
                        if w.lower() not in {"a", "an", "the", "both", "such", "other"}
                    ]
                    if not iw or len(iw) > 4:
                        continue
                    iterm = "_".join(iw).lower()
                    _add(
                        iterm, "is_a", head_singular, sent, paragraph_idx=p_idx, sentence_idx=s_idx
                    )
                    if head_tail != head_singular:
                        _add(
                            iterm, "is_a", head_tail, sent, paragraph_idx=p_idx, sentence_idx=s_idx
                        )

            for m_purp in _PURPOSE_RE.finditer(sent_clean):
                mw = [
                    w
                    for w in m_purp.group(1).strip().split()
                    if w.lower()
                    not in {"a", "an", "the", "many", "several", "design", "use", "apply"}
                ]
                if mw:
                    _add(
                        _singularize_basic("_".join(mw).lower()),
                        "enables",
                        m_purp.group(2),
                        sent,
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )

            if m_bec := re.match(r"^because\s+([^,]+),\s*(.+)$", sent.strip(), flags=re.IGNORECASE):
                stop_b = {"can", "may", "will", "be", "is", "are"}
                c1w = [
                    w.lower()
                    for w in re.findall(r"[a-zA-Z]+", m_bec.group(1))
                    if w.lower() not in _SKIP_SUBJECTS and w.lower() not in stop_b
                ]
                c2w = [
                    w.lower()
                    for w in re.findall(r"[a-zA-Z]+", m_bec.group(2))
                    if w.lower() not in _SKIP_SUBJECTS
                    and w.lower() not in (stop_b | {"to", "like", "and"})
                ]
                if c1w and len(c2w) >= 2:
                    _add(
                        c1w[0],
                        "causes",
                        c2w[1] if len(c2w) > 2 else c2w[0],
                        sent,
                        paragraph_idx=p_idx,
                        sentence_idx=s_idx,
                    )

        if last_subject_raw:
            prev_para_subject = last_subject_raw
            prev_para_plural = last_plural_subject_raw

    return found


_STATIC_RELATIONS = frozenset(
    {"is_a", "has_property", "causes", "requires", "enables", "below", "above", "near"}
)


def commit_propositions(
    propositions: list[ExtractedProposition],
    workspace: Any,
    *,
    ontology_store: Any | None = None,
    grant: Any | None = None,
    author: str = "t4_reading_curriculum",
    batch_size: int = 100,
    link_temporal_events: bool = True,
    strict: bool = False,
    epistemic_modality: Any | None = None,
    origin: IngestionOrigin = IngestionOrigin.TRUSTED_CURRICULUM,
    policy: IngestionWritePolicy | None = None,
    turn_context: Any | None = None,
    on_batch_prepare: Callable[[list[TransactionOperation]], Any] | None = None,
    on_batch_committed: Callable[[list[TransactionOperation], Any, Any], None] | None = None,
    on_store_committed: Callable[[dict[str, Any], str], None] | None = None,
    on_batch_precondition: Callable[[list[TransactionOperation], str], Any] | None = None,
    on_store_prepare: Callable[[dict[str, Any], str], None] | None = None,
    saga_metadata: dict[str, Any] | None = None,
    tenant_id: str | None = None,
) -> tuple[int, int, int]:
    """Commit extracted propositions into HCIR workspace & optional ontology store atomically.

    Commits HCIR graph batches first and only writes secondary ontology-store
    records when all graph batches succeed (preventing split-brain orphans).

    Returns ``(nodes_committed, edges_committed, store_hypernyms_added)``.
    When ``strict`` is True a rejected or raising batch raises
    ``HCIRPersistenceError`` instead of being silently skipped.
    """
    from hbllm.hcir.types import EpistemicModality

    if epistemic_modality is not None:
        mod_val = (
            epistemic_modality
            if isinstance(epistemic_modality, EpistemicModality)
            else EpistemicModality(str(epistemic_modality))
        )
        if mod_val in (
            EpistemicModality.FICTIONAL,
            EpistemicModality.EXTERNAL_DATA,
            EpistemicModality.HYPOTHETICAL,
        ):
            return (0, 0, 0)
    eff_policy = policy or IngestionWritePolicy.for_origin(origin)
    target_ws = (
        getattr(workspace, "persistent", None)
        if not hasattr(workspace, "commit_operations") and hasattr(workspace, "persistent")
        else workspace
    ) or workspace
    ws_tenant = str(
        getattr(target_ws, "tenant_id", "") or getattr(workspace, "tenant_id", "") or ""
    )
    if tenant_id and ws_tenant and ws_tenant != "default" and tenant_id != ws_tenant:
        raise PermissionError(
            f"Caller tenant_id={tenant_id!r} cannot override workspace tenant_id={ws_tenant!r}"
        )
    eff_tenant = tenant_id or ws_tenant or "default"
    node_scope = Scope(tenant_id=eff_tenant)
    node_ops: list[TransactionOperation] = []
    edge_ops: list[TransactionOperation] = []
    created_concepts: set[str] = set()
    seen_edge_ids: set[str] = set()
    ws_graph = getattr(target_ws, "graph", None)
    existing_edges = getattr(ws_graph, "edges", {})
    store_records: list[LexicalOntologyRecord] = []
    last_event_by_para: dict[tuple[str, int], tuple[int, str]] = {}
    effective_grant = (
        grant
        if grant is not None
        else (
            (getattr(workspace, "system_grant", None) or getattr(target_ws, "system_grant", None))
            if eff_policy.allow_system_grant_fallback
            else None
        )
    )

    def _qnode(nd: Any) -> None:
        node_ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=nd.id, node_data=nd.model_dump()
            )
        )

    def _queue_edge(eid: str, edge: HCIREdge, *, force_upsert: bool = False) -> None:
        if eid in seen_edge_ids:
            return
        seen_edge_ids.add(eid)
        op_type = (
            TransactionOp.UPSERT_EDGE
            if force_upsert or eid in existing_edges
            else TransactionOp.ADD_EDGE
        )
        edge_ops.append(
            TransactionOperation(
                op=op_type,
                edge_id=eid,
                edge_data=edge.model_dump(),
            )
        )

    edge_type_map = {
        "is_a": HCIREdgeType.GENERALIZES,
        "causes": HCIREdgeType.CAUSES,
        "requires": HCIREdgeType.REQUIRES,
        "enables": HCIREdgeType.CAUSES,
        "has_property": HCIREdgeType.SUPPORTS,
    }

    for prop in propositions:
        src_id = f"t4_concept_{prop.subject}"
        dst_id = f"t4_concept_{prop.obj}"
        for term, cid in ((prop.subject, src_id), (prop.obj, dst_id)):
            if cid not in created_concepts:
                created_concepts.add(cid)
                display = term.replace("_", " ")
                defn = ""
                if term == prop.subject and prop.relation == "is_a" and prop.polarity:
                    from hbllm.hcir.language.english.realizer import MASS_NOUNS

                    clean_obj = prop.obj.replace("_", " ").strip()
                    lower_obj = clean_obj.lower()
                    if (
                        lower_obj in MASS_NOUNS
                        or (clean_obj and clean_obj[0].isupper())
                        or lower_obj.startswith(("a ", "an ", "the "))
                    ):
                        art_pfx = ""
                    elif lower_obj and lower_obj[0] in "aeiou":
                        art_pfx = "an "
                    else:
                        art_pfx = "a "
                    defn = f"{art_pfx}{clean_obj} ({prop.sentence[:120]})"

                existing_node = ws_graph.get_node(cid) if ws_graph is not None else None
                existing_def = (
                    getattr(existing_node, "definition", None)
                    if existing_node is not None
                    else None
                )
                if existing_node is not None and not defn and existing_def:
                    continue
                _qnode(
                    ConceptNode(
                        id=cid,
                        label=display,
                        definition=defn,
                        domain="t4_reading_curriculum",
                        scope=node_scope,
                        tags=["t4_reading", display],
                    )
                )

        mod_dict: dict[str, Any] = {}
        adjs: list[str] = []
        for k, v in prop.modifiers:
            if k == "adj":
                adjs.append(v)
            else:
                mod_dict[k] = v
        if adjs:
            mod_dict["adj"] = adjs

        belief = BeliefNode(
            id=f"t4_belief_{prop.subject}_{prop.relation}_{prop.obj}",
            statement=f"{prop.subject.replace('_', ' ')} {prop.relation} {prop.obj.replace('_', ' ')}",
            confidence=0.88 if not prop.polarity else 0.82,
            scope=node_scope,
            tags=["t4_reading_curriculum", prop.relation, prop.source_file],
            properties={
                "source_file": prop.source_file,
                "sentence": prop.sentence,
                "language": prop.language,
                "polarity": prop.polarity,
                "temporal_scope": prop.temporal_scope,
                "attribution": prop.attribution,
                "modality": prop.modality,
                "span_start": prop.span_start,
                "span_end": prop.span_end,
                "observation_count": max(1, len(prop.observations)),
                "modifiers": mod_dict,
            },
        )
        _qnode(belief)

        def _make_edge(
            eid: str, etype: HCIREdgeType, src: str, dst: str, w: float, props_d: dict[str, Any]
        ) -> HCIREdge:
            return HCIREdge(
                id=eid, edge_type=etype, sources=[src], targets=[dst], weight=w, properties=props_d
            )

        is_neg = (not prop.polarity) or prop.relation.startswith("not_")
        base_props = {
            "source_file": prop.source_file,
            "relation": prop.relation,
            "language": prop.language,
            "polarity": not is_neg,
            "temporal_scope": prop.temporal_scope,
            "attribution": prop.attribution,
            "modality": prop.modality,
            "span_start": prop.span_start,
            "span_end": prop.span_end,
            "observation_count": max(1, len(prop.observations)),
            "modifiers": mod_dict,
            "sentence": prop.sentence,
        }
        if is_neg:
            pos_rel = prop.relation[4:] if prop.relation.startswith("not_") else prop.relation
            pos_eid = f"t4_{pos_rel}_{src_id}__{dst_id}"
            if pos_eid in existing_edges and pos_eid not in seen_edge_ids:
                seen_edge_ids.add(pos_eid)
                edge_ops.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=pos_eid))
            _queue_edge(
                f"t4_contradicts_{src_id}__{dst_id}__{prop.relation}",
                _make_edge(
                    f"t4_contradicts_{src_id}__{dst_id}__{prop.relation}",
                    HCIREdgeType.CONTRADICTS,
                    src_id,
                    dst_id,
                    0.95,
                    base_props,
                ),
                force_upsert=True,
            )
        else:
            edge_id = f"t4_{prop.relation}_{src_id}__{dst_id}"
            if edge_id not in existing_edges or mod_dict:
                _queue_edge(
                    edge_id,
                    _make_edge(
                        edge_id,
                        edge_type_map.get(prop.relation, HCIREdgeType.SUPPORTS),
                        src_id,
                        dst_id,
                        0.82,
                        base_props,
                    ),
                )

        if (recipient_term := str(mod_dict.get("recipient", "")).strip()) and not is_neg:
            rec_id = f"t4_concept_{recipient_term}"
            if rec_id not in created_concepts:
                created_concepts.add(rec_id)
                rec_display = recipient_term.replace("_", " ")
                if ws_graph is None or ws_graph.get_node(rec_id) is None:
                    _qnode(
                        ConceptNode(
                            id=rec_id,
                            label=rec_display,
                            definition="",
                            domain="t4_reading_curriculum",
                            scope=node_scope,
                            tags=["t4_reading", rec_display],
                        )
                    )
            rec_eid = f"t4_{prop.relation}_recipient_{src_id}__{rec_id}"
            _queue_edge(
                rec_eid,
                _make_edge(
                    rec_eid,
                    HCIREdgeType.SUPPORTS,
                    src_id,
                    rec_id,
                    0.82,
                    {
                        "source_file": prop.source_file,
                        "relation": f"{prop.relation}_recipient",
                        "polarity": True,
                        "sentence": prop.sentence[:160],
                    },
                ),
            )

        if (
            link_temporal_events
            and prop.polarity
            and not prop.relation.startswith(("not_", "located_"))
            and prop.relation not in _STATIC_RELATIONS
        ):
            para_key = (prop.source_file, prop.paragraph_idx)
            if (
                (prev_ev := last_event_by_para.get(para_key)) is not None
                and prop.sentence_idx > prev_ev[0]
                and prev_ev[1] != belief.id
            ):
                beid = f"t4_before_{prev_ev[1]}__{belief.id}"
                _queue_edge(
                    beid,
                    _make_edge(
                        beid,
                        HCIREdgeType.BEFORE,
                        prev_ev[1],
                        belief.id,
                        0.78,
                        {
                            "relation": "before",
                            "source_file": prop.source_file,
                            "paragraph_idx": prop.paragraph_idx,
                        },
                    ),
                )
            last_event_by_para[para_key] = (prop.sentence_idx, belief.id)

        if prop.relation == "is_a" and prop.polarity and prop.modality != "reported":
            store_records.append(
                LexicalOntologyRecord(
                    lemma=prop.subject.replace("_", " "),
                    pos="noun",
                    language=prop.language or "en",
                    definition=prop.sentence[:240],
                    hypernyms=(prop.obj.replace("_", " "),),
                    domain="t4_reading",
                )
            )

    def _commit_batches(ops_list: list[TransactionOperation]) -> tuple[int, bool]:
        import uuid

        cnt = 0
        all_ok = True
        for i in range(0, len(ops_list), batch_size):
            batch = ops_list[i : i + batch_size]
            step_tag = f"rc_{uuid.uuid4().hex[:8]}"
            prep_box: dict[str, Any] = {}
            prep_state: Any = None
            precond_fn = None
            if on_batch_precondition is not None:

                def _step_precond(
                    _b: list[TransactionOperation] = batch,
                    _tag: str = step_tag,
                    _box: dict[str, Any] = prep_box,
                ) -> None:
                    _box["entries"] = on_batch_precondition(_b, _tag)

                precond_fn = _step_precond
            elif on_batch_prepare is not None:
                prep_state = on_batch_prepare(batch)

            tx_meta = dict(saga_metadata or {})
            if saga_metadata:
                tx_meta["language_tx_step_tag"] = step_tag

            if turn_context is not None:
                from hbllm.hcir.language.core.turn_context import commit_language_operations

                tx = commit_language_operations(
                    target_ws,
                    batch,
                    turn_context=turn_context,
                    author=author,
                    capability_name="language.persistent_write",
                    grant=effective_grant,
                    metadata=tx_meta or None,
                    storage_precondition=precond_fn,
                )
            else:
                tx = target_ws.commit_operations(
                    batch,
                    author=author,
                    grant=effective_grant,
                    metadata=tx_meta or None,
                    storage_precondition=precond_fn,
                )
            if getattr(tx, "is_committed", False):
                final_prep = prep_box.get("entries", prep_state)
                if on_batch_committed is not None:
                    on_batch_committed(batch, final_prep, tx)
                cnt += len(batch)
            else:
                all_ok = False
                if strict:
                    from hbllm.hcir.kernel.contracts import HCIRPersistenceError

                    raise HCIRPersistenceError(
                        str(getattr(tx, "id", "") or ""),
                        str(getattr(tx, "rejection_reason", None) or "transaction rejected"),
                    )
        return cnt, all_ok

    nodes_committed, nodes_ok = _commit_batches(node_ops)
    edges_committed, edges_ok = _commit_batches(edge_ops)
    store_hypernyms_added = 0
    store_failed = False
    if (
        nodes_ok
        and edges_ok
        and ontology_store is not None
        and store_records
        and eff_policy.allow_ontology_store_write
    ):
        try:
            store_snaps: dict[str, Any] = {}
            want_snaps = bool(on_store_committed is not None or on_store_prepare is not None)
            if want_snaps and callable(getattr(ontology_store, "snapshot_records", None)):
                store_snaps = ontology_store.snapshot_records(store_records)
                if on_store_prepare is not None and store_snaps:
                    on_store_prepare(store_snaps, author)
            _, store_hypernyms_added = ontology_store.upsert_many(
                store_records,
                source=author,
                preserve_existing=True,
                snapshot_out=store_snaps if want_snaps else None,
            )
            if on_store_committed is not None and store_snaps:
                on_store_committed(store_snaps, author)
        except Exception as exc:
            store_failed = True
            logger.warning(
                "Ontology store write failed after graph commit (pending repair): %s", exc
            )
            if strict:
                from hbllm.hcir.kernel.contracts import HCIRPersistenceError

                raise HCIRPersistenceError("", f"ontology store write failed: {exc}") from exc
    if store_failed and ontology_store is not None:
        raw_t = getattr(target_ws, "tenant_id", None)
        eff_t = raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else "default"
        eff_s = _resolve_store_id(ontology_store)
        queue_pending_store_repair(store_records, tenant_id=eff_t, store_id=eff_s)

    return nodes_committed, edges_committed, store_hypernyms_added


@dataclass(frozen=True)
class ProceduralDefinition:
    """Structured procedural/definitional instruction extracted from reading prose."""

    verb: str
    param_noun: str
    step_clauses: list[str]
    source_file: str
    sentence: str


def extract_procedural_definitions(
    text: str, source_file: str = "reading"
) -> list[ProceduralDefinition]:
    """Extract definitional/procedural rules (e.g. 'To X a Y means to A and then B')."""
    rules = load_constructions_spec("en").get("lexical_rules", {})
    patterns = [re.compile(str(p), re.IGNORECASE) for p in rules.get("definitional_patterns", ())]
    if not patterns:
        return []
    out: list[ProceduralDefinition] = []
    seen: set[str] = set()
    for sent in _SENT_SPLIT_RE.split(text):
        clean = sent.strip().rstrip(".!?")
        if not clean:
            continue
        for pat in patterns:
            if (m := pat.match(clean)) is None:
                continue
            verb = _clean_term(m.group(1))
            param_noun = _clean_term(m.group(2))
            rhs = m.group(3).strip()
            if not verb or verb in seen or not rhs:
                break
            if _SAFE_PROCEDURE_METACHAR_RE.search(verb) or _SAFE_PROCEDURE_METACHAR_RE.search(rhs):
                continue
            if verb in _BANNED_PROCEDURE_VERBS:
                continue
            raw_steps = re.split(
                r"\s*,?\s*\b(?:and\s+then|then|and)\b\s*,?\s*", rhs, flags=re.IGNORECASE
            )
            steps = [s.strip() for s in raw_steps if s.strip()]
            unsafe_step = False
            for st in steps:
                st_tok = _clean_term(st.split(None, 1)[0])
                if not st_tok or st_tok in _BANNED_PROCEDURE_VERBS:
                    unsafe_step = True
                    break
            if steps and not unsafe_step:
                seen.add(verb)
                out.append(ProceduralDefinition(verb, param_noun, steps, source_file, clean))
            break
    return out


def _ins(op: Opcode, cost: int, **params: Any) -> Instruction:
    return Instruction(opcode=op, params=params, cost_estimate=cost)


def compile_procedural_definitions_to_ops(
    defs: Sequence[ProceduralDefinition],
    existing_graph: Any | None = None,
    *,
    tenant_id: str | None = None,
    author: str = "t4_reading_curriculum",
) -> list[TransactionOperation]:
    """Compile `ProceduralDefinition`s into homoiconic `SkillNode` + `ConstructionNode` ops."""
    articles = list(load_constructions_spec("en").get("lexical_rules", {}).get("articles", ()))
    known_skills: dict[str, str] = {}
    if existing_graph is not None:
        for n in existing_graph.nodes_by_type("skill"):
            if isinstance(n, SkillNode) and n.skill_name:
                known_skills[n.skill_name.lower()] = n.id
    for d in defs:
        known_skills.setdefault(d.verb.lower(), f"t4_skill_{d.verb.lower()}")

    ops: list[TransactionOperation] = []
    prov, scope = Provenance(created_by=author), Scope(tenant_id=tenant_id or "default")
    for d in defs:
        v = d.verb.lower()
        skill_id = known_skills[v]
        ins_list: list[Instruction] = [
            _ins(Opcode.UNIFY, 5, pattern={"id": "?target"}, bind="$r0"),
            _ins(Opcode.BRANCH, 0, condition="if_empty", register="$r0", target_label="t4_miss"),
        ]
        for clause in d.step_clauses:
            parts = clause.strip().lower().split(None, 1)
            sv = _clean_term(parts[0])
            sobj = parts[1].strip() if len(parts) > 1 else ""
            for art in articles:
                if sobj.startswith(art):
                    sobj = sobj[len(art) :].strip()
                    break
            tsk = known_skills.get(sv)
            if tsk and tsk != skill_id:
                ins_list.append(
                    _ins(
                        Opcode.CALL,
                        15,
                        skill_id=tsk,
                        args={"target": "$r0", "subject": sobj or d.param_noun},
                        bind="$r1",
                    )
                )
            else:
                ins_list.append(
                    _ins(
                        Opcode.EXECUTE,
                        25,
                        capability=f"motor.{sv}",
                        params={"action": sv, "target": "$r0", "subject": sobj},
                        bind="$r1",
                    )
                )
        if len(ins_list) <= 2:
            # No step clauses bound $r1: a RETURN of it would be unbound.
            continue
        ins_list.append(_ins(Opcode.RETURN, 0, **{"yield": ["$r1"]}))
        ins_list.append(
            Instruction(
                opcode=Opcode.RETURN, label="t4_miss", params={"yield": []}, cost_estimate=0
            )
        )
        stream_dump = InstructionStream(
            author=author, description=d.sentence, instructions=ins_list
        ).model_dump()
        tpl: list[dict[str, Any]] = [
            {
                "opcode": "UNIFY",
                "cost_estimate": 5,
                "params": {"pattern": {"id": "{target_ref}"}, "bind": "$r0"},
            },
            {
                "opcode": "BRANCH",
                "cost_estimate": 0,
                "params": {
                    "condition": "if_empty",
                    "register": "$r0",
                    "target_label": "cxn_miss",
                },
            },
            {
                "opcode": "CALL",
                "cost_estimate": 15,
                "params": {
                    "skill_id": skill_id,
                    "args": {"target": "$r0", "target_ref": "{target_ref}", "subject": "{subject}"},
                    "bind": "$r1",
                },
            },
            {"opcode": "RETURN", "params": {"yield": ["$r1"]}},
            {"opcode": "RETURN", "label": "cxn_miss", "params": {"yield": []}},
        ]
        nodes = (
            SkillNode(
                id=skill_id,
                skill_name=v,
                description=d.sentence,
                parameters=[
                    {"name": "target", "role": d.param_noun, "required": False, "default": None}
                ],
                precondition_pattern={"intent": v, "param": d.param_noun},
                postcondition_pattern={"intent": v, "target": "?target"},
                bytecode_stream=stream_dump,
                alpha_success=3.0,
                beta_failure=1.0,
                lifecycle=NodeLifecycle.ACTIVE,
                provenance=prov,
                scope=scope,
                tags=["t4_skill", v],
            ),
            ConstructionNode(
                id=f"t4_cxn_en_{v}",
                construction_name=f"learned_{v}",
                language="en",
                intent_type="act",
                syntactic_template="{action} {target}",
                trigger_tokens=[v],
                slot_constraints={"target": d.param_noun},
                semantic_mapping={
                    "default_action": v,
                    "description_template": f"Execute {v} on {{target_ref}}",
                },
                compiled_hcir_template=tpl,
                bytecode_stream=stream_dump,
                alpha_success=3.0,
                beta_failure=1.0,
                lifecycle=NodeLifecycle.ACTIVE,
                provenance=prov,
                scope=scope,
                tags=["t4_construction", v],
            ),
        )
        ops.extend(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=nd.id, node_data=nd.model_dump()
            )
            for nd in nodes
        )
    return ops


def commit_procedural_definitions(
    raw_text: str,
    workspace: Any,
    *,
    grant: Any | None = None,
    author: str = "t4_reading_curriculum",
    source_label: str = "reading",
    tenant_id: str | None = None,
    epistemic_modality: Any | None = None,
    origin: IngestionOrigin = IngestionOrigin.TRUSTED_CURRICULUM,
    policy: IngestionWritePolicy | None = None,
) -> int:
    """Extract and transactionally commit procedural definitions when allowed by IngestionWritePolicy."""
    from hbllm.hcir.types import EpistemicModality
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    eff_origin = origin
    if origin == IngestionOrigin.TRUSTED_CURRICULUM and source_label in (
        "dialogue_prose",
        "user_dialogue",
        "untrusted_dialogue",
        "external_web",
    ):
        eff_origin = IngestionOrigin.DIALOGUE_PROSE
    eff_policy = policy or IngestionWritePolicy.for_origin(eff_origin)
    if not eff_policy.allow_active_skills:
        logger.debug(
            "Blocked untrusted active skill/construction compilation from origin=%s source=%s",
            eff_origin.value,
            source_label,
        )
        return 0

    if epistemic_modality is not None:
        mod_val = (
            epistemic_modality
            if isinstance(epistemic_modality, EpistemicModality)
            else EpistemicModality(str(epistemic_modality))
        )
        if mod_val in (
            EpistemicModality.FICTIONAL,
            EpistemicModality.EXTERNAL_DATA,
            EpistemicModality.HYPOTHETICAL,
        ):
            return 0

    defs = extract_procedural_definitions(raw_text, source_file=source_label)
    if not defs:
        return 0
    is_tw = isinstance(workspace, TieredWorkspace)
    target_ws = workspace.persistent if is_tw else workspace
    tid = tenant_id or getattr(target_ws, "tenant_id", None)
    ops = compile_procedural_definitions_to_ops(
        defs, existing_graph=target_ws.graph, tenant_id=tid, author=author
    )
    if not ops:
        return 0
    effective_grant = (
        grant
        if grant is not None
        else (
            (workspace.system_grant if is_tw else None)
            if eff_policy.allow_system_grant_fallback
            else None
        )
    )
    res = target_ws.commit_operations(ops, author=author, grant=effective_grant, tenant_id=tid)
    return len(ops) if res.is_committed else 0


def _record_prop_tally(prop: ExtractedProposition, stats: ReadingCurriculumStats) -> None:
    if not prop.polarity or prop.relation.startswith("not_"):
        stats.relational_extracted += 1
    elif prop.relation == "is_a":
        stats.taxonomic_extracted += 1
    elif prop.relation in ("causes", "enables"):
        stats.causal_extracted += 1
    elif prop.relation == "requires":
        stats.dependency_extracted += 1
    else:
        stats.relational_extracted += 1


def _finalize_sample_props(
    props: Sequence[ExtractedProposition], stats: ReadingCurriculumStats
) -> None:
    for prop in props[:10]:
        stats.sample_propositions.append(
            {
                "subject": prop.subject,
                "relation": prop.relation,
                "object": prop.obj,
                "source": prop.source_file,
            }
        )


class ReadingCurriculumIngestor:
    """Ingests structured knowledge from docs/books into HCIR transactionally."""

    def ingest_directories(
        self,
        directories: list[Path | str],
        workspace: Any,
        *,
        ontology_store: Any | None = None,
        grant: Any | None = None,
        max_files: int = 100,
        max_propositions: int = 300,
        batch_size: int = 100,
    ) -> ReadingCurriculumStats:
        t0 = time.perf_counter()
        stats = ReadingCurriculumStats()
        propositions: list[ExtractedProposition] = []
        seen_global: set[tuple[str, str, str]] = set()
        raw_texts: list[tuple[str, str]] = []

        for raw_dir in directories:
            root = Path(raw_dir)
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if stats.files_read >= max_files or len(propositions) >= max_propositions:
                    break
                if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                stats.files_read += 1
                stats.sentences_scanned += len(_SENT_SPLIT_RE.split(text))
                raw_texts.append((path.name, text))
                for prop in extract_propositions_from_text(
                    text,
                    source_file=path.name,
                    include_extended=True,
                    ontology_store=ontology_store,
                ):
                    key = (prop.subject, prop.relation, prop.obj)
                    if key in seen_global:
                        continue
                    seen_global.add(key)
                    propositions.append(prop)
                    _record_prop_tally(prop, stats)
                    if len(propositions) >= max_propositions:
                        break

        nodes_committed, edges_committed, store_hypernyms_added = commit_propositions(
            propositions,
            workspace,
            ontology_store=ontology_store,
            grant=grant,
            author="t4_reading_curriculum",
            batch_size=batch_size,
        )
        proc_nodes = sum(
            commit_procedural_definitions(
                txt, workspace, grant=grant, author="t4_reading_curriculum", source_label=fname
            )
            for fname, txt in raw_texts
        )
        stats.nodes_committed = nodes_committed + proc_nodes
        stats.edges_committed, stats.store_hypernyms_added = edges_committed, store_hypernyms_added
        _finalize_sample_props(propositions, stats)
        stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    def ingest_book(
        self,
        text_or_path: Path | str,
        workspace: Any,
        *,
        ontology_store: Any | None = None,
        grant: Any | None = None,
        max_propositions: int = 500,
        batch_size: int = 100,
        source_name: str = "",
        tenant_id: str | None = None,
    ) -> ReadingCurriculumStats:
        """Read an entire book/text, consolidate by entity-salience, and commit chronologically."""
        t0 = time.perf_counter()
        stats = ReadingCurriculumStats()

        if isinstance(text_or_path, Path) or (
            isinstance(text_or_path, str)
            and "\n" not in text_or_path
            and len(text_or_path) < 512
            and Path(text_or_path).is_file()
        ):
            book_file = Path(text_or_path)
            raw_bytes = book_file.read_bytes()[:20_000_000]
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            stats.decode_errors += raw_text.count("\ufffd")
            label, stats.files_read = (
                source_name or book_file.name,
                1,
            )
        else:
            raw_text, label = str(text_or_path), source_name or "book_text"
            stats.files_read = 1 if raw_text.strip() else 0

        stats.sentences_scanned = len(_SENT_SPLIT_RE.split(raw_text))
        all_props: list[ExtractedProposition] = []
        seen_global: set[tuple[str, str, str]] = set()
        for prop in extract_propositions_from_text(
            raw_text, source_file=label, include_extended=True, ontology_store=ontology_store
        ):
            key = (prop.subject, prop.relation, prop.obj)
            if key not in seen_global:
                seen_global.add(key)
                all_props.append(prop)

        selected = all_props
        if len(all_props) > max_propositions:
            deg: dict[str, int] = {}
            for p_it in all_props:
                deg[p_it.subject] = deg.get(p_it.subject, 0) + 1
                deg[p_it.obj] = deg.get(p_it.obj, 0) + 1

            def _score(idx_prop: tuple[int, ExtractedProposition]) -> tuple[float, int]:
                idx, pel = idx_prop
                rel_w = (
                    3.0
                    if pel.relation in ("causes", "requires", "enables")
                    else 2.5
                    if pel.relation == "is_a"
                    else 1.5
                    if pel.modifiers
                    else 1.0
                )
                return (float(deg.get(pel.subject, 0) + deg.get(pel.obj, 0)) + rel_w, -idx)

            ranked = sorted(enumerate(all_props), key=_score, reverse=True)[:max_propositions]
            ranked.sort(key=lambda item: item[0])
            selected = [pel for _, pel in ranked]

        for prop in selected:
            _record_prop_tally(prop, stats)

        eff_tenant = tenant_id or str(getattr(workspace, "tenant_id", "") or "default")
        nodes_committed, edges_committed, store_hypernyms_added = commit_propositions(
            selected,
            workspace,
            ontology_store=ontology_store,
            grant=grant,
            author="t4_reading_curriculum",
            batch_size=batch_size,
            link_temporal_events=True,
            tenant_id=eff_tenant,
        )
        proc_nodes = commit_procedural_definitions(
            raw_text,
            workspace,
            grant=grant,
            author="t4_reading_curriculum",
            source_label=label,
            tenant_id=eff_tenant,
        )
        stats.nodes_committed = nodes_committed + proc_nodes
        stats.edges_committed, stats.store_hypernyms_added = edges_committed, store_hypernyms_added
        _finalize_sample_props(selected, stats)
        stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    def ingest_span_store(
        self,
        span_store: Any,
        workspace: Any,
        *,
        tenant_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        ontology_store: Any | None = None,
        grant: Any | None = None,
        max_propositions: int = 2000,
        batch_size: int = 100,
        resume_hashes: set[str] | None = None,
        audit_contradictions: bool = True,
        epistemic_modality: Any | None = None,
    ) -> ReadingCurriculumStats:
        """Stream persisted spans out-of-core (resumably) into HCIR without loading full corpora."""
        t0 = time.perf_counter()
        stats = ReadingCurriculumStats()
        target_ws = (
            getattr(workspace, "persistent", None)
            if not hasattr(workspace, "commit_operations") and hasattr(workspace, "persistent")
            else workspace
        ) or workspace

        seen_global: set[tuple[str, str, str]] = set()
        pending_props: list[ExtractedProposition] = []
        sample_props: list[ExtractedProposition] = []
        allowed_docs = set(doc_ids) if doc_ids is not None else None
        total_props = 0

        def _flush_batch() -> None:
            if not pending_props:
                return
            nc, ec, hc = commit_propositions(
                pending_props,
                target_ws,
                ontology_store=ontology_store,
                grant=grant,
                author="t4_reading_curriculum",
                batch_size=batch_size,
                link_temporal_events=True,
                epistemic_modality=epistemic_modality,
            )
            stats.nodes_committed += nc
            stats.edges_committed += ec
            stats.store_hypernyms_added += hc
            pending_props.clear()

        doc_pairs = (
            [(tenant_id or "default", did) for did in doc_ids]
            if doc_ids is not None and len(doc_ids) <= 5_000 and tenant_id is not None
            else span_store.list_all_documents()
        )
        for tid, did in doc_pairs:
            if tenant_id is not None and tid != tenant_id:
                continue
            if allowed_docs is not None and did not in allowed_docs:
                continue
            if total_props >= max_propositions:
                break
            stats.files_read += 1
            for sp in span_store.list_document_spans(tid, did):
                if total_props >= max_propositions:
                    break
                if resume_hashes is not None and sp.content_hash in resume_hashes:
                    stats.spans_skipped_resumed += 1
                    continue
                txt = span_store.read_span_text(tid, sp.span_id, include_overlap=False) or ""
                stats.spans_scanned += 1
                if not txt.strip():
                    if resume_hashes is not None:
                        resume_hashes.add(sp.content_hash)
                    continue
                stats.sentences_scanned += len(_SENT_SPLIT_RE.split(txt))
                source_tag = f"{did}#{sp.span_id}"
                for prop in extract_propositions_from_text(
                    txt,
                    source_file=source_tag,
                    include_extended=True,
                    ontology_store=ontology_store,
                ):
                    key = (prop.subject, prop.relation, prop.obj)
                    if key in seen_global:
                        continue
                    seen_global.add(key)
                    pending_props.append(prop)
                    sample_props.append(prop)
                    _record_prop_tally(prop, stats)
                    total_props += 1
                    if len(pending_props) >= batch_size:
                        _flush_batch()
                    if total_props >= max_propositions:
                        break
                stats.nodes_committed += commit_procedural_definitions(
                    txt,
                    target_ws,
                    grant=grant,
                    author="t4_reading_curriculum",
                    source_label=source_tag,
                    epistemic_modality=epistemic_modality,
                )
                if resume_hashes is not None:
                    resume_hashes.add(sp.content_hash)

        _flush_batch()

        if sample_props:
            try:
                from hbllm.hcir.language.synthesis_evolution import LanguageSynthesisLearner
                from hbllm.hcir.types import EpistemicModality

                synth_mod = (
                    epistemic_modality
                    if isinstance(epistemic_modality, EpistemicModality)
                    else (
                        EpistemicModality(str(epistemic_modality))
                        if epistemic_modality is not None
                        else EpistemicModality.FACTUAL
                    )
                )
                LanguageSynthesisLearner().mine_and_evolve(
                    target_ws,
                    sample_props[:500],
                    grant=grant,
                    tenant_id=tenant_id,
                    epistemic_modality=synth_mod,
                )
            except Exception as exc:
                logger.debug("Language synthesis evolution pass skipped: %s", exc)

        if audit_contradictions and hasattr(target_ws, "graph"):
            from hbllm.hcir.reasoning.operators.base import (
                CognitiveContext,
                FrozenGraphView,
                ProblemType,
                ReasoningProblem,
            )
            from hbllm.hcir.reasoning.operators.contradiction import ContradictionOperator

            view = FrozenGraphView.from_graph(target_ws.graph)
            prob = ReasoningProblem(
                problem_type=ProblemType.CONTRADICTION,
                description="Audit cross-span T4 curriculum beliefs for contradictions",
            )
            c_res = ContradictionOperator().execute(
                prob,
                CognitiveContext(
                    graph_view=view,
                    problem=prob,
                    scope=Scope(tenant_id=tenant_id or "default"),
                ),
            )
            c_found = int(c_res.conclusions.get("contradictions_found", 0) or 0)
            stats.contradictions_flagged = c_found
            if (
                c_found > 0
                and c_res.proposed_transitions
                and hasattr(target_ws, "commit_operations")
            ):
                try:
                    target_ws.commit_operations(
                        c_res.proposed_transitions,
                        author="t4_contradiction_audit",
                        grant=grant,
                    )
                except Exception as exc:
                    logger.debug("Optional contradiction commit skipped: %s", exc)

        _finalize_sample_props(sample_props, stats)
        stats.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return stats

    @staticmethod
    def _normalize_triple(subj: str, rel: str, obj: str) -> tuple[str, str, str]:
        return (
            re.sub(r"\s+", "_", subj.strip().lower()),
            re.sub(r"\s+", "_", rel.strip().lower()),
            re.sub(r"\s+", "_", obj.strip().lower()),
        )

    def evaluate_extraction_recall(
        self, annotated_samples: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compute precision, recall, and F1 against annotated ground-truth triples."""
        tot_exp = tot_ext = tot_match = 0
        per_sample: list[dict[str, Any]] = []
        for idx, sample in enumerate(annotated_samples):
            sid = str(sample.get("id", f"sample_{idx}"))
            expected = {
                self._normalize_triple(
                    str(it["subject"]) if isinstance(it, dict) else str(it[0]),
                    str(it["relation"]) if isinstance(it, dict) else str(it[1]),
                    str(it.get("object", it.get("obj", "")))
                    if isinstance(it, dict)
                    else str(it[2]),
                )
                for it in (sample.get("expected") or ())
            }
            extracted = {
                self._normalize_triple(p.subject, p.relation, p.obj)
                for p in extract_propositions_from_text(
                    str(sample.get("text", "")), source_file=sid
                )
            }
            n_exp, n_ext, n_m = len(expected), len(extracted), len(expected & extracted)
            tot_exp, tot_ext, tot_match = tot_exp + n_exp, tot_ext + n_ext, tot_match + n_m
            per_sample.append(
                {
                    "id": sid,
                    "expected": n_exp,
                    "extracted": n_ext,
                    "matched": n_m,
                    "precision": round(n_m / max(1, n_ext), 4),
                    "recall": round(n_m / max(1, n_exp), 4),
                    "missed": sorted(expected - extracted),
                }
            )
        prec, rec = tot_match / max(1, tot_ext), tot_match / max(1, tot_exp)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "matched": tot_match,
            "expected_count": tot_exp,
            "extracted_count": tot_ext,
            "per_sample": per_sample,
        }
