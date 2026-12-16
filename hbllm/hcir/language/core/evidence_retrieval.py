"""Support-Calibrated Hybrid Evidence Retrieval & Entailment Verification (LICC-025 / ADR 0021).

Separates lexical/hybrid retrieval relevance from factual answer support:
- Unicode-aware tokenization across Latin, Sinhala (``\\u0D80-\\u0DFF``), Tamil (``\\u0B80-\\u0BFF``),
  and mixed technical scripts without ASCII truncation
- Fail-closed tenant, project/ACL, principal/session, approval, and superseded-lifecycle checks
- Bounded-indexing disclosure via ``CoverageReport`` (no silent ``2000``-span truncation)
- Source freshness weighting and normalized duplicate-span/sentence collapse
- Query-specific entity-anchor, predicate, numeric/unit, and negation entailment verification
- Contradiction detection across competing sources on the same subject/aspect
- Clean separation between verbatim quotes (``[Source: doc_id (span_id)]``) and verified answers
"""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from hbllm.hcir.stores.span_store import ApprovalStatus, DocumentManifest, VerbatimSpan

_COMBINING_MARKS = frozenset({"Mn", "Mc", "Me"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।\u0964\u0965])\s+|\n+")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?:\s*[A-Za-z%°]+)?")

_EN_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "about",
    }
)

_SI_STOPWORDS = frozenset(
    {
        "මොකක්ද",
        "කුමක්ද",
        "කවුද",
        "කොහේද",
        "කොතැනද",
        "කවදාද",
        "ඇයි",
        "කෙසේද",
        "ද",
        "යනු",
        "ගැන",
        "පිළිබඳව",
        "පිළිබඳ",
        "වේ",
        "ඇත",
        "සඳහා",
        "සහ",
        "හෝ",
        "එය",
    }
)

_TA_STOPWORDS = frozenset(
    {
        "என்ன",
        "யார்",
        "எங்கே",
        "எப்போது",
        "ஏன்",
        "எப்படி",
        "பற்றி",
        "என்பது",
        "ஆகும்",
        "உள்ளது",
        "மற்றும்",
        "அல்லது",
        "அது",
        "இது",
    }
)

_STOPWORDS_ALL = _EN_STOPWORDS | _SI_STOPWORDS | _TA_STOPWORDS

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "none",
        "cannot",
        "can't",
        "cant",
        "won't",
        "wont",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "without",
        "false",
        "disabled",
        "prohibited",
        "forbidden",
        "නැත",
        "නොවේ",
        "නැහැ",
        "බැහැ",
        "இல்லை",
        "அல்ல",
        "முடியாது",
    }
)

_QUESTION_LEAD_WORDS = frozenset(
    {
        "what",
        "who",
        "where",
        "when",
        "why",
        "how",
        "which",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "should",
    }
)

_EN_ENTITY_PREP_RE = re.compile(
    r"\b(?:of|for|about|in|on|regarding|between)\s+([A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+){0,2})",
    re.IGNORECASE,
)


class SupportPolarity(StrEnum):
    """Per-evidence entailment status with respect to the user query."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    IRRELEVANT = "irrelevant"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class CoverageReport:
    """Explicit disclosure of span-index coverage vs total persisted spans."""

    total_tenant_spans: int
    eligible_spans: int
    indexed_spans: int
    complete: bool
    truncated_reason: str = ""


@dataclass(frozen=True)
class EvidenceSpanMatch:
    """Verified evidence sentence extracted from an out-of-core span."""

    span_id: str
    doc_id: str
    ordinal: int
    sentence: str
    verbatim_quote: str
    citation: str
    retrieval_score: float
    support_score: float
    polarity: SupportPolarity
    anchor_score: float
    aspect_overlap: float
    freshness_score: float
    duplicate_count: int = 1
    entailed_claims: tuple[str, ...] = ()
    missing_constraints: tuple[str, ...] = ()
    contradicted_claims: tuple[str, ...] = ()
    approval_status: str = "approved"
    project_id: str = "default"
    collection_id: str = "default"
    created_at: float = 0.0
    content_hash: str = ""
    dedup_signature: str = ""


@dataclass(frozen=True)
class VerifiedEvidenceBundle:
    """Support-calibrated evidence retrieval bundle separating hits from factual truth."""

    query_text: str
    language: str
    hits: tuple[EvidenceSpanMatch, ...]
    supporting_hits: tuple[EvidenceSpanMatch, ...]
    contradicting_hits: tuple[EvidenceSpanMatch, ...]
    rejected_distractors: tuple[EvidenceSpanMatch, ...]
    recall_score: float
    evidence_precision: float
    claim_entailment_score: float
    calibrated_confidence: float
    uncertainty: float
    is_known: bool
    is_contradicted: bool
    abstention_reason: str
    coverage: CoverageReport
    verbatim_quotes: tuple[str, ...]
    synthesized_answer: str
    citations: tuple[str, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def unicode_word_tokens(text: str) -> list[str]:
    """Tokenize Unicode text preserving Latin, Sinhala, Tamil, digits, and marks."""
    if not text:
        return []
    tokens: list[str] = []
    cur: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if ch in ("_", "-", "/") and cur:
            # Keep compound identifiers/hyphenated numbers only when alphanumeric follows;
            # break slashes into boundaries so paths don't swallow words.
            if ch == "/":
                tokens.append("".join(cur))
                cur.clear()
                continue
            cur.append(ch)
            continue
        if ch == "_" or ch.isalnum() or unicodedata.category(ch) in _COMBINING_MARKS:
            cur.append(ch)
        elif cur:
            tok = "".join(cur).strip("-_")
            if tok:
                tokens.append(tok)
            cur.clear()
    if cur:
        tok = "".join(cur).strip("-_")
        if tok:
            tokens.append(tok)
    return tokens


def _normalize_stem(token: str) -> str:
    low = unicodedata.normalize("NFC", token).lower().strip("-_")
    if not low:
        return ""
    if any(0x0D80 <= ord(c) <= 0x0DFF for c in low):
        for suf in ("යෙන්", "ගෙන්", "වලින්", "වලට", "වල", "යේ", "ගේ", "න්", "ට", "ත්", "ද"):
            if len(low) > len(suf) + 2 and low.endswith(suf):
                return low[: -len(suf)]
        return low
    if any(0x0B80 <= ord(c) <= 0x0BFF for c in low):
        for suf in ("இலிருந்து", "உக்காக", "உக்கு", "இன்", "இல்", "ஆல்", "ஐ", "கள்"):
            if len(low) > len(suf) + 2 and low.endswith(suf):
                return low[: -len(suf)]
        return low
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith("ing") and len(low) > 5:
        return low[:-3]
    if low.endswith("ed") and len(low) > 4:
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        return low[:-1]
    return low


def _extract_content_terms(
    text: str, *, include_stems: bool = True
) -> tuple[list[str], set[str], set[str]]:
    raw_toks = unicode_word_tokens(text)
    terms: list[str] = []
    seen: set[str] = set()
    negations: set[str] = set()
    for raw in raw_toks:
        low = raw.lower()
        if low in _NEGATION_TOKENS:
            negations.add(low)
            continue
        if low in _STOPWORDS_ALL or low in _QUESTION_LEAD_WORDS:
            continue
        if len(low) < 2 and not any(c.isdigit() for c in low):
            continue
        if low not in seen:
            seen.add(low)
            terms.append(low)
        if include_stems:
            stem = _normalize_stem(low)
            if stem and len(stem) >= 2 and stem not in _STOPWORDS_ALL and stem not in seen:
                seen.add(stem)
    return terms, seen, negations


def _extract_numeric_tokens(text: str) -> set[str]:
    vals: set[str] = set()
    for m in _NUMBER_TOKEN_RE.finditer(text):
        norm = re.sub(r"\s+", "", m.group(0).lower())
        if norm:
            vals.add(norm)
    return vals


def _extract_entity_anchors(
    query_text: str,
    *,
    target_subject: str | None = None,
    ontology_store: Any | None = None,
) -> tuple[set[str], set[str]]:
    """Identify primary entity/subject anchors vs non-entity aspect keywords."""
    anchors: set[str] = set()
    if target_subject and target_subject.strip():
        _, subj_set, _ = _extract_content_terms(target_subject)
        anchors.update(subj_set)

    # Capitalized entities (excluding sentence-initial question words) & code identifiers
    for idx, tok in enumerate(unicode_word_tokens(query_text)):
        low = tok.lower()
        if low in _STOPWORDS_ALL or low in _QUESTION_LEAD_WORDS:
            continue
        if "_" in tok or "::" in tok or any(ch.isdigit() for ch in tok):
            anchors.add(low)
            anchors.add(_normalize_stem(low))
        elif idx > 0 and tok[0].isupper():
            anchors.add(low)
            anchors.add(_normalize_stem(low))

    # English prepositional object heuristic: "melting point of titanium" -> titanium
    if not anchors:
        for m in _EN_ENTITY_PREP_RE.finditer(query_text):
            phrase = m.group(1).strip()
            _, p_terms, _ = _extract_content_terms(phrase)
            anchors.update(p_terms)

    # Fallback: for "What is X?" or short non-English noun queries, use final meaningful terms
    q_terms, _, _ = _extract_content_terms(query_text, include_stems=False)
    if not anchors and q_terms:
        has_non_latin = any(ord(c) > 0x024F for c in query_text)
        if has_non_latin:
            # In SOV languages (Sinhala/Tamil), topic/subject typically leads the sentence.
            anchors.add(q_terms[0])
            anchors.add(_normalize_stem(q_terms[0]))
        else:
            anchors.add(q_terms[-1])
            anchors.add(_normalize_stem(q_terms[-1]))

    # Strip empty strings
    anchors = {a for a in anchors if a and a not in _STOPWORDS_ALL}
    expanded_anchors = set(anchors)
    if ontology_store is not None:
        lookup_fn = getattr(ontology_store, "get_synonyms", None)
        if callable(lookup_fn):
            for a in list(anchors):
                for syn in lookup_fn(a)[:3]:
                    s_low = str(syn).lower().strip()
                    if s_low:
                        expanded_anchors.add(s_low)
    all_terms_ordered, all_set, _ = _extract_content_terms(query_text)
    aspects = {t for t in all_set if t not in expanded_anchors}
    if not aspects and len(all_terms_ordered) > 1:
        aspects = {t for t in all_terms_ordered if t not in anchors}
    return expanded_anchors, aspects


def _parse_temporal_epoch(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _compute_freshness_score(
    manifest: DocumentManifest | None, *, now_epoch: float | None = None
) -> float:
    if manifest is None:
        return 0.75
    now_ts = now_epoch if now_epoch is not None else time.time()
    best_ts: float | None = None
    for candidate in (manifest.effective_from, manifest.approved_at, manifest.ingested_at):
        parsed = _parse_temporal_epoch(candidate)
        if parsed is not None:
            best_ts = parsed
            break
    if best_ts is None and manifest.created_at:
        best_ts = float(manifest.created_at)
    if best_ts is None:
        return 0.75
    age_days = max(0.0, (now_ts - best_ts) / 86400.0)
    # Half-life of 365 days smoothly clamped to [0.35, 1.0]
    decay = math.exp(-age_days / 365.0)
    score = max(0.35, min(1.0, 0.35 + 0.65 * decay))
    if manifest.approval_status == ApprovalStatus.SUPERSEDED:
        score *= 0.25
    return round(score, 4)


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        cleaned = " ".join(raw.split()).strip()
        if len(cleaned) >= 4:
            out.append(cleaned)
    return out


def _dedup_signature(sentence: str) -> str:
    toks = [t.lower() for t in unicode_word_tokens(sentence)]
    return " ".join(toks)


def _principal_allowed(
    manifest: DocumentManifest,
    *,
    principal_id: str | None,
    session_id: str | None,
    authorized_project_ids: Sequence[str] | None,
) -> bool:
    if manifest.approval_status == ApprovalStatus.REJECTED:
        return False
    if authorized_project_ids is not None and manifest.project_id not in set(
        authorized_project_ids
    ):
        return False
    meta = manifest.doc_metadata or {}
    allowed_principals = meta.get("allowed_principals") or meta.get("acl_principals")
    if allowed_principals is not None:
        allowed_set = {str(p) for p in allowed_principals}
        if not principal_id or principal_id not in allowed_set:
            return False
    req_session = meta.get("session_id")
    if req_session is not None and str(req_session):
        if not session_id or str(session_id) != str(req_session):
            return False
    return True


def _extract_value_signature(sentence: str, shared_terms: set[str]) -> tuple[set[str], set[str]]:
    """Extract numeric values and distinct non-shared tail predicate terms for conflict check."""
    nums = _extract_numeric_tokens(sentence)
    _, s_terms, s_neg = _extract_content_terms(sentence)
    residual = {t for t in s_terms if t not in shared_terms and t not in _STOPWORDS_ALL}
    # Normalize booleans/states so "enabled" vs "disabled" or numeric mismatches stand out
    if s_neg:
        residual.add("__negated__")
    return nums, residual


def compute_retrieval_metrics(
    bundle: VerifiedEvidenceBundle,
    *,
    relevant_doc_ids: Sequence[str] = (),
    expected_answerable: bool = True,
    k: int = 5,
) -> dict[str, float]:
    """Measure Recall@k, MRR, evidence precision, claim entailment, and calibrated abstention."""
    rel_set = {str(d) for d in relevant_doc_ids if str(d).strip()}
    ranked = bundle.hits[: max(1, k)]
    recall_at_k = 0.0
    mrr = 0.0
    if rel_set and ranked:
        hit_docs = {h.doc_id for h in ranked}
        recall_at_k = len(hit_docs & rel_set) / float(len(rel_set))
        for idx, h in enumerate(ranked, 1):
            if h.doc_id in rel_set:
                mrr = 1.0 / float(idx)
                break
    elif not rel_set:
        recall_at_k = 1.0 if not expected_answerable else 0.0
        mrr = 1.0 if not expected_answerable else 0.0

    abstention_ok = 1.0 if ((not bundle.is_known) == (not expected_answerable)) else 0.0
    return {
        f"recall@{k}": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
        "evidence_precision": round(bundle.evidence_precision, 4),
        "claim_entailment": round(bundle.claim_entailment_score, 4),
        "calibrated_abstention": round(abstention_ok, 4),
    }


class VerifiedEvidenceRetriever:
    """Support-calibrated hybrid retriever over ISpanStore + HybridSpanIndex."""

    def __init__(
        self,
        *,
        span_store: Any | None,
        hybrid_index: Any | None,
        ontology_store: Any | None = None,
        max_lazy_index_spans: int = 50_000,
    ) -> None:
        self._span_store = span_store
        self._hybrid_index = hybrid_index
        self._ontology_store = ontology_store
        self._max_lazy_index_spans = max(1, int(max_lazy_index_spans))

    def ensure_indexed(
        self,
        *,
        tenant_id: str,
        project_id: str | None = None,
        collection_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
        as_of_date: str | None = None,
        include_superseded: bool = False,
        principal_id: str | None = None,
        session_id: str | None = None,
    ) -> tuple[list[DocumentManifest], CoverageReport]:
        """Ensure authorized spans are indexed lazily in batches and return explicit coverage."""
        if self._span_store is None or self._hybrid_index is None:
            return [], CoverageReport(
                total_tenant_spans=0,
                eligible_spans=0,
                indexed_spans=0,
                complete=True,
            )

        all_tenant_docs = self._span_store.list_documents(tenant_id, include_superseded=True)
        total_tenant_spans = sum(max(0, int(m.span_count)) for m in all_tenant_docs)

        try:
            scoped_docs = self._span_store.list_documents(
                tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                as_of_date=as_of_date,
                include_superseded=include_superseded,
            )
        except PermissionError:
            return [], CoverageReport(
                total_tenant_spans=total_tenant_spans,
                eligible_spans=0,
                indexed_spans=0,
                complete=False,
                truncated_reason="Unauthorized project scope.",
            )

        eligible_docs = [
            m
            for m in scoped_docs
            if _principal_allowed(
                m,
                principal_id=principal_id,
                session_id=session_id,
                authorized_project_ids=authorized_project_ids,
            )
        ]
        eligible_spans = sum(max(0, int(m.span_count)) for m in eligible_docs)
        tracked_doc_spans = getattr(self._hybrid_index, "_doc_spans", {})

        indexed_spans = 0
        pending_batch: list[tuple[str, str, str, int, str, Sequence[str], Sequence[str]]] = []
        truncated = False

        for manifest in eligible_docs:
            existing_set = tracked_doc_spans.get((tenant_id, manifest.doc_id))
            if existing_set and len(existing_set) >= manifest.span_count:
                indexed_spans += len(existing_set)
                continue

            doc_spans: list[VerbatimSpan] = self._span_store.list_document_spans(
                tenant_id, manifest.doc_id
            )
            for sp in doc_spans:
                if existing_set and sp.span_id in existing_set:
                    indexed_spans += 1
                    continue
                if indexed_spans + len(pending_batch) >= self._max_lazy_index_spans:
                    truncated = True
                    break
                raw_bytes = self._span_store.read_span_bytes(
                    tenant_id, sp.span_id, include_overlap=True
                )
                if raw_bytes:
                    pending_batch.append(
                        (
                            tenant_id,
                            sp.span_id,
                            manifest.doc_id,
                            sp.ordinal,
                            raw_bytes.decode("utf-8", errors="replace"),
                            sp.symbols,
                            sp.section_path,
                        )
                    )
                if len(pending_batch) >= 500:
                    self._hybrid_index.upsert_spans_batch(pending_batch)
                    indexed_spans += len(pending_batch)
                    pending_batch.clear()
            if truncated:
                break

        if pending_batch:
            self._hybrid_index.upsert_spans_batch(pending_batch)
            indexed_spans += len(pending_batch)
            pending_batch.clear()

        complete = not truncated and indexed_spans >= eligible_spans
        reason = (
            ""
            if complete
            else (
                f"Bounded span index coverage: indexed {indexed_spans} of "
                f"{eligible_spans} eligible spans (limit={self._max_lazy_index_spans})."
            )
        )
        return eligible_docs, CoverageReport(
            total_tenant_spans=total_tenant_spans,
            eligible_spans=eligible_spans,
            indexed_spans=indexed_spans,
            complete=complete,
            truncated_reason=reason,
        )

    def retrieve(
        self,
        query_text: str,
        *,
        tenant_id: str = "default",
        language: str = "en",
        target_subject: str | None = None,
        meaning_ir: Any | None = None,
        project_id: str | None = None,
        collection_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
        as_of_date: str | None = None,
        include_superseded: bool = False,
        principal_id: str | None = None,
        session_id: str | None = None,
        top_k: int = 8,
        min_support_threshold: float = 0.42,
        quote_only: bool = False,
        require_anchor_match: bool = True,
    ) -> VerifiedEvidenceBundle:
        """Retrieve spans, verify query-specific entailment, detect conflicts, and calibrate truth."""
        clean_query = " ".join((query_text or "").split()).strip()
        if not clean_query or self._span_store is None or self._hybrid_index is None:
            cov = CoverageReport(0, 0, 0, True, "No span store or query available.")
            return VerifiedEvidenceBundle(
                query_text=clean_query,
                language=language,
                hits=(),
                supporting_hits=(),
                contradicting_hits=(),
                rejected_distractors=(),
                recall_score=0.0,
                evidence_precision=0.0,
                claim_entailment_score=0.0,
                calibrated_confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                is_contradicted=False,
                abstention_reason="No evidence store available.",
                coverage=cov,
                verbatim_quotes=(),
                synthesized_answer="",
                citations=(),
            )

        eligible_docs, coverage = self.ensure_indexed(
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
            principal_id=principal_id,
            session_id=session_id,
        )
        if not eligible_docs:
            reason = (
                coverage.truncated_reason or "No authorized non-superseded documents available."
            )
            return VerifiedEvidenceBundle(
                query_text=clean_query,
                language=language,
                hits=(),
                supporting_hits=(),
                contradicting_hits=(),
                rejected_distractors=(),
                recall_score=0.0,
                evidence_precision=0.0,
                claim_entailment_score=0.0,
                calibrated_confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                is_contradicted=False,
                abstention_reason=reason,
                coverage=coverage,
                verbatim_quotes=(),
                synthesized_answer="",
                citations=(),
            )

        allowed_doc_map: dict[str, DocumentManifest] = {m.doc_id: m for m in eligible_docs}
        allowed_doc_ids = list(allowed_doc_map.keys())

        q_terms_ordered, q_term_set, q_negations = _extract_content_terms(clean_query)
        anchor_terms, aspect_terms = _extract_entity_anchors(
            clean_query,
            target_subject=target_subject,
            ontology_store=self._ontology_store,
        )
        if meaning_ir is not None and not anchor_terms:
            ir_subjs = getattr(meaning_ir, "subject_terms", None) or ()
            anchor_terms = {str(x).lower() for x in ir_subjs if str(x).strip()}
        q_numbers = _extract_numeric_tokens(clean_query)

        # Expand query tokens with cleaned terms + stems/synonyms for Unicode/multi-script matching
        search_tokens = list(dict.fromkeys(unicode_word_tokens(clean_query)))
        if self._ontology_store is not None and hasattr(self._ontology_store, "get_synonyms"):
            for t in q_terms_ordered[:4]:
                for syn in self._ontology_store.get_synonyms(t)[:2]:
                    s_clean = str(syn).strip()
                    if s_clean and s_clean not in search_tokens:
                        search_tokens.append(s_clean)
        effective_query = " ".join(search_tokens) if search_tokens else clean_query

        raw_hits = self._hybrid_index.query(
            tenant_id=tenant_id,
            query_text=effective_query,
            top_k=max(top_k * 3, 24),
            doc_ids=allowed_doc_ids,
        )
        # Fallback retry with distilled content terms if verbose query misses strict AND thresholds
        if not raw_hits and q_terms_ordered:
            raw_hits = self._hybrid_index.query(
                tenant_id=tenant_id,
                query_text=" ".join(q_terms_ordered),
                top_k=max(top_k * 3, 24),
                doc_ids=allowed_doc_ids,
            )

        if not raw_hits:
            return VerifiedEvidenceBundle(
                query_text=clean_query,
                language=language,
                hits=(),
                supporting_hits=(),
                contradicting_hits=(),
                rejected_distractors=(),
                recall_score=0.0,
                evidence_precision=0.0,
                claim_entailment_score=0.0,
                calibrated_confidence=0.05,
                uncertainty=0.95,
                is_known=False,
                is_contradicted=False,
                abstention_reason="No matching spans found in authorized corpus.",
                coverage=coverage,
                verbatim_quotes=(),
                synthesized_answer="",
                citations=(),
            )

        max_ret_score = max((float(h.score) for h in raw_hits), default=1.0) or 1.0
        seen_signatures: dict[str, int] = {}
        raw_candidates: list[EvidenceSpanMatch] = []

        for h in raw_hits:
            if h.tenant_id != tenant_id:
                continue
            manifest = allowed_doc_map.get(h.doc_id)
            if manifest is None:
                continue
            raw_bytes = self._span_store.read_span_bytes(tenant_id, h.span_id, include_overlap=True)
            if not raw_bytes:
                continue
            span_text = raw_bytes.decode("utf-8", errors="replace")
            freshness = _compute_freshness_score(manifest)
            norm_ret = min(1.0, max(0.0, float(h.score) / max_ret_score))

            for sent in _split_sentences(span_text):
                sig = _dedup_signature(sent)
                if not sig:
                    continue
                if sig in seen_signatures:
                    idx_prev = seen_signatures[sig]
                    prev = raw_candidates[idx_prev]
                    raw_candidates[idx_prev] = EvidenceSpanMatch(
                        **{
                            **prev.__dict__,
                            "duplicate_count": prev.duplicate_count + 1,
                        }
                    )
                    continue

                _, sent_terms, sent_negs = _extract_content_terms(sent)
                sent_numbers = _extract_numeric_tokens(sent)

                # Anchor alignment
                if anchor_terms:
                    anchor_hits = len(anchor_terms & sent_terms)
                    anchor_score = min(1.0, anchor_hits / max(1, min(len(anchor_terms), 2)))
                else:
                    anchor_score = 1.0

                # Aspect coverage (relation/predicate keywords not in entity anchor)
                if aspect_terms:
                    aspect_overlap = len(aspect_terms & sent_terms) / float(len(aspect_terms))
                else:
                    aspect_overlap = len(q_term_set & sent_terms) / float(max(1, len(q_term_set)))

                # Numeric/quantity verification if query asserts/asks a specific number
                missing: list[str] = []
                contradicted: list[str] = []
                if q_numbers and sent_numbers:
                    if not (q_numbers & sent_numbers):
                        contradicted.append(
                            f"numeric mismatch (query={sorted(q_numbers)}, span={sorted(sent_numbers)})"
                        )

                # Polarity check when query carries explicit affirmative verification vs span negation
                is_yesno_q = clean_query.lower().startswith(
                    ("is ", "are ", "does ", "do ", "can ", "did ", "was ", "were ")
                )
                if is_yesno_q and bool(sent_negs) != bool(q_negations) and anchor_score >= 0.5:
                    if aspect_overlap >= 0.35:
                        contradicted.append("polarity negation conflict")

                if require_anchor_match and anchor_terms and anchor_score <= 0.0:
                    polarity = SupportPolarity.IRRELEVANT
                    missing.append(f"missing entity anchor: {sorted(anchor_terms)[:3]}")
                    support_score = 0.0
                elif contradicted:
                    polarity = SupportPolarity.CONTRADICTS
                    support_score = max(
                        0.0,
                        (0.45 * anchor_score + 0.35 * aspect_overlap + 0.20 * freshness),
                    )
                else:
                    total_cov = (
                        0.55 * anchor_score + 0.45 * aspect_overlap
                        if aspect_terms
                        else anchor_score
                    )
                    support_score = round(
                        min(1.0, total_cov * (0.70 + 0.30 * freshness) * (0.75 + 0.25 * norm_ret)),
                        4,
                    )
                    if support_score >= min_support_threshold and (
                        not require_anchor_match or not anchor_terms or anchor_score >= 0.5
                    ):
                        polarity = SupportPolarity.SUPPORTS
                    else:
                        polarity = SupportPolarity.INSUFFICIENT
                        missing.append(
                            f"insufficient query entailment (support={support_score:.2f} < {min_support_threshold:.2f})"
                        )

                citation = f"[Source: {h.doc_id} ({h.span_id})]"
                match = EvidenceSpanMatch(
                    span_id=h.span_id,
                    doc_id=h.doc_id,
                    ordinal=h.ordinal,
                    sentence=sent,
                    verbatim_quote=f'"{sent}" {citation}',
                    citation=citation,
                    retrieval_score=round(norm_ret, 4),
                    support_score=round(support_score, 4),
                    polarity=polarity,
                    anchor_score=round(anchor_score, 4),
                    aspect_overlap=round(aspect_overlap, 4),
                    freshness_score=freshness,
                    duplicate_count=1,
                    entailed_claims=(sent,) if polarity == SupportPolarity.SUPPORTS else (),
                    missing_constraints=tuple(missing),
                    contradicted_claims=tuple(contradicted),
                    approval_status=manifest.approval_status.value,
                    project_id=manifest.project_id,
                    collection_id=manifest.collection_id,
                    created_at=float(manifest.created_at),
                    content_hash=manifest.content_hash,
                    dedup_signature=sig,
                )
                seen_signatures[sig] = len(raw_candidates)
                raw_candidates.append(match)

        # Inter-evidence contradiction detection across supporting candidates sharing anchor+aspect
        supporting = [c for c in raw_candidates if c.polarity == SupportPolarity.SUPPORTS]
        supporting.sort(
            key=lambda m: (m.support_score, m.freshness_score, m.retrieval_score),
            reverse=True,
        )
        contradicting = [c for c in raw_candidates if c.polarity == SupportPolarity.CONTRADICTS]
        distractors = [
            c
            for c in raw_candidates
            if c.polarity in (SupportPolarity.IRRELEVANT, SupportPolarity.INSUFFICIENT)
        ]

        shared_q = anchor_terms | aspect_terms
        conflict_pairs_detected = False
        if len(supporting) >= 2:
            top_nums, top_res = _extract_value_signature(supporting[0].sentence, shared_q)
            for other in supporting[1:]:
                if other.doc_id == supporting[0].doc_id and other.span_id == supporting[0].span_id:
                    continue
                o_nums, o_res = _extract_value_signature(other.sentence, shared_q)
                num_conflict = bool(top_nums and o_nums and top_nums != o_nums)
                neg_conflict = ("__negated__" in top_res) != ("__negated__" in o_res) and (
                    other.aspect_overlap >= 0.45 and supporting[0].aspect_overlap >= 0.45
                )
                if num_conflict or neg_conflict:
                    conflict_pairs_detected = True
                    contradicting.append(
                        EvidenceSpanMatch(
                            **{
                                **other.__dict__,
                                "polarity": SupportPolarity.CONTRADICTS,
                                "contradicted_claims": (
                                    f"conflicts with {supporting[0].doc_id} ({supporting[0].span_id})",
                                ),
                            }
                        )
                    )

        if conflict_pairs_detected:
            # Remove promoted conflict items from clean supporting list
            c_ids = {(c.doc_id, c.span_id, c.dedup_signature) for c in contradicting}
            supporting = [
                s for s in supporting if (s.doc_id, s.span_id, s.dedup_signature) not in c_ids
            ]

        all_ranked = sorted(
            [*supporting, *contradicting, *distractors],
            key=lambda m: (
                1
                if m.polarity == SupportPolarity.SUPPORTS
                else (0 if m.polarity == SupportPolarity.CONTRADICTS else -1),
                m.support_score,
                m.freshness_score,
                m.retrieval_score,
            ),
            reverse=True,
        )[: max(1, top_k)]

        is_contradicted = bool(contradicting)
        total_eval = max(1, len(all_ranked))
        evidence_precision = len(supporting) / float(total_eval)
        top_support = supporting[0].support_score if supporting else 0.0
        unique_support_docs = len({m.doc_id for m in supporting})
        recall_proxy = min(1.0, len(supporting) / float(max(1, min(top_k, 3))))

        if is_contradicted:
            is_known = False
            calibrated_conf = round(max(0.15, min(0.40, 0.35 * max(top_support, 0.5))), 4)
            abstention_reason = "Conflicting evidence found across retrieved sources; manual or fresher resolution required."
        elif not supporting:
            is_known = False
            calibrated_conf = round(
                min(0.25, 0.20 * max((d.support_score for d in distractors), default=0.0)),
                4,
            )
            abstention_reason = (
                coverage.truncated_reason
                or "Retrieved passages do not entail the query's entity or constraints."
            )
        else:
            is_known = True
            calibrated_conf = round(
                min(0.95, 0.45 + 0.38 * top_support + 0.06 * min(3, unique_support_docs - 1)),
                4,
            )
            abstention_reason = coverage.truncated_reason

        selected_quotes = tuple(
            m.verbatim_quote for m in (supporting[:3] if supporting else contradicting[:2])
        )
        citations = tuple(
            dict.fromkeys(m.citation for m in (supporting[:3] if supporting else contradicting[:2]))
        )

        if is_contradicted:
            conflict_lines = [
                f"{m.sentence} {m.citation}" for m in (supporting[:1] + contradicting[:2])
            ]
            synthesized = "Conflicting evidence detected across sources: " + " | ".join(
                conflict_lines
            )
        elif quote_only and selected_quotes:
            synthesized = "\n".join(selected_quotes)
        elif supporting:
            top_sents = supporting[:2]
            synthesized = " ".join(f"{m.sentence} {m.citation}" for m in top_sents)
            if not coverage.complete and coverage.truncated_reason:
                synthesized = f"{synthesized} [Note: {coverage.truncated_reason}]"
        else:
            synthesized = ""

        return VerifiedEvidenceBundle(
            query_text=clean_query,
            language=language,
            hits=tuple(all_ranked),
            supporting_hits=tuple(supporting[:top_k]),
            contradicting_hits=tuple(contradicting[:top_k]),
            rejected_distractors=tuple(distractors[:top_k]),
            recall_score=round(recall_proxy, 4),
            evidence_precision=round(evidence_precision, 4),
            claim_entailment_score=round(top_support, 4),
            calibrated_confidence=calibrated_conf,
            uncertainty=round(max(0.0, min(1.0, 1.0 - calibrated_conf)), 4),
            is_known=is_known,
            is_contradicted=is_contradicted,
            abstention_reason=abstention_reason,
            coverage=coverage,
            verbatim_quotes=selected_quotes,
            synthesized_answer=synthesized,
            citations=citations,
            diagnostics={
                "anchor_terms": sorted(anchor_terms),
                "aspect_terms": sorted(aspect_terms),
                "unique_supporting_docs": unique_support_docs,
                "duplicate_collapsed": sum(max(0, m.duplicate_count - 1) for m in raw_candidates),
            },
        )


__all__ = [
    "CoverageReport",
    "EvidenceSpanMatch",
    "SupportPolarity",
    "VerifiedEvidenceBundle",
    "VerifiedEvidenceRetriever",
    "compute_retrieval_metrics",
    "unicode_word_tokens",
]
