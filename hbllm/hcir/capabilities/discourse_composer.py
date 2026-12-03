"""Pure-HCIR Discourse & Narrative Composer (zero LLMs).

Synthesizes connected multi-paragraph narratives, essays, and summaries from:
  1. ``TieredWorkspace.persistent`` & ``LexicalOntologyStore`` via ``ConceptExplainer``
  2. Grounded verbatim span excerpts retrieved from ``ISpanStore`` & ``HybridSpanIndex``

All claims remain strictly grounded in ingested HCIR knowledge and spans with
explicit provenance citations when source documents are present.
"""

from __future__ import annotations

import re
from typing import Any

_STYLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "narrative": ("story", "tale", "narrative", "fiction"),
    "summary": ("summary", "overview", "brief"),
    "essay": ("essay", "article", "report", "composition"),
}
_WRAPPER_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:write|compose|draft|create|tell)\s+"
    r"(?:me\s+)?(?:(?:a|an|the)\s+)?(?:short\s+|brief\s+|creative\s+|detailed\s+)*"
    r"(?:story|tale|narrative|essay|article|report|summary|overview|piece)\s+"
    r"(?:about|on|of|for|regarding)\s+",
    re.IGNORECASE,
)
_LEADING_PREP_RE = re.compile(
    r"^\s*(?:about|on|regarding|for|of)\s+(?:(?:the|a|an)\s+)?",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset(
    "the a an and or of in on at to for with by from is are was were as it its that this".split()
)


def extract_topic_and_style(
    raw_text: str,
    *,
    patient: str = "",
    destination: str = "",
    theme: str = "",
) -> tuple[str, str]:
    """Infer composition ``(topic, style)`` from parsed command roles and raw text."""
    combined = f"{patient} {raw_text}".lower()
    style = "expository"
    for style_name, cues in _STYLE_KEYWORDS.items():
        if any(cue in combined for cue in cues):
            style = style_name
            break

    topic = ""
    if destination and destination.strip():
        topic = _LEADING_PREP_RE.sub("", destination.strip()).strip()
    if not topic:
        stripped = _WRAPPER_PREFIX_RE.sub("", raw_text.strip())
        if stripped and stripped.lower() != raw_text.strip().lower():
            topic = _LEADING_PREP_RE.sub("", stripped).strip()
    if not topic:
        for cand in (theme, patient):
            c = cand.strip()
            if c and not any(cue in c.lower() for cues in _STYLE_KEYWORDS.values() for cue in cues):
                topic = _LEADING_PREP_RE.sub("", c).strip()
                break
    if not topic:
        topic = _LEADING_PREP_RE.sub("", raw_text.strip()).strip()

    topic = re.sub(r"^(?:the|a|an)\s+", "", topic.rstrip("?.!"), flags=re.IGNORECASE).strip()
    return topic, style


class DiscourseComposer:
    """Symbolic multi-beat discourse planner backed by HCIR knowledge and out-of-core spans."""

    def __init__(
        self,
        *,
        tiered_workspace: Any | None = None,
        ontology_store: Any | None = None,
        span_store: Any | None = None,
        hybrid_span_index: Any | None = None,
    ) -> None:
        self._tiered_workspace = tiered_workspace
        self._ontology_store = ontology_store
        self._span_store = span_store
        self._hybrid_span_index = hybrid_span_index

    def _retrieve_grounded_sentences(
        self,
        topic: str,
        *,
        tenant_id: str,
        max_sentences: int = 4,
    ) -> tuple[list[str], list[str]]:
        if self._span_store is None or self._hybrid_span_index is None or not topic:
            return [], []

        if self._hybrid_span_index.span_count(tenant_id) == 0:
            loaded = 0
            for tid, did in self._span_store.list_all_documents():
                if tid != tenant_id:
                    continue
                for sp in self._span_store.list_document_spans(tid, did):
                    txt = (
                        self._span_store.read_span_text(tid, sp.span_id, include_overlap=False)
                        or ""
                    )
                    if not txt.strip():
                        continue
                    self._hybrid_span_index.upsert_span(
                        tenant_id=tid,
                        span_id=sp.span_id,
                        doc_id=sp.doc_id,
                        ordinal=sp.ordinal,
                        text=txt,
                        symbols=sp.symbols,
                        section_path=sp.section_path,
                    )
                    loaded += 1
                    if loaded >= 2000:
                        break
                if loaded >= 2000:
                    break

        raw_toks = re.findall(r"[a-zA-Z0-9_-]{2,}", topic.lower())
        kw_toks = [t for t in raw_toks if t not in _STOPWORDS] or raw_toks
        kw_set = set(kw_toks)
        proper = {
            t.lower()
            for t in re.findall(r"[A-Za-z][a-zA-Z0-9_-]{1,}", topic)
            if t[0].isupper() and t.lower() not in _STOPWORDS
        }
        hits = self._hybrid_span_index.query(
            tenant_id=tenant_id, query_text=" ".join(kw_toks), top_k=6
        )
        if not hits:
            return [], []

        ranked: list[tuple[int, float, Any, str]] = []
        for hit in hits:
            span_txt = (
                self._span_store.read_span_text(tenant_id, hit.span_id, include_overlap=False) or ""
            )
            if not span_txt.strip():
                continue
            words = set(re.findall(r"[a-zA-Z0-9_-]{2,}", span_txt.lower()))
            score = len(kw_set & words) + 2 * len(proper & words)
            ranked.append((score, float(getattr(hit, "score", 0.0)), hit, span_txt))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

        sentences: list[str] = []
        doc_ids: list[str] = []
        seen_sents: set[str] = set()
        for _rank, _bm25, hit, span_txt in ranked[:2]:
            doc_id = str(getattr(hit, "doc_id", ""))
            if doc_id and doc_id not in doc_ids:
                doc_ids.append(doc_id)
            scored_sents: list[tuple[int, int, str]] = []
            for idx, raw_sent in enumerate(_SENT_SPLIT_RE.split(span_txt)):
                cleaned = re.sub(r"\s+", " ", raw_sent).strip()
                if len(cleaned) < 25 or len(cleaned) > 260:
                    continue
                s_words = set(re.findall(r"[a-zA-Z0-9_-]{2,}", cleaned.lower()))
                overlap = len(kw_set & s_words) + 2 * len(proper & s_words)
                if overlap <= 0:
                    continue
                scored_sents.append((overlap, -idx, cleaned))
            scored_sents.sort(reverse=True)
            for _ov, _neg_i, s in scored_sents:
                if s in seen_sents:
                    continue
                seen_sents.add(s)
                sentences.append(s)
                if len(sentences) >= max_sentences:
                    return sentences, doc_ids
        return sentences, doc_ids

    def _compose_narrative(
        self,
        topic: str,
        snapshot: Any | None,
        grounded_sents: list[str],
    ) -> str:
        beats: list[str] = []
        disp = topic[0].upper() + topic[1:] if topic else "It"
        has_snap = snapshot is not None and snapshot.has_knowledge

        # Beat 1: Setting
        if grounded_sents:
            beats.append(grounded_sents[0])
        elif has_snap and snapshot.definition:
            defn = snapshot.definition.rstrip(".")
            beats.append(
                f"{disp} is {defn}." if not defn.lower().startswith(topic.lower()) else f"{defn}."
            )
        else:
            beats.append(f"The account begins with {topic}.")

        # Beat 2: Progression / causal & relational movement
        progression: list[str] = []
        if has_snap and snapshot.causes:
            progression.append(f"As events unfold, it drives {', '.join(snapshot.causes[:2])}.")
        if has_snap and snapshot.beliefs:
            for belief in snapshot.beliefs[:2]:
                clean_b = belief.rstrip(".").replace("is_a", "is a").replace("_", " ")
                if clean_b:
                    progression.append(f"Along the way, {clean_b}.")
        for extra in grounded_sents[1:3]:
            progression.append(extra)
        if progression:
            beats.append(" ".join(progression))

        # Beat 3: Resolution / closing observation
        if len(grounded_sents) > 3:
            beats.append(f"In the end, {grounded_sents[3][0].lower() + grounded_sents[3][1:]}")
        elif has_snap and snapshot.requires:
            beats.append(
                f"Throughout this progression, {topic} continues to depend on {', '.join(snapshot.requires[:2])}."
            )

        return "\n\n".join(beats)

    def _compose_expository(
        self,
        topic: str,
        snapshot: Any | None,
        grounded_sents: list[str],
    ) -> str:
        sections: list[str] = []
        if snapshot is not None and snapshot.has_knowledge:
            from hbllm.hcir.capabilities.concept_explainer import ConceptExplainer

            explainer = ConceptExplainer(
                tiered_workspace=self._tiered_workspace,
                ontology_store=self._ontology_store,
            )
            sections.append(explainer.synthesize_discourse(snapshot))
        elif grounded_sents:
            sections.append(" ".join(grounded_sents[:2]))
            grounded_sents = grounded_sents[2:]

        if grounded_sents:
            sections.append("Grounded observations: " + " ".join(grounded_sents[:2]))
        return "\n\n".join(sections)

    def compose(
        self,
        *,
        topic: str,
        style: str = "expository",
        tenant_id: str = "default",
        raw_text: str = "",
    ) -> dict[str, Any]:
        """Compose a grounded narrative or expository passage for *topic*."""
        clean_topic = topic.strip() or raw_text.strip()
        snapshot = None
        if (self._tiered_workspace is not None or self._ontology_store is not None) and clean_topic:
            from hbllm.hcir.capabilities.concept_explainer import ConceptExplainer

            explainer = ConceptExplainer(
                tiered_workspace=self._tiered_workspace,
                ontology_store=self._ontology_store,
            )
            snapshot = explainer.gather_knowledge(clean_topic)

        grounded_sents, doc_ids = self._retrieve_grounded_sentences(
            clean_topic,
            tenant_id=tenant_id,
        )
        has_snap = snapshot is not None and snapshot.has_knowledge
        if not has_snap and not grounded_sents:
            return {
                "ok": True,
                "has_knowledge": False,
                "concept": clean_topic,
                "style": style,
                "content": (
                    f"I do not have recorded knowledge about '{clean_topic}' "
                    f"to compose a {style} passage yet."
                ),
            }

        if style == "narrative":
            body = self._compose_narrative(clean_topic, snapshot, grounded_sents)
        else:
            body = self._compose_expository(clean_topic, snapshot, grounded_sents)

        if doc_ids:
            body = f"{body}\n\n[Grounded in: {', '.join(doc_ids)}]"

        return {
            "ok": True,
            "concept": clean_topic,
            "style": style,
            "sources": doc_ids,
            "content": body,
        }
