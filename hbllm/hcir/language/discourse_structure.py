"""Structured textbook, Markdown, list, table, and appositive preprocessor.

Converts headings, topic-lead-in bullet/numbered lists, GFM pipe tables,
glossary bullets, inline citations/links, and definitional appositives into
clean declarative sentences for ``ReadingCurriculumIngestor`` without any LLMs
or domain-specific lexical tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_HEADING_NUM_PREFIX_RE = re.compile(
    r"^(?:(?:chapter|section|unit|part|lesson|module)\s+\d+(?:\.\d+)*[:.\s-]+|\d+(?:\.\d+)+[:.\s-]+|\d+[.)]\s+)",
    re.IGNORECASE,
)
_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*)?\|?\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+(.+)$")
_GLOSSARY_BULLET_RE = re.compile(
    r"^(?:\*\*([^*]{2,55})\*\*|([A-Za-z][A-Za-z0-9\s/-]{1,45}))\s*(?::|—|–|-)\s+(.+)$"
)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_REF_CIT_RE = re.compile(
    r"\[(?:\d+(?:\s*[-,–]\s*\d+)*|citation needed|note\s+\d+|edit)\]",
    re.IGNORECASE,
)
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")

_TAXONOMIC_LEAD_RE = re.compile(
    r"^(?:(?:the\s+)?(?:types|kinds|categories|classes|examples|forms|varieties)\s+of\s+"
    r"([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,50}?)|"
    r"([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,50}?)\s+(?:include|includes|are\s+classified\s+into))\s*:\s*$",
    re.IGNORECASE,
)
_MERONYMIC_LEAD_RE = re.compile(
    r"^(?:(?:the\s+)?(?:components|parts|structures|stages|steps|elements|layers|phases)\s+of\s+"
    r"(?:a\s+|an\s+|the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,50}?)|"
    r"(?:a\s+|an\s+|the\s+)?([a-zA-Z0-9][a-zA-Z0-9\s_-]{1,50}?)\s+"
    r"(?:consists?\s+of|contains?|comprises?|is\s+composed\s+of|is\s+made\s+of))\s*:\s*$",
    re.IGNORECASE,
)

_DASH_DEF_RE = re.compile(
    r"^([A-Z][a-zA-Z0-9\s_-]{1,40}|(?:a|an|the)\s+[a-zA-Z][a-zA-Z0-9\s_-]{1,40})\s+"
    r"(?:—|–|--)\s+((?:is\s+|are\s+|refers\s+to\s+)?(?:a|an|the)\s+.+)$",
    re.IGNORECASE,
)
_APPOSITIVE_RE = re.compile(
    r"^((?:the\s+|a\s+|an\s+)?[A-Za-z][A-Za-z0-9_-]{1,30}(?:\s+[A-Za-z0-9_-]{1,25}){0,2})"
    r",\s+((?:a|an)\s+[^,]{3,65}),\s+"
    r"([a-z][a-z0-9_'-]*(?:\s+.+)?)$"
)
_PAREN_ALIAS_RE = re.compile(
    r"^((?:the\s+|a\s+|an\s+)?[A-Za-z][A-Za-z0-9_-]{1,30}(?:\s+[A-Za-z0-9_-]{1,25}){0,2})"
    r"\s+\((?:also\s+(?:known|called)(?:\s+as)?|or\s+simply|or)\s+([^)]{2,45})\)\s+(.+)$",
    re.IGNORECASE,
)

_EMPTY_CELL_VALUES = frozenset({"", "-", "--", "---", "n/a", "na", "none", "null", "unknown"})


@dataclass(frozen=True)
class DocumentBlock:
    """Normalized structural block extracted from a textbook or web document."""

    text: str
    section_topic: str = ""
    block_kind: str = "paragraph"


def clean_markdown_inline(text: str, *, preserve_leading_bold_glossary: bool = False) -> str:
    """Strip Markdown links, citations, code fences, and emphasis markers cleanly."""
    cleaned = _MD_IMAGE_RE.sub(lambda m: m.group(1).strip(), text)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_REF_CIT_RE.sub("", cleaned)
    cleaned = _MD_CODE_RE.sub(lambda m: m.group(1), cleaned)

    glossary_prefix = ""
    if preserve_leading_bold_glossary:
        m_gl = re.match(r"^(\*?\s*\*\*[^*]{2,50}\*\*:)\s*(.+)$", cleaned.strip())
        if m_gl:
            glossary_prefix = f"{m_gl.group(1)} "
            cleaned = m_gl.group(2)

    cleaned = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = _MD_ITALIC_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return f"{glossary_prefix}{cleaned}".strip() if glossary_prefix else cleaned


def _clean_heading_topic(raw_heading: str) -> str:
    stripped = clean_markdown_inline(raw_heading).strip()
    stripped = _HEADING_NUM_PREFIX_RE.sub("", stripped).strip(" :-–—")
    # Drop trailing parenthetical gloss in headings ("Cell Nucleus (Overview)")
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", stripped).strip()
    words = stripped.split()
    if not words or len(words) > 6:
        return ""
    if words[0].lower() in {
        "introduction",
        "overview",
        "summary",
        "references",
        "contents",
        "index",
    }:
        return ""
    return stripped


def _split_table_row(line: str) -> list[str]:
    m = _TABLE_ROW_RE.match(line.strip())
    if not m:
        return []
    return [clean_markdown_inline(cell).strip() for cell in m.group(1).split("|")]


def _table_to_sentences(rows: list[list[str]]) -> list[str]:
    """Convert parsed table rows (header row first) into declarative sentences."""
    if len(rows) < 2:
        return []
    headers = [h.strip() for h in rows[0]]
    out: list[str] = []
    for row in rows[1:]:
        if not row:
            continue
        subj = row[0].strip()
        if not subj or subj.lower() in _EMPTY_CELL_VALUES or len(subj.split()) > 6:
            continue
        for col_idx in range(1, min(len(headers), len(row))):
            hdr_raw = headers[col_idx].strip()
            val = row[col_idx].strip()
            if not hdr_raw or not val or val.lower() in _EMPTY_CELL_VALUES:
                continue
            hdr = hdr_raw.lower().strip(":")
            val_clean = val.rstrip(".")
            if hdr in {"type", "kind", "category", "class", "classification", "group", "family"}:
                if re.match(r"^(?:a|an|the)\s+", val_clean, re.IGNORECASE):
                    out.append(f"{subj} is {val_clean}.")
                else:
                    out.append(f"{subj} is a {val_clean}.")
            elif hdr in {"role", "function", "purpose", "uses", "application", "benefit"}:
                out.append(f"{subj} enables {val_clean}.")
            elif hdr in {"cause", "causes", "triggers", "produces", "output", "outputs", "product"}:
                out.append(f"{subj} produces {val_clean}.")
            elif hdr in {"requires", "needs", "input", "inputs", "prerequisite", "prerequisites"}:
                out.append(f"{subj} requires {val_clean}.")
            elif hdr in {
                "component",
                "components",
                "part",
                "parts",
                "contains",
                "element",
                "elements",
            }:
                out.append(f"{subj} contains {val_clean}.")
            elif hdr in {"location", "found in", "habitat", "site", "region"}:
                out.append(f"{subj} is located in {val_clean}.")
            elif hdr in {"property", "properties", "state", "form", "trait", "characteristic"}:
                out.append(f"{subj} is {val_clean}.")
            elif hdr in {"definition", "description", "summary"}:
                if re.match(
                    r"^(?:is|are|causes|requires|enables|contains|produces)\b",
                    val_clean,
                    re.IGNORECASE,
                ):
                    out.append(f"{subj} {val_clean}.")
                else:
                    out.append(f"{subj} is {val_clean}.")
            else:
                hdr_slug = re.sub(r"\s+", "_", hdr)
                out.append(f"{subj} {hdr_slug} is {val_clean}.")
    return out


def _clean_lead_parent(raw_parent: str) -> str:
    cleaned = clean_markdown_inline(raw_parent).strip()
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _list_block_to_lines(
    items: list[str],
    *,
    lead_in: str = "",
) -> list[str]:
    """Normalize a bullet or numbered list into declarative sentences or glossary lines."""
    lead_clean = clean_markdown_inline(lead_in).strip()
    tax_parent = ""
    mer_parent = ""
    if lead_clean:
        m_tax = _TAXONOMIC_LEAD_RE.match(lead_clean)
        if m_tax:
            tax_parent = _clean_lead_parent(m_tax.group(1) or m_tax.group(2) or "")
        else:
            m_mer = _MERONYMIC_LEAD_RE.match(lead_clean)
            if m_mer:
                mer_parent = _clean_lead_parent(m_mer.group(1) or m_mer.group(2) or "")

    out: list[str] = []
    for raw_item in items:
        item_stripped = raw_item.strip()
        m_gl = _GLOSSARY_BULLET_RE.match(item_stripped)
        if m_gl:
            bold_term = (m_gl.group(1) or "").strip()
            plain_term = (m_gl.group(2) or "").strip()
            body = clean_markdown_inline(m_gl.group(3)).strip()
            term = bold_term or plain_term
            if bold_term and len(bold_term.split()) <= 5:
                out.append(f"**{term}**: {body}")
                continue
            if (
                plain_term
                and len(plain_term.split()) <= 4
                and re.match(
                    r"^(?:is|are|a|an|the|produces|causes|requires|enables|contains|stores)\b",
                    body,
                    re.IGNORECASE,
                )
            ):
                out.append(f"**{term}**: {body}")
                continue

        clean_item = clean_markdown_inline(item_stripped).strip()
        if not clean_item:
            continue
        words = clean_item.split()
        is_short_np = 1 <= len(words) <= 5 and not re.search(
            r"\b(?:is|are|was|were|causes|requires|enables|produces|contains|stores|converts|uses)\b",
            clean_item,
            re.IGNORECASE,
        )
        if is_short_np and tax_parent:
            out.append(f"{clean_item.rstrip('.')} is a {tax_parent}.")
        elif is_short_np and mer_parent:
            out.append(f"{mer_parent} contains {clean_item.rstrip('.')}.")
        elif not is_short_np:
            out.append(clean_item if clean_item.endswith((".", "!", "?")) else f"{clean_item}.")
    return out


def expand_sentence_structures(sentence: str) -> list[str]:
    """Expand dash definitions, parenthetical aliases, and definitional appositives."""
    s = sentence.strip()
    if not s:
        return []

    m_dash = _DASH_DEF_RE.match(s)
    if m_dash:
        subj = m_dash.group(1).strip()
        body = m_dash.group(2).strip()
        if re.match(r"^(?:is|are)\s+", body, re.IGNORECASE):
            return [f"{subj} {body}"]
        if re.match(r"^refers\s+to\s+", body, re.IGNORECASE):
            body_rest = re.sub(r"^refers\s+to\s+", "", body, flags=re.IGNORECASE)
            return [f"{subj} is {body_rest}"]
        return [f"{subj} is {body}"]

    m_alias = _PAREN_ALIAS_RE.match(s)
    if m_alias:
        subj = m_alias.group(1).strip()
        alias = m_alias.group(2).strip()
        rest = m_alias.group(3).strip()
        alias_stmt = (
            f"{subj} is {alias}."
            if re.match(r"^(?:a|an|the)\s+", alias, re.IGNORECASE)
            else f"{subj} is a {alias}."
        )
        return [alias_stmt, f"{subj} {rest}"]

    m_app = _APPOSITIVE_RE.match(s)
    if m_app:
        subj = m_app.group(1).strip()
        app_np = m_app.group(2).strip()
        rest = m_app.group(3).strip()
        return [f"{subj} is {app_np}.", f"{subj} {rest}"]

    return [s]


def preprocess_structured_document(text: str) -> list[DocumentBlock]:
    """Parse structured Markdown/prose into normalized ``DocumentBlock`` items."""
    lines = text.splitlines()
    blocks: list[DocumentBlock] = []
    section_topic = ""
    para_lines: list[str] = []
    n_lines = len(lines)
    i = 0

    def _flush_para() -> None:
        if not para_lines:
            return
        cleaned_parts = [
            clean_markdown_inline(ln, preserve_leading_bold_glossary=True)
            for ln in para_lines
            if ln.strip()
        ]
        joined = " ".join(p for p in cleaned_parts if p).strip()
        if joined:
            blocks.append(
                DocumentBlock(text=joined, section_topic=section_topic, block_kind="paragraph")
            )
        para_lines.clear()

    while i < n_lines:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_para()
            i += 1
            continue

        # Skip fenced code blocks cleanly
        if stripped.startswith("```"):
            _flush_para()
            i += 1
            while i < n_lines and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            continue

        m_head = _HEADING_RE.match(line)
        if m_head:
            _flush_para()
            topic = _clean_heading_topic(m_head.group(2))
            if topic:
                section_topic = topic
            i += 1
            continue

        # GFM pipe tables
        if (
            _TABLE_ROW_RE.match(stripped)
            and i + 1 < n_lines
            and _TABLE_SEP_RE.match(lines[i + 1].strip())
        ):
            _flush_para()
            table_rows: list[list[str]] = [_split_table_row(stripped)]
            i += 2
            while i < n_lines and _TABLE_ROW_RE.match(lines[i].strip()):
                table_rows.append(_split_table_row(lines[i].strip()))
                i += 1
            table_sents = _table_to_sentences(table_rows)
            if table_sents:
                blocks.append(
                    DocumentBlock(
                        text=" ".join(table_sents),
                        section_topic=section_topic,
                        block_kind="table",
                    )
                )
            continue

        # Bullet / numbered list (possibly preceded by a lead-in line in para_lines ending with ':')
        m_li = _LIST_ITEM_RE.match(line)
        if m_li:
            lead_in = ""
            if para_lines and para_lines[-1].strip().endswith(":"):
                lead_in = para_lines.pop().strip()
            _flush_para()
            items: list[str] = []
            while i < n_lines:
                m_next = _LIST_ITEM_RE.match(lines[i])
                if not m_next:
                    break
                items.append(m_next.group(1))
                i += 1
            list_lines = _list_block_to_lines(items, lead_in=lead_in)
            if list_lines:
                blocks.append(
                    DocumentBlock(
                        text="\n".join(list_lines),
                        section_topic=section_topic,
                        block_kind="list",
                    )
                )
            continue

        para_lines.append(line)
        i += 1

    _flush_para()
    if not blocks and text.strip():
        return [
            DocumentBlock(
                text=clean_markdown_inline(text, preserve_leading_bold_glossary=True),
                section_topic="",
                block_kind="paragraph",
            )
        ]
    return blocks
