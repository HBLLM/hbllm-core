"""Curated Hugging Face dataset presets and schema adapters for Pure-HCIR."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

_GSM8K_CALC_RE = re.compile(r"<<[^>\n]+>>")
_WS_COLLAPSE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class HFDatasetPreset:
    """Named high-signal Hugging Face dataset preset mapped to HCIR ingestion."""

    name: str
    family: str
    description: str
    dataset_name: str
    subset: str | None = None
    split: str = "train"
    text_field: str = "text"
    id_field: str | None = None
    title_field: str | None = None
    min_score_field: str | None = None
    min_score: float | None = None
    language_field: str | None = None
    language_filter: str | None = None
    record_adapter: str | None = None
    epistemic_modality: str = "factual"


HF_DATASET_PRESETS: dict[str, HFDatasetPreset] = {
    "openstax_books": HFDatasetPreset(
        name="openstax_books",
        family="textbooks",
        description="Peer-reviewed OpenStax college textbooks (structured chapters/sections).",
        dataset_name="HuggingFaceTB/openstax_paragraphs",
        subset=None,
        split="train",
        text_field="chapters",
        title_field="book_title",
        language_field="language",
        language_filter="en",
        record_adapter="openstax_paragraphs",
    ),
    "cosmopedia_openstax": HFDatasetPreset(
        name="cosmopedia_openstax",
        family="textbooks",
        description="HuggingFaceTB Cosmopedia synthetic textbooks seeded from OpenStax.",
        dataset_name="HuggingFaceTB/cosmopedia",
        subset="openstax",
        split="train",
        text_field="text",
        record_adapter="markdown_prose",
    ),
    "wikipedia_simple": HFDatasetPreset(
        name="wikipedia_simple",
        family="encyclopedia",
        description="Simple English Wikipedia (20231101.simple) — crisp factual prose.",
        dataset_name="wikimedia/wikipedia",
        subset="20231101.simple",
        split="train",
        text_field="text",
        id_field="id",
        title_field="title",
        record_adapter="titled_article",
    ),
    "wikipedia_en": HFDatasetPreset(
        name="wikipedia_en",
        family="encyclopedia",
        description="English Wikipedia (20231101.en) — broad encyclopedic knowledge.",
        dataset_name="wikimedia/wikipedia",
        subset="20231101.en",
        split="train",
        text_field="text",
        id_field="id",
        title_field="title",
        record_adapter="titled_article",
    ),
    "fineweb_edu": HFDatasetPreset(
        name="fineweb_edu",
        family="educational_web",
        description="FineWeb-Edu (sample-10BT) filtered to high educational score (int_score >= 4).",
        dataset_name="HuggingFaceFW/fineweb-edu",
        subset="sample-10BT",
        split="train",
        text_field="text",
        id_field="id",
        min_score_field="int_score",
        min_score=4.0,
        language_field="language",
        language_filter="en",
    ),
    "sciq": HFDatasetPreset(
        name="sciq",
        family="science_qa",
        description="AllenAI SciQ science textbook support passages & grounded science facts.",
        dataset_name="allenai/sciq",
        subset=None,
        split="train",
        text_field="support",
        record_adapter="sciq",
    ),
    "gsm8k": HFDatasetPreset(
        name="gsm8k",
        family="math_reasoning",
        description="OpenAI GSM8K grade-school multi-step arithmetic word problems.",
        dataset_name="openai/gsm8k",
        subset="main",
        split="train",
        text_field="question",
        record_adapter="gsm8k",
    ),
    "hendrycks_math": HFDatasetPreset(
        name="hendrycks_math",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (algebra) step-by-step derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="algebra",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
}

DEFAULT_CURRICULUM_PRESETS: tuple[str, ...] = (
    "openstax_books",
    "cosmopedia_openstax",
    "wikipedia_simple",
    "fineweb_edu",
    "sciq",
    "gsm8k",
    "hendrycks_math",
)


def _clean_line(raw: Any) -> str:
    return _WS_COLLAPSE_RE.sub(" ", str(raw or "")).strip()


def _collect_openstax_sections(
    node: Any,
    *,
    heading_path: tuple[str, ...],
    out_sections: list[tuple[str, str]],
    max_sections: int | None = None,
) -> None:
    """Recursively flatten OpenStax chapter/section/module trees into Markdown docs."""
    if node is None or (max_sections is not None and len(out_sections) >= max_sections):
        return
    if isinstance(node, list):
        for item in node:
            if max_sections is not None and len(out_sections) >= max_sections:
                break
            _collect_openstax_sections(
                item,
                heading_path=heading_path,
                out_sections=out_sections,
                max_sections=max_sections,
            )
        return
    if not isinstance(node, Mapping):
        return

    title = _clean_line(node.get("title", ""))
    next_path = (*heading_path, title) if title and title not in heading_path else heading_path

    para_lines: list[str] = []
    abstract = _clean_line(node.get("abstract", ""))
    if abstract:
        para_lines.append(abstract)

    for key in ("paragraph", "paragraphs", "text", "content"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            para_lines.append(val.strip())
        elif isinstance(val, list):
            for el in val:
                if isinstance(el, str) and el.strip():
                    para_lines.append(el.strip())
                elif isinstance(el, Mapping):
                    txt = _clean_line(
                        el.get("text") or el.get("paragraph") or el.get("content") or ""
                    )
                    if txt:
                        para_lines.append(txt)

    if para_lines:
        hdr_md = "\n".join(f"{'#' * min(idx + 1, 4)} {h}" for idx, h in enumerate(next_path) if h)
        body_md = "\n\n".join(para_lines)
        full_md = f"{hdr_md}\n\n{body_md}".strip() if hdr_md else body_md
        sec_label = " / ".join(next_path[-2:]) if next_path else "section"
        out_sections.append((sec_label, full_md))

    for child_key in ("module", "sections", "chapters"):
        if max_sections is not None and len(out_sections) >= max_sections:
            break
        child = node.get(child_key)
        if child is not None:
            _collect_openstax_sections(
                child,
                heading_path=next_path,
                out_sections=out_sections,
                max_sections=max_sections,
            )


def adapt_hf_row(
    row: Mapping[str, Any],
    *,
    doc_prefix: str,
    row_index: int,
    text_field: str = "text",
    id_field: str | None = None,
    title_field: str | None = None,
    record_adapter: str | None = None,
    max_sections_per_doc: int | None = None,
) -> Iterator[tuple[str, str]]:
    """Convert one Hugging Face dataset row into zero or more ``(doc_id, text)`` documents."""
    raw_id = row.get(id_field) if id_field else None
    base_id = str(raw_id).strip() if raw_id not in (None, "") else f"{doc_prefix}_{row_index}"

    if record_adapter == "openstax_paragraphs":
        book_title = _clean_line(row.get(title_field or "book_title", "")) or base_id
        sections: list[tuple[str, str]] = []
        _collect_openstax_sections(
            row.get("chapters"),
            heading_path=(book_title,),
            out_sections=sections,
            max_sections=max_sections_per_doc,
        )
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", book_title.lower()).strip("_")[:48] or base_id
        for sec_idx, (_, md_text) in enumerate(sections):
            if md_text.strip():
                yield f"{doc_prefix}:{slug}:s{sec_idx}", md_text
        return

    if record_adapter == "sciq":
        support = str(row.get("support") or "").strip()
        if support:
            yield base_id, support
        return

    if record_adapter == "gsm8k":
        question = str(row.get("question") or "").strip()
        answer = _GSM8K_CALC_RE.sub("", str(row.get("answer") or "")).strip()
        if question and answer:
            yield base_id, f"Problem: {question}\n\nSolution: {answer}"
        return

    if record_adapter == "hendrycks_math":
        problem = str(row.get("problem") or "").strip()
        solution = str(row.get("solution") or "").strip()
        m_type = _clean_line(row.get("type", "Mathematics"))
        level = _clean_line(row.get("level", ""))
        if problem and solution:
            hdr = f"# {m_type} ({level})" if level else f"# {m_type}"
            yield base_id, f"{hdr}\n\nProblem: {problem}\n\nSolution: {solution}"
        return

    text = ""
    for key in (text_field, "text", "content", "article"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            break
    if not text:
        return

    if record_adapter == "titled_article":
        title = _clean_line(row.get(title_field or "title", ""))
        if title and not text.lstrip().startswith("#"):
            text = f"# {title}\n\n{text}"

    yield base_id, text
