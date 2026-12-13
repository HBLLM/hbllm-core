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
    "hendrycks_math_counting": HFDatasetPreset(
        name="hendrycks_math_counting",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (counting & probability) derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="counting_and_probability",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "hendrycks_math_geometry": HFDatasetPreset(
        name="hendrycks_math_geometry",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (geometry) proofs & derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="geometry",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "hendrycks_math_intermediate": HFDatasetPreset(
        name="hendrycks_math_intermediate",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (intermediate algebra) derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="intermediate_algebra",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "hendrycks_math_number_theory": HFDatasetPreset(
        name="hendrycks_math_number_theory",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (number theory) proofs & derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="number_theory",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "hendrycks_math_prealgebra": HFDatasetPreset(
        name="hendrycks_math_prealgebra",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (prealgebra) step-by-step solutions.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="prealgebra",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "hendrycks_math_precalculus": HFDatasetPreset(
        name="hendrycks_math_precalculus",
        family="math_reasoning",
        description="EleutherAI Hendrycks MATH (precalculus) derivations.",
        dataset_name="EleutherAI/hendrycks_math",
        subset="precalculus",
        split="train",
        text_field="problem",
        record_adapter="hendrycks_math",
    ),
    "openr1_math": HFDatasetPreset(
        name="openr1_math",
        family="math_reasoning",
        description="OpenR1-Math-220k (93.7k verified mathematical problem & proof traces).",
        dataset_name="open-r1/OpenR1-Math-220k",
        subset="default",
        split="train",
        text_field="problem",
        record_adapter="openr1_math",
    ),
    "arc_challenge": HFDatasetPreset(
        name="arc_challenge",
        family="science_qa",
        description="AI2 ARC-Challenge grade-school science reasoning problems.",
        dataset_name="allenai/ai2_arc",
        subset="ARC-Challenge",
        split="train",
        text_field="question",
        id_field="id",
        record_adapter="arc",
    ),
    "arc_easy": HFDatasetPreset(
        name="arc_easy",
        family="science_qa",
        description="AI2 ARC-Easy foundational science QA facts.",
        dataset_name="allenai/ai2_arc",
        subset="ARC-Easy",
        split="train",
        text_field="question",
        id_field="id",
        record_adapter="arc",
    ),
    "pubmedqa": HFDatasetPreset(
        name="pubmedqa",
        family="science_qa",
        description="PubMedQA biomedical research contexts & conclusions.",
        dataset_name="qiaojin/PubMedQA",
        subset="pqa_labeled",
        split="train",
        text_field="question",
        id_field="pubid",
        record_adapter="pubmedqa",
    ),
    "cosmopedia_stanford": HFDatasetPreset(
        name="cosmopedia_stanford",
        family="textbooks",
        description="HuggingFaceTB Cosmopedia Stanford university-level synthetic prose (1M+).",
        dataset_name="HuggingFaceTB/cosmopedia",
        subset="stanford",
        split="train",
        text_field="text",
        record_adapter="markdown_prose",
    ),
    "cosmopedia_wikihow": HFDatasetPreset(
        name="cosmopedia_wikihow",
        family="procedural",
        description="HuggingFaceTB Cosmopedia WikiHow procedural step-by-step guides (179k).",
        dataset_name="HuggingFaceTB/cosmopedia",
        subset="wikihow",
        split="train",
        text_field="text",
        record_adapter="markdown_prose",
        epistemic_modality="procedural",
    ),
    "daily_dialog": HFDatasetPreset(
        name="daily_dialog",
        family="conversation",
        description="Multi-turn daily conversational dialogues for bottom-up pragmatic induction.",
        dataset_name="li2017dailydialog/daily_dialog",
        subset=None,
        split="train",
        text_field="dialog",
        record_adapter="daily_dialog",
        epistemic_modality="observed",
    ),
    "empathetic_dialogues": HFDatasetPreset(
        name="empathetic_dialogues",
        family="conversation",
        description="Empathetic grounded multi-turn conversational exchanges.",
        dataset_name="facebook/empathetic_dialogues",
        subset=None,
        split="train",
        text_field="utterance",
        record_adapter="empathetic_dialogues",
        epistemic_modality="observed",
    ),
    "blended_skill_talk": HFDatasetPreset(
        name="blended_skill_talk",
        family="conversation",
        description="Multi-turn blended chit-chat, persona, and empathetic dialogue.",
        dataset_name="ParlAI/blended_skill_talk",
        subset=None,
        split="train",
        text_field="free_messages",
        record_adapter="blended_skill_talk",
        epistemic_modality="observed",
    ),
}

CONVERSATIONAL_CURRICULUM_PRESETS: tuple[str, ...] = (
    "daily_dialog",
    "empathetic_dialogues",
    "blended_skill_talk",
)

DEFAULT_CURRICULUM_PRESETS: tuple[str, ...] = (
    "openstax_books",
    "cosmopedia_openstax",
    "wikipedia_simple",
    "fineweb_edu",
    "sciq",
    "gsm8k",
    "hendrycks_math",
)

FULL_WEB_CURRICULUM_PRESETS: tuple[str, ...] = (
    # Phase 1: High-signal finite textbooks, science/biomedical QA, and math (complete coverage)
    "openstax_books",
    "sciq",
    "pubmedqa",
    "arc_challenge",
    "arc_easy",
    "gsm8k",
    "hendrycks_math",
    "hendrycks_math_prealgebra",
    "hendrycks_math_counting",
    "hendrycks_math_geometry",
    "hendrycks_math_intermediate",
    "hendrycks_math_number_theory",
    "hendrycks_math_precalculus",
    "openr1_math",
    # Phase 2: Synthetic textbooks, procedural guides, Simple Wikipedia
    "cosmopedia_openstax",
    "cosmopedia_wikihow",
    "wikipedia_simple",
    "cosmopedia_stanford",
    # Phase 3: Full Web & Encyclopedic Scale (6.4M Wikipedia-EN + 9.67M FineWeb-Edu)
    "wikipedia_en",
    "fineweb_edu",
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

    if record_adapter == "openr1_math":
        problem = str(row.get("problem") or "").strip()
        solution = str(row.get("solution") or "").strip()
        answer = _clean_line(row.get("answer", ""))
        ptype = _clean_line(row.get("problem_type") or row.get("question_type") or "Mathematics")
        if problem and (solution or answer):
            body = f"# {ptype}\n\nProblem: {problem}"
            if solution:
                body += f"\n\nSolution: {solution}"
            elif answer:
                body += f"\n\nAnswer: {answer}"
            yield base_id, body
        return

    if record_adapter == "arc":
        question = str(row.get("question") or "").strip()
        choices = row.get("choices") or {}
        ans_key = str(row.get("answerKey") or "").strip()
        ans_text = ""
        if isinstance(choices, Mapping):
            labels = list(choices.get("label") or [])
            texts = list(choices.get("text") or [])
            for lbl, txt in zip(labels, texts):
                if str(lbl).strip() == ans_key:
                    ans_text = str(txt).strip()
                    break
        if question and ans_text:
            yield base_id, f"Question: {question}\n\nAnswer: {ans_text}"
        return

    if record_adapter == "pubmedqa":
        question = str(row.get("question") or "").strip()
        ctx = row.get("context") or {}
        pubmed_parts: list[str] = []
        if isinstance(ctx, Mapping):
            contexts = ctx.get("contexts") or []
            if isinstance(contexts, list):
                pubmed_parts.extend(str(c).strip() for c in contexts if str(c).strip())
        elif isinstance(ctx, str) and ctx.strip():
            pubmed_parts.append(ctx.strip())
        long_ans = str(row.get("long_answer") or "").strip()
        sections_txt = "\n\n".join(pubmed_parts)
        parts = [
            p
            for p in (f"# Biomedical QA: {question}" if question else "", sections_txt, long_ans)
            if p
        ]
        if parts:
            yield base_id, "\n\n".join(parts)
        return

    if record_adapter in (
        "daily_dialog",
        "empathetic_dialogues",
        "blended_skill_talk",
        "dialogue_turns",
    ):
        from plugins.hbllm_hf_trainer.dialogue_inducer import extract_turn_pairs

        pairs = extract_turn_pairs(row, adapter=record_adapter)
        if pairs:
            lines = [f"{inp}\n{rep}" for inp, rep in pairs]
            yield base_id, "\n\n".join(lines)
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
