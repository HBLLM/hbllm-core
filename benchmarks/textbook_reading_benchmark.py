"""Textbook & Web Reading Comprehension Benchmark (Pure-HCIR, 0 LLM tokens).

Measures structured extraction recall, web boilerplate rejection, multi-chapter
EPUB ingestion, end-to-end dialogue QA accuracy, out-of-core span retrieval,
and ADR 009 fiction belief firewall integrity.

Run:
    HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.textbook_reading_benchmark
"""

from __future__ import annotations

import json
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from hbllm.hcir.language.reading_curriculum import extract_propositions_from_text
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_doc_ingestor import DocumentIngestorConfig, ingest_documents
from plugins.hbllm_doc_ingestor.extractors import ExtractedDocument, extract_main_html_article

_TEXTBOOK_CHAPTERS: list[dict[str, Any]] = [
    {
        "id": "physics_circuits",
        "title": "DC & AC Circuits",
        "markdown": """
# Chapter 1: Passive Circuit Elements

**Capacitor**: is a passive component. It stores electrical energy in an electric field.

Resistors, a fundamental component, limit electrical current in circuits.

Types of circuit_component:
- Inductor
- Diode

| Component | Role |
| --- | --- |
| Transformer | Voltage conversion |
""",
        "expected": [
            ("capacitor", "is_a", "component"),
            ("resistor", "is_a", "component"),
            ("inductor", "is_a", "circuit_component"),
            ("diode", "is_a", "circuit_component"),
            ("transformer", "enables", "conversion"),
        ],
    },
    {
        "id": "biology_cells",
        "title": "Cellular Energetics",
        "markdown": """
# 2.1 Mitochondria and Chloroplasts

A chloroplast is a plant organelle. It converts sunlight into glucose during photosynthesis.
This organelle contains chlorophyll.

| Organelle | Role | Components |
| --- | --- | --- |
| Mitochondrion | Cellular respiration | Cristae |
""",
        "expected": [
            ("chloroplast", "is_a", "organelle"),
            ("chloroplast", "contain", "chlorophyll"),
            ("mitochondrion", "enables", "respiration"),
            ("mitochondrion", "contain", "cristae"),
        ],
    },
    {
        "id": "geology_rocks",
        "title": "Petrology",
        "markdown": """
# Petrology

Types of igneous_rock:
- Basalt
- Obsidian

Heat causes metamorphism. Pressure requires deep burial.
""",
        "expected": [
            ("basalt", "is_a", "igneous_rock"),
            ("obsidian", "is_a", "igneous_rock"),
            ("heat", "causes", "metamorphism"),
            ("pressure", "requires", "burial"),
        ],
    },
    {
        "id": "cs_os",
        "title": "Operating Systems",
        "markdown": """
## Chapter 4: Virtual Memory

Paging (also known as memory_paging) maps virtual addresses to physical frames.
It prevents external fragmentation.
""",
        "expected": [
            ("paging", "is_a", "memory_paging"),
            ("paging", "prevent", "fragmentation"),
        ],
    },
]

_NOISY_WEB_HTML = """
<!DOCTYPE html>
<html>
<head><title>Ocean Currents Article</title><script>trackCookie();</script></head>
<body>
  <header><nav>Subscribe Login Pricing Cookie Policy</nav></header>
  <div class="cookie-banner">Accept tracking cookies to continue reading our website.</div>
  <aside id="sidebar">Advertisement: buy ocean cruises today!</aside>
  <article>
    <h1>Thermohaline Circulation</h1>
    <p>Thermohaline_circulation is an ocean current. It transports heat toward polar regions.</p>
    <p>Salinity causes density differences in seawater.</p>
  </article>
  <footer class="footer">Copyright 2026 NewsSite Newsletter</footer>
</body>
</html>
"""


def _build_demo_epub(path: Path) -> None:
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        "</container>"
    )
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Botany MiniBook</dc:title></metadata>'
        '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
        '<spine><itemref idref="c1"/></spine></package>'
    )
    xhtml = (
        "<html><body><article><h1>Vascular Plants</h1>"
        "<p>Xylem is a vascular tissue. It transports water from roots to leaves.</p>"
        "</article></body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("content.opf", opf)
        zf.writestr("ch1.xhtml", xhtml)


def run_benchmark() -> dict[str, Any]:
    """Run the textbook and web reading benchmark and return structured metrics."""
    t0 = time.perf_counter()

    # 1. Extraction recall across structured textbook chapters
    tot_expected = 0
    tot_matched = 0
    per_chapter: list[dict[str, Any]] = []
    for ch in _TEXTBOOK_CHAPTERS:
        extracted = {
            (p.subject, p.relation, p.obj)
            for p in extract_propositions_from_text(
                ch["markdown"], source_file=ch["id"], include_extended=True
            )
        }
        expected = {tuple(t) for t in ch["expected"]}
        matched = len(expected & extracted)
        tot_expected += len(expected)
        tot_matched += matched
        per_chapter.append(
            {
                "id": ch["id"],
                "expected": len(expected),
                "matched": matched,
                "recall": round(matched / max(1, len(expected)), 4),
                "missed": sorted(expected - extracted),
            }
        )
    extraction_recall = round(tot_matched / max(1, tot_expected), 4)

    # 2. Boilerplate pollution audit on noisy HTML web article
    _, clean_md = extract_main_html_article(_NOISY_WEB_HTML, source_url="https://example.org/ocean")
    web_props = extract_propositions_from_text(
        clean_md, source_file="web_ocean", include_extended=True
    )
    boilerplate_terms = ("cookie", "subscribe", "newsletter", "advertisement", "cruise", "pricing")
    boilerplate_pollution_count = sum(
        1
        for p in web_props
        if any(bt in f"{p.subject} {p.relation} {p.obj}".lower() for bt in boilerplate_terms)
    )

    # 3. Full ingestion (chapters + cleaned HTML + synthetic EPUB) & QA / span retrieval
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        epub_path = tmp_dir / "botany.epub"
        _build_demo_epub(epub_path)

        sys_obj = build_cognitive_system(
            CognitiveSystemConfig(world_id="textbook_bench", memory_dir=None, enable_logging=False)
        )
        try:
            docs: list[ExtractedDocument] = [
                ExtractedDocument(
                    doc_id=ch["id"],
                    source=ch["id"],
                    title=ch["title"],
                    format="md",
                    markdown_text=ch["markdown"],
                )
                for ch in _TEXTBOOK_CHAPTERS
            ]
            docs.append(
                ExtractedDocument(
                    doc_id="web_ocean",
                    source="https://example.org/ocean",
                    title="Ocean Currents",
                    format="html",
                    markdown_text=clean_md,
                )
            )
            stats_main = ingest_documents(
                DocumentIngestorConfig(world_id="textbook_bench", audit_contradictions=False),
                system=sys_obj,
                document_source=docs,
            )
            stats_epub = ingest_documents(
                DocumentIngestorConfig(
                    paths=(epub_path,), world_id="textbook_bench", audit_contradictions=False
                ),
                system=sys_obj,
            )

            qa_probes = [
                ("What is a capacitor?", "component"),
                ("What is a chloroplast?", "organelle"),
                ("What is basalt?", "rock"),
                ("What does heat cause?", "metamorphism"),
                ("What is xylem?", "tissue"),
                ("What is thermohaline_circulation?", "current"),
            ]
            qa_hits = 0
            for q, expected_kw in qa_probes:
                ans = sys_obj.process_dialogue(q).response_text.lower()
                if expected_kw in ans:
                    qa_hits += 1
            qa_recall = round(qa_hits / len(qa_probes), 4)

            span_queries = [
                ("voltage conversion", "Transformer"),
                ("cristae respiration", "Mitochondrion"),
                ("external fragmentation", "Paging"),
                ("density differences in seawater", "Salinity"),
            ]
            span_hits = 0
            active_tenant = sys_obj.config.tenant_id or "default"
            hybrid_idx = getattr(sys_obj.services, "hybrid_span_index", None)
            for query, target_token in span_queries:
                if hybrid_idx is not None:
                    hits = hybrid_idx.query(
                        tenant_id=active_tenant,
                        query_text=query,
                        top_k=5,
                    )
                    joined = " ".join(
                        sys_obj.services.span_store.read_span_text(
                            active_tenant, h.span_id, include_overlap=False
                        )
                        or ""
                        for h in hits
                    )
                    if target_token.lower() in joined.lower():
                        span_hits += 1
                else:
                    for tid, did in sys_obj.services.span_store.list_all_documents():
                        if tid != active_tenant:
                            continue
                        for sp in sys_obj.services.span_store.list_document_spans(tid, did):
                            txt = sys_obj.services.span_store.read_span_text(tid, sp.span_id) or ""
                            if target_token.lower() in txt.lower():
                                span_hits += 1
                                break
                        else:
                            continue
                        break
            span_retrieval_recall = round(span_hits / len(span_queries), 4)

            # 4. ADR 009 fiction firewall check
            sys_fiction = build_cognitive_system(
                CognitiveSystemConfig(
                    world_id="fiction_bench", memory_dir=None, enable_logging=False
                )
            )
            try:
                ingest_documents(
                    DocumentIngestorConfig(
                        world_id="fiction_bench",
                        epistemic_modality="fictional",
                        audit_contradictions=False,
                    ),
                    system=sys_fiction,
                    document_source=[
                        ExtractedDocument(
                            doc_id="novel_1",
                            source="novel.txt",
                            title="Novel",
                            format="txt",
                            markdown_text="A griffin is a mythical beast. Starlight triggers portal opening.",
                        )
                    ],
                )
                fiction_belief_leaks = sum(
                    1
                    for n in sys_fiction.tiered_workspace.persistent.graph.nodes.values()
                    if n.node_type == HCIRNodeType.BELIEF
                )
            finally:
                sys_fiction.close()
        finally:
            sys_obj.close()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "extraction_recall": extraction_recall,
        "boilerplate_pollution_count": boilerplate_pollution_count,
        "qa_recall": qa_recall,
        "span_retrieval_recall": span_retrieval_recall,
        "fiction_belief_leaks": fiction_belief_leaks,
        "docs_ingested": stats_main.docs_ingested + stats_epub.docs_ingested,
        "propositions_committed": stats_main.propositions_committed
        + stats_epub.propositions_committed,
        "elapsed_ms": elapsed_ms,
        "per_chapter": per_chapter,
        "llm_tokens": 0,
    }


def main() -> int:
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    ok = (
        report["extraction_recall"] >= 0.90
        and report["boilerplate_pollution_count"] == 0
        and report["qa_recall"] >= 0.80
        and report["span_retrieval_recall"] >= 0.75
        and report["fiction_belief_leaks"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
