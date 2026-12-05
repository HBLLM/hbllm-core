"""Hermetic unit tests for plugins/hbllm_doc_ingestor (EPUB, PDF, HTML, SSRF, ADR 009)."""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path

import pytest

from hbllm.hcir.nodes import HCIRNodeType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_doc_ingestor import (
    DocumentIngestorConfig,
    DocumentKnowledgeIngestor,
    extract_file_document,
    extract_main_html_article,
    fetch_web_document,
    ingest_documents,
)


def _write_synthetic_epub(path: Path) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Cell Biology Textbook</dc:title>"
        "</metadata>"
        "<manifest>"
        '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="c1"/><itemref idref="c2"/></spine>'
        "</package>"
    )
    ch1_xhtml = (
        "<html><head><title>Ch 1</title></head><body>"
        "<nav>Previous Next</nav>"
        "<article><h1>Organelles</h1>"
        "<p>A ribosome is an organelle. It synthesizes protein inside cells.</p>"
        "</article></body></html>"
    )
    ch2_xhtml = (
        "<html><head><title>Ch 2</title></head><body>"
        "<article><h1>Respiration</h1>"
        "<p>Glycolysis causes pyruvate production. It requires glucose.</p>"
        "</article></body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/ch1.xhtml", ch1_xhtml)
        zf.writestr("OEBPS/ch2.xhtml", ch2_xhtml)


def _write_synthetic_pdf(path: Path, lines: list[str]) -> None:
    stream_ops = ["BT", "/F1 12 Tf", "72 720 Td"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            stream_ops.append("0 -18 Td")
        stream_ops.append(f"({escaped}) Tj")
    stream_ops.append("ET")
    compressed = zlib.compress("\n".join(stream_ops).encode("latin-1"))

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R /MediaBox [0 0 612 792] >> endobj\n",
        (
            f"4 0 obj << /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode(
                "ascii"
            )
            + compressed
            + b"\nendstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(out))


def test_extract_and_ingest_epub_and_query_via_dialogue(tmp_path: Path) -> None:
    epub_path = tmp_path / "cell_bio.epub"
    _write_synthetic_epub(epub_path)

    doc = extract_file_document(epub_path)
    assert doc.format == "epub"
    assert doc.title == "Cell Biology Textbook"
    assert "Previous Next" not in doc.markdown_text
    assert "synthesizes protein" in doc.markdown_text

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="epub_test", memory_dir=None, enable_logging=False)
    )
    try:
        stats = ingest_documents(
            DocumentIngestorConfig(
                paths=(epub_path,), world_id="epub_test", audit_contradictions=False
            ),
            system=sys_obj,
        )
        assert stats.docs_ingested == 1
        assert stats.propositions_committed >= 2
        ans = sys_obj.process_dialogue("What is a ribosome?")
        assert "organelle" in ans.response_text.lower()
    finally:
        sys_obj.close()


def test_extract_and_ingest_compressed_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "physics.pdf"
    _write_synthetic_pdf(
        pdf_path,
        [
            "Capacitor Fundamentals",
            "A capacitor is an electrical component.",
            "It stores energy in an electric field.",
        ],
    )
    doc = extract_file_document(pdf_path)
    assert doc.format == "pdf"
    assert "electrical component" in doc.markdown_text

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="pdf_test", memory_dir=None, enable_logging=False)
    )
    try:
        stats = DocumentKnowledgeIngestor().ingest(
            DocumentIngestorConfig(
                paths=(pdf_path,), world_id="pdf_test", audit_contradictions=False
            ),
            system=sys_obj,
        )
        assert stats.docs_ingested == 1
        assert stats.propositions_committed >= 1
        ans = sys_obj.process_dialogue("What is a capacitor?")
        assert "component" in ans.response_text.lower()
    finally:
        sys_obj.close()


def test_html_main_article_strips_boilerplate_and_ssrf_blocks_private_url(tmp_path: Path) -> None:
    noisy_html = """
    <html>
      <head><title>Electromagnetism Guide</title></head>
      <body>
        <header><nav>Home Pricing Login Signup</nav></header>
        <div class="cookie-banner">We use cookies to track visitors.</div>
        <aside class="sidebar">Sponsored ad: cheap electronics!</aside>
        <main>
          <article>
            <h1>Transformer</h1>
            <p>A transformer is an electrical device. It transfers alternating current between circuits.</p>
            <table>
              <tr><th>Core</th><th>Role</th></tr>
              <tr><td>Silicon_steel</td><td>Magnetic flux</td></tr>
            </table>
          </article>
        </main>
        <footer>Copyright 2026 MegaCorp All Rights Reserved</footer>
      </body>
    </html>
    """
    title, md = extract_main_html_article(noisy_html, source_url="https://example.org/transformer")
    assert "Electromagnetism Guide" in title
    assert "cookies" not in md.lower()
    assert "cheap electronics" not in md.lower()
    assert "Home Pricing" not in md
    assert "Transformer" in md
    assert "Silicon_steel" in md

    with pytest.raises(ValueError, match="SSRF"):
        fetch_web_document("http://127.0.0.1/secret")


def test_fictional_book_modality_obeys_adr009_belief_firewall(tmp_path: Path) -> None:
    story_path = tmp_path / "fiction.md"
    story_path.write_text(
        "# Dragon Chronicles\n\nA wyvern is a winged dragon. Firebreath causes crystal melting.\n",
        encoding="utf-8",
    )
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="fiction_fw", memory_dir=None, enable_logging=False)
    )
    try:
        stats = ingest_documents(
            DocumentIngestorConfig(
                paths=(story_path,),
                world_id="fiction_fw",
                epistemic_modality="fictional",
                audit_contradictions=False,
            ),
            system=sys_obj,
        )
        assert stats.docs_ingested == 1
        assert stats.spans_indexed >= 1
        assert stats.concepts_created == 0
        beliefs = [
            n
            for n in sys_obj.tiered_workspace.persistent.graph.nodes.values()
            if n.node_type == HCIRNodeType.BELIEF
        ]
        assert len(beliefs) == 0
    finally:
        sys_obj.close()
