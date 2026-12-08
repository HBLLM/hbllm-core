"""Hermetic unit tests for plugins/hbllm_doc_ingestor (EPUB, PDF, HTML, SSRF, ADR 009)."""

from __future__ import annotations

import io
import zipfile
import zlib
from pathlib import Path

import pytest

from hbllm.hcir.nodes import HCIRNodeType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_doc_ingestor import (
    DocumentIngestorConfig,
    DocumentKnowledgeIngestor,
    extract_bytes_document,
    extract_csv_bytes,
    extract_docx_bytes,
    extract_file_document,
    extract_main_html_article,
    extract_pdf_bytes,
    extract_xlsx_bytes,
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


def _make_docx_bytes() -> bytes:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Structural Design Spec</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Section 3.1 Foundation Limits</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>Exterior footings require 40 MPa minimum compressive strength.</w:t></w:r></w:p>"
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Element</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Strength</w:t></w:r></w:p></w:tc></w:tr>"
        "<w:tr><w:tc><w:p><w:r><w:t>Slab</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>30 MPa</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="StrengthSchedule" sheetId="1" r:id="rId1"/>'
        '<sheet name="Curing" sheetId="2" r:id="rId2"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>'
        "</Relationships>"
    )
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<si><t>Component</t></si>"
        "<si><t>Value</t></si>"
        "<si><t>Exterior Footing</t></si>"
        "<si><t>Parameter</t></si>"
        "<si><t>Wet Curing Days</t></si>"
        "</sst>"
    )
    s1_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>40</v></c><c r="C2" t="inlineStr"><is><t>MPa</t></is></c></row>'
        "</sheetData></worksheet>"
    )
    s2_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>3</v></c><c r="B1" t="s"><v>4</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>14</v></c></row>'
        "</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", s1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", s2_xml)
    return buf.getvalue()


def _make_multipage_pdf_bytes() -> bytes:
    s1 = zlib.compress(b"BT (Page one general scope statement for project Alpha.) Tj ET")
    s2 = zlib.compress(b"BT (Section 4.2 Roof insulation thickness is 120 mm.) Tj ET")
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length "
        + str(len(s1)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + s1
        + b"\nendstream endobj\n"
        b"2 0 obj << /Length "
        + str(len(s2)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + s2
        + b"\nendstream endobj\n%%EOF"
    )


def test_enterprise_docx_xlsx_csv_and_multipage_pdf_extractors(tmp_path: Path) -> None:
    """DOCX, XLSX, CSV, and multi-page PDF extract cleanly with headings, tables & page bounds."""
    docx_doc = extract_docx_bytes(_make_docx_bytes(), source_name="spec.docx")
    assert docx_doc.format == "docx"
    assert "# Structural Design Spec" in docx_doc.markdown_text
    assert "## Section 3.1 Foundation Limits" in docx_doc.markdown_text
    assert "| Element | Strength |" in docx_doc.markdown_text
    assert "| Slab | 30 MPa |" in docx_doc.markdown_text

    xlsx_doc = extract_xlsx_bytes(_make_xlsx_bytes(), source_name="schedule.xlsx")
    assert xlsx_doc.format == "xlsx"
    assert xlsx_doc.metadata["sheets"] == ["StrengthSchedule", "Curing"]
    assert "## Sheet: StrengthSchedule" in xlsx_doc.markdown_text
    assert "| Exterior Footing | 40 | MPa |" in xlsx_doc.markdown_text
    assert "## Sheet: Curing" in xlsx_doc.markdown_text

    csv_doc = extract_csv_bytes(
        b"Zone,Rate\nprod,100 req/s\nstaging,1000 req/s\n", source_name="limits.csv"
    )
    assert csv_doc.format == "csv"
    assert "| Zone | Rate |" in csv_doc.markdown_text
    assert "| prod | 100 req/s |" in csv_doc.markdown_text

    pdf_doc = extract_pdf_bytes(_make_multipage_pdf_bytes(), source_name="spec.pdf")
    assert pdf_doc.format == "pdf"
    assert pdf_doc.metadata["pages"] == 2
    bounds = pdf_doc.metadata["page_boundaries"]
    assert len(bounds) == 2
    md_bytes = pdf_doc.markdown_text.encode("utf-8")
    p2_slice = md_bytes[bounds[1]["byte_start"] : bounds[1]["byte_end"]].decode("utf-8")
    assert "Roof insulation thickness is 120 mm." in p2_slice

    # Dispatch via filename & disk file path
    via_dispatch = extract_bytes_document(
        _make_xlsx_bytes(),
        filename="schedule.xlsx",
    )
    assert via_dispatch.format == "xlsx"
    docx_path = tmp_path / "spec.docx"
    docx_path.write_bytes(_make_docx_bytes())
    via_file = extract_file_document(docx_path)
    assert "| Slab | 30 MPa |" in via_file.markdown_text
