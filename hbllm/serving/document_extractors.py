"""Pure-stdlib & optional-codec enterprise document extractors (0 LLM) for HBLLM Serving.

Supports `.md`, `.markdown`, `.txt`, `.html`, `.htm`, `.csv`, `.tsv`, `.docx`, `.xlsx`,
`.epub`, and `.pdf` with structure preservation (Markdown headings, pipe tables, and UTF-8
byte page boundaries).
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import posixpath
import re
import xml.etree.ElementTree as ET  # nosec B405 - parses trusted ZIP/OPF/OOXML safely
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.capabilities.web_capabilities import (
    _BOILERPLATE_ATTR_RE,
    SimpleHTMLTextExtractor,
)

logger = logging.getLogger(__name__)

try:
    from lxml import html as _lxml_html  # type: ignore[import-untyped]
except ImportError:
    _lxml_html = None  # type: ignore[assignment]

try:
    import trafilatura  # type: ignore[import-not-found]
except ImportError:
    trafilatura = None  # type: ignore[assignment]


SUPPORTED_EXTENSIONS = frozenset(
    {
        ".md",
        ".markdown",
        ".txt",
        ".html",
        ".htm",
        ".csv",
        ".tsv",
        ".docx",
        ".xlsx",
        ".epub",
        ".pdf",
    }
)

_MIME_TO_EXTENSION: dict[str, str] = {
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/plain": ".txt",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/epub+zip": ".epub",
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}

_DROP_HTML_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "button",
        "input",
        "select",
        "textarea",
        "iframe",
        "dialog",
        "menu",
        "figcaption",
    }
)
_BT_ET_RE = re.compile(rb"\bBT\b(.*?)\bET\b", re.DOTALL)
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized document ready for evidence collection & span ingestion."""

    doc_id: str
    source: str
    title: str
    format: str
    markdown_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _pipe_table(rows: Sequence[Sequence[str]], *, min_width: int = 1) -> str:
    """Serialize non-empty cell rows into a clean Markdown pipe table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", str(c or "")).strip().replace("|", "/") for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    width = max(min_width, max(len(r) for r in cleaned_rows))
    lines: list[str] = []
    for idx, row in enumerate(cleaned_rows):
        padded = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(padded[:width]) + " |")
        if idx == 0:
            lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    return "\n".join(lines)


def _lxml_serialize_table(table_el: Any) -> str:
    rows: list[list[str]] = []
    for tr in table_el.xpath(".//tr"):
        cells = [str(cell.text_content() or "") for cell in tr.xpath("./th|./td")]
        if any(c.strip() for c in cells):
            rows.append(cells)
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    if width < 2:
        return ""
    return _pipe_table(rows, min_width=2)


def _lxml_node_to_markdown(node: Any, out: list[str]) -> None:
    tag = str(getattr(node, "tag", "") or "").lower()
    if "}" in tag:
        tag = tag.split("}", 1)[1]
    if tag in _DROP_HTML_TAGS:
        return
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        txt = re.sub(r"\s+", " ", node.text_content() or "").strip()
        if txt:
            out.append(f"\n\n{'#' * int(tag[1])} {txt}\n\n")
        return
    if tag == "table":
        md_tbl = _lxml_serialize_table(node)
        if md_tbl:
            out.append(f"\n\n{md_tbl}\n\n")
        return
    if tag in ("ul", "ol"):
        items: list[str] = []
        for li in node.xpath("./li"):
            txt = re.sub(r"\s+", " ", li.text_content() or "").strip()
            if txt:
                items.append(f"- {txt}")
        if items:
            out.append("\n\n" + "\n".join(items) + "\n\n")
        return
    if tag == "p":
        txt = re.sub(r"\s+", " ", node.text_content() or "").strip()
        if txt:
            out.append(f"\n\n{txt}\n\n")
        return
    if node.text and node.text.strip():
        out.append(re.sub(r"[ \t]+", " ", node.text).strip() + " ")
    for child in node:
        _lxml_node_to_markdown(child, out)
        if child.tail and child.tail.strip():
            out.append(re.sub(r"[ \t]+", " ", child.tail).strip() + " ")


def _score_content_block(el: Any) -> float:
    text = re.sub(r"\s+", " ", el.text_content() or "").strip()
    if len(text) < 80:
        return -1.0
    anchor_len = sum(
        len(re.sub(r"\s+", " ", a.text_content() or "").strip()) for a in el.xpath(".//a")
    )
    return float(len(text)) - 1.5 * float(anchor_len)


def extract_main_html_article(html_text: str, *, source_url: str = "") -> tuple[str, str]:
    """Extract clean article title and Markdown body, stripping web boilerplate."""
    title = ""
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(
                html_text,
                output_format="markdown",
                include_tables=True,
                include_links=False,
            )
            if extracted and len(extracted.strip()) >= 80:
                if _lxml_html is not None:
                    doc = _lxml_html.fromstring(html_text)
                    t_els = doc.xpath("//head/title")
                    if t_els:
                        title = re.sub(r"\s+", " ", t_els[0].text_content() or "").strip()
                return title or source_url, extracted.strip()
        except Exception as exc:
            logger.debug("trafilatura fallback triggered: %s", exc)

    if _lxml_html is not None:
        try:
            doc = _lxml_html.fromstring(html_text)
            t_els = doc.xpath("//head/title")
            if t_els:
                title = re.sub(r"\s+", " ", t_els[0].text_content() or "").strip()

            to_drop: list[Any] = []
            for el in doc.iter():
                tag = str(getattr(el, "tag", "") or "").lower()
                if tag in ("html", "body"):
                    continue
                if tag in _DROP_HTML_TAGS:
                    to_drop.append(el)
                    continue
                attr_blob = " ".join(
                    str(el.attrib.get(k, "") or "") for k in ("id", "class", "role", "aria-label")
                ).strip()
                if attr_blob and _BOILERPLATE_ATTR_RE.search(attr_blob):
                    to_drop.append(el)
            for el in to_drop:
                parent = el.getparent()
                if parent is not None:
                    parent.remove(el)

            candidates = doc.xpath("//article") or doc.xpath("//main")
            best_root: Any = None
            if candidates:
                scored = sorted(
                    ((_score_content_block(c), c) for c in candidates),
                    key=lambda item: item[0],
                    reverse=True,
                )
                if scored and scored[0][0] > 0:
                    best_root = scored[0][1]

            if best_root is None:
                blocks = doc.xpath("//section | //div | //body")
                scored = sorted(
                    ((_score_content_block(b), b) for b in blocks),
                    key=lambda item: item[0],
                    reverse=True,
                )
                if scored and scored[0][0] > 0:
                    best_root = scored[0][1]

            if best_root is None:
                bodies = doc.xpath("//body")
                best_root = bodies[0] if bodies else doc

            chunks: list[str] = []
            _lxml_node_to_markdown(best_root, chunks)
            md_body = SimpleHTMLTextExtractor._normalize_chunks(chunks)
            if md_body.strip():
                return title or source_url, md_body
        except Exception as exc:
            logger.debug("lxml HTML fallback triggered: %s", exc)

    extractor = SimpleHTMLTextExtractor()
    extractor.feed(html_text)
    fallback_title, fallback_text = extractor.get_result()
    return fallback_title or source_url, fallback_text


_MAX_ARCHIVE_MEMBERS = 2000
_MAX_ARCHIVE_MEMBER_BYTES = 16 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_ARCHIVE_EXPANSION_RATIO = 100.0


def _safe_read_zip_member(
    zf: zipfile.ZipFile,
    member: str,
    *,
    state: dict[str, int],
) -> bytes:
    """Safely read a ZIP archive member with traversal, count, size, and ratio bounds."""
    norm = member.replace("\\", "/")
    if norm.startswith("/") or ".." in norm.split("/"):
        raise ValueError(f"Forbidden archive path traversal: {member!r}")
    state["members"] = state.get("members", 0) + 1
    if state["members"] > _MAX_ARCHIVE_MEMBERS:
        raise ValueError("Archive exceeds maximum member count")
    info = zf.getinfo(member)
    if info.file_size > _MAX_ARCHIVE_MEMBER_BYTES:
        raise ValueError("Archive member exceeds maximum expanded size")
    if info.file_size > 65536 and (
        info.file_size / max(1, info.compress_size) > _MAX_ARCHIVE_EXPANSION_RATIO
    ):
        raise ValueError("Archive member exceeds maximum compression expansion ratio")
    chunks: list[bytes] = []
    member_bytes = 0
    total_bytes = state.get("total_bytes", 0)
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            member_bytes += len(chunk)
            total_bytes += len(chunk)
            if member_bytes > _MAX_ARCHIVE_MEMBER_BYTES or total_bytes > _MAX_ARCHIVE_TOTAL_BYTES:
                raise ValueError("Archive exceeds safe extraction limits")
            chunks.append(chunk)
    state["total_bytes"] = total_bytes
    return b"".join(chunks)


def _safe_xml_fromstring(xml_bytes: bytes) -> ET.Element:
    """Parse XML bytes while rejecting DTD/ENTITY declarations."""
    low = xml_bytes.lower()
    if b"<!doctype" in low or b"<!entity" in low:
        raise ValueError("XML DTD/entity declarations are forbidden")
    return ET.fromstring(xml_bytes)  # nosec B314


def extract_epub_bytes(raw_bytes: bytes, *, source_name: str = "book.epub") -> ExtractedDocument:
    """Extract ordered chapter Markdown from raw EPUB bytes using bounded stdlib XML/ZIP."""
    chapter_markdowns: list[str] = []
    src_path = Path(source_name or "book.epub")
    book_title = src_path.stem
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    zip_state: dict[str, int] = {}

    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        if len(names) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError("Archive exceeds maximum member count")
        opf_path = ""
        if "META-INF/container.xml" in names:
            c_root = _safe_xml_fromstring(
                _safe_read_zip_member(zf, "META-INF/container.xml", state=zip_state)
            )
            for el in c_root.iter():
                if el.tag.endswith("rootfile") and "full-path" in el.attrib:
                    opf_path = el.attrib["full-path"]
                    break

        spine_files: list[str] = []
        if opf_path and opf_path in names:
            opf_dir = posixpath.dirname(opf_path)
            opf_root = _safe_xml_fromstring(_safe_read_zip_member(zf, opf_path, state=zip_state))
            manifest: dict[str, tuple[str, str]] = {}
            for el in opf_root.iter():
                local = el.tag.split("}", 1)[-1]
                if local == "title" and el.text and el.text.strip():
                    book_title = el.text.strip()
                elif local == "item" and "id" in el.attrib and "href" in el.attrib:
                    manifest[el.attrib["id"]] = (
                        el.attrib["href"],
                        el.attrib.get("media-type", ""),
                    )
            for el in opf_root.iter():
                if el.tag.split("}", 1)[-1] == "itemref":
                    idref = el.attrib.get("idref", "")
                    if idref in manifest:
                        href, mtype = manifest[idref]
                        if (
                            not mtype
                            or "html" in mtype
                            or href.endswith((".xhtml", ".html", ".htm"))
                        ):
                            resolved = posixpath.normpath(
                                posixpath.join(opf_dir, href) if opf_dir else href
                            )
                            if resolved in names:
                                spine_files.append(resolved)

        if not spine_files:
            spine_files = sorted(
                n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for member in spine_files:
            raw_html = _safe_read_zip_member(zf, member, state=zip_state).decode(
                "utf-8", errors="ignore"
            )
            _, md = extract_main_html_article(raw_html, source_url=member)
            if md.strip():
                chapter_markdowns.append(md.strip())

    combined = "\n\n".join(chapter_markdowns)
    if not combined.strip():
        raise RuntimeError(f"EPUB contained no extractable chapter text: {source_name}")
    return ExtractedDocument(
        doc_id=f"epub:{src_path.stem}:{content_sha256[:12]}",
        source=source_name,
        title=book_title,
        format="epub",
        markdown_text=combined,
        metadata={"chapters": len(chapter_markdowns), "content_sha256": content_sha256},
    )


def extract_epub_text(path: Path) -> ExtractedDocument:
    """Extract ordered chapter Markdown from an EPUB file on disk."""
    return extract_epub_bytes(path.read_bytes(), source_name=str(path))


def _decode_pdf_literal(raw: bytes) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in (110, 114):
                out.append("\n")
                i += 2
            elif nxt == 116:
                out.append(" ")
                i += 2
            elif nxt in (40, 41, 92):
                out.append(chr(nxt))
                i += 2
            elif 48 <= nxt <= 55:
                oct_digits = bytes([nxt])
                j = i + 2
                while j < min(n, i + 4) and 48 <= raw[j] <= 55:
                    oct_digits += bytes([raw[j]])
                    j += 1
                out.append(chr(int(oct_digits, 8)))
                i = j
            else:
                out.append(chr(nxt))
                i += 2
        else:
            out.append(chr(ch) if 32 <= ch < 127 or ch in (9, 10) else " ")
            i += 1
    return "".join(out)


def _decode_pdf_hex(raw: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", raw)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        data = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="ignore")
    return data.decode("latin-1", errors="ignore")


def _extract_pdf_text_ops(stream_bytes: bytes) -> list[str]:
    pieces: list[str] = []
    for bt_match in _BT_ET_RE.finditer(stream_bytes):
        block = bt_match.group(1)
        pos = 0
        n = len(block)
        block_buf: list[str] = []
        last_item = ""
        while pos < n:
            b = block[pos : pos + 1]
            if b == b"(":
                depth = 1
                j = pos + 1
                while j < n and depth > 0:
                    if block[j] == 92:
                        j += 2
                        continue
                    if block[j] == 40:
                        depth += 1
                    elif block[j] == 41:
                        depth -= 1
                    j += 1
                last_item = _decode_pdf_literal(block[pos + 1 : max(pos + 1, j - 1)])
                pos = j
                continue
            if b == b"<" and pos + 1 < n and block[pos + 1 : pos + 2] != b"<":
                end_hex = block.find(b">", pos + 1)
                if end_hex != -1:
                    last_item = _decode_pdf_hex(block[pos + 1 : end_hex])
                    pos = end_hex + 1
                    continue
            if b == b"[":
                end_arr = block.find(b"]", pos + 1)
                if end_arr != -1:
                    arr_bytes = block[pos + 1 : end_arr]
                    arr_parts: list[str] = []
                    ap = 0
                    an = len(arr_bytes)
                    while ap < an:
                        if arr_bytes[ap : ap + 1] == b"(":
                            depth = 1
                            aj = ap + 1
                            while aj < an and depth > 0:
                                if arr_bytes[aj] == 92:
                                    aj += 2
                                    continue
                                if arr_bytes[aj] == 40:
                                    depth += 1
                                elif arr_bytes[aj] == 41:
                                    depth -= 1
                                aj += 1
                            arr_parts.append(_decode_pdf_literal(arr_bytes[ap + 1 : aj - 1]))
                            ap = aj
                        elif arr_bytes[ap : ap + 1] == b"<":
                            aend = arr_bytes.find(b">", ap + 1)
                            if aend != -1:
                                arr_parts.append(_decode_pdf_hex(arr_bytes[ap + 1 : aend]))
                                ap = aend + 1
                            else:
                                ap += 1
                        else:
                            ap += 1
                    last_item = "".join(arr_parts)
                    pos = end_arr + 1
                    continue
            m_op = re.match(rb"\s*(T[jJm*dD]|['\"])", block[pos:])
            if m_op:
                op = m_op.group(1)
                if op in (b"Tj", b"TJ", b"'", b'"') and last_item:
                    if op in (b"'", b'"') and block_buf:
                        block_buf.append("\n")
                    block_buf.append(last_item)
                    last_item = ""
                elif op in (b"T*", b"Td", b"TD"):
                    if block_buf and not block_buf[-1].endswith("\n"):
                        block_buf.append("\n")
                pos += m_op.end()
                continue
            pos += 1
        joined = "".join(block_buf).strip()
        if joined:
            pieces.append(joined)
    return pieces


def _extract_pdf_pages_builtin(raw_bytes: bytes) -> list[str]:
    if b"/Encrypt" in raw_bytes:
        raise RuntimeError("Encrypted PDF cannot be decoded without optional pypdf/fitz support")
    pages: list[str] = []
    for m in _PDF_STREAM_RE.finditer(raw_bytes):
        header_window = raw_bytes[max(0, m.start() - 256) : m.start()]
        stream_data = m.group(1)
        if b"/FlateDecode" in header_window:
            try:
                stream_data = zlib.decompress(stream_data)
            except zlib.error:
                continue
        if b"BT" in stream_data and (b"Tj" in stream_data or b"TJ" in stream_data):
            ops_text = "\n\n".join(
                c.strip() for c in _extract_pdf_text_ops(stream_data) if c.strip()
            )
            if ops_text:
                ops_text = re.sub(r"[ \t]+\n", "\n", ops_text)
                pages.append(ops_text)
    return pages


def extract_pdf_bytes(raw_bytes: bytes, *, source_name: str = "document.pdf") -> ExtractedDocument:
    """Extract structure-preserving per-page Markdown & byte page boundaries from PDF bytes."""
    pages_text: list[str] = []
    src_path = Path(source_name or "document.pdf")
    try:
        import fitz  # type: ignore[import-not-found]

        with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
            for page in doc:
                txt = page.get_text("text").strip()
                if txt:
                    pages_text.append(txt)
    except ImportError:
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(io.BytesIO(raw_bytes))
            for p in reader.pages:
                txt = (p.extract_text() or "").strip()
                if txt:
                    pages_text.append(txt)
        except ImportError:
            pages_text = _extract_pdf_pages_builtin(raw_bytes)

    if not pages_text:
        raise RuntimeError(
            f"No extractable text found in PDF (scanned image PDFs require OCR): {source_name}"
        )

    parts: list[str] = []
    page_boundaries: list[dict[str, int]] = []
    byte_cursor = 0
    for idx, p_txt in enumerate(pages_text, start=1):
        block = f"## Page {idx}\n\n{p_txt.strip()}"
        if parts:
            parts.append("\n\n")
            byte_cursor += 2
        b_len = len(block.encode("utf-8"))
        page_boundaries.append(
            {"page": idx, "byte_start": byte_cursor, "byte_end": byte_cursor + b_len}
        )
        parts.append(block)
        byte_cursor += b_len

    combined = "".join(parts)
    return ExtractedDocument(
        doc_id=f"pdf:{src_path.stem}:{hashlib.blake2b(source_name.encode(), digest_size=6).hexdigest()}",
        source=source_name,
        title=src_path.stem.replace("_", " ").replace("-", " "),
        format="pdf",
        markdown_text=combined,
        metadata={"pages": len(pages_text), "page_boundaries": page_boundaries},
    )


def extract_pdf_text(path: Path) -> ExtractedDocument:
    """Extract text from a PDF file using PyMuPDF, pypdf, or built-in Flate stream decoder."""
    return extract_pdf_bytes(path.read_bytes(), source_name=str(path))


def _xml_local_tag(el: Any) -> str:
    tag = str(getattr(el, "tag", "") or "")
    return tag.split("}", 1)[-1]


def _docx_paragraph_text(p_el: Any) -> str:
    pieces: list[str] = []
    for sub in p_el.iter():
        ltag = _xml_local_tag(sub)
        if ltag == "t" and sub.text:
            pieces.append(sub.text)
        elif ltag == "tab":
            pieces.append(" ")
        elif ltag in ("br", "cr"):
            pieces.append("\n")
    return re.sub(r"[ \t]+", " ", "".join(pieces)).strip()


def _docx_paragraph_heading_and_bullet(p_el: Any) -> tuple[int, bool]:
    heading_level = 0
    is_bullet = False
    for sub in p_el.iter():
        ltag = _xml_local_tag(sub)
        if ltag == "pStyle":
            for k, val in sub.attrib.items():
                if k.endswith("val") or k == "val":
                    m = re.search(r"(?:heading|title)\s*([1-6])?", val, re.IGNORECASE)
                    if m:
                        heading_level = int(m.group(1)) if m.group(1) else 1
        elif ltag == "numPr":
            is_bullet = True
    return heading_level, is_bullet


def extract_docx_bytes(
    raw_bytes: bytes, *, source_name: str = "document.docx"
) -> ExtractedDocument:
    """Extract headings, paragraphs, and Markdown tables from OOXML `.docx` bytes."""
    src_path = Path(source_name or "document.docx")
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    zip_state: dict[str, int] = {}
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        if len(zf.namelist()) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError("Archive exceeds maximum member count")
        if "word/document.xml" not in zf.namelist():
            raise RuntimeError(f"Invalid DOCX archive (missing word/document.xml): {source_name}")
        root = _safe_xml_fromstring(_safe_read_zip_member(zf, "word/document.xml", state=zip_state))

    body = next((el for el in root.iter() if _xml_local_tag(el) == "body"), root)
    blocks: list[str] = []
    title = ""
    table_count = 0

    for child in body:
        ltag = _xml_local_tag(child)
        if ltag == "p":
            txt = _docx_paragraph_text(child)
            if not txt:
                continue
            lvl, is_bullet = _docx_paragraph_heading_and_bullet(child)
            if lvl > 0:
                if not title:
                    title = txt
                blocks.append(f"{'#' * lvl} {txt}")
            elif is_bullet:
                blocks.append(f"- {txt}")
            else:
                blocks.append(txt)
        elif ltag == "tbl":
            rows: list[list[str]] = []
            for tr in child:
                if _xml_local_tag(tr) != "tr":
                    continue
                row_cells: list[str] = []
                for tc in tr:
                    if _xml_local_tag(tc) != "tc":
                        continue
                    cell_paras = [
                        _docx_paragraph_text(p) for p in tc.iter() if _xml_local_tag(p) == "p"
                    ]
                    row_cells.append(" ".join(p for p in cell_paras if p))
                if any(c.strip() for c in row_cells):
                    rows.append(row_cells)
            tbl_md = _pipe_table(rows)
            if tbl_md:
                table_count += 1
                blocks.append(tbl_md)

    combined = "\n\n".join(blocks).strip()
    if not combined:
        raise RuntimeError(f"DOCX contained no extractable text: {source_name}")
    return ExtractedDocument(
        doc_id=f"docx:{src_path.stem}:{content_sha256[:12]}",
        source=source_name,
        title=title or src_path.stem.replace("_", " ").replace("-", " "),
        format="docx",
        markdown_text=combined,
        metadata={"tables": table_count, "blocks": len(blocks), "content_sha256": content_sha256},
    )


def extract_docx_text(path: Path) -> ExtractedDocument:
    """Extract headings, paragraphs, and Markdown tables from a `.docx` file."""
    return extract_docx_bytes(path.read_bytes(), source_name=str(path))


def _xlsx_col_index(cell_ref: str) -> int:
    col = 0
    for ch in cell_ref:
        if ch.isalpha():
            col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return max(0, col - 1)


def extract_xlsx_bytes(
    raw_bytes: bytes, *, source_name: str = "workbook.xlsx"
) -> ExtractedDocument:
    """Extract sheets and Markdown tables from OOXML `.xlsx` bytes with formula provenance."""
    src_path = Path(source_name or "workbook.xlsx")
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    zip_state: dict[str, int] = {}
    formula_cells = 0
    formula_cell_refs: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        if len(names) > _MAX_ARCHIVE_MEMBERS:
            raise ValueError("Archive exceeds maximum member count")
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = _safe_xml_fromstring(
                _safe_read_zip_member(zf, "xl/sharedStrings.xml", state=zip_state)
            )
            for si in ss_root:
                if _xml_local_tag(si) != "si":
                    continue
                parts = [sub.text for sub in si.iter() if _xml_local_tag(sub) == "t" and sub.text]
                shared_strings.append("".join(parts))

        rel_targets: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = _safe_xml_fromstring(
                _safe_read_zip_member(zf, "xl/_rels/workbook.xml.rels", state=zip_state)
            )
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    resolved = posixpath.normpath(
                        target.lstrip("/")
                        if target.startswith("/")
                        else posixpath.join("xl", target)
                    )
                    rel_targets[rid] = resolved

        sheet_specs: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb_root = _safe_xml_fromstring(
                _safe_read_zip_member(zf, "xl/workbook.xml", state=zip_state)
            )
            for el in wb_root.iter():
                if _xml_local_tag(el) == "sheet":
                    sname = el.attrib.get("name", "Sheet")
                    rid = next(
                        (v for k, v in el.attrib.items() if k.endswith("id") or k == "id"),
                        "",
                    )
                    target = rel_targets.get(rid, "")
                    if target in names:
                        sheet_specs.append((sname, target))

        if not sheet_specs:
            for member in sorted(names):
                if member.startswith("xl/worksheets/sheet") and member.endswith(".xml"):
                    sheet_specs.append((Path(member).stem, member))

        sheet_blocks: list[str] = []
        sheet_names: list[str] = []
        for sname, spath in sheet_specs:
            s_root = _safe_xml_fromstring(_safe_read_zip_member(zf, spath, state=zip_state))
            rows: list[list[str]] = []
            for row_el in s_root.iter():
                if _xml_local_tag(row_el) != "row":
                    continue
                row_map: dict[int, str] = {}
                next_col = 0
                for c_el in row_el:
                    if _xml_local_tag(c_el) != "c":
                        continue
                    cref = c_el.attrib.get("r", "")
                    c_idx = _xlsx_col_index(cref) if cref else next_col
                    next_col = c_idx + 1
                    f_el = next((ch for ch in c_el if _xml_local_tag(ch) == "f"), None)
                    if f_el is not None:
                        formula_cells += 1
                        if len(formula_cell_refs) < 200:
                            formula_cell_refs.append(f"{sname}!{cref or c_idx}")
                    ctype = c_el.attrib.get("t", "")
                    val_text = ""
                    if ctype == "inlineStr":
                        val_text = "".join(
                            sub.text
                            for sub in c_el.iter()
                            if _xml_local_tag(sub) == "t" and sub.text
                        )
                    else:
                        v_el = next((ch for ch in c_el if _xml_local_tag(ch) == "v"), None)
                        raw_v = (v_el.text or "") if v_el is not None else ""
                        if ctype == "s" and raw_v.strip().isdigit():
                            s_i = int(raw_v.strip())
                            val_text = (
                                shared_strings[s_i] if 0 <= s_i < len(shared_strings) else raw_v
                            )
                        elif ctype == "b":
                            val_text = "TRUE" if raw_v.strip() == "1" else "FALSE"
                        else:
                            val_text = raw_v
                    if val_text.strip():
                        row_map[c_idx] = val_text.strip()
                if row_map:
                    max_col = max(row_map.keys())
                    rows.append([row_map.get(ci, "") for ci in range(max_col + 1)])
            tbl_md = _pipe_table(rows)
            if tbl_md:
                sheet_names.append(sname)
                sheet_blocks.append(f"## Sheet: {sname}\n\n{tbl_md}")

    combined = "\n\n".join(sheet_blocks).strip()
    if not combined:
        raise RuntimeError(f"XLSX contained no extractable cells: {source_name}")
    return ExtractedDocument(
        doc_id=f"xlsx:{src_path.stem}:{content_sha256[:12]}",
        source=source_name,
        title=src_path.stem.replace("_", " ").replace("-", " "),
        format="xlsx",
        markdown_text=combined,
        metadata={
            "sheets": sheet_names,
            "sheet_count": len(sheet_names),
            "content_sha256": content_sha256,
            "formula_cells": formula_cells,
            "has_cached_formulas": formula_cells > 0,
            "formula_provenance": "cached_values_only" if formula_cells > 0 else "none",
            "formula_cell_refs": formula_cell_refs,
        },
    )


def extract_xlsx_text(path: Path) -> ExtractedDocument:
    """Extract sheets and Markdown tables from an `.xlsx` file."""
    return extract_xlsx_bytes(path.read_bytes(), source_name=str(path))


def extract_csv_bytes(
    raw_bytes: bytes, *, source_name: str = "table.csv", delimiter: str = ","
) -> ExtractedDocument:
    """Parse delimited CSV/TSV bytes into a Markdown pipe table."""
    src_path = Path(source_name or "table.csv")
    decoded = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    rows = [[str(cell) for cell in row] for row in reader if any(c.strip() for c in row)]
    tbl_md = _pipe_table(rows)
    if not tbl_md:
        raise RuntimeError(f"CSV/TSV contained no non-empty rows: {source_name}")
    fmt = "tsv" if delimiter == "\t" else "csv"
    return ExtractedDocument(
        doc_id=f"{fmt}:{src_path.stem}:{hashlib.blake2b(source_name.encode(), digest_size=6).hexdigest()}",
        source=source_name,
        title=src_path.stem.replace("_", " ").replace("-", " "),
        format=fmt,
        markdown_text=tbl_md,
        metadata={"rows": len(rows)},
    )


def extract_bytes_document(
    raw_bytes: bytes,
    *,
    filename: str = "",
    content_type: str = "",
) -> ExtractedDocument:
    """Dispatch raw uploaded document bytes into a structure-preserving ``ExtractedDocument``."""
    suffix = Path(filename).suffix.lower() if filename else ""
    if not suffix and content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        suffix = _MIME_TO_EXTENSION.get(mime, "")
    if not suffix:
        suffix = ".txt"

    src_name = filename or f"uploaded{suffix}"
    stem = Path(src_name).stem or "uploaded"
    digest = hashlib.blake2b(src_name.encode(), digest_size=6).hexdigest()

    if suffix == ".pdf":
        return extract_pdf_bytes(raw_bytes, source_name=src_name)
    if suffix == ".docx":
        return extract_docx_bytes(raw_bytes, source_name=src_name)
    if suffix == ".xlsx":
        return extract_xlsx_bytes(raw_bytes, source_name=src_name)
    if suffix == ".epub":
        return extract_epub_bytes(raw_bytes, source_name=src_name)
    if suffix == ".csv":
        return extract_csv_bytes(raw_bytes, source_name=src_name, delimiter=",")
    if suffix == ".tsv":
        return extract_csv_bytes(raw_bytes, source_name=src_name, delimiter="\t")
    if suffix in (".html", ".htm"):
        decoded = raw_bytes.decode("utf-8", errors="ignore")
        title, md = extract_main_html_article(decoded, source_url=src_name)
        return ExtractedDocument(
            doc_id=f"html:{stem}:{digest}",
            source=src_name,
            title=title or stem,
            format="html",
            markdown_text=md,
        )
    if suffix in (".md", ".markdown", ".txt"):
        decoded = raw_bytes.decode("utf-8", errors="ignore")
        return ExtractedDocument(
            doc_id=f"doc:{stem}:{digest}",
            source=src_name,
            title=stem,
            format=suffix.lstrip("."),
            markdown_text=decoded,
        )
    raise ValueError(f"Unsupported document extension {suffix!r} for {src_name}")


def extract_file_document(path: Path) -> ExtractedDocument:
    """Extract normalized Markdown/text from a local Markdown, HTML, CSV, DOCX, XLSX, EPUB, or PDF file."""
    return extract_bytes_document(path.read_bytes(), filename=str(path))
