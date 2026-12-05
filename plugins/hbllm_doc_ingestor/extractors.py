"""Book, EPUB, PDF, Markdown, and main-article web extractors (0 LLM)."""

from __future__ import annotations

import hashlib
import posixpath
import re
import urllib.request
import xml.etree.ElementTree as ET  # nosec B405 - parses trusted ZIP/OPF XML safely
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.capabilities.web_capabilities import (
    _BOILERPLATE_ATTR_RE,
    _SAFE_OPENER,
    DEFAULT_USER_AGENT,
    SimpleHTMLTextExtractor,
    is_safe_url,
)

try:
    from lxml import html as _lxml_html  # type: ignore[import-untyped]
except ImportError:
    _lxml_html = None  # type: ignore[assignment]

try:
    import trafilatura  # type: ignore[import-not-found]
except ImportError:
    trafilatura = None  # type: ignore[assignment]


SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm", ".epub", ".pdf"})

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
    """Normalized document ready for ``OutOfCoreTrainingCorpus`` & T4 reading."""

    doc_id: str
    source: str
    title: str
    format: str
    markdown_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _lxml_serialize_table(table_el: Any) -> str:
    rows: list[list[str]] = []
    for tr in table_el.xpath(".//tr"):
        cells: list[str] = []
        for cell in tr.xpath("./th|./td"):
            txt = re.sub(r"\s+", " ", cell.text_content() or "").strip().replace("|", "/")
            cells.append(txt)
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    if width < 2:
        return ""
    lines: list[str] = []
    for idx, row in enumerate(rows):
        padded = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(padded[:width]) + " |")
        if idx == 0:
            lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    return "\n".join(lines)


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
        except Exception:
            pass

    if _lxml_html is not None:
        try:
            doc = _lxml_html.fromstring(html_text)
            t_els = doc.xpath("//head/title")
            if t_els:
                title = re.sub(r"\s+", " ", t_els[0].text_content() or "").strip()

            # Remove ignored structural and boilerplate elements safely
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
        except Exception:
            pass

    extractor = SimpleHTMLTextExtractor()
    extractor.feed(html_text)
    fallback_title, fallback_text = extractor.get_result()
    return fallback_title or source_url, fallback_text


def extract_epub_text(path: Path) -> ExtractedDocument:
    """Extract ordered chapter Markdown from an EPUB book using stdlib XML/ZIP."""
    chapter_markdowns: list[str] = []
    book_title = path.stem

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        opf_path = ""
        if "META-INF/container.xml" in names:
            c_root = ET.fromstring(zf.read("META-INF/container.xml"))  # nosec B314
            for el in c_root.iter():
                if el.tag.endswith("rootfile") and "full-path" in el.attrib:
                    opf_path = el.attrib["full-path"]
                    break

        spine_files: list[str] = []
        if opf_path and opf_path in names:
            opf_dir = posixpath.dirname(opf_path)
            opf_root = ET.fromstring(zf.read(opf_path))  # nosec B314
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
            raw_html = zf.read(member).decode("utf-8", errors="ignore")
            _, md = extract_main_html_article(raw_html, source_url=member)
            if md.strip():
                chapter_markdowns.append(md.strip())

    combined = "\n\n".join(chapter_markdowns)
    if not combined.strip():
        raise RuntimeError(f"EPUB contained no extractable chapter text: {path}")
    return ExtractedDocument(
        doc_id=f"epub:{path.stem}:{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}",
        source=str(path),
        title=book_title,
        format="epub",
        markdown_text=combined,
        metadata={"chapters": len(chapter_markdowns)},
    )


def _decode_pdf_literal(raw: bytes) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            if nxt in (110, 114):  # \n or \r
                out.append("\n")
                i += 2
            elif nxt == 116:  # \t
                out.append(" ")
                i += 2
            elif nxt in (40, 41, 92):  # \( \) \\
                out.append(chr(nxt))
                i += 2
            elif 48 <= nxt <= 55:  # octal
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
                    if block[j] == 92:  # escape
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


def _extract_pdf_builtin(raw_bytes: bytes) -> str:
    if b"/Encrypt" in raw_bytes:
        raise RuntimeError("Encrypted PDF cannot be decoded without optional pypdf/fitz support")
    chunks: list[str] = []
    for m in _PDF_STREAM_RE.finditer(raw_bytes):
        header_window = raw_bytes[max(0, m.start() - 256) : m.start()]
        stream_data = m.group(1)
        if b"/FlateDecode" in header_window:
            try:
                stream_data = zlib.decompress(stream_data)
            except zlib.error:
                continue
        if b"BT" in stream_data and (b"Tj" in stream_data or b"TJ" in stream_data):
            chunks.extend(_extract_pdf_text_ops(stream_data))
    text = "\n\n".join(c for c in chunks if c.strip())
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def extract_pdf_text(path: Path) -> ExtractedDocument:
    """Extract text from a PDF using PyMuPDF, pypdf, or built-in Flate stream decoder."""
    text = ""
    page_count = 0
    try:
        import fitz  # type: ignore[import-not-found]

        with fitz.open(path) as doc:
            page_count = len(doc)
            text = "\n\n".join(
                page.get_text("text") for page in doc if page.get_text("text").strip()
            )
    except ImportError:
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(str(path))
            page_count = len(reader.pages)
            pages = [p.extract_text() or "" for p in reader.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
        except ImportError:
            raw_bytes = path.read_bytes()
            text = _extract_pdf_builtin(raw_bytes)

    if not text.strip():
        raise RuntimeError(
            f"No extractable text found in PDF (scanned image PDFs require OCR): {path}"
        )

    return ExtractedDocument(
        doc_id=f"pdf:{path.stem}:{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}",
        source=str(path),
        title=path.stem.replace("_", " ").replace("-", " "),
        format="pdf",
        markdown_text=text.strip(),
        metadata={"pages": page_count},
    )


def extract_file_document(path: Path) -> ExtractedDocument:
    """Extract normalized Markdown/text from a local book, Markdown, HTML, EPUB, or PDF file."""
    suffix = path.suffix.lower()
    if suffix == ".epub":
        return extract_epub_text(path)
    if suffix == ".pdf":
        return extract_pdf_text(path)
    if suffix in (".html", ".htm"):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        title, md = extract_main_html_article(raw, source_url=path.name)
        return ExtractedDocument(
            doc_id=f"html:{path.stem}:{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}",
            source=str(path),
            title=title or path.stem,
            format="html",
            markdown_text=md,
        )
    if suffix in (".md", ".markdown", ".txt"):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return ExtractedDocument(
            doc_id=f"doc:{path.stem}:{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}",
            source=str(path),
            title=path.stem,
            format=suffix.lstrip("."),
            markdown_text=raw,
        )
    raise ValueError(f"Unsupported document extension {suffix!r} for {path}")


def fetch_web_document(
    url: str,
    *,
    timeout: float = 15.0,
    max_bytes: int = 2_000_000,
    user_agent: str = DEFAULT_USER_AGENT,
) -> ExtractedDocument:
    """Fetch a public HTTP(S) page via the SSRF-guarded opener and extract main article prose."""
    safe, reason = is_safe_url(url)
    if not safe:
        raise ValueError(f"URL rejected by SSRF safety guard: {reason}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8,*/*;q=0.5",
        },
    )
    with _SAFE_OPENER.open(req, timeout=timeout) as resp:  # nosec B310 - SSRF validated
        content_type = str(resp.headers.get("Content-Type", "")).lower()
        if not any(tok in content_type for tok in ("text/", "html", "xml", "json")):
            raise ValueError(f"Unsupported web content type {content_type!r} for {url}")
        raw_bytes = resp.read(max_bytes)
        charset = resp.headers.get_content_charset() or "utf-8"
        decoded = raw_bytes.decode(charset, errors="replace")

    if "html" in content_type or "<html" in decoded.lower() or "<body" in decoded.lower():
        title, md = extract_main_html_article(decoded, source_url=url)
        fmt = "html"
    else:
        title, md = url, decoded.strip()
        fmt = "text"

    return ExtractedDocument(
        doc_id=f"web:{hashlib.blake2b(url.encode(), digest_size=8).hexdigest()}",
        source=url,
        title=title or url,
        format=fmt,
        markdown_text=md,
    )
