"""Plugin wrappers & SSRF-safe web article fetching for ``hbllm_doc_ingestor`` (0 LLM)."""

from __future__ import annotations

import hashlib
import urllib.request

from hbllm.hcir.capabilities.web_capabilities import (
    _SAFE_OPENER,
    DEFAULT_USER_AGENT,
    is_safe_url,
)
from hbllm.serving.document_extractors import (
    SUPPORTED_EXTENSIONS,
    ExtractedDocument,
    extract_bytes_document,
    extract_csv_bytes,
    extract_docx_bytes,
    extract_docx_text,
    extract_epub_bytes,
    extract_epub_text,
    extract_file_document,
    extract_main_html_article,
    extract_pdf_bytes,
    extract_pdf_text,
    extract_xlsx_bytes,
    extract_xlsx_text,
)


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


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ExtractedDocument",
    "extract_bytes_document",
    "extract_csv_bytes",
    "extract_docx_bytes",
    "extract_docx_text",
    "extract_epub_bytes",
    "extract_epub_text",
    "extract_file_document",
    "extract_main_html_article",
    "extract_pdf_bytes",
    "extract_pdf_text",
    "extract_xlsx_bytes",
    "extract_xlsx_text",
    "fetch_web_document",
]
