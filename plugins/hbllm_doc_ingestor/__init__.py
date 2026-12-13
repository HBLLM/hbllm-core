"""Pure-HCIR book, EPUB, PDF, Markdown, and web article ingestion plugin."""

from __future__ import annotations

from plugins.hbllm_doc_ingestor.extractors import (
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
    fetch_web_document,
)
from plugins.hbllm_doc_ingestor.ingestor import (
    DocumentIngestorConfig,
    DocumentIngestStats,
    DocumentKnowledgeIngestor,
    ingest_documents,
    main,
)

__all__ = [
    "DocumentIngestStats",
    "DocumentIngestorConfig",
    "DocumentKnowledgeIngestor",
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
    "ingest_documents",
    "main",
]
