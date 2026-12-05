"""Pure-HCIR book, EPUB, PDF, Markdown, and web article ingestion plugin."""

from __future__ import annotations

from plugins.hbllm_doc_ingestor.extractors import (
    ExtractedDocument,
    extract_epub_text,
    extract_file_document,
    extract_main_html_article,
    extract_pdf_text,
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
    "extract_epub_text",
    "extract_file_document",
    "extract_main_html_article",
    "extract_pdf_text",
    "fetch_web_document",
    "ingest_documents",
    "main",
]
