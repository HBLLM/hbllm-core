"""Module entry point for ``python -m plugins.hbllm_doc_ingestor``."""

from __future__ import annotations

from plugins.hbllm_doc_ingestor.ingestor import main

if __name__ == "__main__":
    raise SystemExit(main())
