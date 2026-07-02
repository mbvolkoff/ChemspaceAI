#!/usr/bin/env python
# coding: utf-8
"""
Document ingestion into a namespaced knowledge corpus.

Turns local files (PDF/XML) into embedded vector-store chunks by composing the
existing extract → chunk → embed pieces:

- extraction + chunking are reused from the HIC pipeline
  (``pipelines/hic_mining/extraction``) — those modules are already generic and
  carry no HIC-specific logic. (Lifting them into this package is future work;
  see ``docs/architecture/rag-knowledge.md``.)
- embedding + pgvector insert is ``KnowledgeStore.ingest`` (Agno
  ``Knowledge.add_content`` → FastEmbed + PgVector).

This module is UI-agnostic; the Chainlit upload handler is one caller.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

from .store import KnowledgeStore, default_knowledge_store

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Outcome of ingesting a single document."""

    document: str
    chunks: int
    error: Optional[str] = None


class DocumentIngestor:
    """Ingest local documents into a single :class:`KnowledgeStore` corpus."""

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    def ingest_path(
        self,
        path: Union[str, Path],
        *,
        name: Optional[str] = None,
        source: str = "upload",
        extra_metadata: Optional[Dict[str, str]] = None,
    ) -> IngestionResult:
        """Extract, chunk, and embed one document into the corpus.

        ``source`` tags each chunk's provenance ("upload", "doi", …) and
        ``extra_metadata`` merges extra fields (e.g. the DOI) into every chunk's
        metadata. Raises nothing for empty documents (0 chunks); unsupported file
        types propagate the extractor's ``ValueError`` to the caller.
        """
        # Imported here (not at module load) to keep this module importable even
        # when the optional `hic` extra providing pdfplumber is absent.
        from cs_copilot.pipelines.hic_mining.extraction.chunking import chunk_text
        from cs_copilot.pipelines.hic_mining.extraction.pdf_extract import extract

        path = Path(path)
        doc_name = name or path.name
        extracted = extract(path)
        chunks = chunk_text(extracted.combined_text())
        extra = dict(extra_metadata or {})
        for i, chunk in enumerate(chunks):
            self._store.ingest(
                chunk,
                name=doc_name,
                metadata={
                    "document": doc_name,
                    "chunk_index": str(i),
                    "source": source,
                    **extra,
                },
            )
        return IngestionResult(document=doc_name, chunks=len(chunks))


def ingest_documents(paths: List[Union[str, Path]], namespace: str) -> List[IngestionResult]:
    """Ingest several documents into ``namespace``, one result per input path.

    A failure on one document (unreadable file, unsupported type, extraction
    error) is captured as an ``IngestionResult.error`` and does not abort the
    batch. Raises ``HicConfigError`` only if the corpus DB is not configured.
    """
    store = default_knowledge_store(namespace)
    ingestor = DocumentIngestor(store)
    results: List[IngestionResult] = []
    for path in paths:
        try:
            results.append(ingestor.ingest_path(path))
        except Exception as exc:  # noqa: BLE001 - one bad doc must not fail the batch
            logger.exception("Failed to ingest %s", path)
            results.append(IngestionResult(document=str(path), chunks=0, error=str(exc)))
    return results
