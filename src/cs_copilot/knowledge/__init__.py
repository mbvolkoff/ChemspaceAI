#!/usr/bin/env python
# coding: utf-8
"""
Shared, domain-agnostic RAG / knowledge core.

Generalizes the vector-store machinery that originated in the HIC mining
pipeline (``pipelines/hic_mining/agents/knowledge.py``) so any corpus — not
just nanobody papers — can be embedded into pgvector and searched by an agent.

Public surface:
- ``KnowledgeStore(namespace, db_url)`` — Agno ``Knowledge`` (PgVector +
  FastEmbed) scoped to one namespace/corpus.
- ``default_knowledge_store(namespace)`` — build a store from the shared
  pgvector connection configuration (``HIC_PG_*`` env).
- ``KnowledgeRetrievalToolkit`` — the ``search_corpus`` retrieval surface,
  reusable by the Research agent and (later) the QSARIA report step.

See ``docs/architecture/rag-knowledge.md``.
"""

from .ingestion import DocumentIngestor, IngestionResult, ingest_documents
from .ingestion_toolkit import CorpusIngestionToolkit
from .store import KnowledgeStore, default_knowledge_store
from .toolkit import KnowledgeRetrievalToolkit

__all__ = [
    "KnowledgeStore",
    "default_knowledge_store",
    "KnowledgeRetrievalToolkit",
    "CorpusIngestionToolkit",
    "DocumentIngestor",
    "IngestionResult",
    "ingest_documents",
]
