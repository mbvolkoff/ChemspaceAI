#!/usr/bin/env python
# coding: utf-8
"""
Agentic RAG knowledge store: chunked document text embedded into Postgres
via pgvector, searched by the classifier/extractor agents instead of
stuffing whole papers into the prompt.

The vector-store machinery is now the shared, domain-agnostic
``cs_copilot.knowledge`` core; this module is just the HIC caller
(``namespace="hic"`` → the ``ai.hic_document_chunks`` table). See
``docs/architecture/rag-knowledge.md``.
"""

from agno.knowledge.knowledge import Knowledge

from cs_copilot.knowledge.store import KnowledgeStore

from ..config import HicConfig
from ..db.engine import postgres_dsn

# Namespace whose table (hic_document_chunks) is what the mining pipeline
# populates; kept as a constant so the HIC ↔ shared-core mapping is explicit.
_NAMESPACE = "hic"


def build_hic_knowledge(config: HicConfig) -> Knowledge:
    """Build the Knowledge instance backing agentic RAG for this pipeline.

    Delegates to the shared ``KnowledgeStore`` (FastEmbed local ONNX embeddings,
    pgvector hybrid search) with the ``hic`` namespace, which resolves to the
    same ``ai.hic_document_chunks`` table this pipeline has always used —
    behavior is unchanged.
    """
    return KnowledgeStore(namespace=_NAMESPACE, db_url=postgres_dsn(config)).as_knowledge()
