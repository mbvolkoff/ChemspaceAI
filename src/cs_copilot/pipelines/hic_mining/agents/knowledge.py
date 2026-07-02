#!/usr/bin/env python
# coding: utf-8
"""
Agentic RAG knowledge store: chunked document text embedded into Postgres
via pgvector, searched by the classifier/extractor agents instead of
stuffing whole papers into the prompt.
"""

from agno.knowledge.embedder.fastembed import FastEmbedEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.pgvector import PgVector, SearchType

from ..config import HicConfig
from ..db.engine import postgres_dsn

_TABLE_NAME = "hic_document_chunks"
_SCHEMA = "ai"


def build_hic_knowledge(config: HicConfig) -> Knowledge:
    """Build the Knowledge instance backing agentic RAG for this pipeline.

    Uses FastEmbedEmbedder (local ONNX model, BAAI/bge-small-en-v1.5) rather
    than a hosted embedding API: the pipeline's LLM provider is DeepSeek
    (which has no first-party embedding endpoint), and this avoids requiring
    a second paid API key/account just for embeddings — consistent with the
    project's self-hostable, DeepSeek-first stance.
    """
    return Knowledge(
        vector_db=PgVector(
            table_name=_TABLE_NAME,
            schema=_SCHEMA,
            db_url=postgres_dsn(config),
            search_type=SearchType.hybrid,
            embedder=FastEmbedEmbedder(),
        ),
        max_results=10,
    )
