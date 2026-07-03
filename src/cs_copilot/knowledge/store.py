#!/usr/bin/env python
# coding: utf-8
"""
Namespaced vector-store wrapper over Agno ``Knowledge`` (PgVector + FastEmbed).

One ``KnowledgeStore`` == one corpus, identified by a ``namespace`` string that
maps to a dedicated pgvector table (``{namespace}_document_chunks`` in schema
``ai``). This keeps corpora isolated: the persistent ``hic`` corpus, a
session-scoped uploaded corpus (``session:{thread}``), and fetched web pages
(``web:{thread}``) never bleed into one another.

Construction is cheap and does not touch the database or download the embedding
model — the first ``search()``/``ingest()`` call does. FastEmbed
(BAAI/bge-small-en-v1.5, local ONNX) is used for embeddings rather than a hosted
API: the project is DeepSeek-first (no first-party embedding endpoint) and this
avoids a second paid API key.
"""

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_SCHEMA = "ai"
_DEFAULT_MAX_RESULTS = 10
_TABLE_SUFFIX = "_document_chunks"
# Postgres caps identifiers at 63 chars. Agno PgVector derives index names as
# ``idx_{table}_content_hash`` (its longest), so the table name itself must leave
# room for that: 63 - len("idx_") - len("_content_hash") = 46.
_MAX_TABLE_NAME = 63 - len("idx_") - len("_content_hash")  # 46


def _table_for(namespace: str) -> str:
    """Map a namespace to its pgvector table name.

    ``"hic"`` resolves to ``hic_document_chunks`` — backward-compatible with the
    table the HIC mining pipeline already populates. Arbitrary namespaces
    (e.g. ``"session:<uuid>"``) are sanitized; long ones are shortened with a
    deterministic hash so the table name — and the index names PgVector derives
    from it — stay within Postgres's 63-char identifier limit.
    """
    slug = (
        re.sub(r"[^a-z0-9]+", "_", (namespace or "default").strip().lower()).strip("_") or "default"
    )
    table = f"{slug}{_TABLE_SUFFIX}"
    if len(table) <= _MAX_TABLE_NAME:
        return table
    # Too long (e.g. session:<uuid>): keep a short readable tag from the leading
    # token + a deterministic hash of the full namespace. Worst case:
    # 16 (tag) + 1 + 12 (hash) + 16 (suffix) = 45 <= 46.
    tag = slug.split("_", 1)[0][:16]
    digest = hashlib.sha1(namespace.encode("utf-8")).hexdigest()[:12]
    return f"{tag}_{digest}{_TABLE_SUFFIX}"


def _doc_to_dict(doc: Any) -> Dict[str, Any]:
    """Serialize an Agno retrieval Document into a JSON-safe hit dict."""
    payload: Dict[str, Any] = {}
    try:
        payload = doc.to_dict()
    except Exception:  # noqa: BLE001 - fall back to attribute access
        payload = {}
    return {
        "content": getattr(doc, "content", None) or payload.get("content"),
        "name": getattr(doc, "name", None) or payload.get("name"),
        "metadata": getattr(doc, "meta_data", None) or payload.get("meta_data") or {},
        "score": getattr(doc, "reranking_score", None),
    }


class KnowledgeStore:
    """A single namespaced corpus backed by pgvector + FastEmbed."""

    def __init__(
        self,
        namespace: str,
        db_url: str,
        *,
        schema: str = _SCHEMA,
        max_results: int = _DEFAULT_MAX_RESULTS,
    ) -> None:
        self.namespace = namespace
        self.table_name = _table_for(namespace)
        self._db_url = db_url
        self._schema = schema
        self._max_results = max_results
        self._knowledge = None  # built lazily on first use

    def as_knowledge(self):
        """Return the underlying Agno ``Knowledge`` (for attaching to an Agent).

        Built lazily so merely constructing a store — e.g. while assembling a
        team — never connects to Postgres or loads the embedding model.
        """
        if self._knowledge is None:
            from agno.knowledge.embedder.fastembed import FastEmbedEmbedder
            from agno.knowledge.knowledge import Knowledge
            from agno.vectordb.pgvector import PgVector, SearchType

            self._knowledge = Knowledge(
                vector_db=PgVector(
                    table_name=self.table_name,
                    schema=self._schema,
                    db_url=self._db_url,
                    search_type=SearchType.hybrid,
                    embedder=FastEmbedEmbedder(),
                ),
                max_results=self._max_results,
            )
        return self._knowledge

    def search(self, query: str, max_results: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve the most relevant chunks for ``query`` as JSON-safe dicts."""
        docs = self.as_knowledge().search(query=query, max_results=max_results or self._max_results)
        return [_doc_to_dict(d) for d in docs]

    def ingest(
        self,
        text: str,
        *,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Embed a piece of text into this corpus (chunking handled upstream)."""
        self.as_knowledge().add_content(text_content=text, name=name, metadata=metadata)

    def drop(self) -> None:
        """Best-effort drop of this corpus's pgvector table.

        Used to tear down ephemeral corpora (e.g. a per-session uploaded corpus)
        so they don't accumulate. Idempotent (``DROP TABLE IF EXISTS``); never
        raises — a failed drop is logged and swallowed.
        """
        from sqlalchemy import create_engine, text

        engine = create_engine(self._db_url)
        try:
            with engine.begin() as conn:
                conn.execute(text(f'DROP TABLE IF EXISTS "{self._schema}"."{self.table_name}"'))
        except Exception:  # noqa: BLE001 - cleanup is best-effort
            logger.warning("Failed to drop corpus table %s.%s", self._schema, self.table_name)
        finally:
            engine.dispose()


def default_knowledge_store(
    namespace: str, *, max_results: int = _DEFAULT_MAX_RESULTS
) -> KnowledgeStore:
    """Build a ``KnowledgeStore`` from the shared pgvector connection config.

    Reuses the HIC pipeline's Postgres configuration (``HIC_PG_*`` env), which
    points at the pgvector-enabled ``hic-postgres`` service — the same instance
    every corpus lives in. (A dedicated RAG config is future work; see
    ``docs/architecture/rag-knowledge.md``.) Raises ``HicConfigError`` if the
    pgvector connection is not configured.
    """
    from cs_copilot.pipelines.hic_mining.config import HicConfig
    from cs_copilot.pipelines.hic_mining.db.engine import postgres_dsn

    config = HicConfig.from_env()
    config.require_postgres()
    return KnowledgeStore(namespace=namespace, db_url=postgres_dsn(config), max_results=max_results)
